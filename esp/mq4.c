// micro-qwen4 decode engine (see mq4.h). The int8 and W4R PIE kernels and the int8 KV attention come from
// micro-qwen3 (esp/microqwen.c); the Gated DeltaNet step, the conv, the gates and partial RoPE are new.
#include "mq4.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

uint64_t mq4_prof_us[MQ4P_N];
uint64_t (*mq4_now_us)(void) = NULL;
int mq4_pie = 1;

static void *heap_a16(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 16, (n + 15) & ~(size_t)15)) return NULL;
    return p;
}
void *(*mq4_alloc_fast)(size_t n) = heap_a16;
void *(*mq4_alloc_slow)(size_t n) = heap_a16;

#define PROF_T(v) uint64_t v = mq4_now_us ? mq4_now_us() : 0
#define PROF_ADD(k, t0) do { if (mq4_now_us) { uint64_t _t = mq4_now_us(); mq4_prof_us[k] += _t - (t0); (t0) = _t; } } while (0)

// ---- int8 · int8 -> int32 (PIE: 16 products per instruction into the 40-bit ACCX). Needs 16-aligned, n % 16 == 0.
static int32_t dot_s8(const int8_t *w, const int8_t *x, int n) {
#if defined(MQ_PIE)
    if (mq4_pie && ((((uintptr_t)w) | ((uintptr_t)x)) & 15) == 0 && (n & 15) == 0) {
        int32_t r;
        __asm__ volatile("ee.zero.accx" ::: "memory");
        for (int i = 0; i < n; i += 16)
            __asm__ volatile("ee.vld.128.ip q0, %0, 16\n\t"
                             "ee.vld.128.ip q1, %1, 16\n\t"
                             "ee.vmulas.s8.accx q0, q1"
                             : "+r"(w), "+r"(x)::"memory");
        __asm__ volatile("movi a8, 0\n\tee.srs.accx %0, a8, 0" : "=r"(r)::"a8");
        return r;
    }
#endif
    int32_t acc = 0;
    for (int i = 0; i < n; i++) acc += (int32_t)w[i] * x[i];
    return acc;
}

#if defined(MQ_PIE)
static const uint8_t MASK0F[16] __attribute__((aligned(16))) = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15};
#endif

// ---- W4R row: Σ u·x over groups of 32 (u = nibble), without the zero-point correction (−8·Σx, by the caller)
static int32_t dot_u4row(const uint8_t *w, const int8_t *x, int groups) {
#if defined(MQ_PIE)
    if (mq4_pie) {
        int32_t r;
        __asm__ volatile("ee.vld.128.ip q7, %[m], 0\n\t"
                         "ee.zero.accx" : : [m] "r"(MASK0F) : "memory");
        for (int g = 0; g < groups; g++)
            __asm__ volatile("movi a9, 4\n\t"
                             "ssr a9\n\t"
                             "ee.vld.128.ip q0, %[w], 16\n\t"
                             "ee.vld.128.ip q1, %[x], 16\n\t"
                             "ee.vld.128.ip q2, %[x], 16\n\t"
                             "ee.andq q3, q0, q7\n\t"
                             "ee.vsr.32 q4, q0\n\t"
                             "ee.andq q4, q4, q7\n\t"
                             "ee.vmulas.s8.accx q3, q1\n\t"
                             "ee.vmulas.s8.accx q4, q2"
                             : [w] "+r"(w), [x] "+r"(x) : : "a9", "memory");
        __asm__ volatile("movi a9, 0\n\tee.srs.accx %0, a9, 0" : "=r"(r) : : "a9");
        return r;
    }
#endif
    int32_t acc = 0;
    for (int g = 0; g < groups; g++, w += 16, x += 32)
        for (int i = 0; i < 16; i++) acc += (int32_t)(w[i] & 15) * x[i] + (int32_t)(w[i] >> 4) * x[16 + i];
    return acc;
}

static float quant_s8(int8_t *q, const float *x, int n) {
    float amax = 0;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float s = amax / 127.0f + 1e-12f, inv = 1.0f / s;
    for (int i = 0; i < n; i++) {
        float t = roundf(x[i] * inv);
        q[i] = (int8_t)(t > 127 ? 127 : t < -127 ? -127 : t);
    }
    return s;
}

static void matmul(MQ4Model *m, float *y, const MQ4Mat *W, const float *x) {
    if (W->bits == 32) {
        for (int o = 0; o < W->out; o++) {
            const float *r = W->f + (size_t)o * W->in;
            float acc = 0;
            for (int i = 0; i < W->in; i++) acc += r[i] * x[i];
            y[o] = acc;
        }
        return;
    }
    float sx = quant_s8(m->xq, x, W->in);
    int32_t sum = 0;
    for (int i = 0; i < W->in; i++) sum += m->xq[i];
    int G = W->in / 32;
    for (int o = 0; o < W->out; o++)
        y[o] = (float)(dot_u4row(W->q4 + (size_t)o * G * 16, m->xq, G) - 8 * sum) * W->s[o] * sx;
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
}
static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static void l2norm(float *x, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss + 1e-6f);
    for (int i = 0; i < n; i++) x[i] *= r;
}

static size_t g_fast, g_slow;
static void *state_alloc(size_t n) {
    void *p = mq4_alloc_fast(n);
    if (p) { g_fast += n; return p; }
    p = mq4_alloc_slow(n);
    if (p) g_slow += n;
    return p;
}

static void *work_alloc(size_t n) {          // work buffers: fast memory first, like the state
    void *p = mq4_alloc_fast(n);
    return p ? p : mq4_alloc_slow(n);
}

int mq4_init(MQ4Model *m, int state_fmt) {
    MQ4Config *c = &m->c;
    m->state_fmt = state_fmt;
    int C = 2 * c->nk * c->dk + c->nv * c->dv;              // GDN conv channels: q, k, v
    int big = c->vocab;
    int mix = C + c->nv * c->dv + 2 * c->nv;
    int amix = c->heads * c->hd * 2 + 2 * c->kv_heads * c->hd;
    if (mix > big) big = mix;
    if (amix > big) big = amix;
    if (2 * c->inter > big) big = 2 * c->inter;
    int wide = c->dim > c->inter ? c->dim : c->inter;
    if (c->heads * c->hd > wide) wide = c->heads * c->hd;
    if (c->nv * c->dv > wide) wide = c->nv * c->dv;
    m->x = work_alloc(c->dim * 4); m->xn = work_alloc(c->dim * 4); m->y = work_alloc(c->dim * 4);
    m->hb = work_alloc((size_t)big * 4); m->logits = work_alloc((size_t)c->vocab * 4);
    m->qkv = work_alloc((size_t)C * 4); m->att = work_alloc((size_t)c->heads * c->hd * 4);
    m->gdn_out = work_alloc((size_t)c->nv * c->dv * 4); m->kv = work_alloc(c->dv * 4); m->delta = work_alloc(c->dv * 4);
    m->scores = work_alloc((size_t)(c->max_pos + 16) * 4);
    m->xq = work_alloc(wide + 32); m->qq = work_alloc(c->hd); m->wq = work_alloc(c->max_pos + 16);
    if (!m->x || !m->xn || !m->y || !m->hb || !m->logits || !m->qkv || !m->att || !m->gdn_out || !m->kv ||
        !m->delta || !m->scores || !m->xq || !m->qq || !m->wq) return -1;
    g_fast = g_slow = 0;
    for (int l = 0; l < c->layers; l++) {
        MQ4Layer *L = &m->L[l];
        if (c->full[l]) {
            size_t per = (size_t)c->max_pos * c->kv_heads * c->hd;
            L->kq = state_alloc(per); L->vT = state_alloc(per);
            L->ks = state_alloc((size_t)c->max_pos * c->kv_heads * 4);
            L->vs = state_alloc((size_t)c->max_pos * c->kv_heads * 4);
            if (!L->kq || !L->vT || !L->ks || !L->vs) return -2;
        } else {
            size_t n = (size_t)c->nv * c->dk * c->dv * (state_fmt == MQ4_STATE_I16 ? 2 : 4);
            L->S = state_alloc(n);
            L->conv_hist = state_alloc((size_t)(c->conv_k - 1) * C * 4);
            L->S_scale = state_alloc(c->nv * 4); L->S_max = state_alloc(c->nv * 4);
            if (!L->S || !L->conv_hist || !L->S_scale || !L->S_max) return -3;
        }
    }
    m->state_internal = g_fast; m->state_external = g_slow;
    mq4_reset(m);
    return 0;
}

void mq4_reset(MQ4Model *m) {
    MQ4Config *c = &m->c;
    int C = 2 * c->nk * c->dk + c->nv * c->dv;
    for (int l = 0; l < c->layers; l++) {
        MQ4Layer *L = &m->L[l];
        if (c->full[l]) {
            memset(L->vT, 0, (size_t)c->max_pos * c->kv_heads * c->hd);   // the attention tail reads zeros past pos
        } else {
            memset(L->S, 0, (size_t)c->nv * c->dk * c->dv * (m->state_fmt == MQ4_STATE_I16 ? 2 : 4));
            memset(L->conv_hist, 0, (size_t)(c->conv_k - 1) * C * 4);
            for (int h = 0; h < c->nv; h++) { L->S_scale[h] = 1.0f; L->S_max[h] = 0; }
        }
    }
}

// ---- gated delta rule, one token, one value head. S [dk][dv]; q carries dk^-0.5; a = exp(g).
static void delta_f32(float *S, const float *q, const float *k, const float *v, float a, float beta, float *out,
                      float *kv, float *delta, int dk, int dv) {
    for (int j = 0; j < dv; j++) kv[j] = 0;
    for (int i = 0; i < dk; i++) {
        const float *r = S + (size_t)i * dv; float ki = k[i];
        for (int j = 0; j < dv; j++) kv[j] += r[j] * ki;
    }
    for (int j = 0; j < dv; j++) { delta[j] = (v[j] - a * kv[j]) * beta; out[j] = 0; }
    for (int i = 0; i < dk; i++) {
        float *r = S + (size_t)i * dv; float ki = k[i], qi = q[i];
        for (int j = 0; j < dv; j++) { float s = a * r[j] + ki * delta[j]; r[j] = s; out[j] += s * qi; }
    }
}

// int16 state with one scale per head: S = s·Ŝ. The decay only scales s; the new scale is picked from a bound on
// |a·S + k·δ| so Ŝ always uses the int16 range (no overflow, no slow loss of precision as s shrinks).
static void delta_i16(int16_t *S, float *sp, int32_t *mp, const float *q, const float *k, const float *v, float a,
                      float beta, float *out, float *kv, float *delta, int dk, int dv) {
    float s = *sp, as = a * s;
    for (int j = 0; j < dv; j++) kv[j] = 0;
    float kmax = 0;
    for (int i = 0; i < dk; i++) {
        const int16_t *r = S + (size_t)i * dv; float ki = k[i];
        if (fabsf(ki) > kmax) kmax = fabsf(ki);
        for (int j = 0; j < dv; j++) kv[j] += (float)r[j] * ki;
    }
    float dmax = 0;
    for (int j = 0; j < dv; j++) {
        delta[j] = (v[j] - as * kv[j]) * beta; out[j] = 0;
        if (fabsf(delta[j]) > dmax) dmax = fabsf(delta[j]);
    }
    float bound = as * (float)*mp + kmax * dmax;
    float ns = bound > 1e-30f ? bound / 32767.0f : 1.0f, inv = 1.0f / ns;
    int32_t nm = 0;
    for (int i = 0; i < dk; i++) {
        int16_t *r = S + (size_t)i * dv; float ki = k[i], qi = q[i];
        for (int j = 0; j < dv; j++) {
            float f = as * (float)r[j] + ki * delta[j];
            int32_t t = (int32_t)lrintf(f * inv);
            t = t > 32767 ? 32767 : t < -32767 ? -32767 : t;
            r[j] = (int16_t)t;
            int32_t at = t < 0 ? -t : t; if (at > nm) nm = at;
            out[j] += f * qi;
        }
    }
    *sp = ns; *mp = nm;
}

static void gdn_step(MQ4Model *m, MQ4Layer *L, int pos, uint64_t *t) {
    MQ4Config *c = &m->c;
    int kd = c->nk * c->dk, vd = c->nv * c->dv, C = 2 * kd + vd, K = c->conv_k;
    float *h = m->hb;                                    // rows: qkv [C], z [vd], b [nv], a [nv]
    matmul(m, h, &L->mix_in, m->xn);
    PROF_ADD(MQ4P_MAT, *t);
    if (pos == 0) memset(L->conv_hist, 0, (size_t)(K - 1) * C * 4);
    for (int ch = 0; ch < C; ch++) {                     // window oldest first: hist[0..K-2], then the current row
        const float *w = L->conv_w + (size_t)ch * K;
        float acc = h[ch] * w[K - 1];
        for (int j = 0; j < K - 1; j++) acc += L->conv_hist[(size_t)j * C + ch] * w[j];
        m->qkv[ch] = silu(acc);
    }
    memmove(L->conv_hist, L->conv_hist + C, (size_t)(K - 2) * C * 4);
    memcpy(L->conv_hist + (size_t)(K - 2) * C, h, (size_t)C * 4);
    float *q = m->qkv, *k = m->qkv + kd, *v = m->qkv + 2 * kd, *z = h + C, *b = h + C + vd, *ga = h + C + vd + c->nv;
    float qs = 1.0f / sqrtf((float)c->dk);
    for (int hk = 0; hk < c->nk; hk++) {
        l2norm(q + hk * c->dk, c->dk); l2norm(k + hk * c->dk, c->dk);
        for (int i = 0; i < c->dk; i++) q[hk * c->dk + i] *= qs;
    }
    int rep = c->nv / c->nk;
    for (int hv = 0; hv < c->nv; hv++) {
        float beta = sigm(b[hv]);
        float g = pos == 0 ? -60.0f : -expf(L->A_log[hv]) * softplus(ga[hv] + L->dt_bias[hv]);
        float a = expf(g);
        const float *qh = q + (hv / rep) * c->dk, *kh = k + (hv / rep) * c->dk;
        float *o = m->gdn_out + hv * c->dv;
        size_t off = (size_t)hv * c->dk * c->dv;
        if (m->state_fmt == MQ4_STATE_I16)
            delta_i16((int16_t *)L->S + off, &L->S_scale[hv], &L->S_max[hv], qh, kh, v + hv * c->dv, a, beta, o,
                      m->kv, m->delta, c->dk, c->dv);
        else
            delta_f32((float *)L->S + off, qh, kh, v + hv * c->dv, a, beta, o, m->kv, m->delta, c->dk, c->dv);
        rmsnorm(o, o, L->gnorm, c->dv, c->eps);
        for (int j = 0; j < c->dv; j++) o[j] *= sigm(z[hv * c->dv + j]);
    }
    PROF_ADD(MQ4P_GDN, *t);
    matmul(m, m->y, &L->mix_out, m->gdn_out);
    PROF_ADD(MQ4P_MAT, *t);
}

// Partial rotate-half RoPE on the first rot dims: pairs (i, i + rot/2).
static void rope(float *x, int rot, const float *cs, const float *sn) {
    int half = rot / 2;
    for (int i = 0; i < half; i++) {
        float a = x[i], b = x[i + half];
        x[i] = a * cs[i] - b * sn[i];
        x[i + half] = b * cs[i] + a * sn[i];
    }
}

static void attend_q8(float *out, const float *qh, const int8_t *kq, const float *ks, const int8_t *vT,
                      const float *vs, int8_t *qq, int8_t *wq, float *scores, int pos, int hd, int kstride,
                      int sstride, int max_pos, float scale) {
    float sq = quant_s8(qq, qh, hd);
    float mx = -1e30f;
    for (int t = 0; t <= pos; t++) {
        float s = (float)dot_s8(qq, kq + (size_t)t * kstride, hd) * sq * ks[(size_t)t * sstride] * scale;
        scores[t] = s;
        if (s > mx) mx = s;
    }
    float sum = 0;
    for (int t = 0; t <= pos; t++) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
    float inv = 1.0f / sum;
    for (int t = 0; t <= pos; t++) scores[t] *= inv * vs[(size_t)t * sstride];
    int Lp = (pos + 16) & ~15;
    float sw = quant_s8(wq, scores, pos + 1);
    memset(wq + pos + 1, 0, Lp - pos - 1);
    for (int i = 0; i < hd; i++) out[i] = (float)dot_s8(wq, vT + (size_t)i * max_pos, Lp) * sw;
}

static void attn_step(MQ4Model *m, MQ4Layer *L, int pos, uint64_t *t, const float *cs, const float *sn) {
    MQ4Config *c = &m->c;
    int H = c->heads, hd = c->hd, G = c->kv_heads;
    float *h = m->hb;                                    // rows: per head [q hd, gate hd], then k [G*hd], v [G*hd]
    matmul(m, h, &L->mix_in, m->xn);
    PROF_ADD(MQ4P_MAT, *t);
    float *kk = h + H * 2 * hd, *vv = kk + G * hd;
    for (int g = 0; g < G; g++) {
        float *kg = kk + g * hd;
        rmsnorm(kg, kg, L->k_norm, hd, c->eps);
        rope(kg, c->rot, cs, sn);
        L->ks[(size_t)pos * G + g] = quant_s8(L->kq + ((size_t)pos * G + g) * hd, kg, hd);
        L->vs[(size_t)pos * G + g] = quant_s8(m->qq, vv + g * hd, hd);
        int8_t *vTg = L->vT + (size_t)g * hd * c->max_pos;
        for (int i = 0; i < hd; i++) vTg[(size_t)i * c->max_pos + pos] = m->qq[i];
    }
    float scale = 1.0f / sqrtf((float)hd);
    for (int hh = 0; hh < H; hh++) {
        float *qh = h + hh * 2 * hd, *gate = qh + hd;
        rmsnorm(qh, qh, L->q_norm, hd, c->eps);
        rope(qh, c->rot, cs, sn);
        int g = hh / (H / G);
        float *o = m->att + hh * hd;
        attend_q8(o, qh, L->kq + (size_t)g * hd, L->ks + g, L->vT + (size_t)g * hd * c->max_pos, L->vs + g, m->qq,
                  m->wq, m->scores, pos, hd, G * hd, G, c->max_pos, scale);
        for (int i = 0; i < hd; i++) o[i] *= sigm(gate[i]);
    }
    PROF_ADD(MQ4P_ATTN, *t);
    matmul(m, m->y, &L->mix_out, m->att);
    PROF_ADD(MQ4P_MAT, *t);
}

float *mq4_step(MQ4Model *m, int token, int pos) {
    MQ4Config *c = &m->c;
    int d = c->dim;
    PROF_T(t);
    if (m->emb.bits == 4) {
        const uint8_t *er = m->emb.q4 + (size_t)token * (d / 32) * 16;
        float sc = m->emb.s[token];
        for (int i = 0; i < d; i++) {
            int g = i >> 5, j = i & 31;
            uint8_t bb = er[g * 16 + (j & 15)];
            m->x[i] = (float)((j < 16 ? (bb & 15) : (bb >> 4)) - 8) * sc;
        }
    } else memcpy(m->x, m->emb.f + (size_t)token * d, d * 4);
    float cs[32], sn[32];
    for (int i = 0; i < c->rot / 2; i++) {
        float ang = (float)pos * powf(c->theta, -(float)i / (c->rot / 2));
        cs[i] = cosf(ang); sn[i] = sinf(ang);
    }
    PROF_ADD(MQ4P_OTHER, t);
    for (int l = 0; l < c->layers; l++) {
        MQ4Layer *L = &m->L[l];
        rmsnorm(m->xn, m->x, L->in_norm, d, c->eps);
        PROF_ADD(MQ4P_OTHER, t);
        if (c->full[l]) attn_step(m, L, pos, &t, cs, sn);
        else gdn_step(m, L, pos, &t);
        for (int i = 0; i < d; i++) m->x[i] += m->y[i];
        rmsnorm(m->xn, m->x, L->post_norm, d, c->eps);
        PROF_ADD(MQ4P_OTHER, t);
        matmul(m, m->hb, &L->gate_up, m->xn);
        PROF_ADD(MQ4P_MAT, t);
        for (int i = 0; i < c->inter; i++) m->hb[i] = silu(m->hb[i]) * m->hb[c->inter + i];
        PROF_ADD(MQ4P_OTHER, t);
        matmul(m, m->y, &L->down, m->hb);
        PROF_ADD(MQ4P_MAT, t);
        for (int i = 0; i < d; i++) m->x[i] += m->y[i];
    }
    rmsnorm(m->xn, m->x, m->final_norm, d, c->eps);
    PROF_ADD(MQ4P_OTHER, t);
    matmul(m, m->logits, &m->emb, m->xn);
    PROF_ADD(MQ4P_HEAD, t);
    return m->logits;
}
