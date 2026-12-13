// micro-qwen4 decode engine (see mq4.h). The int8 and W4R PIE kernels and the int8 KV attention come from
// micro-qwen3 (esp/microqwen.c); the Gated DeltaNet step, the conv, the gates and partial RoPE are new.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L   // posix_memalign under -std=c11 (the studio build)
#endif
#include "mq4.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

uint64_t mq4_prof_us[MQ4P_N];
#ifdef MQ_TRACE
MQ4Trace *mq4_trace = NULL;
static int g_tl;                 // the layer being traced
static float *g_tr_p;            // attend_q8 writes this head's attention weights here (NULL: not traced)
#endif
uint64_t (*mq4_now_us)(void) = NULL;
int mq4_pie = 1;
int mq4_pie_rows = 1;
int mq4_moe_force0 = 0;
int (*mq4_ng_read)(size_t off, void *dst, size_t n) = NULL;
void (*mq4_par)(void (*fn)(void *, int, int, int), void *, int) = NULL;
int mq4_par_mask = 0;
static int g_mbit = MQ4_PAR_MAT;   // which mask bit the matrix rows go by: layer matrices, or the output layer
static inline int par_on(int bit) { return mq4_par && (mq4_par_mask & bit); }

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

// ---- int16 · int16 (PIE: 8 products per instruction into the 40-bit ACCX). Returned as float: the sum can pass
// 2^31 (64 products of up to 2^29), so ACCX is read shifted right by 4 and scaled back. Needs 16-aligned, n % 8 == 0.
static float dot_s16(const int16_t *a, const int16_t *b, int n) {
#if defined(MQ_PIE)
    if (mq4_pie && ((((uintptr_t)a) | ((uintptr_t)b)) & 15) == 0 && (n & 7) == 0) {
        int32_t r;
        __asm__ volatile("ee.zero.accx" ::: "memory");
        for (int i = 0; i < n; i += 8)
            __asm__ volatile("ee.vld.128.ip q0, %0, 16\n\t"
                             "ee.vld.128.ip q1, %1, 16\n\t"
                             "ee.vmulas.s16.accx q0, q1"
                             : "+r"(a), "+r"(b)::"memory");
        __asm__ volatile("movi a8, 4\n\tee.srs.accx %0, a8, 0" : "=r"(r)::"a8");
        return (float)r * 16.0f;
    }
#endif
    int64_t acc = 0;                                     // the same as ACCX read out: >> 4 (floor), saturated
    for (int i = 0; i < n; i++) acc += (int32_t)a[i] * b[i];
    acc >>= 4;
    if (acc > INT32_MAX) acc = INT32_MAX;
    if (acc < INT32_MIN) acc = INT32_MIN;
    return (float)(int32_t)acc * 16.0f;
}

static inline int32_t fround(float x);
static float quant_s8(int8_t *q, const float *x, int n) {
    float amax = 0;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float s = amax / 127.0f + 1e-12f, inv = 1.0f / s;
    for (int i = 0; i < n; i++) {
        int32_t t = fround(x[i] * inv);
        q[i] = (int8_t)(t > 127 ? 127 : t < -127 ? -127 : t);
    }
    return s;
}

// y = W x with x already quantized (xq, its sum and scale): several matrices that read the same input quantize it once.
typedef struct { float *y; const MQ4Mat *W; const float *x; const int8_t *xq; int32_t sum; float sx; } MatJob;
static void mat_rows(void *arg, int lo, int hi, int w) {
    (void)w;
    MatJob *j = arg; const MQ4Mat *W = j->W; float *y = j->y;
    if (W->bits == 32) {
        for (int o = lo; o < hi; o++) {
            const float *r = W->f + (size_t)o * W->in;
            float acc = 0;
            for (int i = 0; i < W->in; i++) acc += r[i] * j->x[i];
            y[o] = acc;
        }
        return;
    }
    if (W->bits == 8) {
        for (int o = lo; o < hi; o++) y[o] = (float)dot_s8(W->q8 + (size_t)o * W->in, j->xq, W->in) * W->s[o] * j->sx;
        return;
    }
    int G = W->in / 32;
    for (int o = lo; o < hi; o++)
        y[o] = (float)(dot_u4row(W->q4 + (size_t)o * G * 16, j->xq, G) - 8 * j->sum) * W->s[o] * j->sx;
}

static void matmul_pre(float *y, const MQ4Mat *W, const float *x, const int8_t *xq, int32_t sum, float sx) {
    MatJob j = {y, W, x, xq, sum, sx};
    if (par_on(g_mbit) && W->out >= 32) mq4_par(mat_rows, &j, W->out);   // ADR-027: half of the rows on core 0
    else mat_rows(&j, 0, W->out, 0);
}

static void matmul(MQ4Model *m, float *y, const MQ4Mat *W, const float *x) {
    float sx = 0;
    int32_t sum = 0;
    if (W->bits != 32) {
        sx = quant_s8(m->xq, x, W->in);
        for (int i = 0; i < W->in; i++) sum += m->xq[i];
    }
    matmul_pre(y, W, x, m->xq, sum, sx);
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
}
// Fast math for the board, where expf costs ~1060 ns, a float division ~320 and lrintf ~350 (measured): the FPU has
// no divider and libm is generic. fround: nearest integer (halves away from zero). fexp: 2^n · 2^f with n the nearest
// integer to x·log2 e and a degree-6 polynomial for 2^f on [-0.5, 0.5] (Cephes exp2f, relative error ~2e-7).
// frecip (y > 0): bit trick start (~12%) and three Newton steps (~1e-7).
static inline int32_t fround(float x) { return (int32_t)(x >= 0 ? x + 0.5f : x - 0.5f); }
static inline float fexp(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float t = x * 1.44269504f;
    int32_t n = fround(t);
    float f = t - (float)n;
    float p = 1.535336188e-4f;
    p = p * f + 1.339887440e-3f; p = p * f + 9.618437357e-3f; p = p * f + 5.550332471e-2f;
    p = p * f + 2.402264791e-1f; p = p * f + 6.931472028e-1f; p = p * f + 1.0f;
    union { uint32_t u; float f; } b = { (uint32_t)(n + 127) << 23 };
    return p * b.f;
}
static inline float frecip(float y) {
    union { float f; uint32_t u; } b = { y };
    b.u = 0x7EF311C3u - b.u;
    float r = b.f;
    r = r * (2.0f - y * r); r = r * (2.0f - y * r); r = r * (2.0f - y * r);
    return r;
}
static inline float sigm(float x) { return frecip(1.0f + fexp(-x)); }
float mq4_exp(float x) { return fexp(x); }
static inline float silu(float x) { return x * frecip(1.0f + fexp(-x)); }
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

static int layer_state(MQ4Model *m, MQ4Layer *L, int l) {
    MQ4Config *c = &m->c;
    int C = 2 * c->nk * c->dk + c->nv * c->dv;
    if (c->full[l]) {
        size_t per = (size_t)c->max_pos * c->kv_heads * c->hd;
        L->kq = state_alloc(per); L->vT = state_alloc(per);
        L->ks = state_alloc((size_t)c->max_pos * c->kv_heads * 4);
        L->vs = state_alloc((size_t)c->max_pos * c->kv_heads * 4);
        if (!L->kq || !L->vT || !L->ks || !L->vs) return -2;
    } else {
        size_t n = (size_t)c->nv * c->dk * c->dv * (m->state_fmt == MQ4_STATE_F32 ? 4 : 2);
        L->S = state_alloc(n);
        L->conv_hist = state_alloc((size_t)(c->conv_k - 1) * C * 4);
        L->S_scale = state_alloc(c->nv * 4); L->S_max = state_alloc(c->nv * 4);
        if (!L->S || !L->conv_hist || !L->S_scale || !L->S_max) return -3;
    }
    return 0;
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
    if (2 * c->exp_inter > big) big = 2 * c->exp_inter;
    if (2 * c->shared_inter > big) big = 2 * c->shared_inter;
    int wide = c->dim > c->inter ? c->dim : c->inter;
    if (c->exp_inter > wide) wide = c->exp_inter;
    if (c->shared_inter > wide) wide = c->shared_inter;
    if (c->heads * c->hd > wide) wide = c->heads * c->hd;
    if (c->nv * c->dv > wide) wide = c->nv * c->dv;
    m->x = work_alloc(c->dim * 4); m->xn = work_alloc(c->dim * 4); m->y = work_alloc(c->dim * 4);
    m->hb = work_alloc((size_t)big * 4); m->logits = work_alloc((size_t)c->vocab * 4);
    m->qkv = work_alloc((size_t)C * 4); m->att = work_alloc((size_t)c->heads * c->hd * 4);
    m->gdn_out = work_alloc((size_t)c->nv * c->dv * 4); m->kv = work_alloc(c->dv * 4); m->delta = work_alloc(c->dv * 4);
    m->scores = work_alloc((size_t)(c->max_pos + 16) * 4);
    m->xq = work_alloc(wide + 32); m->qq = work_alloc(c->hd); m->wq = work_alloc(c->max_pos + 16);
    m->k16 = work_alloc(c->dk * 2); m->q16 = work_alloc(c->dk * 2); m->ey = work_alloc(c->dim * 4); m->xq2 = work_alloc(c->dim + 32);
    if (!m->x || !m->xn || !m->y || !m->hb || !m->logits || !m->qkv || !m->att || !m->gdn_out || !m->kv ||
        !m->delta || !m->scores || !m->xq || !m->qq || !m->wq || !m->k16 || !m->q16 || !m->ey || !m->xq2) return -1;
    if (mq4_par) {                                       // the other core's scratch (ADR-027)
        m->k16b = work_alloc(c->dk * 2); m->q16b = work_alloc(c->dk * 2);
        m->kvb = work_alloc(c->dv * 4); m->deltab = work_alloc(c->dv * 4);
        m->scoresb = work_alloc((size_t)(c->max_pos + 16) * 4);
        m->qqb = work_alloc(c->hd); m->wqb = work_alloc(c->max_pos + 16);
        if (!m->k16b || !m->q16b || !m->kvb || !m->deltab || !m->scoresb || !m->qqb || !m->wqb) return -1;
    }
    g_fast = g_slow = 0;
    for (int l = 0; l < c->layers; l++) { int rc = layer_state(m, &m->L[l], l); if (rc) return rc; }
    int nw = 0, GD = c->kv_heads * c->hd, dec = 0;
    for (int l = 0; l < c->layers; l++) { nw += c->writer[l]; dec |= c->full[l] == 2; }
    if (nw) { m->depth = work_alloc((size_t)nw * 2 * GD * 4); if (!m->depth) return -5; }
    if (c->loops > 1 || dec) {
        m->zmem = work_alloc(c->dim * 4); m->xkv = work_alloc(2 * GD * 4);
        if (!m->zmem || !m->xkv) return -5;
        for (int l = 0; l < c->layers; l++)
            if (c->reader[l] && !c->full[l]) {
                m->L[l].Sm = state_alloc((size_t)c->nv * c->dk * c->dv * 4);
                if (!m->L[l].Sm) return -5;
            }
        if (c->loop_mode == 1) {                       // residual loops: the same weights, a state per pass
            m->loopL = calloc((size_t)(c->loops - 1) * c->layers, sizeof(MQ4Layer));
            if (!m->loopL) return -5;
            for (int r = 1; r < c->loops; r++)
                for (int l = 0; l < c->layers; l++) {
                    MQ4Layer *L = &m->loopL[(r - 1) * c->layers + l];
                    *L = m->L[l];
                    int rc = layer_state(m, L, l); if (rc) return rc;
                }
        }
    }
    if (c->ng_n) {
        int W = c->ng_n * c->ng_heads * c->ng_dim, dil = 0;
        for (int o = 0; o < c->ng_n; o++) if (c->ng_order[o] > dil) dil = c->ng_order[o];
        m->ng_e = work_alloc(W * 4); m->ng_k = work_alloc(c->dim * 4); m->ng_v = work_alloc(c->dim * 4);
        m->ng_row = work_alloc(c->ng_dim + 16);
        if (!m->ng_e || !m->ng_k || !m->ng_v || !m->ng_row) return -4;
        if (c->ng_conv) {
            m->ng_chist = state_alloc((size_t)(c->ng_conv - 1) * dil * c->dim * 4);
            if (!m->ng_chist) return -4;
        }
    }
    m->state_internal = g_fast; m->state_external = g_slow;
    mq4_reset(m);
    return 0;
}

void mq4_reset(MQ4Model *m) {
    MQ4Config *c = &m->c;
    int C = 2 * c->nk * c->dk + c->nv * c->dv;
    int passes = c->loops > 1 && c->loop_mode == 1 ? c->loops : 1;
    for (int k = 0; k < passes * c->layers; k++) {
        int l = k % c->layers;
        MQ4Layer *L = k < c->layers ? &m->L[l] : &m->loopL[k - c->layers];
        if (c->full[l]) {
            memset(L->vT, 0, (size_t)c->max_pos * c->kv_heads * c->hd);   // the attention tail reads zeros past pos
        } else {
            memset(L->S, 0, (size_t)c->nv * c->dk * c->dv * (m->state_fmt == MQ4_STATE_F32 ? 4 : 2));
            memset(L->conv_hist, 0, (size_t)(c->conv_k - 1) * C * 4);
            for (int h = 0; h < c->nv; h++) { L->S_scale[h] = 1.0f; L->S_max[h] = 0; }
            if (L->Sm) memset(L->Sm, 0, (size_t)c->nv * c->dk * c->dv * 4);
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

// Q16 update of all rows of one head and the read-out: R_j ← (A·R_j + E_j·k̂ + 2^13) >> 14 (saturated to int16),
// out_j = (R_j·q̂)·oscale. Returns max |R| after the update.
// PIE: per 8 lanes, QACC ← 8192 (ldqa: the shift of srcmb floors, measured on the board, so this rounds to
// nearest), += R·A, += k̂·E (40-bit lanes), srcmb >> 14 saturates to int16; ACCX += R'·q̂ for the read-out;
// running max and min of R' in q4, q5. Bit-exact with the C loop below.
#if defined(MQ_PIE)
static const int16_t RND14[8] __attribute__((aligned(16))) = {8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192};
#endif
static int32_t gdn_rows_q16(int16_t *R, const int16_t *kh, const float *delta, float ef, int16_t A, int dk, int dv,
                            const int16_t *qh, float *out, float oscale) {
#if defined(MQ_PIE)
    if (mq4_pie && mq4_pie_rows && ((((uintptr_t)R) | ((uintptr_t)kh) | ((uintptr_t)qh)) & 15) == 0 && (dk & 7) == 0) {
        int16_t mx[8] __attribute__((aligned(16))), mn[8] __attribute__((aligned(16)));   // not static: two cores
        int16_t ae[2] __attribute__((aligned(4)));
        __asm__ volatile("ee.zero.q q4\n\tee.zero.q q5" ::: "memory");
        for (int j = 0; j < dv; j++) {
            int16_t *r = R + (size_t)j * dk;
            const int16_t *kp = kh, *qp = qh, *rnd = RND14;
            int32_t E = fround(delta[j] * ef);
            ae[0] = A; ae[1] = (int16_t)(E > 32767 ? 32767 : E < -32767 ? -32767 : E);
            const int16_t *pa = &ae[0], *pe = &ae[1];
            __asm__ volatile("ee.vldbc.16 q6, %0\n\tee.vldbc.16 q7, %1\n\tee.zero.accx" : : "r"(pa), "r"(pe) : "memory");
            for (int i = 0; i < dk; i += 8)
                __asm__ volatile("movi a8, 14\n\t"
                                 "ee.ldqa.s16.128.ip %[rnd], 0\n\t"
                                 "ee.vld.128.ip q0, %[r], 0\n\t"
                                 "ee.vld.128.ip q1, %[k], 16\n\t"
                                 "ee.vld.128.ip q3, %[q], 16\n\t"
                                 "ee.vmulas.s16.qacc q0, q6\n\t"
                                 "ee.vmulas.s16.qacc q1, q7\n\t"
                                 "ee.srcmb.s16.qacc q2, a8, 0\n\t"
                                 "ee.vst.128.ip q2, %[r], 16\n\t"
                                 "ee.vmax.s16 q4, q4, q2\n\t"
                                 "ee.vmin.s16 q5, q5, q2\n\t"
                                 "ee.vmulas.s16.accx q2, q3"
                                 : [rnd] "+r"(rnd), [r] "+r"(r), [k] "+r"(kp), [q] "+r"(qp) : : "a8", "memory");
            int32_t acc;
            __asm__ volatile("movi a8, 4\n\tee.srs.accx %0, a8, 0" : "=r"(acc) : : "a8");
            out[j] = (float)acc * 16.0f * oscale;
        }
        int16_t *px = mx, *pn = mn;
        __asm__ volatile("ee.vst.128.ip q4, %0, 0\n\tee.vst.128.ip q5, %1, 0" : "+r"(px), "+r"(pn) : : "memory");
        int32_t nm = 0;
        for (int i = 0; i < 8; i++) {
            int32_t a = mx[i], b = -(int32_t)mn[i];
            if (a > nm) nm = a;
            if (b > nm) nm = b;
        }
        return nm;
    }
#endif
    int32_t nm = 0;
    for (int j = 0; j < dv; j++) {
        int16_t *r = R + (size_t)j * dk;
        int32_t E = fround(delta[j] * ef);
        E = E > 32767 ? 32767 : E < -32767 ? -32767 : E;
        for (int i = 0; i < dk; i++) {
            int32_t t = (r[i] * (int32_t)A + kh[i] * E + 8192) >> 14;
            t = t > 32767 ? 32767 : t < -32768 ? -32768 : t;
            r[i] = (int16_t)t;
            int32_t at = t < 0 ? -t : t;
            nm = at > nm ? at : nm;
        }
        out[j] = dot_s16(r, qh, dk) * oscale;
    }
    return nm;
}

// Q16: int16 state transposed, R[j][i] = Ŝ[i][j] (row j = one value dim, length dk), S = s·Ŝ per head.
// Per row: kv_j = R_j·k (PIE dot), δ_j = (v_j − a·kv_j)·β, R_j ← (A·R_j + E_j·k̂ + 2^13) >> 14 in integers, out_j = R_j·q.
// k and q go to int16 relative to their max (k̂ = 16384·k/max|k|, clamped to 16383). New scale s' from the bound
// a·s·max|Ŝ| + max|k|·max|δ| (no overflow), but never below a·s/1.9999, so A = 16384·a·s/s' fits int16 (≤ 32767);
// a state far below its scale regains the range by doubling each step. E_j = δ_j·max|k|/s' ≤ 32767 by the bound.
// The update is written as the PIE kernel computes it (int16 lanes, 40-bit accumulators, shift 14), so the C and
// the PIE paths agree to the bit when the PIE shift rounds the same way.
static void delta_q16(int16_t *R, float *sp, int32_t *mp, const float *q, const float *k, const float *v, float a,
                      float beta, float *out, int16_t *kh, int16_t *qh, float *delta, int dk, int dv) {
    float s = *sp, as = a * s, kmax = 0, qmax = 0;
    for (int i = 0; i < dk; i++) {
        float ak = fabsf(k[i]), aq = fabsf(q[i]);
        if (ak > kmax) kmax = ak;
        if (aq > qmax) qmax = aq;
    }
    float ki = kmax > 0 ? 16384.0f / kmax : 0, qi = qmax > 0 ? 16384.0f / qmax : 0;
    for (int i = 0; i < dk; i++) {
        int32_t a1 = fround(k[i] * ki), a2 = fround(q[i] * qi);
        kh[i] = (int16_t)(a1 > 16383 ? 16383 : a1 < -16383 ? -16383 : a1);
        qh[i] = (int16_t)(a2 > 16383 ? 16383 : a2 < -16383 ? -16383 : a2);
    }
    float kscale = s * kmax / 16384.0f, dmax = 0;
    for (int j = 0; j < dv; j++) {
        float kv = dot_s16(R + (size_t)j * dk, kh, dk) * kscale;
        float d = (v[j] - a * kv) * beta;
        delta[j] = d;
        if (fabsf(d) > dmax) dmax = fabsf(d);
    }
    float bound = as * (float)*mp + kmax * dmax;
    float ns = bound / 32767.0f;
    if (ns < as * (1.0f / 1.9999f)) ns = as * (1.0f / 1.9999f);
    if (!(ns > 1e-30f)) ns = 1.0f;                       // empty state and no update
    int32_t A = fround(as / ns * 16384.0f);
    if (A > 32767) A = 32767;
    float ef = kmax / ns, oscale = ns * qmax / 16384.0f;
    int32_t nm = gdn_rows_q16(R, kh, delta, ef, (int16_t)A, dk, dv, qh, out, oscale);
    *sp = ns; *mp = nm;
}

// The value heads of one GDN step, hv in [lo, hi): w = 1 is the other core (its own scratch, ADR-027).
typedef struct { MQ4Model *m; MQ4Layer *L; float *q, *k, *v, *z, *b, *ga; int rep, pos; } GdnJob;
static void gdn_heads(void *arg, int lo, int hi, int w) {
    GdnJob *J = arg; MQ4Model *m = J->m; MQ4Layer *L = J->L; MQ4Config *c = &m->c;
    float *q = J->q, *k = J->k, *v = J->v, *z = J->z, *b = J->b, *ga = J->ga;
    int rep = J->rep, pos = J->pos;
    for (int hv = lo; hv < hi; hv++) {
        float beta = sigm(b[hv]);
        float g = pos == 0 ? -60.0f : -expf(L->A_log[hv]) * softplus(ga[hv] + L->dt_bias[hv]);
        float a = expf(g);
#ifdef MQ_TRACE
        if (mq4_trace) { mq4_trace->gdn_beta[g_tl * c->nv + hv] = beta; mq4_trace->gdn_decay[g_tl * c->nv + hv] = a; }
#endif
        const float *qh = q + (hv / rep) * c->dk, *kh = k + (hv / rep) * c->dk;
        float *o = m->gdn_out + hv * c->dv;
        size_t off = (size_t)hv * c->dk * c->dv;
        if (m->state_fmt == MQ4_STATE_Q16)
            delta_q16((int16_t *)L->S + off, &L->S_scale[hv], &L->S_max[hv], qh, kh, v + hv * c->dv, a, beta, o,
                      w ? m->k16b : m->k16, w ? m->q16b : m->q16, w ? m->deltab : m->delta, c->dk, c->dv);
        else if (m->state_fmt == MQ4_STATE_I16)
            delta_i16((int16_t *)L->S + off, &L->S_scale[hv], &L->S_max[hv], qh, kh, v + hv * c->dv, a, beta, o,
                      w ? m->kvb : m->kv, w ? m->deltab : m->delta, c->dk, c->dv);
        else
            delta_f32((float *)L->S + off, qh, kh, v + hv * c->dv, a, beta, o, w ? m->kvb : m->kv, w ? m->deltab : m->delta, c->dk, c->dv);
        if (L->Sm) {                                     // loop memory state (j < pos), read with the same query
            float *Sm = L->Sm + off;
            if (pos == 0) memset(Sm, 0, (size_t)c->dk * c->dv * 4);
            for (int i = 0; i < c->dk; i++) { const float *r = Sm + (size_t)i * c->dv; float qi = qh[i];
                for (int j = 0; j < c->dv; j++) o[j] += r[j] * qi; }
        }
        rmsnorm(o, o, L->gnorm, c->dv, c->eps);
        for (int j = 0; j < c->dv; j++) o[j] *= sigm(z[hv * c->dv + j]);
    }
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
    GdnJob J = {m, L, q, k, v, z, b, ga, c->nv / c->nk, pos};
    if (par_on(MQ4_PAR_GDN) && c->nv >= 2) mq4_par(gdn_heads, &J, c->nv);
    else gdn_heads(&J, 0, c->nv, 0);
#ifdef MQ_TRACE
    if (mq4_trace) {
        memcpy(mq4_trace->gdn_out + (size_t)g_tl * vd, m->gdn_out, (size_t)vd * 4);
        if (mq4_trace->gdn_k) memcpy(mq4_trace->gdn_k + (size_t)g_tl * kd, k, (size_t)kd * 4);
        if (mq4_trace->gdn_v) memcpy(mq4_trace->gdn_v + (size_t)g_tl * vd, v, (size_t)vd * 4);
        if (m->state_fmt == MQ4_STATE_F32)
            memcpy(mq4_trace->gdn_state + (size_t)g_tl * c->nv * c->dk * c->dv, L->S, (size_t)c->nv * c->dk * c->dv * 4);
    }
#endif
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

// nd depth slots (MoDA): float keys dk0 + w·dstride and values dv0 + w·dstride share the softmax with the cache
static void attend_q8(float *out, const float *qh, const int8_t *kq, const float *ks, const int8_t *vT,
                      const float *vs, int8_t *qq, int8_t *wq, float *scores, int pos, int hd, int kstride,
                      int sstride, int max_pos, float scale, const float *dk0, const float *dv0, int nd, int dstride) {
    float sq = quant_s8(qq, qh, hd);
    float mx = -1e30f, sd[MQ4_MAXL];
    for (int t = 0; t <= pos; t++) {
        float s = (float)dot_s8(qq, kq + (size_t)t * kstride, hd) * sq * ks[(size_t)t * sstride] * scale;
        scores[t] = s;
        if (s > mx) mx = s;
    }
    for (int w = 0; w < nd; w++) {
        const float *kw = dk0 + (size_t)w * dstride; float s = 0;
        for (int i = 0; i < hd; i++) s += qh[i] * kw[i];
        sd[w] = s * scale;
        if (sd[w] > mx) mx = sd[w];
    }
    float sum = 0;
    for (int t = 0; t <= pos; t++) { scores[t] = fexp(scores[t] - mx); sum += scores[t]; }
    for (int w = 0; w < nd; w++) { sd[w] = fexp(sd[w] - mx); sum += sd[w]; }
    float inv = 1.0f / sum;
#ifdef MQ_TRACE
    if (g_tr_p) for (int t = 0; t <= pos; t++) g_tr_p[t] = scores[t] * inv;
#endif
    for (int t = 0; t <= pos; t++) scores[t] *= inv * vs[(size_t)t * sstride];
    int Lp = (pos + 16) & ~15;
    float sw = quant_s8(wq, scores, pos + 1);
    memset(wq + pos + 1, 0, Lp - pos - 1);
    for (int i = 0; i < hd; i++) out[i] = (float)dot_s8(wq, vT + (size_t)i * max_pos, Lp) * sw;
    for (int w = 0; w < nd; w++) {
        const float *vw = dv0 + (size_t)w * dstride; float p = sd[w] * inv;
        for (int i = 0; i < hd; i++) out[i] += p * vw[i];
    }
}

// k (normed with knorm, rotated) and v of G kv heads into the cache slot pos (int8, a scale per row)
static void kv_store(MQ4Model *m, MQ4Layer *L, int pos, float *kk, const float *vv, const float *knorm,
                     const float *cs, const float *sn) {
    MQ4Config *c = &m->c;
    int hd = c->hd, G = c->kv_heads;
    for (int g = 0; g < G; g++) {
        float *kg = kk + g * hd;
        rmsnorm(kg, kg, knorm, hd, c->eps);
        rope(kg, c->rot, cs, sn);
        L->ks[(size_t)pos * G + g] = quant_s8(L->kq + ((size_t)pos * G + g) * hd, kg, hd);
        L->vs[(size_t)pos * G + g] = quant_s8(m->qq, vv + g * hd, hd);
        int8_t *vTg = L->vT + (size_t)g * hd * c->max_pos;
        for (int i = 0; i < hd; i++) vTg[(size_t)i * c->max_pos + pos] = m->qq[i];
    }
}

// Loops, MoLT-KV: after the token's pass its memory key/value (from src) replaces its own in the cache slot pos.
// During the pass the slot held the own key/value, so the reader saw memory at j < pos and itself at pos in one
// softmax: attn_step needs no change.
static void mem_append(MQ4Model *m, MQ4Layer *L, int pos, const float *src, const float *cs, const float *sn) {
    int GD = m->c.kv_heads * m->c.hd;
    matmul(m, m->hb, &L->mem_kv, src);
    kv_store(m, L, pos, m->hb, m->hb + GD, L->mem_k_norm, cs, sn);
}

// cross: a U-MoLT decoder layer, k and v from the memory source m->zmem; depth: read the MoDA slots
// GDN reader: this token's memory (from src) enters the memory state after its pass
static void gdn_mem_append(MQ4Model *m, MQ4Layer *L, const float *src) {
    MQ4Config *c = &m->c;
    int kd = c->nk * c->dk, vd = c->nv * c->dv, rep = c->nv / c->nk;
    float *h = m->hb;                                    // rows: k [kd], v [vd], b [nv], a [nv]
    matmul(m, h, &L->gmem_in, src);
    float *k = h, *v = h + kd, *b = h + kd + vd, *ga = b + c->nv;
    for (int hk = 0; hk < c->nk; hk++) l2norm(k + hk * c->dk, c->dk);
    for (int hv = 0; hv < c->nv; hv++) {
        float beta = sigm(b[hv]);
        float a = expf(-expf(L->gmem_A_log[hv]) * softplus(ga[hv] + L->gmem_dt_bias[hv]));
        const float *kh = k + (hv / rep) * c->dk;
        delta_f32(L->Sm + (size_t)hv * c->dk * c->dv, kh, kh, v + hv * c->dv, a, beta, m->ey, m->kv, m->delta, c->dk, c->dv);
    }
}

// The query heads of one attention step, hh in [lo, hi): w = 1 is the other core (its own scratch, ADR-027).
typedef struct { MQ4Model *m; MQ4Layer *L; float *h; const float *cs, *sn; int pos, nd, GD; float scale; } AttnJob;
static void attn_heads(void *arg, int lo, int hi, int w) {
    AttnJob *J = arg; MQ4Model *m = J->m; MQ4Layer *L = J->L; MQ4Config *c = &m->c;
    int H = c->heads, hd = c->hd, G = c->kv_heads, pos = J->pos, nd = J->nd, GD = J->GD;
    float *h = J->h, scale = J->scale; const float *cs = J->cs, *sn = J->sn;
    for (int hh = lo; hh < hi; hh++) {
        float *qh = h + hh * 2 * hd, *gate = qh + hd;
        rmsnorm(qh, qh, L->q_norm, hd, c->eps);
        rope(qh, c->rot, cs, sn);
        int g = hh / (H / G);
        float *o = m->att + hh * hd;
#ifdef MQ_TRACE
        g_tr_p = mq4_trace ? mq4_trace->attn_p + ((size_t)g_tl * H + hh) * c->max_pos : NULL;
#endif
        attend_q8(o, qh, L->kq + (size_t)g * hd, L->ks + g, L->vT + (size_t)g * hd * c->max_pos, L->vs + g, w ? m->qqb : m->qq,
                  w ? m->wqb : m->wq, w ? m->scoresb : m->scores, pos, hd, G * hd, G, c->max_pos, scale,
                  m->depth + g * hd, m->depth + GD + g * hd, nd, 2 * GD);
        for (int i = 0; i < hd; i++) o[i] *= sigm(gate[i]);
#ifdef MQ_TRACE
        if (mq4_trace && mq4_trace->attn_gate)
            for (int i = 0; i < hd; i++) mq4_trace->attn_gate[((size_t)g_tl * H + hh) * hd + i] = sigm(gate[i]);
#endif
    }
}

static void attn_step(MQ4Model *m, MQ4Layer *L, int pos, uint64_t *t, const float *cs, const float *sn, int cross,
                      int depth) {
    MQ4Config *c = &m->c;
    int H = c->heads, hd = c->hd, G = c->kv_heads;
    float *h = m->hb;                                    // rows: per head [q hd, gate hd], then k [G*hd], v [G*hd]
    matmul(m, h, &L->mix_in, m->xn);
    float *kk = h + H * 2 * hd, *vv = kk + G * hd;
    if (cross) { matmul(m, m->xkv, &L->mem_kv, m->zmem); kk = m->xkv; vv = kk + G * hd; }
    PROF_ADD(MQ4P_MAT, *t);
#ifdef MQ_TRACE
    if (mq4_trace) memcpy(mq4_trace->v_out + (size_t)g_tl * G * hd, vv, (size_t)G * hd * 4);
#endif
    kv_store(m, L, pos, kk, vv, L->k_norm, cs, sn);
    int nd = depth ? m->n_depth : 0, GD = G * hd;
    float scale = 1.0f / sqrtf((float)hd);
    AttnJob J = {m, L, h, cs, sn, pos, nd, GD, scale};
    if (par_on(MQ4_PAR_ATTN) && H >= 2) mq4_par(attn_heads, &J, H);
    else attn_heads(&J, 0, H, 0);
#ifdef MQ_TRACE
    g_tr_p = NULL;
    if (mq4_trace) memcpy(mq4_trace->head_out + (size_t)g_tl * H * hd, m->att, (size_t)H * hd * 4);
#endif
    PROF_ADD(MQ4P_ATTN, *t);
    matmul(m, m->y, &L->mix_out, m->att);
    PROF_ADD(MQ4P_MAT, *t);
}

// MoE MLP (micro_qwen4/model.py MoE): softmax router, top-k experts (weights renormalized over the picked when
// norm_topk), y = Σ w_e · down_e(silu(gate_e x) · up_e x) + sigmoid(g·x) · shared(x). The input is quantized once
// for the router (int8 rows, PIE) and every expert's gate+up; xq2 keeps it while the down matrices quantize theirs.
static void ffn(MQ4Model *m, float *y, const MQ4Mat *gu, const MQ4Mat *dn, const int8_t *xq, int32_t sum, float sx,
                uint64_t *t) {
    int I = dn->in;
    matmul_pre(m->hb, gu, m->xn, xq, sum, sx);
    PROF_ADD(MQ4P_MAT, *t);
    for (int i = 0; i < I; i++) m->hb[i] = silu(m->hb[i]) * m->hb[I + i];
    PROF_ADD(MQ4P_OTHER, *t);
    matmul(m, y, dn, m->hb);
    PROF_ADD(MQ4P_MAT, *t);
}

#ifdef MQ_TRACE
// row j of the step's expert record: the weighted output (m->ey · w) and the hidden activations (m->hb, I of them)
static void trace_expert(MQ4Model *m, int j, float w, int I) {
    MQ4Config *c = &m->c;
    int d = c->dim, K1 = c->top_k + 1, IM = c->exp_inter > c->shared_inter ? c->exp_inter : c->shared_inter;
    float *o = mq4_trace->exp_out + ((size_t)g_tl * K1 + j) * d, *a = mq4_trace->exp_act + ((size_t)g_tl * K1 + j) * IM;
    for (int i = 0; i < d; i++) o[i] = w * m->ey[i];
    memcpy(a, m->hb, (size_t)I * 4);
    for (int i = I; i < IM; i++) a[i] = 0;
}
#endif

static void moe_mlp(MQ4Model *m, MQ4Layer *L, uint64_t *t) {
    MQ4Config *c = &m->c;
    int E = c->n_exp, K = c->top_k, d = c->dim;
    float sx = quant_s8(m->xq2, m->xn, d);
    int32_t sum = 0;
    for (int i = 0; i < d; i++) sum += m->xq2[i];
    float p[MQ4_MAXE], mx = -1e30f, tot = 0;
    for (int e = 0; e < E; e++) {
        float a;
        if (L->router_f) {
            const float *r = L->router_f + (size_t)e * d;
            a = 0;
            for (int i = 0; i < d; i++) a += r[i] * m->xn[i];
        } else a = (float)dot_s8(L->router_q + (size_t)e * d, m->xq2, d) * L->router_s[e] * sx;
        p[e] = a;
        if (a > mx) mx = a;
    }
    for (int e = 0; e < E; e++) { p[e] = fexp(p[e] - mx); tot += p[e]; }
    int pick[MQ4_MAXE]; float w[MQ4_MAXE], ws = 0;
    uint64_t used[1] = {0};
    for (int j = 0; j < K; j++) {
        int b = -1;
        for (int e = 0; e < E; e++) if (!(used[0] >> e & 1) && (b < 0 || p[e] > p[b])) b = e;
        used[0] |= 1ull << b; pick[j] = b;
    }
    if (mq4_moe_force0 && !(used[0] & 1)) pick[K - 1] = 0;
    for (int j = 0; j < K; j++) { w[j] = p[pick[j]] / tot; ws += w[j]; }
    if (!c->norm_topk) ws = 1.0f;
#ifdef MQ_TRACE
    if (mq4_trace) {
        for (int e = 0; e < E; e++) mq4_trace->router_p[g_tl * E + e] = p[e] / tot;
        for (int j = 0; j < K; j++) { mq4_trace->pick[g_tl * K + j] = pick[j]; mq4_trace->pick_w[g_tl * K + j] = w[j] / ws; }
    }
#endif
    for (int i = 0; i < d; i++) m->y[i] = 0;
    PROF_ADD(MQ4P_OTHER, *t);
    for (int j = 0; j < K; j++) {
        int e = pick[j];
        if (L->picks) L->picks[e]++;
        ffn(m, m->ey, &L->e_gu[e], &L->e_down[e], m->xq2, sum, sx, t);
        float we = w[j] / ws;
        for (int i = 0; i < d; i++) m->y[i] += we * m->ey[i];
#ifdef MQ_TRACE
        if (mq4_trace) trace_expert(m, j, we, L->e_down[e].in);
#endif
        PROF_ADD(MQ4P_OTHER, *t);
    }
    if (c->shared_inter) {
        float g = 0;
        for (int i = 0; i < d; i++) g += L->sh_gate[i] * m->xn[i];
        g = sigm(g);
#ifdef MQ_TRACE
        if (mq4_trace) mq4_trace->shared_g[g_tl] = g;
#endif
        ffn(m, m->ey, &L->sh_gu, &L->sh_down, m->xq2, sum, sx, t);
        for (int i = 0; i < d; i++) m->y[i] += g * m->ey[i];
#ifdef MQ_TRACE
        if (mq4_trace) trace_expert(m, K, g, L->sh_down.in);
#endif
        PROF_ADD(MQ4P_OTHER, *t);
    }
}

// ---- n-gram layer (model.py NGram, ngram_rows): the same 32-bit hash, rows read from the table, gate, optional conv
static const uint32_t NG_MIX[4] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu};
static const uint32_t NG_HEAD[4] = {0x165667B1u, 0xD3A2646Du, 0xFD7046C5u, 0xB55A4F09u};

static void ngram_push(MQ4Model *m, int token, int pos) {
    if (pos == 0) memset(m->ng_hist, 0, sizeof m->ng_hist);
    memmove(m->ng_hist + 1, m->ng_hist, 7 * sizeof m->ng_hist[0]);
    m->ng_hist[0] = token;                             // ng_hist[j]: the token j back (0 before the story start)
}

static void ngram_step(MQ4Model *m, int token, int pos) {
    MQ4Config *c = &m->c;
    int d = c->dim, D = c->ng_dim, tab = 0, dil = 0;
    size_t off = 0;
    for (int o = 0; o < c->ng_n; o++) {
        int n = c->ng_order[o], R = c->ng_rows[o], bits = 0;
        if (n > dil) dil = n;
        while ((1 << bits) < R) bits++;
        int ok = c->ng_pad || pos >= n;
        uint32_t h0 = (uint32_t)token * NG_MIX[0];
        for (int j = 1; j < n; j++) h0 ^= (uint32_t)(pos >= j ? m->ng_hist[j] : 0) * NG_MIX[j];
        h0 ^= h0 >> 15;
        for (int h = 0; h < c->ng_heads; h++, tab++, off += R) {
            float *e = m->ng_e + tab * D;
            if (!ok) { memset(e, 0, D * 4); continue; }
            size_t r = off + ((h0 * NG_HEAD[h]) >> (32 - bits));
            if (m->ng_tab_f) { memcpy(e, m->ng_tab_f + r * D, D * 4); continue; }
            const int8_t *q = m->ng_tab_q + r * D;
            if (mq4_ng_read) { mq4_ng_read(r * D, m->ng_row, D); q = m->ng_row; }
            const float *sc = m->ng_scale + tab * D;
            for (int i = 0; i < D; i++) e[i] = q[i] * sc[i];
        }
    }
    matmul(m, m->ng_k, &m->ng_key, m->ng_e);
    matmul(m, m->ng_v, &m->ng_value, m->ng_e);
    rmsnorm(m->xn, m->x, m->ng_hnorm, d, c->eps);
    rmsnorm(m->ng_k, m->ng_k, m->ng_knorm, d, c->eps);
    float s = 0;
    for (int i = 0; i < d; i++) s += m->xn[i] * m->ng_k[i];
    s /= sqrtf((float)d);
    if (c->ng_sqrt) s = s < 0 ? -sqrtf(fmaxf(-s, 1e-6f)) : sqrtf(fmaxf(s, 1e-6f));
    float g = sigm(s);
    for (int i = 0; i < d; i++) m->ng_v[i] *= g;
    if (c->ng_conv) {                                  // ring of the last (K-1)·dil normed values, slot = pos % len
        int K = c->ng_conv, len = (K - 1) * dil;
        float *vn = m->ey;
        rmsnorm(vn, m->ng_v, m->ng_cnorm, d, c->eps);
        for (int i = 0; i < d; i++) {
            const float *w = m->ng_conv_w + (size_t)i * K;
            float acc = vn[i] * w[K - 1];
            for (int j = 1; j < K; j++)
                if (pos >= j * dil) acc += m->ng_chist[(size_t)((pos - j * dil) % len) * d + i] * w[K - 1 - j];
            m->ng_v[i] += silu(acc);
        }
        memcpy(m->ng_chist + (size_t)(pos % len) * d, vn, d * 4);
    }
    for (int i = 0; i < d; i++) m->x[i] += m->ng_v[i];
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
    } else if (m->emb.bits == 8) {
        const int8_t *er = m->emb.q8 + (size_t)token * d;
        float sc = m->emb.s[token];
        for (int i = 0; i < d; i++) m->x[i] = (float)er[i] * sc;
    } else memcpy(m->x, m->emb.f + (size_t)token * d, d * 4);
    float cs[32], sn[32];
    for (int i = 0; i < c->rot / 2; i++) {
        float ang = (float)pos * powf(c->theta, -(float)i / (c->rot / 2));
        cs[i] = cosf(ang); sn[i] = sinf(ang);
    }
    if (c->ng_n) ngram_push(m, token, pos);
    m->n_depth = 0;
    PROF_ADD(MQ4P_OTHER, t);
    int passes = c->loops > 1 && c->loop_mode == 1 ? c->loops : 1;
    for (int r = 0; r < passes; r++) {
    if (r > 0) memcpy(m->x, m->xn, d * 4);             // residual loop: the next pass starts from the normed output
    for (int l = 0; l < c->layers; l++) {
        MQ4Layer *L = r ? &m->loopL[(r - 1) * c->layers + l] : &m->L[l];
        if (c->ng_n && l == c->ng_layer) { ngram_step(m, token, pos); PROF_ADD(MQ4P_NGRAM, t); }
#ifdef MQ_TRACE
        g_tl = l;
        if (mq4_trace && r == 0) memcpy(mq4_trace->resid + (size_t)l * d, m->x, d * 4);
#endif
        rmsnorm(m->xn, m->x, L->in_norm, d, c->eps);
        PROF_ADD(MQ4P_OTHER, t);
        int depth = m->n_depth && c->full[l] == 1 && c->reader[l];
        if (c->writer[l]) {                              // MoDA: this layer's key/value at the token
            int GD = c->kv_heads * c->hd;
            float *dkv = m->depth + (size_t)m->n_depth++ * 2 * GD;
            matmul(m, dkv, &L->depth_kv, m->xn);
            for (int g = 0; g < c->kv_heads; g++) {
                rmsnorm(dkv + g * c->hd, dkv + g * c->hd, L->depth_k_norm, c->hd, c->eps);
                rope(dkv + g * c->hd, c->rot, cs, sn);
            }
            PROF_ADD(MQ4P_LOOP, t);
        }
        if (c->full[l]) attn_step(m, L, pos, &t, cs, sn, c->full[l] == 2, depth);
        else gdn_step(m, L, pos, &t);
#ifdef MQ_TRACE
        if (mq4_trace && r == 0) memcpy(mq4_trace->mix_out + (size_t)l * d, m->y, d * 4);
#endif
        for (int i = 0; i < d; i++) m->x[i] += m->y[i];
        rmsnorm(m->xn, m->x, L->post_norm, d, c->eps);
        PROF_ADD(MQ4P_OTHER, t);
        if (c->n_exp) moe_mlp(m, L, &t);
        else {
            matmul(m, m->hb, &L->gate_up, m->xn);
            PROF_ADD(MQ4P_MAT, t);
            for (int i = 0; i < c->inter; i++) m->hb[i] = silu(m->hb[i]) * m->hb[c->inter + i];
            PROF_ADD(MQ4P_OTHER, t);
            matmul(m, m->y, &L->down, m->hb);
            PROF_ADD(MQ4P_MAT, t);
        }
#ifdef MQ_TRACE
        if (mq4_trace && r == 0) memcpy(mq4_trace->mlp_out + (size_t)l * d, m->y, d * 4);
#endif
        for (int i = 0; i < d; i++) m->x[i] += m->y[i];
        if (m->zmem && c->loop_mode == 0 && l + 1 == c->loop_exit) rmsnorm(m->zmem, m->x, m->mem_norm, d, c->eps);
    }
#ifdef MQ_TRACE
    if (mq4_trace && r == 0) memcpy(mq4_trace->resid + (size_t)c->layers * d, m->x, d * 4);
#endif
    rmsnorm(m->xn, m->x, m->final_norm, d, c->eps);
    PROF_ADD(MQ4P_OTHER, t);
    }
#ifdef MQ_TRACE
    if (mq4_trace) {
        memcpy(mq4_trace->final_norm, m->xn, d * 4);
        if (m->zmem) memcpy(mq4_trace->mem, c->loop_exit >= 0 ? m->zmem : m->xn, d * 4);
    }
#endif
    if (c->loops > 1 && c->loop_mode == 0 && m->loop_pass != 1) {   // this token's memory for the tokens after it
        for (int l = 0; l < c->layers; l++) {
            const float *src = m->loop_pass >= 2 && m->loop_prev ? m->loop_prev + (size_t)pos * d
                             : c->loop_exit >= 0 ? m->zmem : m->xn;
            if (c->reader[l] && c->full[l]) mem_append(m, &m->L[l], pos, src, cs, sn);
            else if (c->reader[l]) gdn_mem_append(m, &m->L[l], src);
        }
        PROF_ADD(MQ4P_LOOP, t);
    }
    g_mbit = MQ4_PAR_HEAD;
    matmul(m, m->logits, &m->emb, m->xn);
    g_mbit = MQ4_PAR_MAT;
    PROF_ADD(MQ4P_HEAD, t);
    return m->logits;
}

#ifdef MQ_TRACE
void mq4_project(MQ4Model *m, const float *x, float *out) {
    rmsnorm(m->ey, x, m->final_norm, m->c.dim, m->c.eps);
    matmul(m, out, &m->emb, m->ey);
}
#endif
