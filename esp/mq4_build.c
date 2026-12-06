// Building micro-qwen4 models for the engine: a layout's config, random W4R weights (speed on the board) and
// W4R quantization of f32 matrices (host checks of the 4-bit path).
#include "mq4_build.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void mq4_layout(MQ4Config *c, int dim, int layers, const int *full_layers, int n_full) {
    memset(c, 0, sizeof *c);
    c->vocab = 4128; c->dim = dim; c->layers = layers; c->inter = 3 * dim;
    c->nk = 1; c->nv = dim / 64; c->dk = 64; c->dv = 64; c->conv_k = 4;
    c->heads = 4; c->kv_heads = 1; c->hd = 64; c->rot = 16; c->max_pos = 512;
    c->theta = 1e4f; c->eps = 1e-6f;
    for (int i = 0; i < n_full; i++) c->full[full_layers[i]] = 1;
}

static uint32_t rng = 12345;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float urand(void) { return (rnd() >> 8) * (1.0f / 16777216.0f); }

static size_t g_bytes;
static void *(*g_alloc)(size_t);

static MQ4Mat rand_w4r(int out, int in) {
    MQ4Mat W = {0}; W.out = out; W.in = in; W.bits = 4;
    size_t nb = (size_t)out * in / 2;
    uint8_t *q = g_alloc(nb); float *s = g_alloc((size_t)out * 4);
    if (!q || !s) { W.out = 0; return W; }
    uint32_t *q32 = (uint32_t *)q;
    for (size_t i = 0; i < nb / 4; i++) q32[i] = rnd();
    float sc = 0.6f / sqrtf((float)in) / 4.0f;          // keeps the activations in a sane range
    for (int o = 0; o < out; o++) s[o] = sc * (0.5f + urand());
    g_bytes += nb + (size_t)out * 4;
    W.q4 = q; W.s = s;
    return W;
}
static float *rand_vec(int n, float lo, float hi) {
    float *v = g_alloc((size_t)n * 4);
    if (!v) return NULL;
    for (int i = 0; i < n; i++) v[i] = lo + (hi - lo) * urand();
    g_bytes += (size_t)n * 4;
    return v;
}

size_t mq4_build_random(MQ4Model *m, void *(*alloc_w)(size_t), uint32_t seed) {
    MQ4Config *c = &m->c;
    rng = seed ? seed : 12345; g_bytes = 0; g_alloc = alloc_w;
    int d = c->dim, kd = c->nk * c->dk, vd = c->nv * c->dv, C = 2 * kd + vd;
    m->emb = rand_w4r(c->vocab, d);
    m->final_norm = rand_vec(d, 0.9f, 1.1f);
    for (int l = 0; l < c->layers; l++) {
        MQ4Layer *L = &m->L[l];
        L->in_norm = rand_vec(d, 0.9f, 1.1f); L->post_norm = rand_vec(d, 0.9f, 1.1f);
        if (c->full[l]) {
            L->mix_in = rand_w4r(c->heads * c->hd * 2 + 2 * c->kv_heads * c->hd, d);
            L->q_norm = rand_vec(c->hd, 0.9f, 1.1f); L->k_norm = rand_vec(c->hd, 0.9f, 1.1f);
            L->mix_out = rand_w4r(d, c->heads * c->hd);
        } else {
            L->mix_in = rand_w4r(C + vd + 2 * c->nv, d);
            L->conv_w = rand_vec(C * c->conv_k, -0.5f, 0.5f);
            L->A_log = rand_vec(c->nv, -4.0f, 2.7f); L->dt_bias = rand_vec(c->nv, 0.9f, 1.1f);
            L->gnorm = rand_vec(c->dv, 0.9f, 1.1f);
            L->mix_out = rand_w4r(d, vd);
        }
        if (c->n_exp) {
            int E = c->n_exp;
            L->e_gu = g_alloc(E * sizeof(MQ4Mat)); L->e_down = g_alloc(E * sizeof(MQ4Mat));
            L->picks = g_alloc(E * 4);
            int8_t *rq = g_alloc((size_t)E * d); float *rs = g_alloc(E * 4);
            if (!L->e_gu || !L->e_down || !L->picks || !rq || !rs) return 0;
            for (size_t i = 0; i < (size_t)E * d; i++) rq[i] = (int8_t)(rnd() & 0xff);
            for (int e = 0; e < E; e++) { rs[e] = 0.1f / 127.0f; L->picks[e] = 0; }
            L->router_q = rq; L->router_s = rs; L->router_f = NULL;
            g_bytes += (size_t)E * (d + 4);
            for (int e = 0; e < E; e++) {
                L->e_gu[e] = rand_w4r(2 * c->exp_inter, d);
                L->e_down[e] = rand_w4r(d, c->exp_inter);
                if (!L->e_gu[e].out || !L->e_down[e].out) return 0;
            }
            if (c->shared_inter) {
                L->sh_gu = rand_w4r(2 * c->shared_inter, d);
                L->sh_down = rand_w4r(d, c->shared_inter);
                L->sh_gate = rand_vec(d, -0.05f, 0.05f);
                if (!L->sh_gu.out || !L->sh_down.out || !L->sh_gate) return 0;
            }
            L->gate_up.out = L->down.out = 1;               // unused with MoE
        } else {
            L->gate_up = rand_w4r(2 * c->inter, d);
            L->down = rand_w4r(d, c->inter);
        }
        if (!L->mix_in.out || !L->mix_out.out || !L->gate_up.out || !L->down.out) return 0;
    }
    return m->emb.out ? g_bytes : 0;
}

MQ4Mat mq4_quant_w4r(const MQ4Mat *F) {
    MQ4Mat W = {0}; W.out = F->out; W.in = F->in; W.bits = 4;
    uint8_t *q = calloc((size_t)F->out * F->in / 2, 1); float *s = malloc((size_t)F->out * 4);
    int G = F->in / 32;
    for (int o = 0; o < F->out; o++) {
        const float *r = F->f + (size_t)o * F->in;
        float amax = 0;
        for (int i = 0; i < F->in; i++) if (fabsf(r[i]) > amax) amax = fabsf(r[i]);
        float sc = amax / 7.0f + 1e-12f;
        s[o] = sc;
        for (int g = 0; g < G; g++)
            for (int i = 0; i < 32; i++) {
                int t = (int)lrintf(r[g * 32 + i] / sc);
                t = t > 7 ? 7 : t < -8 ? -8 : t;
                uint8_t u = (uint8_t)(t + 8);
                uint8_t *b = q + ((size_t)o * G + g) * 16 + (i & 15);
                *b |= i < 16 ? u : (uint8_t)(u << 4);
            }
    }
    W.q4 = q; W.s = s;
    return W;
}

MQ4Mat mq4_quant_w8(const MQ4Mat *F) {
    MQ4Mat W = {0}; W.out = F->out; W.in = F->in; W.bits = 8;
    int8_t *q = malloc((size_t)F->out * F->in); float *s = malloc((size_t)F->out * 4);
    for (int o = 0; o < F->out; o++) {
        const float *r = F->f + (size_t)o * F->in;
        float amax = 0;
        for (int i = 0; i < F->in; i++) if (fabsf(r[i]) > amax) amax = fabsf(r[i]);
        float sc = amax / 127.0f + 1e-12f;
        s[o] = sc;
        for (int i = 0; i < F->in; i++) {
            int t = (int)lrintf(r[i] / sc);
            q[(size_t)o * F->in + i] = (int8_t)(t > 127 ? 127 : t < -127 ? -127 : t);
        }
    }
    W.q8 = q; W.s = s;
    return W;
}

size_t mq4_weight_bytes(const MQ4Model *m) {
    size_t n = 0;
    const MQ4Mat *mats[4];
    for (int l = 0; l < m->c.layers; l++) {
        const MQ4Layer *L = &m->L[l];
        mats[0] = &L->mix_in; mats[1] = &L->mix_out; mats[2] = &L->gate_up; mats[3] = &L->down;
        int nm = m->c.n_exp ? 2 : 4;
        for (int i = 0; i < nm; i++) n += (size_t)mats[i]->out * mats[i]->in / 2 + (size_t)mats[i]->out * 4;
        if (m->c.n_exp) {                                   // per token: top_k experts, the shared one, the router
            const MQ4Mat *g = &L->e_gu[0], *dn = &L->e_down[0];
            n += (size_t)m->c.top_k * ((size_t)g->out * g->in / 2 + (size_t)g->out * 4 + (size_t)dn->out * dn->in / 2 + (size_t)dn->out * 4);
            if (m->c.shared_inter)
                n += (size_t)L->sh_gu.out * L->sh_gu.in / 2 + (size_t)L->sh_gu.out * 4 + (size_t)L->sh_down.out * L->sh_down.in / 2
                     + (size_t)L->sh_down.out * 4 + (size_t)m->c.dim * 4;
            n += (size_t)m->c.n_exp * (m->c.dim + 4);
        }
    }
    return n + (size_t)m->emb.out * m->emb.in / 2 + (size_t)m->emb.out * 4;
}

void mq4_quant_ngram(MQ4Model *m) {
    const MQ4Config *c = &m->c;
    int D = c->ng_dim, tab = 0;
    size_t rows = 0;
    for (int o = 0; o < c->ng_n; o++) rows += (size_t)c->ng_rows[o] * c->ng_heads;
    int8_t *q = malloc(rows * D); float *sc = malloc((size_t)c->ng_n * c->ng_heads * D * 4);
    size_t r0 = 0;
    for (int o = 0; o < c->ng_n; o++)
        for (int h = 0; h < c->ng_heads; h++, tab++, r0 += c->ng_rows[o]) {
            for (int i = 0; i < D; i++) {
                float amax = 0;
                for (size_t r = r0; r < r0 + c->ng_rows[o]; r++) { float a = fabsf(m->ng_tab_f[r * D + i]); if (a > amax) amax = a; }
                sc[tab * D + i] = amax / 127.0f + 1e-12f;
            }
            for (size_t r = r0; r < r0 + c->ng_rows[o]; r++)
                for (int i = 0; i < D; i++) q[r * D + i] = (int8_t)lrintf(m->ng_tab_f[r * D + i] / sc[tab * D + i]);
        }
    m->ng_tab_q = q; m->ng_scale = sc; m->ng_tab_f = NULL;
}
