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
            L->router = rand_vec(c->n_exp * d, -0.1f, 0.1f);
            for (int e = 0; e < c->n_exp; e++) {
                L->e_gu[e] = rand_w4r(2 * c->exp_inter, d);
                L->e_down[e] = rand_w4r(d, c->exp_inter);
                if (!L->e_gu[e].out || !L->e_down[e].out) return 0;
            }
            L->gate_up.out = L->down.out = 1;               // unused with MoE
            if (!L->router) return 0;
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

size_t mq4_weight_bytes(const MQ4Model *m) {
    size_t n = 0;
    const MQ4Mat *mats[4];
    for (int l = 0; l < m->c.layers; l++) {
        const MQ4Layer *L = &m->L[l];
        mats[0] = &L->mix_in; mats[1] = &L->mix_out; mats[2] = &L->gate_up; mats[3] = &L->down;
        int nm = m->c.n_exp ? 2 : 4;
        for (int i = 0; i < nm; i++) n += (size_t)mats[i]->out * mats[i]->in / 2 + (size_t)mats[i]->out * 4;
        if (m->c.n_exp) {                                   // the experts read per token: top_k of them, and the router
            const MQ4Mat *g = &L->e_gu[0], *dn = &L->e_down[0];
            n += (size_t)m->c.top_k * ((size_t)g->out * g->in / 2 + (size_t)g->out * 4 + (size_t)dn->out * dn->in / 2 + (size_t)dn->out * 4);
            n += (size_t)m->c.n_exp * m->c.dim * 4;
        }
    }
    return n + (size_t)m->emb.out * m->emb.in / 2 + (size_t)m->emb.out * 4;
}
