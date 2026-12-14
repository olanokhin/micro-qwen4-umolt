// Board image of a trained model: one walk over the tensors, either writing them (host) or pointing into the image.
#include <string.h>
#include "mq4_image.h"

#define VER 4            // W4R matrices (the board)
#define VER_W8 5         // the same layout with W8 matrices: int8 [out][in] then f32 row scales (the browser studio)
#define HDR_INTS 37

typedef struct { FILE *f; const uint8_t *img; size_t len, off; int err, bits; } W;

static void pad(W *w) {
    size_t a = (w->off + 15) & ~(size_t)15;
    if (w->f) for (; w->off < a; w->off++) fputc(0, w->f);
    w->off = a;
}
// one blob: write src (n bytes) or return the pointer to it in the image
static const void *blob(W *w, const void *src, size_t n) {
    pad(w);
    const void *p = NULL;
    if (w->f) { fwrite(src, 1, n, w->f); }
    else if (w->off + n > w->len) { w->err = -3; return NULL; }
    else p = w->img + w->off;
    w->off += n;
    return p;
}
static void vec(W *w, const float **v, size_t n) { const void *p = blob(w, *v, n * 4); if (!w->f) *v = p; }
static void mat(W *w, MQ4Mat *M, int out, int in) {
    if (!w->f) { memset(M, 0, sizeof *M); M->out = out; M->in = in; M->bits = w->bits; }
    int w8 = w->bits == 8;
    const void *q = w8 ? blob(w, M->q8, (size_t)out * in) : blob(w, M->q4, (size_t)out * in / 2);
    const void *s = blob(w, M->s, (size_t)out * 4);
    if (!w->f) { if (w8) M->q8 = q; else M->q4 = q; M->s = s; }
}

static int walk(W *w, MQ4Model *m, void *(*alloc)(size_t)) {
    MQ4Config *c = &m->c;
    int d = c->dim, kd = c->nk * c->dk, vd = c->nv * c->dv, C = 2 * kd + vd;
    mat(w, &m->emb, c->vocab, d); vec(w, &m->final_norm, d);
    for (int l = 0; l < c->layers && !w->err; l++) {
        MQ4Layer *L = &m->L[l];
        vec(w, &L->in_norm, d); vec(w, &L->post_norm, d);
        if (c->full[l]) {
            int dec = c->full[l] == 2;
            mat(w, &L->mix_in, c->heads * c->hd * 2 + (dec ? 0 : 2 * c->kv_heads * c->hd), d);
            vec(w, &L->q_norm, c->hd); vec(w, &L->k_norm, c->hd);
            mat(w, &L->mix_out, d, c->heads * c->hd);
            if (dec) mat(w, &L->mem_kv, 2 * c->kv_heads * c->hd, d);
        } else {
            mat(w, &L->mix_in, C + vd + 2 * c->nv, d);
            vec(w, &L->conv_w, (size_t)C * c->conv_k); vec(w, &L->A_log, c->nv); vec(w, &L->dt_bias, c->nv);
            vec(w, &L->gnorm, c->dv);
            mat(w, &L->mix_out, d, vd);
        }
        if (c->n_exp) {
            int E = c->n_exp;
            const void *rq = blob(w, L->router_q, (size_t)E * d), *rs = blob(w, L->router_s, (size_t)E * 4);
            if (!w->f) {
                L->router_q = rq; L->router_s = rs; L->router_f = NULL;
                L->e_gu = alloc(E * sizeof(MQ4Mat)); L->e_down = alloc(E * sizeof(MQ4Mat));
                if (!L->e_gu || !L->e_down) return -4;
            }
            for (int e = 0; e < E; e++) { mat(w, &L->e_gu[e], 2 * c->exp_inter, d); mat(w, &L->e_down[e], d, c->exp_inter); }
            if (c->shared_inter) {
                mat(w, &L->sh_gu, 2 * c->shared_inter, d); mat(w, &L->sh_down, d, c->shared_inter); vec(w, &L->sh_gate, d);
            }
        } else {
            mat(w, &L->gate_up, 2 * c->inter, d); mat(w, &L->down, d, c->inter);
        }
    }
    if (c->ng_n && !w->err) {                         // the n-gram layer; the table itself is a separate file
        int T = c->ng_n * c->ng_heads, D = c->ng_dim;
        vec(w, &m->ng_scale, (size_t)T * D);
        mat(w, &m->ng_key, d, T * D); mat(w, &m->ng_value, d, T * D);
        vec(w, &m->ng_hnorm, d); vec(w, &m->ng_knorm, d);
        if (c->ng_conv) { vec(w, &m->ng_cnorm, d); vec(w, &m->ng_conv_w, (size_t)d * c->ng_conv); }
    }
    for (int l = 0; l < c->layers && !w->err; l++)     // loop memory readers
        if (c->reader[l] && c->full[l]) { mat(w, &m->L[l].mem_kv, 2 * c->kv_heads * c->hd, d); vec(w, &m->L[l].mem_k_norm, c->hd); }
        else if (c->reader[l]) {
            mat(w, &m->L[l].gmem_in, kd + vd + 2 * c->nv, d); vec(w, &m->L[l].gmem_A_log, c->nv); vec(w, &m->L[l].gmem_dt_bias, c->nv);
        }
    for (int l = 0; l < c->layers && !w->err; l++)     // MoDA writers
        if (c->writer[l]) { mat(w, &m->L[l].depth_kv, 2 * c->kv_heads * c->hd, d); vec(w, &m->L[l].depth_k_norm, c->hd); }
    if (c->loop_mode == 0 && c->loop_exit >= 0) vec(w, &m->mem_norm, d);
    pad(w);
    return w->err;
}

int mq4_image_write(const MQ4Model *m, FILE *f) {
    const MQ4Config *c = &m->c;
    int bits = m->emb.bits;                           // all matrices share the format of the embedding
    int32_t h[4 + HDR_INTS] = {0, bits == 8 ? VER_W8 : VER, 0, 0, c->vocab, c->dim, c->layers, c->inter, c->nk, c->nv, c->dk, c->dv, c->conv_k,
                               c->heads, c->kv_heads, c->hd, c->rot, c->max_pos, c->n_exp, c->top_k, c->exp_inter,
                               c->shared_inter, c->norm_topk, c->ng_n, c->ng_order[0], c->ng_order[1], c->ng_order[2],
                               c->ng_order[3], c->ng_rows[0], c->ng_rows[1], c->ng_rows[2], c->ng_rows[3], c->ng_heads,
                               c->ng_dim, c->ng_layer, c->ng_pad, c->ng_sqrt, c->ng_conv, c->loops, c->loop_mode,
                               c->loop_exit};
    memcpy(h, "MQ4W", 4);
    float fl[2] = {c->theta, c->eps};
    int32_t full[MQ4_MAXL];                           // bits 0-1: layer kind, bit 2: memory reader, bit 3: MoDA writer
    for (int l = 0; l < MQ4_MAXL; l++) full[l] = c->full[l] | c->reader[l] << 2 | c->writer[l] << 3;
    fwrite(h, 4, 4 + HDR_INTS, f); fwrite(fl, 4, 2, f); fwrite(full, 4, MQ4_MAXL, f);
    W w = {.f = f, .off = (4 + HDR_INTS + 2 + MQ4_MAXL) * 4, .bits = bits};
    int rc = walk(&w, (MQ4Model *)m, NULL);
    int32_t end = (int32_t)w.off;                     // total and extras offset: the model part only, for now
    fseek(f, 8, SEEK_SET); fwrite(&end, 4, 1, f); fwrite(&end, 4, 1, f); fseek(f, 0, SEEK_END);
    return rc;
}

int mq4_image_load(MQ4Model *m, const uint8_t *img, size_t len, MQ4Extras *x, void *(*alloc)(size_t)) {
    if (len < 16 || memcmp(img, "MQ4W", 4)) return -1;
    const int32_t *h = (const int32_t *)img;
    if (h[1] != VER && h[1] != VER_W8) return -2;
    if ((size_t)h[2] > len) return -3;
    len = h[2];
    memset(m, 0, sizeof *m);
    MQ4Config *c = &m->c;
    const int32_t *g = h + 4;
    c->vocab = g[0]; c->dim = g[1]; c->layers = g[2]; c->inter = g[3]; c->nk = g[4]; c->nv = g[5]; c->dk = g[6];
    c->dv = g[7]; c->conv_k = g[8]; c->heads = g[9]; c->kv_heads = g[10]; c->hd = g[11]; c->rot = g[12];
    c->max_pos = g[13]; c->n_exp = g[14]; c->top_k = g[15]; c->exp_inter = g[16]; c->shared_inter = g[17];
    c->norm_topk = g[18];
    c->ng_n = g[19];
    for (int o = 0; o < 4; o++) { c->ng_order[o] = g[20 + o]; c->ng_rows[o] = g[24 + o]; }
    c->ng_heads = g[28]; c->ng_dim = g[29]; c->ng_layer = g[30]; c->ng_pad = g[31]; c->ng_sqrt = g[32]; c->ng_conv = g[33];
    c->loops = g[34]; c->loop_mode = g[35]; c->loop_exit = g[36];
    const float *fl = (const float *)(g + HDR_INTS); c->theta = fl[0]; c->eps = fl[1];
    const int32_t *full = (const int32_t *)(fl + 2);
    for (int l = 0; l < MQ4_MAXL; l++) { c->full[l] = full[l] & 3; c->reader[l] = full[l] >> 2 & 1; c->writer[l] = full[l] >> 3 & 1; }
    W w = {.img = img, .len = len, .off = (4 + HDR_INTS + 2 + MQ4_MAXL) * 4, .bits = h[1] == VER_W8 ? 8 : 4};
    int rc = walk(&w, m, alloc);
    if (rc) return rc;
    memset(x, 0, sizeof *x);
    size_t o = h[3];
    if (o + 4 > len) return 0;                        // no extras
    const int32_t *e = (const int32_t *)(img + o);
    x->n_str = e[0]; x->str_off = e + 1; x->str = (const uint8_t *)(e + 2 + x->n_str);
    e = (const int32_t *)(((uintptr_t)(x->str + x->str_off[x->n_str]) + 3) & ~(uintptr_t)3);
    x->n_prompts = *e++; if (x->n_prompts > 8) x->n_prompts = 8;
    static int32_t plen[8]; x->prompt_len = plen;
    for (int i = 0; i < x->n_prompts; i++) { plen[i] = *e++; x->prompt[i] = e; e += plen[i]; }
    x->n_ref = *e++; x->ref = e; e += x->n_ref; x->ref_argmax = e;
    e += x->n_ref;
    if ((const uint8_t *)(e + 1) <= img + len) {      // the BPE merges (older board images have none)
        x->n_merges = *e++; x->merges = (const uint16_t *)e;
        if ((const uint8_t *)(x->merges + 3 * (size_t)x->n_merges) > img + len) { x->n_merges = 0; x->merges = NULL; }
    }
    return 0;
}

const uint8_t *mq4_token_bytes(const MQ4Extras *x, int t, int *len) {
    if (t < 0 || t >= x->n_str) { *len = 0; return x->str; }
    *len = x->str_off[t + 1] - x->str_off[t];
    return x->str + x->str_off[t];
}
