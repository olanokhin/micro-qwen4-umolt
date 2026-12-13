// Host check of the engine against MLX: loads a file from scripts/export_mq4.py and runs the reference tokens.
//   ./host_check model.f32            f32 weights, f32 and int16 state: logits must match Model.step closely
//   ./host_check model.f32 w4r        the same with W4R weights (quantized here): close, not exact; w8: W8 (studio)
//   ./host_check bench                random W4R layouts, tok/s on this Mac (sanity of the board bench code)
//   ./host_check model.f32 gen f32|w4r|w8 N TEMP SEED id...   continue the prompt ids by N tokens (TEMP 0: greedy),
//                                     prints the ids; stops at <|endoftext|> (id 0). scripts/gen_host.py decodes.
//   ./host_check model.f32 pack out.part   the model part of the board image (W4R), scripts/pack_mq4w.py adds the rest;
//                                     pack8: the studio image (W8 matrices, image version 5)
//   ./host_check model.f32 bpb f32|w4r|w8 docs.bin K J   nats and bytes over the stories K, K+J, K+2J, ... of docs.bin
//                                     (scripts/bpb_host.py: the board math over the held-out set, in parallel)
//   ./host_check image.bin img N      the board image as the firmware runs it: reference argmax vs MLX, then N greedy
//                                     tokens for every prompt (text and ids)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mq4.h"
#include "mq4_build.h"
#include "mq4_image.h"
#include <pthread.h>

// MQ_PAR=mask in the environment: the second-core split (ADR-027) with a thread per call, to check that the split
// gives the same tokens as one core (speed means nothing here).
typedef struct { void (*fn)(void *, int, int, int); void *arg; int lo, hi; } ParJob;
static void *par_thread(void *p) { ParJob *j = p; j->fn(j->arg, j->lo, j->hi, 1); return NULL; }
static void par_host(void (*fn)(void *, int, int, int), void *arg, int n) {
    ParJob j = {fn, arg, n / 2, n}; pthread_t th;
    pthread_create(&th, NULL, par_thread, &j);
    fn(arg, 0, n / 2, 0);
    pthread_join(th, NULL);
}

static uint8_t *buf; static size_t blen, boff;
static const void *take(size_t n) { if (boff + n > blen) { fprintf(stderr, "file too short\n"); exit(1); } const void *p = buf + boff; boff += n; return p; }
static const float *vec(size_t n) { return take(n * 4); }
static MQ4Mat mat(int out, int in) { MQ4Mat W = {0}; W.out = out; W.in = in; W.bits = 32; W.f = vec((size_t)out * in); return W; }

// Weight format of the host runs: 0 f32 as exported, 4 W4R (the board), 8 W8 (the studio); argument "w4r" or "w8".
static int g_bits;
static MQ4Mat quant(const MQ4Mat *F) { return g_bits == 8 ? mq4_quant_w8(F) : mq4_quant_w4r(F); }
static int wfmt(const char *a) { return !strcmp(a, "w4r") ? 4 : !strcmp(a, "w8") ? 8 : 0; }

static int load(MQ4Model *m, const char *path, int w4r, int *n, const int **toks, const float **ref) {
    g_bits = w4r;                                      // 0 f32, 4 W4R, 8 W8 (the router is int8 in both)
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    fseek(f, 0, SEEK_END); blen = ftell(f); fseek(f, 0, SEEK_SET);
    buf = malloc(blen); if (fread(buf, 1, blen, f) != blen) return -1; fclose(f); boff = 0;
    if (memcmp(take(4), "MQ4F", 4)) return -2;
    int ver = *(const int32_t *)take(4);
    const int32_t *h = take(14 * 4);
    MQ4Config *c = &m->c; memset(m, 0, sizeof *m);
    c->vocab = h[0]; c->dim = h[1]; c->layers = h[2]; c->inter = h[3]; c->nk = h[4]; c->nv = h[5]; c->dk = h[6];
    c->dv = h[7]; c->conv_k = h[8]; c->heads = h[9]; c->kv_heads = h[10]; c->hd = h[11]; c->rot = h[12]; c->max_pos = h[13];
    const float *fl = take(8); c->theta = fl[0]; c->eps = fl[1];
    const int32_t *full = take(c->layers * 4);
    for (int l = 0; l < c->layers; l++) c->full[l] = full[l];
    if (ver >= 2) {
        const int32_t *mo = take(5 * 4);
        c->n_exp = mo[0]; c->top_k = mo[1]; c->exp_inter = mo[2]; c->shared_inter = mo[3]; c->norm_topk = mo[4];
    }
    if (ver >= 3) {
        const int32_t *g = take(15 * 4);
        c->ng_n = g[0];
        for (int o = 0; o < 4; o++) { c->ng_order[o] = g[1 + o]; c->ng_rows[o] = g[5 + o]; }
        c->ng_heads = g[9]; c->ng_dim = g[10]; c->ng_layer = g[11]; c->ng_pad = g[12]; c->ng_sqrt = g[13]; c->ng_conv = g[14];
    }
    c->loops = 1; c->loop_exit = -1;
    if (ver >= 4) {
        const int32_t *lp = take(3 * 4), *rd = take(c->layers * 4);
        c->loops = lp[0]; c->loop_mode = lp[1]; c->loop_exit = lp[2];
        for (int l = 0; l < c->layers; l++) { c->reader[l] = rd[l] & 1; c->writer[l] = ver >= 5 && rd[l] >> 1 & 1; }
    }
    int d = c->dim, kd = c->nk * c->dk, vd = c->nv * c->dv, C = 2 * kd + vd;
    m->emb = mat(c->vocab, d); m->final_norm = vec(d);
    for (int l = 0; l < c->layers; l++) {
        MQ4Layer *L = &m->L[l];
        L->in_norm = vec(d); L->post_norm = vec(d);
        if (c->full[l] == 2) {                         // decoder: q rows, norms, out, then its k+v rows
            L->mix_in = mat(c->heads * c->hd * 2, d);
            L->q_norm = vec(c->hd); L->k_norm = vec(c->hd);
            L->mix_out = mat(d, c->heads * c->hd);
            L->mem_kv = mat(2 * c->kv_heads * c->hd, d);
            if (w4r) L->mem_kv = quant(&L->mem_kv);
        } else if (c->full[l]) {
            L->mix_in = mat(c->heads * c->hd * 2 + 2 * c->kv_heads * c->hd, d);
            L->q_norm = vec(c->hd); L->k_norm = vec(c->hd);
            L->mix_out = mat(d, c->heads * c->hd);
        } else {
            L->mix_in = mat(C + vd + 2 * c->nv, d);
            L->conv_w = vec((size_t)C * c->conv_k); L->A_log = vec(c->nv); L->dt_bias = vec(c->nv); L->gnorm = vec(c->dv);
            L->mix_out = mat(d, vd);
        }
        if (c->n_exp) {
            int E = c->n_exp;
            L->router_f = vec((size_t)E * d);
            L->e_gu = calloc(E, sizeof(MQ4Mat)); L->e_down = calloc(E, sizeof(MQ4Mat));
            for (int e = 0; e < E; e++) { L->e_gu[e] = mat(2 * c->exp_inter, d); L->e_down[e] = mat(d, c->exp_inter); }
            if (c->shared_inter) { L->sh_gu = mat(2 * c->shared_inter, d); L->sh_down = mat(d, c->shared_inter); L->sh_gate = vec(d); }
            if (w4r) {
                for (int e = 0; e < E; e++) { L->e_gu[e] = quant(&L->e_gu[e]); L->e_down[e] = quant(&L->e_down[e]); }
                if (c->shared_inter) { L->sh_gu = quant(&L->sh_gu); L->sh_down = quant(&L->sh_down); }
                int8_t *rq = malloc((size_t)E * d); float *rs = malloc(E * 4);     // the board router: int8 rows
                for (int e = 0; e < E; e++) {
                    const float *r = L->router_f + (size_t)e * d; float amax = 0;
                    for (int i = 0; i < d; i++) if (fabsf(r[i]) > amax) amax = fabsf(r[i]);
                    rs[e] = amax / 127.0f + 1e-12f;
                    for (int i = 0; i < d; i++) rq[(size_t)e * d + i] = (int8_t)lrintf(r[i] / rs[e]);
                }
                L->router_q = rq; L->router_s = rs; L->router_f = NULL;
            }
        } else {
            L->gate_up = mat(2 * c->inter, d); L->down = mat(d, c->inter);
        }
        if (w4r) {
            L->mix_in = quant(&L->mix_in); L->mix_out = quant(&L->mix_out);
            if (!c->n_exp) { L->gate_up = quant(&L->gate_up); L->down = quant(&L->down); }
        }
    }
    if (c->ng_n) {
        size_t rows = 0; int T = c->ng_n * c->ng_heads, D = c->ng_dim, W = T * D;
        for (int o = 0; o < c->ng_n; o++) rows += (size_t)c->ng_rows[o] * c->ng_heads;
        m->ng_tab_f = vec(rows * D);
        m->ng_key = mat(d, W); m->ng_value = mat(d, W); m->ng_hnorm = vec(d); m->ng_knorm = vec(d);
        if (c->ng_conv) { m->ng_cnorm = vec(d); m->ng_conv_w = vec((size_t)d * c->ng_conv); }
        if (w4r) {                                     // the board table: int8, a scale per table and column
            m->ng_key = quant(&m->ng_key); m->ng_value = quant(&m->ng_value);
            mq4_quant_ngram(m);
        }
    }
    for (int l = 0; l < c->layers; l++)
        if (c->reader[l]) {
            MQ4Layer *L = &m->L[l];
            if (c->full[l]) {
                L->mem_kv = mat(2 * c->kv_heads * c->hd, d); L->mem_k_norm = vec(c->hd);
                if (w4r) L->mem_kv = quant(&L->mem_kv);
            } else {
                L->gmem_in = mat(kd + vd + 2 * c->nv, d); L->gmem_A_log = vec(c->nv); L->gmem_dt_bias = vec(c->nv);
                if (w4r) L->gmem_in = quant(&L->gmem_in);
            }
        }
    for (int l = 0; l < c->layers; l++)
        if (c->writer[l]) {
            MQ4Layer *L = &m->L[l];
            L->depth_kv = mat(2 * c->kv_heads * c->hd, d); L->depth_k_norm = vec(c->hd);
            if (w4r) L->depth_kv = quant(&L->depth_kv);
        }
    if (c->loop_mode == 0 && c->loop_exit >= 0) m->mem_norm = vec(d);
    if (w4r) m->emb = quant(&m->emb);
    *n = *(const int32_t *)take(4); *toks = take((size_t)*n * 4); *ref = vec((size_t)*n * c->vocab);
    return 0;
}

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

static int check(const char *path, int w4r) {
    for (int fmt = 0; fmt < 3; fmt++) {
        MQ4Model m; int n; const int *toks; const float *ref;
        if (load(&m, path, w4r, &n, &toks, &ref)) { fprintf(stderr, "cannot load %s\n", path); return 1; }
        if (mq4_init(&m, fmt)) { fprintf(stderr, "init failed\n"); return 1; }
        double worst = 0, sum_rel = 0; int agree = 0;
        for (int p = 0; p < n; p++) {
            const float *lg = mq4_step(&m, toks[p], p), *r = ref + (size_t)p * m.c.vocab;
            double num = 0, den = 0, mxd = 0;
            for (int i = 0; i < m.c.vocab; i++) {
                double e = lg[i] - r[i]; num += e * e; den += (double)r[i] * r[i];
                if (fabs(e) > mxd) mxd = fabs(e);
            }
            double rel = sqrt(num / (den + 1e-30));
            if (getenv("MQ4_VERBOSE") && fmt == 0) printf("  token %d: relative error %.2e\n", p, rel);
            sum_rel += rel; if (mxd > worst) worst = mxd;
            agree += argmax(lg, m.c.vocab) == argmax(r, m.c.vocab);
        }
        printf("%s %s state %s: %d tokens, mean relative error %.2e, max |diff| %.3g, argmax agrees %d/%d\n", path,
               w4r == 8 ? "W8" : w4r ? "W4R" : "f32", fmt == 2 ? "q16" : fmt ? "int16" : "f32", n, sum_rel / n, worst, agree, n);
        free(buf);
    }
    return 0;
}

static uint64_t now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000; }
static void *alloc16(size_t n) { void *p = NULL; return posix_memalign(&p, 16, (n + 15) & ~(size_t)15) ? NULL : p; }

static int bench(void) {
    static const int f6[] = {6}, f3[] = {3}, f2[] = {2}, q[] = {3, 7, 11};
    struct { const char *name; int d, L; const int *full; int nf; } lay[] = {
        {"12x128 A@6", 128, 12, f6, 1}, {"12x128 A@3,7,11", 128, 12, q, 3}, {"5x192", 192, 5, f3, 1}, {"3x256", 256, 3, f2, 1}};
    for (unsigned i = 0; i < sizeof lay / sizeof lay[0]; i++) {
        MQ4Model m; memset(&m, 0, sizeof m);
        mq4_layout(&m.c, lay[i].d, lay[i].L, lay[i].full, lay[i].nf);
        if (!mq4_build_random(&m, alloc16, 1) || mq4_init(&m, MQ4_STATE_Q16)) return 1;
        int N = 512; uint64_t t0 = now_us(); float s = 0;
        for (int p = 0; p < N; p++) s += mq4_step(&m, (p * 37) % m.c.vocab, p)[0];
        double dt = (now_us() - t0) / 1e6;
        printf("%-16s weights %.2f MB  state %zu KB  %.0f tok/s on this Mac (check %g)\n", lay[i].name,
               mq4_weight_bytes(&m) / 1e6, m.state_internal / 1024, N / dt, isfinite(s) ? 1.0 : 0.0);
    }
    return 0;
}

static int gen(const char *path, int w4r, int N, float temp, unsigned seed, int np, char **ids) {
    MQ4Model m; int n; const int *toks; const float *ref;
    if (load(&m, path, w4r, &n, &toks, &ref) || mq4_init(&m, MQ4_STATE_Q16)) { fprintf(stderr, "cannot load %s\n", path); return 1; }
    srand(seed);
    int pos = 0, tok = 0; const float *lg = NULL;
    for (int i = 0; i < np; i++) lg = mq4_step(&m, tok = atoi(ids[i]), pos++);
    float *p = malloc(m.c.vocab * sizeof(float));
    for (int t = 0; t < N && pos < m.c.max_pos; t++) {
        if (temp <= 0) tok = argmax(lg, m.c.vocab);
        else {
            float mx = lg[argmax(lg, m.c.vocab)]; double z = 0;
            for (int i = 0; i < m.c.vocab; i++) z += p[i] = expf((lg[i] - mx) / temp);
            double r = (double)rand() / RAND_MAX * z; tok = m.c.vocab - 1;
            for (int i = 0; i < m.c.vocab; i++) if ((r -= p[i]) <= 0) { tok = i; break; }
        }
        printf("%d ", tok); fflush(stdout);
        if (tok == 0) break;
        lg = mq4_step(&m, tok, pos++);
    }
    printf("\n"); free(p);
    return 0;
}

static int bpb(const char *path, int w4r, const char *docs, int k0, int dk) {
    MQ4Model m; int n; const int *toks; const float *ref;
    if (load(&m, path, w4r, &n, &toks, &ref) || mq4_init(&m, MQ4_STATE_Q16)) { fprintf(stderr, "cannot load %s\n", path); return 1; }
    FILE *f = fopen(docs, "rb"); if (!f) return 1;
    int nd; if (fread(&nd, 4, 1, f) != 1) return 1;
    double nll = 0; long bytes = 0, ntok = 0; int ids[1024];
    for (int k = 0; k < nd; k++) {
        int hb[2]; if (fread(hb, 4, 2, f) != 2 || hb[1] > 1024 || fread(ids, 4, hb[1], f) != (size_t)hb[1]) return 1;
        if (k < k0 || (k - k0) % dk) continue;
        for (int p = 0; p < hb[1]; p++) {
            const float *lg = mq4_step(&m, ids[p], p);
            int y = p + 1 < hb[1] ? ids[p + 1] : 0;
            float mx = lg[argmax(lg, m.c.vocab)]; double z = 0;
            for (int i = 0; i < m.c.vocab; i++) z += exp((double)lg[i] - mx);
            nll += log(z) + mx - lg[y];
        }
        bytes += hb[0]; ntok += hb[1];
    }
    printf("%.6f %ld %ld\n", nll, bytes, ntok);
    return 0;
}

static void *alloc_plain(size_t n) { return malloc(n); }

static int img(const char *path, int N) {
    FILE *f = fopen(path, "rb"); if (!f) return 1;
    fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = alloc16(n); if (fread(b, 1, n, f) != n) return 1; fclose(f);
    MQ4Model m; MQ4Extras x;
    int rc = mq4_image_load(&m, b, n, &x, alloc_plain);
    if (!rc && m.c.ng_n) {                             // the table next to the image, as the board's ngram partition
        char p[1024]; snprintf(p, sizeof p, "%s.ngram", path);
        FILE *g = fopen(p, "rb"); if (!g) { fprintf(stderr, "no %s\n", p); return 1; }
        fseek(g, 0, SEEK_END); size_t gn = ftell(g); fseek(g, 0, SEEK_SET);
        int8_t *t = malloc(gn); if (fread(t, 1, gn, g) != gn) return 1; fclose(g);
        m.ng_tab_q = t;
    }
    if (rc || mq4_init(&m, MQ4_STATE_Q16)) { fprintf(stderr, "image load failed: %d\n", rc); return 1; }
    int agree = 0;
    for (int p = 0; p < x.n_ref; p++) agree += argmax(mq4_step(&m, x.ref[p], p), m.c.vocab) == x.ref_argmax[p];
    printf("reference: argmax agrees with MLX %d/%d\n", agree, x.n_ref);
    {                                                  // the board's speed run: prompt 0, then 256 greedy steps
        int pos = 0; const float *lg = NULL;
        for (int i = 0; i < x.prompt_len[0]; i++) lg = mq4_step(&m, x.prompt[0][i], pos++);
        printf("speed run, first ids:");
        for (int nn = 0; nn < 256; nn++) { int t = argmax(lg, m.c.vocab); if (nn < 24) printf(" %d", t); lg = mq4_step(&m, t, pos++); }
        printf("\n");
    }
    for (int k = 0; k < x.n_prompts; k++) {
        int pos = 0, tok = 0; const float *lg = NULL;
        for (int i = 0; i < x.prompt_len[k]; i++) lg = mq4_step(&m, tok = x.prompt[k][i], pos++);
        printf("--- prompt %d\n", k);
        for (int i = 1; i < x.prompt_len[k]; i++) { int l; const uint8_t *s = mq4_token_bytes(&x, x.prompt[k][i], &l); fwrite(s, 1, l, stdout); }
        printf("|");
        for (int t = 0; t < N && pos < m.c.max_pos; t++) {
            tok = argmax(lg, m.c.vocab);
            if (tok == 0) break;
            int l; const uint8_t *s = mq4_token_bytes(&x, tok, &l); fwrite(s, 1, l, stdout);
            lg = mq4_step(&m, tok, pos++);
        }
        printf("\n");
    }
    return 0;
}

int main(int argc, char **argv) {
    if (getenv("MQ_PAR")) { mq4_par = par_host; mq4_par_mask = atoi(getenv("MQ_PAR")); }
    if (argc >= 4 && (!strcmp(argv[2], "pack") || !strcmp(argv[2], "pack8"))) {
        MQ4Model m; int n; const int *toks; const float *ref;
        if (load(&m, argv[1], argv[2][4] == '8' ? 8 : 4, &n, &toks, &ref)) return 1;
        FILE *f = fopen(argv[3], "wb+"); if (!f) return 1;
        int rc = mq4_image_write(&m, f); long sz = ftell(f); fclose(f);
        printf("%s: model part %.2f MB (rc %d)\n", argv[3], sz / 1e6, rc);
        if (m.c.ng_n) {
            size_t rows = 0;
            for (int o = 0; o < m.c.ng_n; o++) rows += (size_t)m.c.ng_rows[o] * m.c.ng_heads;
            char p[1024]; snprintf(p, sizeof p, "%s.ngram", argv[3]);
            FILE *g = fopen(p, "wb"); if (!g) return 1;
            fwrite(m.ng_tab_q, 1, rows * m.c.ng_dim, g); fclose(g);
            printf("%s: n-gram table %.2f MB\n", p, rows * m.c.ng_dim / 1e6);
        }
        return rc != 0;
    }
    if (argc >= 7 && !strcmp(argv[2], "bpb")) return bpb(argv[1], wfmt(argv[3]), argv[4], atoi(argv[5]), atoi(argv[6]));
    if (argc >= 4 && !strcmp(argv[2], "img")) return img(argv[1], atoi(argv[3]));
    if (argc >= 2 && !strcmp(argv[1], "bench")) return bench();
    if (argc >= 8 && !strcmp(argv[2], "gen"))
        return gen(argv[1], wfmt(argv[3]), atoi(argv[4]), atof(argv[5]), atoi(argv[6]), argc - 7, argv + 7);
    if (argc < 2) { fprintf(stderr, "usage: %s model.f32 [w4r|w8] | bench\n", argv[0]); return 2; }
    return check(argv[1], argc > 2 ? wfmt(argv[2]) : 0);
}
