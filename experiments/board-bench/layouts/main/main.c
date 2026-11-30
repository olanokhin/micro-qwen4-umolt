// micro-qwen4 layouts on the ESP32-S3 (N16R8), random W4R weights: tokens per second over a whole 512 window,
// time per part (weight matrices, GDN, attention, output layer, the rest), and where the decode state lands.
// Weights live in PSRAM (as in the micro-qwen3 firmware: copied there from flash); decode state and work buffers in
// internal SRAM while it lasts, then PSRAM. One core, no Wi-Fi. Engine: esp/mq4.c (checked against MLX on the Mac).
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mq4.h"
#include "mq4_build.h"

#define MAXP 2048
static void *ptrs[MAXP]; static int np;
static void *track(void *p) { if (p && np < MAXP) ptrs[np++] = p; return p; }
static void free_all(void) { for (int i = 0; i < np; i++) heap_caps_free(ptrs[i]); np = 0; }
static void *a_fast(size_t n) { return track(heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)); }
static void *a_slow(size_t n) { return track(heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_SPIRAM)); }
static void *a_none(size_t n) { (void)n; return NULL; }
static uint64_t now_us(void) { return (uint64_t)esp_timer_get_time(); }

typedef struct { const char *name; int d, L; int full[4]; int nf; int fmt; int nk, inter, rot, hk, nv, win, ne, k, ei, hot, sh, hotkb; } Lay;   // 0: default
static const Lay lays[] = {
    // MoE widths (30 November), 5x192, 3 GDN heads 32x32, NoPE: experts in PSRAM (~7-7.8 MB of weights), the shared
    // expert of the first layers in SRAM within hotkb (the Wi-Fi demo has ~110 KB free)
#define A32 .rot = -1, .hk = 32
#define B5 .d = 192, .L = 5, .full = {3}, .nf = 1, .fmt = MQ4_STATE_Q16, A32, .nv = 3
    {.name = "5x192 dense",            B5},
    {.name = "e16x288 k2",             B5, .ne = 16, .k = 2, .ei = 288},
    {.name = "s192 e24x192 k2",        B5, .ne = 24, .k = 2, .ei = 192, .sh = 192},
    {.name = "s192 e24x192 k2 hot",    B5, .ne = 24, .k = 2, .ei = 192, .sh = 192, .hotkb = 100},
    {.name = "s144 e32x144 k3",        B5, .ne = 32, .k = 3, .ei = 144, .sh = 144},
    {.name = "s144 e32x144 k3 hot",    B5, .ne = 32, .k = 3, .ei = 144, .sh = 144, .hotkb = 100},
    {.name = "s128 e32x128 k3",        B5, .ne = 32, .k = 3, .ei = 128, .sh = 128},
    {.name = "s128 e32x128 k3 hot",    B5, .ne = 32, .k = 3, .ei = 128, .sh = 128, .hotkb = 100},
    {.name = "s96 e48x96 k5",          B5, .ne = 48, .k = 5, .ei = 96, .sh = 96},
    {.name = "s96 e48x96 k5 hot",      B5, .ne = 48, .k = 5, .ei = 96, .sh = 96, .hotkb = 100},
    {.name = NULL},
    // the SRAM block (29 November, NoPE base): GDN heads 32x32 (3 heads: value width 96, as trained; 6 heads: 192)
    // and the context window (the KV cache of the attention layers)
    {"5x192 nope",          192,  5, {3}, 1, MQ4_STATE_Q16, 0, 0, -1},
    {"5x192 h32x3",         192,  5, {3}, 1, MQ4_STATE_Q16, 0, 0, -1, 32, 3},
    {"5x192 h32x6",         192,  5, {3}, 1, MQ4_STATE_Q16, 0, 0, -1, 32, 6},
    {"5x192 w448",          192,  5, {3}, 1, MQ4_STATE_Q16, 0, 0, -1, 0, 0, 448},
    {"5x192 w384",          192,  5, {3}, 1, MQ4_STATE_Q16, 0, 0, -1, 0, 0, 384},
    {"5x192 h32x3 w384",    192,  5, {3}, 1, MQ4_STATE_Q16, 0, 0, -1, 32, 3, 384},
    {"12x128 nope",         128, 12, {6}, 1, MQ4_STATE_Q16, 0, 0, -1},
    {"12x128 h32x2",        128, 12, {6}, 1, MQ4_STATE_Q16, 0, 0, -1, 32, 2},
    {"12x128 h32x4",        128, 12, {6}, 1, MQ4_STATE_Q16, 0, 0, -1, 32, 4},
    {"12x128 A@3,7,11 nope",128, 12, {3, 7, 11}, 3, MQ4_STATE_Q16, 0, 0, -1},
    {"12x128 A@3,7,11 h32x2",128, 12, {3, 7, 11}, 3, MQ4_STATE_Q16, 0, 0, -1, 32, 2},
    {"12x128 A@3,7,11 w384",128, 12, {3, 7, 11}, 3, MQ4_STATE_Q16, 0, 0, -1, 0, 0, 384},
    {"6x128",            128,  6, {3}, 1, MQ4_STATE_Q16},
    {"9x128 A@4",        128,  9, {4}, 1, MQ4_STATE_Q16},
    {"12x128 A@6",       128, 12, {6}, 1, MQ4_STATE_Q16},
    {"12x128 A@5,11",    128, 12, {5, 11}, 2, MQ4_STATE_Q16},
    {"12x128 A@3,7,11",  128, 12, {3, 7, 11}, 3, MQ4_STATE_Q16},
    {"4x192",            192,  4, {3}, 1, MQ4_STATE_Q16},
    {"5x192",            192,  5, {3}, 1, MQ4_STATE_Q16},
    {"5x192 A@1,3",      192,  5, {1, 3}, 2, MQ4_STATE_Q16},
    {"6x192",            192,  6, {3}, 1, MQ4_STATE_Q16},
    {"3x256",            256,  3, {2}, 1, MQ4_STATE_Q16},
    {"4x256",            256,  4, {3}, 1, MQ4_STATE_Q16},
    // the state format: the first int16 step (float math per element), f32 where it fits, 12x128 f32 (spills)
    {"5x192 i16 old",    192,  5, {3}, 1, MQ4_STATE_I16},
    {"12x128 A@6 i16 old", 128, 12, {6}, 1, MQ4_STATE_I16},
    {"5x192 f32",        192,  5, {3}, 1, MQ4_STATE_F32},
    {"3x256 f32",        256,  3, {2}, 1, MQ4_STATE_F32},
    {"12x128 A@6 f32",   128, 12, {6}, 1, MQ4_STATE_F32},
    // everything in PSRAM: what SRAM buys
    {"5x192 psram",      192,  5, {3}, 1, -MQ4_STATE_Q16 - 1},
    {"12x128 A@6 psram", 128, 12, {6}, 1, -MQ4_STATE_Q16 - 1},
};

static MQ4Model M;

static void run(const Lay *ly) {
    int fmt = ly->fmt, all_psram = fmt < 0;
    if (all_psram) fmt = -fmt - 1;
    memset(&M, 0, sizeof M);
    mq4_layout(&M.c, ly->d, ly->L, ly->full, ly->nf);
    if (ly->nk) M.c.nk = ly->nk;
    if (ly->inter) M.c.inter = ly->inter;
    if (ly->rot) M.c.rot = ly->rot < 0 ? 0 : ly->rot;
    if (ly->hk) M.c.dk = M.c.dv = ly->hk;
    if (ly->nv) M.c.nv = ly->nv;
    if (ly->win) M.c.max_pos = ly->win;
    if (ly->ne) { M.c.n_exp = ly->ne; M.c.top_k = ly->k; M.c.exp_inter = ly->ei; M.c.shared_inter = ly->sh; M.c.norm_topk = 1; }
    size_t free0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    if (!mq4_build_random(&M, a_slow, 7)) { printf("%-22s | out of PSRAM\n", ly->name); free_all(); return; }
    mq4_alloc_fast = all_psram ? a_none : a_fast; mq4_alloc_slow = a_slow;
    size_t hot_bytes = 0;
    int hot_layers = 0;
    for (int l = 0; ly->hotkb && M.c.shared_inter && l < M.c.layers; l++) {   // shared experts into SRAM, first layers
        MQ4Mat *ms[2] = {&M.L[l].sh_gu, &M.L[l].sh_down};
        size_t need = 0;
        for (int i = 0; i < 2; i++) need += (size_t)ms[i]->out * ms[i]->in / 2 + (size_t)ms[i]->out * 4;
        if (hot_bytes + need > (size_t)ly->hotkb * 1024) break;
        for (int i = 0; i < 2; i++) {
            size_t nq = (size_t)ms[i]->out * ms[i]->in / 2, ns = (size_t)ms[i]->out * 4;
            uint8_t *q = a_fast(nq); float *sc = a_fast(ns);
            if (!q || !sc) { printf("%-22s | no SRAM for a shared expert\n", ly->name); free_all(); return; }
            memcpy(q, ms[i]->q4, nq); memcpy(sc, ms[i]->s, ns);
            ms[i]->q4 = q; ms[i]->s = sc;
        }
        hot_bytes += need; hot_layers++;
    }
    mq4_moe_force0 = 0;
    if (mq4_init(&M, fmt)) { printf("%-22s | init failed\n", ly->name); free_all(); return; }
    size_t free1 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    memset(mq4_prof_us, 0, sizeof mq4_prof_us);
    const int N = M.c.max_pos < 512 ? M.c.max_pos : 512;
    uint64_t t0 = now_us(), t64 = 0, tlast = 0;
    float chk = 0;
    for (int p = 0; p < N; p++) {
        uint64_t a = now_us();
        chk += mq4_step(&M, (p * 37 + 11) % M.c.vocab, p)[5];
        uint64_t b = now_us();
        if (p < 64) t64 += b - a;
        if (p >= N - 64) tlast += b - a;
        if ((p & 63) == 63) vTaskDelay(1);          // let the idle task run
    }
    double tot = (now_us() - t0) / 1e3;
    double ms = tot / N;
    printf("%-22s | %4.2f MB | state %3u KB SRAM %3u KB PSRAM | free SRAM %3u KB | %5.1f tok/s (pos<64 %5.1f, last 64 %5.1f)"
           " | ms/tok mat %5.2f gdn %5.2f attn %5.2f head %5.2f other %5.2f%s\n",
           ly->name, mq4_weight_bytes(&M) / 1e6, (unsigned)(M.state_internal / 1024), (unsigned)(M.state_external / 1024),
           (unsigned)(free1 / 1024), 1000.0 / ms, 64000.0 / (t64 / 1e3), 64000.0 / (tlast / 1e3),
           mq4_prof_us[MQ4P_MAT] / 1e3 / N, mq4_prof_us[MQ4P_GDN] / 1e3 / N, mq4_prof_us[MQ4P_ATTN] / 1e3 / N,
           mq4_prof_us[MQ4P_HEAD] / 1e3 / N, mq4_prof_us[MQ4P_OTHER] / 1e3 / N, chk == chk ? "" : " NaN!");
    if (M.c.n_exp) printf("%-22s |   MoE: %d experts of %d, %d active, shared %d; shared experts in SRAM: %d layers, %u KB\n",
                          ly->name, M.c.n_exp, M.c.exp_inter, M.c.top_k, M.c.shared_inter, hot_layers, (unsigned)(hot_bytes / 1024));
    mq4_moe_force0 = 0;
    (void)free0;
    free_all();
}

// PIE int16 accumulator semantics, checked on known values (the TRM leaves the rounding of srcmb open):
// QACC loaded from int16 lanes, shifted right by 1 with srcmb sel 0 and sel 1; products of 30000·30000 twice
// (1.8e9: needs the 40-bit lanes) shifted by 16 and 14 (saturation).
static int16_t pa[8] __attribute__((aligned(16))) = {3, 5, -3, -5, 6, -6, 7, 1};
static int16_t pb[8] __attribute__((aligned(16))) = {30000, 30000, 30000, 30000, -30000, -30000, 1000, 1};
static int16_t pc[8] __attribute__((aligned(16))) = {30000, 30000, 30000, 30000, 30000, 30000, 3, 3};
static int16_t po[4][8] __attribute__((aligned(16)));
static void pie_probe(void) {
    int16_t *a = pa, *o0 = po[0], *o1 = po[1], *o2 = po[2], *o3 = po[3], *b = pb, *c = pc;
    __asm__ volatile(
        "movi a8, 1\n\t"
        "ee.ldqa.s16.128.ip %[a], 0\n\t"
        "ee.srcmb.s16.qacc q0, a8, 0\n\t"
        "ee.vst.128.ip q0, %[o0], 0\n\t"
        "ee.ldqa.s16.128.ip %[a], 0\n\t"
        "ee.srcmb.s16.qacc q0, a8, 1\n\t"
        "ee.vst.128.ip q0, %[o1], 0\n\t"
        "ee.vld.128.ip q1, %[b], 0\n\t"
        "ee.vld.128.ip q2, %[c], 0\n\t"
        "movi a8, 16\n\t"
        "ee.zero.qacc\n\t"
        "ee.vmulas.s16.qacc q1, q2\n\t"
        "ee.vmulas.s16.qacc q1, q2\n\t"
        "ee.srcmb.s16.qacc q0, a8, 0\n\t"
        "ee.vst.128.ip q0, %[o2], 0\n\t"
        "movi a8, 14\n\t"
        "ee.zero.qacc\n\t"
        "ee.vmulas.s16.qacc q1, q2\n\t"
        "ee.vmulas.s16.qacc q1, q2\n\t"
        "ee.srcmb.s16.qacc q0, a8, 0\n\t"
        "ee.vst.128.ip q0, %[o3], 0\n\t"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [o0] "+r"(o0), [o1] "+r"(o1), [o2] "+r"(o2), [o3] "+r"(o3)
        : : "a8", "memory");
    for (int r = 0; r < 4; r++) {
        printf("pie probe %d:", r);
        for (int i = 0; i < 8; i++) printf(" %d", po[r][i]);
        printf("\n");
    }
}

static volatile float sink;
static void bench_math(void) {                       // cost of the nonlinear functions the engine calls per element
    const int N = 20000;
    float acc = 0, x = -3.0f;
    uint64_t t0 = now_us();
    for (int i = 0; i < N; i++) { acc += expf(x); x += 0.0003f; }
    uint64_t t1 = now_us();
    for (int i = 0; i < N; i++) { acc += x / (1.0f + expf(-x)); x -= 0.0003f; }
    uint64_t t2 = now_us();
    for (int i = 0; i < N; i++) { acc += (float)lrintf(x * 1000.0f); x += 0.0003f; }
    uint64_t t3 = now_us();
    for (int i = 0; i < N; i++) { acc += 1.0f / (x + 4.0f); x -= 0.0003f; }
    uint64_t t4 = now_us();
    sink = acc;
    printf("math ns/call: expf %.0f, silu %.0f, lrintf %.0f, div %.0f\n", (t1 - t0) * 1e3 / N, (t2 - t1) * 1e3 / N,
           (t3 - t2) * 1e3 / N, (t4 - t3) * 1e3 / N);
}

// PIE against the plain C path on one model (5x192, Q16 state): two copies share the weights and step in lockstep.
// mode 0: only the Q16 update differs (PIE rows vs C rows, the other kernels PIE in both); mode 1: everything else
// differs (all PIE vs all C, C rows in both). Relative logit error at a few positions and the worst.
static MQ4Model M2;
static void check_pie(int mode) {
    static const int f3[] = {3};
    memset(&M, 0, sizeof M);
    mq4_layout(&M.c, 192, 5, f3, 1);
    if (!mq4_build_random(&M, a_slow, 7)) { printf("check: out of PSRAM\n"); return; }
    M2 = M;
    mq4_alloc_fast = a_fast; mq4_alloc_slow = a_slow;
    if (mq4_init(&M, MQ4_STATE_Q16) || mq4_init(&M2, MQ4_STATE_Q16)) { printf("check: init failed\n"); free_all(); return; }
    double worst = 0; int agree = 0, N = 256;
    printf("check mode %d (%s):", mode, mode ? "all PIE vs all C" : "PIE rows vs C rows");
    for (int p = 0; p < N; p++) {
        int tok = (p * 37 + 11) % M.c.vocab;
        if (mode == 0) { mq4_pie = 1; mq4_pie_rows = 1; } else { mq4_pie = 1; mq4_pie_rows = 0; }
        const float *a = mq4_step(&M, tok, p);
        if (mode == 0) { mq4_pie = 1; mq4_pie_rows = 0; } else { mq4_pie = 0; mq4_pie_rows = 0; }
        const float *b = mq4_step(&M2, tok, p);
        double num = 0, den = 0; int ia = 0, ib = 0;
        for (int i = 0; i < M.c.vocab; i++) {
            double e = a[i] - b[i]; num += e * e; den += (double)b[i] * b[i];
            if (a[i] > a[ia]) ia = i;
            if (b[i] > b[ib]) ib = i;
        }
        double rel = sqrt(num / (den + 1e-30));
        if (rel > worst) worst = rel;
        agree += ia == ib;
        if (p == 0 || p == 1 || p == 2 || p == 4 || p == 16 || p == 64 || p == 255) printf(" p%d %.1e", p, rel);
    }
    mq4_pie = 1; mq4_pie_rows = 1;
    printf(" | worst %.2e, argmax agrees %d/%d\n", worst, agree, N);
    free_all();
}

static void bench_task(void *arg) {
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(1500));
    pie_probe();
    mq4_now_us = NULL;
    // check_pie(0); check_pie(1);   // PIE vs C: bit-exact on 29 November (layouts-pie.log); slow, off
    bench_math();
    printf("=== layouts start; free internal %u KB, PSRAM %u KB\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    mq4_now_us = now_us;
    for (unsigned i = 0; i < sizeof lays / sizeof lays[0] && lays[i].name; i++) run(&lays[i]);   // up to the first NULL
    printf("=== layouts done\n");
    vTaskDelete(NULL);
}

void app_main(void) { xTaskCreatePinnedToCore(bench_task, "layouts", 8192, NULL, 5, NULL, 1); }
