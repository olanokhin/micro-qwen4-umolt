// micro-qwen4 layouts on the ESP32-S3 (N16R8), random W4R weights: tokens per second over a whole 512 window,
// time per part (weight matrices, GDN, attention, output layer, the rest), and where the decode state lands.
// Weights live in PSRAM (as in the micro-qwen3 firmware: copied there from flash); decode state and work buffers in
// internal SRAM while it lasts, then PSRAM. One core, no Wi-Fi. Engine: esp/mq4.c (checked against MLX on the Mac).
#include <stdio.h>
#include <string.h>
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

typedef struct { const char *name; int d, L; int full[4]; int nf; int fmt; } Lay;
static const Lay lays[] = {
    {"6x128",            128,  6, {3}, 1, MQ4_STATE_I16},
    {"9x128 A@4",        128,  9, {4}, 1, MQ4_STATE_I16},
    {"12x128 A@6",       128, 12, {6}, 1, MQ4_STATE_I16},
    {"12x128 A@5,11",    128, 12, {5, 11}, 2, MQ4_STATE_I16},
    {"12x128 A@3,7,11",  128, 12, {3, 7, 11}, 3, MQ4_STATE_I16},
    {"4x192",            192,  4, {3}, 1, MQ4_STATE_I16},
    {"5x192",            192,  5, {3}, 1, MQ4_STATE_I16},
    {"5x192 A@1,3",      192,  5, {1, 3}, 2, MQ4_STATE_I16},
    {"6x192",            192,  6, {3}, 1, MQ4_STATE_I16},
    {"3x256",            256,  3, {2}, 1, MQ4_STATE_I16},
    {"4x256",            256,  4, {3}, 1, MQ4_STATE_I16},
    // the state format: f32 where it fits, and 12x128 f32 (spills to PSRAM)
    {"5x192 f32",        192,  5, {3}, 1, MQ4_STATE_F32},
    {"3x256 f32",        256,  3, {2}, 1, MQ4_STATE_F32},
    {"12x128 A@6 f32",   128, 12, {6}, 1, MQ4_STATE_F32},
    // everything in PSRAM: what SRAM buys
    {"5x192 psram",      192,  5, {3}, 1, -MQ4_STATE_I16 - 1},
    {"12x128 A@6 psram", 128, 12, {6}, 1, -MQ4_STATE_I16 - 1},
};

static MQ4Model M;

static void run(const Lay *ly) {
    int fmt = ly->fmt, all_psram = fmt < 0;
    if (all_psram) fmt = -fmt - 1;
    memset(&M, 0, sizeof M);
    mq4_layout(&M.c, ly->d, ly->L, ly->full, ly->nf);
    size_t free0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    if (!mq4_build_random(&M, a_slow, 7)) { printf("%-17s | out of PSRAM\n", ly->name); free_all(); return; }
    mq4_alloc_fast = all_psram ? a_none : a_fast; mq4_alloc_slow = a_slow;
    if (mq4_init(&M, fmt)) { printf("%-17s | init failed\n", ly->name); free_all(); return; }
    size_t free1 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    memset(mq4_prof_us, 0, sizeof mq4_prof_us);
    const int N = 512;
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
    printf("%-17s | %4.2f MB | state %3u KB SRAM %3u KB PSRAM | free SRAM %3u KB | %5.1f tok/s (pos<64 %5.1f, last 64 %5.1f)"
           " | ms/tok mat %5.2f gdn %5.2f attn %5.2f head %5.2f other %5.2f%s\n",
           ly->name, mq4_weight_bytes(&M) / 1e6, (unsigned)(M.state_internal / 1024), (unsigned)(M.state_external / 1024),
           (unsigned)(free1 / 1024), 1000.0 / ms, 64000.0 / (t64 / 1e3), 64000.0 / (tlast / 1e3),
           mq4_prof_us[MQ4P_MAT] / 1e3 / N, mq4_prof_us[MQ4P_GDN] / 1e3 / N, mq4_prof_us[MQ4P_ATTN] / 1e3 / N,
           mq4_prof_us[MQ4P_HEAD] / 1e3 / N, mq4_prof_us[MQ4P_OTHER] / 1e3 / N, chk == chk ? "" : " NaN!");
    (void)free0;
    free_all();
}

static void bench_task(void *arg) {
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(1500));
    printf("=== layouts start; free internal %u KB, PSRAM %u KB\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    mq4_now_us = now_us;
    for (unsigned i = 0; i < sizeof lays / sizeof lays[0]; i++) run(&lays[i]);
    printf("=== layouts done\n");
    vTaskDelete(NULL);
}

void app_main(void) { xTaskCreatePinnedToCore(bench_task, "layouts", 8192, NULL, 5, NULL, 1); }
