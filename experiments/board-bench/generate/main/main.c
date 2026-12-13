// micro-qwen4 on the ESP32-S3 (N16R8) with trained weights: the board image (esp/mq4_image.h, scripts/pack_mq4w.py)
// is read from the "model" flash partition into PSRAM and used in place. Shared experts of the first layers go to
// internal SRAM (as the layouts bench), decode state and work buffers to SRAM while it lasts. No Wi-Fi.
// Prints: the reference check (argmax vs MLX on the tokens of a validation story), then a greedy story for every
// prompt in the image and one sampled story, with tokens per second. Compare with: host_check image.bin img 200.
// N-gram layer: the int8 table sits in the "ngram" partition and is mapped into the address space (rows through the
// flash cache, shared with PSRAM). Loops (plan V6): the image's loop settings are printed. Speed: prompt 0, then
// SPEED_N greedy steps regardless of <|endoftext|> (the same work for every model), tok/s, the first ids (compare
// with host_check image.bin img) and a profile per part. Second core (ADR-027): the speed run goes over the split
// options P0..P4 (mq4_par_mask), the stories run with all of them.
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "mq4.h"
#include "mq4_image.h"

#define HOT_KB 100
#define N_GEN 200
#define SPEED_N 256

static MQ4Model M;
static const esp_partition_t *NG;
static int __attribute__((unused)) ng_read(size_t off, void *dst, size_t n) { return esp_partition_read(NG, off, dst, n) != ESP_OK; }
static uint64_t now_us(void) { return esp_timer_get_time(); }
static MQ4Extras X;
static void *a_fast(size_t n) { return heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); }
static void *a_slow(size_t n) { return heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_SPIRAM); }
static void *a_small(size_t n) { void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); return p ? p : a_slow(n); }

// Second core (ADR-027): a worker pinned to core 0 takes the second half of a split (mq4_par). It spins on a
// sequence number while work keeps coming and sleeps after ~2 ms without any; the caller wakes it only then.
static void (*volatile job_fn)(void *, int, int, int);
static void *volatile job_arg;
static volatile int job_lo, job_hi, job_seq, done_seq, worker_sleeps;
static TaskHandle_t worker_h;
static void worker(void *p) {
    (void)p;
    int seen = 0;
    for (;;) {
        uint32_t c0 = esp_cpu_get_cycle_count();
        while (job_seq == seen) {
            if (esp_cpu_get_cycle_count() - c0 > 480000) {   // 2 ms at 240 MHz
                worker_sleeps = 1; __sync_synchronize();
                if (job_seq == seen) ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
                worker_sleeps = 0; c0 = esp_cpu_get_cycle_count();
            }
        }
        seen = job_seq; __sync_synchronize();
        job_fn(job_arg, job_lo, job_hi, 1);
        __sync_synchronize(); done_seq = seen;
    }
}
static void par_esp(void (*fn)(void *, int, int, int), void *arg, int n) {
    job_fn = fn; job_arg = arg; job_lo = n / 2; job_hi = n; __sync_synchronize();
    int s = job_seq + 1; job_seq = s; __sync_synchronize();
    if (worker_sleeps) xTaskNotifyGive(worker_h);
    fn(arg, 0, n / 2, 0);
    while (done_seq != s) { }
    __sync_synchronize();
}

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static uint32_t rng = 1;
static float urand(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng >> 8) * (1.0f / 16777216.0f); }

static int sample(const float *lg, int V, float temp) {
    if (temp <= 0) return argmax(lg, V);
    static float p[8192];
    // the engine's exp and one multiply instead of expf and a division per token (expf ~1060 ns, division ~320 ns
    // on the board: 4128 tokens cost ~6 ms per step); tokens below e^-20 of the best get no probability
    float mx = lg[argmax(lg, V)], z = 0, it = 1.0f / temp;
    for (int i = 0; i < V; i++) { float t = (lg[i] - mx) * it; z += p[i] = t < -20.0f ? 0.0f : mq4_exp(t); }
    float r = urand() * z;
    for (int i = 0; i < V; i++) if ((r -= p[i]) <= 0) return i;
    return V - 1;
}

static double story(int k, float temp, const char *mode) {
    int pos = 0; const float *lg = NULL;
    for (int i = 0; i < X.prompt_len[k]; i++) lg = mq4_step(&M, X.prompt[k][i], pos++);
    printf("--- prompt %d, %s%s%s\n", k, temp > 0 ? "sampled, temperature 0.8" : "greedy", mode ? ", " : "", mode ? mode : "");
    for (int i = 1; i < X.prompt_len[k]; i++) { int l; const uint8_t *s = mq4_token_bytes(&X, X.prompt[k][i], &l); fwrite(s, 1, l, stdout); }
    printf("|");
    int n = 0; uint64_t t0 = esp_timer_get_time();
    while (n < N_GEN && pos < M.c.max_pos) {
        int tok = sample(lg, M.c.vocab, temp);
        if (tok == 0) break;
        int l; const uint8_t *s = mq4_token_bytes(&X, tok, &l); fwrite(s, 1, l, stdout); fflush(stdout);
        lg = mq4_step(&M, tok, pos++); n++;
        if ((n & 31) == 0) vTaskDelay(1);
    }
    double dt = (esp_timer_get_time() - t0) / 1e6;
    printf("\n[%d tokens in %.1f s: %.1f tok/s; prompt %d tokens, context %d]\n", n, dt, n / dt, (int)X.prompt_len[k], pos);
    return n / dt;
}

static void gen_task(void *arg) {
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(1500));
    printf("\n=== micro-qwen4 generate; free internal %u KB, PSRAM %u KB\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    int32_t h[4];
    if (!part || esp_partition_read(part, 0, h, 16) != ESP_OK || memcmp(h, "MQ4W", 4)) {
        printf("no image in the model partition\n"); vTaskDelete(NULL); return;
    }
    size_t len = h[2];
    uint8_t *img = a_slow(len);
    if (!img) { printf("no %u KB of PSRAM for the image\n", (unsigned)(len / 1024)); vTaskDelete(NULL); return; }
    uint64_t t0 = esp_timer_get_time();
    for (size_t o = 0; o < len; o += 65536) esp_partition_read(part, o, img + o, len - o < 65536 ? len - o : 65536);
    printf("image %.2f MB read from flash in %.1f s\n", len / 1e6, (esp_timer_get_time() - t0) / 1e6);
    int rc = mq4_image_load(&M, img, len, &X, a_small);
    if (rc) { printf("image load failed: %d\n", rc); vTaskDelete(NULL); return; }
    size_t hot = 0; int hot_layers = 0;
    for (int l = 0; M.c.shared_inter && l < M.c.layers; l++) {          // shared experts into SRAM, first layers
        MQ4Mat *ms[2] = {&M.L[l].sh_gu, &M.L[l].sh_down};
        size_t need = 0;
        for (int i = 0; i < 2; i++) need += (size_t)ms[i]->out * ms[i]->in / 2 + (size_t)ms[i]->out * 4;
        if (hot + need > HOT_KB * 1024) break;
        for (int i = 0; i < 2; i++) {
            size_t nq = (size_t)ms[i]->out * ms[i]->in / 2, ns = (size_t)ms[i]->out * 4;
            uint8_t *q = a_fast(nq); float *s = a_fast(ns);
            if (!q || !s) break;
            memcpy(q, ms[i]->q4, nq); memcpy(s, ms[i]->s, ns); ms[i]->q4 = q; ms[i]->s = s;
        }
        hot += need; hot_layers++;
    }
    mq4_alloc_fast = a_fast; mq4_alloc_slow = a_slow;
    mq4_par = par_esp;                                   // the other core's scratch is allocated by mq4_init
    if (mq4_init(&M, MQ4_STATE_Q16)) { printf("init failed\n"); vTaskDelete(NULL); return; }
    printf("model: vocab %d, %d x %d, %d experts of %d (%d active) + shared %d; shared experts in SRAM: %d layers, %u KB;"
           " state %u KB SRAM, %u KB PSRAM; free internal %u KB, PSRAM %u KB\n",
           M.c.vocab, M.c.layers, M.c.dim, M.c.n_exp, M.c.exp_inter, M.c.top_k, M.c.shared_inter, hot_layers,
           (unsigned)(hot / 1024), (unsigned)(M.state_internal / 1024), (unsigned)(M.state_external / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    const void *ng_map = NULL;
    if (M.c.ng_n) {
        NG = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x41, "ngram");
        size_t rows = 0;
        for (int o = 0; o < M.c.ng_n; o++) rows += (size_t)M.c.ng_rows[o] * M.c.ng_heads;
        esp_partition_mmap_handle_t mh;
        if (!NG || esp_partition_mmap(NG, 0, rows * M.c.ng_dim, ESP_PARTITION_MMAP_DATA, &ng_map, &mh) != ESP_OK) {
            printf("no n-gram table in the ngram partition\n"); vTaskDelete(NULL); return;
        }
        M.ng_tab_q = ng_map;
        printf("n-gram layer: orders %d (+%d), %d heads, rows of %d, table %.2f MB mapped from flash%s%s\n",
               M.c.ng_order[0], M.c.ng_n > 1 ? M.c.ng_order[1] : 0, M.c.ng_heads, M.c.ng_dim, rows * M.c.ng_dim / 1e6,
               M.c.ng_sqrt ? ", sqrt gate" : "", M.c.ng_conv ? ", conv" : "");
    }
    {
        int nr = 0; for (int l = 0; l < M.c.layers; l++) nr += M.c.reader[l];
        printf("layers: ");
        for (int l = 0; l < M.c.layers; l++) printf("%c%s", M.c.full[l] ? 'A' : 'G', M.c.reader[l] ? "*" : "");
        if (M.c.loops > 1)
            printf("; loops %d, %s%s, memory from %s\n", M.c.loops, M.c.loop_mode ? "residual (passes per token)" : "MoLT-KV (one pass per token)",
                   nr ? ", * reads memory" : "", M.c.loop_exit >= 0 ? "a middle layer" : "the final output");
        else printf("; no loops\n");
    }
    int agree = 0;
    for (int p = 0; p < X.n_ref; p++) agree += argmax(mq4_step(&M, X.ref[p], p), M.c.vocab) == X.ref_argmax[p];
    printf("reference: argmax agrees with MLX %d/%d\n", agree, X.n_ref);
    // ADR-027 grid: P0 one core, P1 layer matrices, P2 + output layer, P3 + GDN heads, P4 + attention heads, P0 again.
    static const int masks[] = {0, MQ4_PAR_MAT, MQ4_PAR_MAT | MQ4_PAR_HEAD, MQ4_PAR_MAT | MQ4_PAR_HEAD | MQ4_PAR_GDN,
                                MQ4_PAR_MAT | MQ4_PAR_HEAD | MQ4_PAR_GDN | MQ4_PAR_ATTN, 0};
    static const char *names[] = {"P0 one core", "P1 layer matrices", "P2 + output layer", "P3 + GDN heads",
                                  "P4 + attention heads", "P0 one core again"};
    int ids0[24];
    for (int v = 0; v < 6; v++) {
      mq4_par_mask = masks[v];
      for (int prof = 0; prof < 2; prof++) {             // speed, then the same run with the profile
        int pos = 0, ids[24]; const float *lg = NULL;
        for (int i = 0; i < X.prompt_len[0]; i++) lg = mq4_step(&M, X.prompt[0][i], pos++);
        memset(mq4_prof_us, 0, sizeof mq4_prof_us); mq4_now_us = prof ? now_us : NULL;
        uint64_t t0 = esp_timer_get_time();
        for (int n = 0; n < SPEED_N; n++) {
            int t = argmax(lg, M.c.vocab); if (n < 24) ids[n] = t;
            lg = mq4_step(&M, t, pos++);
            if ((n & 31) == 31) vTaskDelay(1);
        }
        double dt = (esp_timer_get_time() - t0) / 1e6;
        mq4_now_us = NULL;
        if (!prof) {
            if (v == 0) memcpy(ids0, ids, sizeof ids);
            printf("speed %s (mask %d): %d tokens after prompt 0 in %.2f s: %.1f tok/s; ids %s; first ids:", names[v],
                   masks[v], SPEED_N, dt, SPEED_N / dt, memcmp(ids, ids0, sizeof ids) ? "DIFFER from P0" : "same as P0");
            for (int i = 0; i < 24; i++) printf(" %d", ids[i]);
            printf("\n");
        } else {
            static const char *nm[MQ4P_N] = {"matrices", "GDN", "attention", "output", "other", "n-gram", "loop memory"};
            printf("  profile, us per token:");
            for (int i = 0; i < MQ4P_N; i++) printf(" %s %.0f", nm[i], (double)mq4_prof_us[i] / SPEED_N);
            printf("\n");
        }
      }
    }
    mq4_par_mask = masks[4];
    printf("stories with %s\n", names[4]);
    for (int k = 0; k < X.n_prompts; k++) story(k, 0, NULL);
    story(0, 0.8f, NULL);
    printf("=== generate done\n");
    vTaskDelete(NULL);
}

void app_main(void) {
    xTaskCreatePinnedToCore(worker, "core0 worker", 6144, NULL, 5, &worker_h, 0);
    xTaskCreatePinnedToCore(gen_task, "generate", 8192, NULL, 5, NULL, 1);
}
