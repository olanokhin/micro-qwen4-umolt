// micro-qwen4 memory benchmark for the ESP32-S3 (N16R8): how fast the model can read weights from internal SRAM,
// PSRAM (octal, 80 MHz) and flash (QIO, 80 MHz, memory-mapped through the same 64 KB data cache).
//   1. sequential read with 32-bit loads and with 128-bit PIE loads (MB/s);
//   2. the board's real W4R row kernel (mq_dot_u4row, PIE) over a matrix that lives in each memory (MB/s of weights);
//   3. random rows (64 and 16 bytes, like n-gram table rows or a cold expert), microseconds per row.
// Big regions (2 MB) are far larger than the cache, so each pass really goes to the memory.
#include <stdio.h>
#include <string.h>
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "microqwen.h"
#include "freertos/semphr.h"

static volatile uint32_t sink;
static int8_t xq_core[2][640] __attribute__((aligned(16)));

// Two cores: each core runs the W4R kernel over its own rows (job), started together; time until both finish.
typedef struct { const uint8_t *p; size_t n; int in; double mbs; } Job;
static Job jobs[2];
static SemaphoreHandle_t go[2], done;
static void worker(void *arg) {
    int c = (int)(intptr_t)arg;
    for (;;) {
        xSemaphoreTake(go[c], portMAX_DELAY);
        Job *j = &jobs[c];
        int G = j->in / 32, row = G * 16, rows = j->n / row;
        int64_t t0 = esp_timer_get_time(); int32_t s = 0;
        for (int o = 0; o < rows; o++) s += mq_dot_u4row(j->p + (size_t)o * row, xq_core[c], G);
        sink = s;
        j->mbs = (double)rows * row / (esp_timer_get_time() - t0);
        xSemaphoreGive(done);
    }
}


static double seq32(const uint8_t *p, size_t n, int reps) {
    int64_t t0 = esp_timer_get_time();
    uint32_t s = 0;
    for (int r = 0; r < reps; r++) {
        const uint32_t *w = (const uint32_t *)p;
        for (size_t i = 0; i < n / 4; i += 8)
            s += w[i] + w[i + 1] + w[i + 2] + w[i + 3] + w[i + 4] + w[i + 5] + w[i + 6] + w[i + 7];
    }
    sink = s;
    return (double)n * reps / (esp_timer_get_time() - t0);   // bytes per microsecond = MB/s
}

static double seq128(const uint8_t *p, size_t n, int reps) {
    int64_t t0 = esp_timer_get_time();
    for (int r = 0; r < reps; r++) {
        const uint8_t *q = p;
        for (size_t i = 0; i < n; i += 64)
            __asm__ volatile("ee.vld.128.ip q0, %0, 16\n\tee.vld.128.ip q1, %0, 16\n\t"
                             "ee.vld.128.ip q2, %0, 16\n\tee.vld.128.ip q3, %0, 16" : "+r"(q) :: "memory");
    }
    return (double)n * reps / (esp_timer_get_time() - t0);
}

static int8_t xq[640] __attribute__((aligned(16)));

static double w4r(const uint8_t *p, size_t n, int in, int reps) {    // rows of in/2 bytes, groups of 32 inputs
    int G = in / 32, row = G * 16, rows = n / row;
    int64_t t0 = esp_timer_get_time();
    int32_t s = 0;
    for (int r = 0; r < reps; r++)
        for (int o = 0; o < rows; o++) s += mq_dot_u4row(p + (size_t)o * row, xq, G);
    sink = s;
    return (double)rows * row * reps / (esp_timer_get_time() - t0);
}

static uint32_t rng = 12345;
static double rand_rows(const uint8_t *p, size_t n, int bytes, int count) {
    int64_t t0 = esp_timer_get_time();
    uint32_t s = 0;
    for (int i = 0; i < count; i++) {
        rng = rng * 1664525u + 1013904223u;
        const uint32_t *w = (const uint32_t *)(p + ((size_t)(rng >> 8) % (n / 64)) * 64);
        for (int j = 0; j < bytes / 4; j++) s += w[j];
    }
    sink = s;
    return (double)(esp_timer_get_time() - t0) / count;     // microseconds per row
}

static void run(const char *name, const uint8_t *p, size_t n, int reps) {
    printf("%-6s %5u KB | seq32 %6.1f MB/s | seq128 %6.1f MB/s | W4R in=192 %6.1f MB/s | W4R in=576 %6.1f MB/s",
           name, (unsigned)(n / 1024), seq32(p, n, reps), seq128(p, n, reps), w4r(p, n, 192, reps), w4r(p, n, 576, reps));
    printf(" | random 64 B %5.2f us, 16 B %5.2f us\n", rand_rows(p, n, 64, 20000), rand_rows(p, n, 16, 20000));
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(1500));
    for (int i = 0; i < 640; i++) xq[i] = (int8_t)(i * 37 % 255 - 127);
    printf("\n=== membench start; free internal %u KB, PSRAM %u KB\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    const size_t SRAM_N = 144 * 1024, BIG = 2 * 1024 * 1024;     // 144 KB = whole rows for in=192 and in=576
    uint8_t *sram = heap_caps_aligned_alloc(16, SRAM_N, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint8_t *psram = heap_caps_aligned_alloc(16, BIG, MALLOC_CAP_SPIRAM);
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    const void *flash = NULL; esp_partition_mmap_handle_t h;
    if (!sram || !psram || !part || esp_partition_mmap(part, 0, BIG, ESP_PARTITION_MMAP_DATA, &flash, &h) != ESP_OK) {
        printf("alloc/mmap failed: sram %p psram %p part %p\n", sram, psram, part); return;
    }
    memcpy(psram, flash, BIG);                                   // same bytes in every memory (real model weights)
    memcpy(sram, flash, SRAM_N);
    for (int pass = 0; pass < 1; pass++) {
        printf("--- pass %d\n", pass + 1);
        run("SRAM", sram, SRAM_N, 14);
        run("PSRAM", psram, BIG, 1);
        run("flash", (const uint8_t *)flash, BIG, 1);
    }
    // --- two cores
    for (int c = 0; c < 2; c++) { go[c] = xSemaphoreCreateBinary(); memcpy(xq_core[c], xq, 640); }
    done = xSemaphoreCreateCounting(2, 0);
    xTaskCreatePinnedToCore(worker, "w0", 4096, (void *)0, 5, NULL, 0);
    xTaskCreatePinnedToCore(worker, "w1", 4096, (void *)1, 5, NULL, 1);
    const size_t SRAM2_N = 96 * 1024;
    uint8_t *sram2 = heap_caps_aligned_alloc(16, SRAM2_N, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (sram2) memcpy(sram2, flash, SRAM2_N); else printf("sram2 alloc failed\n");
    struct { const char *name; const uint8_t *p0; size_t n0; const uint8_t *p1; size_t n1; } cases[] = {
        {"PSRAM alone, core 1        ", NULL, 0, psram, BIG},
        {"PSRAM split over 2 cores    ", psram, BIG / 2, psram + BIG / 2, BIG / 2},
        {"SRAM alone, core 1          ", NULL, 0, sram, SRAM_N},
        {"SRAM split over 2 cores     ", sram, SRAM_N / 2, sram + SRAM_N / 2, SRAM_N / 2},
        {"core0 SRAM + core1 PSRAM    ", sram2, SRAM2_N, psram, BIG},
        {"flash alone, core 1         ", NULL, 0, (const uint8_t *)flash, BIG},
        {"core0 PSRAM + core1 flash   ", psram, BIG, (const uint8_t *)flash, BIG},
    };
    for (int pass = 0; pass < 2; pass++)
    for (int k = 0; k < 7; k++) {
        if (!cases[k].p0 && !cases[k].p1) continue;
        int nj = 0;
        for (int c = 0; c < 2; c++) {
            const uint8_t *pp = c ? cases[k].p1 : cases[k].p0; size_t nn = c ? cases[k].n1 : cases[k].n0;
            jobs[c] = (Job){pp, nn, 576, 0};
            if (pp) nj++;
        }
        int64_t t0 = esp_timer_get_time();
        for (int c = 1; c >= 0; c--) if (c ? cases[k].p1 : cases[k].p0) xSemaphoreGive(go[c]);   // core 1 first: the core-0 worker preempts app_main
        for (int i = 0; i < nj; i++) xSemaphoreTake(done, portMAX_DELAY);
        double total = (double)(cases[k].n0 + cases[k].n1) / (esp_timer_get_time() - t0);
        printf("2core %s | core0 %6.1f MB/s | core1 %6.1f MB/s | together %6.1f MB/s\n",
               cases[k].name, jobs[0].mbs, jobs[1].mbs, total);
    }
    printf("PIE fallbacks: %u\n=== membench done\n", (unsigned)mq_pie_fallbacks);
}
