// micro-qwen4 on the ESP32-S3 (N16R8) with Wi-Fi on, as the demo runs: the board image from the "model" partition
// (as experiments/board-bench/generate), then Wi-Fi (station mode from .env, or its own network), mDNS and an HTTP
// server on core 0; the model on core 1. SRAM order as in the demo: decode state first, then Wi-Fi, then shared
// experts into what is left (keeping RESERVE_KB for the server at run time).
// Prints the memory after each step, then two speed runs of the same work (prompt 0, SPEED_N greedy steps):
//   1. Wi-Fi joined and idle (the console only), with the profile per part;
//   2. the page streaming: GET /api/generate sends the tokens as Server-Sent Events, one batch every SEND_MS (ADR-005).
// The first ids of both runs must equal host_check image.bin img (the same greedy tokens). Second core (ADR-027):
// every run goes once on one core and once split over both (all of mq4_par_mask); one request streams both.
#include <stdio.h>
#include <string.h>
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_netif.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/message_buffer.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "lwip/sockets.h"
#include "mdns.h"
#include "nvs_flash.h"
#include "mq4.h"
#include "mq4_image.h"

#define HOT_KB 100       // shared experts in SRAM at most (as the generate firmware)
#define RESERVE_KB 40    // SRAM left free for the server, sockets and Wi-Fi buffers at run time
#define SPEED_N 256
#define SEND_MS 50

static MQ4Model M;
static MQ4Extras X;
static uint64_t now_us(void) { return esp_timer_get_time(); }
static void *a_fast(size_t n) { return heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); }
static void *a_slow(size_t n) { return heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_SPIRAM); }
static void *a_small(size_t n) { void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); return p ? p : a_slow(n); }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

static unsigned free_kb(void) { return (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024); }
static void heap_report(const char *when) {
    printf("[memory %s] internal free %u KB (largest block %u KB), PSRAM %u KB\n", when, free_kb(),
           (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

// ---------------------------------------------------------------- second core (ADR-027)
// The worker on core 0, below the web server's priority: Wi-Fi, lwIP and the server preempt it whenever they have
// work, and the model's core waits for its half meanwhile (that cost is what this bench measures). It spins while
// work keeps coming and sleeps after ~2 ms without any.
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
#define PAR_ALL (MQ4_PAR_MAT | MQ4_PAR_HEAD | MQ4_PAR_GDN | MQ4_PAR_ATTN)

// ---------------------------------------------------------------- speed run (core 1)
static MessageBufferHandle_t tok_mb;          // token bytes, core 1 -> the HTTP task on core 0
static SemaphoreHandle_t web_go;              // the page asked for the streamed run
static volatile int gen_done;
static volatile double gen_tps;

static double speed_run(int prof, int stream, const char *what) {
    int pos = 0, ids[24]; const float *lg = NULL;
    for (int i = 0; i < X.prompt_len[0]; i++) lg = mq4_step(&M, X.prompt[0][i], pos++);
    memset(mq4_prof_us, 0, sizeof mq4_prof_us); mq4_now_us = prof ? now_us : NULL;
    uint64_t t0 = esp_timer_get_time();
    for (int n = 0; n < SPEED_N; n++) {
        int t = argmax(lg, M.c.vocab); if (n < 24) ids[n] = t;
        if (stream) { int l; const uint8_t *s = mq4_token_bytes(&X, t, &l); xMessageBufferSend(tok_mb, s, l, portMAX_DELAY); }
        lg = mq4_step(&M, t, pos++);
        if ((n & 31) == 31) vTaskDelay(1);
    }
    double dt = (esp_timer_get_time() - t0) / 1e6;
    mq4_now_us = NULL;
    if (prof) {
        static const char *nm[MQ4P_N] = {"matrices", "GDN", "attention", "output", "other", "n-gram", "loop memory"};
        printf("profile (%s), us per token:", what);
        for (int i = 0; i < MQ4P_N; i++) printf(" %s %.0f", nm[i], (double)mq4_prof_us[i] / SPEED_N);
        printf("\n");
    } else {
        printf("speed (%s): %d tokens after prompt 0 in %.2f s: %.1f tok/s; first ids:", what, SPEED_N, dt, SPEED_N / dt);
        for (int i = 0; i < 24; i++) printf(" %d", ids[i]);
        printf("\n");
    }
    return SPEED_N / dt;
}

// ---------------------------------------------------------------- HTTP (core 0)
static int sse_send(httpd_req_t *req, const uint8_t *b, int len, int ntok) {
    static char *out; enum { OUTN = 6400 };
    if (!out) out = heap_caps_malloc(OUTN, MALLOC_CAP_SPIRAM);
    int o = snprintf(out, OUTN, "data: [\"");
    for (int i = 0; i < len && o < (int)OUTN - 24; i++) {
        unsigned char ch = b[i];
        if (ch == '"' || ch == '\\') { out[o++] = '\\'; out[o++] = ch; }
        else if (ch == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (ch < 0x20) o += snprintf(out + o, OUTN - o, "\\u%04x", ch);
        else out[o++] = ch;
    }
    o += snprintf(out + o, OUTN - o, "\",%d]\n\n", ntok);
    return httpd_resp_send_chunk(req, out, o) == ESP_OK;
}

// One test client: the handler itself waits for the run (the server has nothing else to serve here).
static esp_err_t h_generate(httpd_req_t *req) {
    httpd_resp_set_type(req, "text/event-stream");
    httpd_resp_set_hdr(req, "Cache-Control", "no-cache");
    int one = 1;
    setsockopt(httpd_req_to_sockfd(req), IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    xMessageBufferReset(tok_mb);
    gen_done = 0;
    xSemaphoreGive(web_go);
    static uint8_t *acc; enum { ACCN = 2048 };
    if (!acc) acc = heap_caps_malloc(ACCN, MALLOC_CAP_SPIRAM);
    uint8_t tokb[64]; int acc_len = 0, acc_tok = 0, alive = 1, events = 0;
    int64_t last = esp_timer_get_time();
    for (;;) {
        size_t got = xMessageBufferReceive(tok_mb, tokb, sizeof tokb, pdMS_TO_TICKS(SEND_MS));
        if (got && acc_len + (int)got <= ACCN) { memcpy(acc + acc_len, tokb, got); acc_len += got; acc_tok++; }
        int finished = gen_done && xMessageBufferIsEmpty(tok_mb);
        int64_t now = esp_timer_get_time();
        if (acc_tok && (finished || now - last >= SEND_MS * 1000)) {
            if (alive && !sse_send(req, acc, acc_len, acc_tok)) alive = 0;
            acc_len = acc_tok = 0; last = now; events++;
        }
        if (finished) break;
    }
    if (alive) {
        char done[96];
        snprintf(done, sizeof done, "event: done\ndata: {\"n\":%d,\"tps\":%.2f,\"events\":%d}\n\n", SPEED_N, gen_tps, events);
        httpd_resp_sendstr_chunk(req, done);
        httpd_resp_send_chunk(req, NULL, 0);
    }
    printf("[web] stream sent in %d events%s\n", events, alive ? "" : " (client left)");
    return ESP_OK;
}

static EventGroupHandle_t net_ev;
#ifdef MQ_STA_SSID
static esp_netif_t *sta_netif;
static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) { esp_netif_create_ip6_linklocal(sta_netif); return; }
    if (base == WIFI_EVENT && (id == WIFI_EVENT_STA_START || id == WIFI_EVENT_STA_DISCONNECTED)) {
        if (id == WIFI_EVENT_STA_DISCONNECTED) printf("Wi-Fi: not connected, retrying\n");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        printf("Wi-Fi: joined -> http://" IPSTR "\n", IP2STR(&e->ip_info.ip));
        xEventGroupSetBits(net_ev, 1);
    }
}
#endif

static void start_web(void) {
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t wcfg = WIFI_INIT_CONFIG_DEFAULT();
#ifdef MQ_STA_SSID
    sta_netif = esp_netif_create_default_wifi_sta();
    ESP_ERROR_CHECK(esp_wifi_init(&wcfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_wifi, NULL));
    wifi_config_t sta = {0};
    strlcpy((char *)sta.sta.ssid, MQ_STA_SSID, sizeof sta.sta.ssid);
    strlcpy((char *)sta.sta.password, MQ_STA_PASS, sizeof sta.sta.password);
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_ps(WIFI_PS_NONE);
    if (mdns_init() == ESP_OK) { mdns_hostname_set("micro-qwen"); mdns_service_add(NULL, "_http", "_tcp", 80, NULL, 0); }
#else
    esp_netif_create_default_wifi_ap();
    ESP_ERROR_CHECK(esp_wifi_init(&wcfg));
    wifi_config_t ap = {.ap = {.ssid = "micro-qwen4", .ssid_len = 11, .password = "microqwen",
                               .channel = 6, .max_connection = 2, .authmode = WIFI_AUTH_WPA2_PSK}};
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
    printf("Wi-Fi: network \"micro-qwen4\" -> http://192.168.4.1\n");
    xEventGroupSetBits(net_ev, 1);
#endif
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 6144; cfg.core_id = 0; cfg.lru_purge_enable = true; cfg.max_open_sockets = 4;
    httpd_handle_t srv = NULL;
    ESP_ERROR_CHECK(httpd_start(&srv, &cfg));
    httpd_uri_t u = {.uri = "/api/generate", .method = HTTP_GET, .handler = h_generate};
    httpd_register_uri_handler(srv, &u);
}

// ---------------------------------------------------------------- the runs (core 1)
static void bench_task(void *arg) {
    (void)arg;
    xEventGroupWaitBits(net_ev, 1, pdFALSE, pdTRUE, pdMS_TO_TICKS(30000));
    vTaskDelay(pdMS_TO_TICKS(2000));                   // let DHCP, mDNS and the first beacons settle
    heap_report("Wi-Fi joined");
    int agree = 0;
    for (int p = 0; p < X.n_ref; p++) agree += argmax(mq4_step(&M, X.ref[p], p), M.c.vocab) == X.ref_argmax[p];
    printf("reference: argmax agrees with MLX %d/%d\n", agree, X.n_ref);
    mq4_par_mask = 0;
    speed_run(0, 0, "Wi-Fi idle, one core");
    speed_run(1, 0, "Wi-Fi idle, one core");
    mq4_par_mask = PAR_ALL;
    speed_run(0, 0, "Wi-Fi idle, two cores");
    speed_run(1, 0, "Wi-Fi idle, two cores");
    printf("ready for the web run: GET /api/generate\n");
    if (xSemaphoreTake(web_go, pdMS_TO_TICKS(120000)) != pdTRUE) { printf("no web client\n=== generate-wifi done\n"); vTaskDelete(NULL); return; }
    mq4_par_mask = 0;                                  // one request streams both runs, one core first
    speed_run(0, 1, "page streaming, batches of 50 ms, one core");
    mq4_par_mask = PAR_ALL;
    gen_tps = speed_run(0, 1, "page streaming, batches of 50 ms, two cores");
    gen_done = 1;
    vTaskDelay(pdMS_TO_TICKS(500));
    heap_report("after the web run");
    printf("=== generate-wifi done\n");
    vTaskDelete(NULL);
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(1500));
    printf("\n=== micro-qwen4 generate with Wi-Fi\n");
    heap_report("start");
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    int32_t h[4];
    if (!part || esp_partition_read(part, 0, h, 16) != ESP_OK || memcmp(h, "MQ4W", 4)) { printf("no image in the model partition\n"); return; }
    size_t len = h[2];
    uint8_t *img = a_slow(len);
    if (!img) { printf("no %u KB of PSRAM for the image\n", (unsigned)(len / 1024)); return; }
    for (size_t o = 0; o < len; o += 65536) esp_partition_read(part, o, img + o, len - o < 65536 ? len - o : 65536);
    if (mq4_image_load(&M, img, len, &X, a_small)) { printf("image load failed\n"); return; }
    mq4_alloc_fast = a_fast; mq4_alloc_slow = a_slow;
    mq4_par = par_esp;                                   // the other core's scratch is allocated by mq4_init
    if (mq4_init(&M, MQ4_STATE_Q16)) { printf("init failed\n"); return; }
    printf("model: %d x %d, loops %d, layers ", M.c.layers, M.c.dim, M.c.loops);
    for (int l = 0; l < M.c.layers; l++) printf("%c", M.c.full[l] == 2 ? 'C' : M.c.full[l] ? 'A' : 'G');
    printf("; state %u KB SRAM, %u KB PSRAM\n", (unsigned)(M.state_internal / 1024), (unsigned)(M.state_external / 1024));
    heap_report("after the model");
    net_ev = xEventGroupCreate();
    web_go = xSemaphoreCreateBinary();
    tok_mb = xMessageBufferCreate(4096);
    start_web();
    heap_report("after Wi-Fi and the server");
    // shared experts into what is left, first layers first, keeping RESERVE_KB free
    size_t hot = 0; int hot_layers = 0;
    for (int l = 0; M.c.shared_inter && l < M.c.layers; l++) {
        MQ4Mat *ms[2] = {&M.L[l].sh_gu, &M.L[l].sh_down};
        size_t need = 0;
        for (int i = 0; i < 2; i++) need += (size_t)ms[i]->out * ms[i]->in / 2 + (size_t)ms[i]->out * 4;
        if (hot + need > HOT_KB * 1024 || free_kb() * 1024 < need + RESERVE_KB * 1024) break;
        for (int i = 0; i < 2; i++) {
            size_t nq = (size_t)ms[i]->out * ms[i]->in / 2, ns = (size_t)ms[i]->out * 4;
            uint8_t *q = a_fast(nq); float *s = a_fast(ns);
            if (!q || !s) break;
            memcpy(q, ms[i]->q4, nq); memcpy(s, ms[i]->s, ns); ms[i]->q4 = q; ms[i]->s = s;
        }
        hot += need; hot_layers++;
    }
    printf("shared experts in SRAM: %d layers, %u KB (budget %d KB, reserve %d KB)\n", hot_layers, (unsigned)(hot / 1024), HOT_KB, RESERVE_KB);
    heap_report("after the shared experts");
    printf("the model runs on core 1 (with a worker on core 0 for the two-core runs); Wi-Fi, mDNS and the web server on core 0\n");
    xTaskCreatePinnedToCore(worker, "core0 worker", 6144, NULL, 2, &worker_h, 0);
    xTaskCreatePinnedToCore(bench_task, "bench", 8192, NULL, configMAX_PRIORITIES - 3, NULL, 1);
}
