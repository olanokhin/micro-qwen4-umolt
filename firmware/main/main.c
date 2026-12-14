// micro-qwen4-UMoLT on the ESP32-S3 (N16R8): the web demo.
// The board starts its own Wi-Fi network "micro-qwen4" and serves a page at http://192.168.4.1: up to three words and
// four switches (dialogue, bad ending, moral, twist) make an order, and the story is written on the chip and streams
// to the browser in small batches (Server-Sent Events). The USB console works too: a line in, a story out.
//
// The model is the board image in the "model" flash partition (scripts/pack_mq4w.py), copied to PSRAM and used in place.
// A story is made exactly as in the TensorLupa studio (its engine/viz4.c): the order as service tokens, then every
// answer step masks the ids without text, pushes the requested words (logit bias), finishes a started word letter by
// letter (the spelling automaton), cuts the tail with top-k and min-p 0.02 and samples at temperature 0.6.
//
// Cores (ADR-027): the model runs on core 1 and hands half of every matrix and of the GDN and attention heads to a
// worker on core 0; Wi-Fi, the web server and the console run on core 0 too. A message buffer of token bytes sits
// between the model and the server, so generation never waits for the network.
//
// Optional home Wi-Fi: firmware/.env (see main/CMakeLists.txt) compiles the network name and password into the image;
// such a build must never be published.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_cpu.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_netif.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/message_buffer.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "nvs_flash.h"
#ifdef MQ_STA_SSID
#include "mdns.h"
#endif
#include "microqwen.h"
#include "mq4.h"
#include "mq4_image.h"

#define AP_SSID "micro-qwen4"
#define AP_PASS "microqwen"
#define HOT_KB 100       // shared experts copied to internal SRAM at most
#define RESERVE_KB 40    // internal SRAM left free for the server, sockets and Wi-Fi buffers at run time
#define SEND_MS 50       // tokens go to the page in batches, one event every 50 ms (ADR-005)
#define MAX_NEW 320      // as the studio and the evals of micro-qwen4

// sampling and the word push as the studio's defaults for micro-qwen4 (tensorlupa web/core.js DEF4)
#define TEMP 0.6f
#define TOP_K 40
#define WB_BASE 2.0f
#define WB_TAU 100.0f
#define WB_START 0.5f
#define FSM_LOCK 2
#define FSM_BONUS 4.0f

// service tokens of micro-qwen4 (scripts/prepare_instruct.py: 4097 + index)
enum { T_USER = 4097, T_ASSISTANT, T_SUMMARIZE, T_WORDS, T_FEATURES, T_PLOT, T_SENTENCE, T_DIALOGUE, T_BAD_ENDING,
       T_MORAL, T_TWIST };
enum { F_DIALOGUE = 1, F_BAD_ENDING = 2, F_MORAL = 4, F_TWIST = 8 };

extern const char index_html_start[] asm("_binary_index_html_start");
extern const char index_html_end[] asm("_binary_index_html_end");

static MQ4Model M;
static MQ4Extras X;
static MQModel T;                      // the tokenizer side, as microqwen.c's text code reads it
static SemaphoreHandle_t model_lock;   // one story at a time
static size_t image_bytes;

static void *a_fast(size_t n) { return heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); }
static void *a_slow(size_t n) { return heap_caps_aligned_alloc(16, (n + 15) & ~15u, MALLOC_CAP_SPIRAM); }
static void *a_small(size_t n) { void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); return p ? p : a_slow(n); }
static unsigned free_kb(void) { return (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024); }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

static void heap_report(const char *when) {
    printf("[memory %s] internal free %u KB (largest block %u KB), PSRAM %u KB\n", when, free_kb(),
           (unsigned)(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) / 1024),
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

// ---------------------------------------------------------------- second core (ADR-027)
// The worker on core 0, below the web server's priority: Wi-Fi, lwIP and the server preempt it whenever they have
// work. It spins while work keeps coming and sleeps after ~2 ms without any.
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

// ---------------------------------------------------------------- the order and the story
typedef int (*TokenCb)(const uint8_t *bytes, int len);   // return 0 to stop
typedef struct { int n; double seconds, tps; int words_used, words_total; uint32_t seed; } GenStats;

// tokens of a user text: "<|" is broken up, so a typed "<|endoftext|>" stays text (as the studio's encode_user)
static int encode_user(const char *s, int *out, int max_out) {
    enum { BUFN = 700 };
    static char *buf;
    if (!buf) buf = a_slow(BUFN);             // PSRAM: internal SRAM is short once Wi-Fi runs
    int n = 0;
    for (; *s && n < BUFN - 2; s++) {
        buf[n++] = *s;
        if (s[0] == '<' && s[1] == '|') buf[n++] = ' ';
    }
    buf[n] = 0;
    return n ? mq_encode(&T, buf, out, max_out) : 0;
}

// the order as the model learned it: <|endoftext|> USER WORDS " w1 w2 w3" FEATURES DIALOGUE ... ASSISTANT
static int order_ids(const char *words, int features, int *ids) {
    int n = 0;
    ids[n++] = 0; ids[n++] = T_USER;
    char wbuf[96]; int wl = 0;
    for (const char *p = words; p && *p && wl < (int)sizeof wbuf - 2;) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        wbuf[wl++] = ' ';
        while (*p && *p != ' ' && *p != ',' && wl < (int)sizeof wbuf - 1) wbuf[wl++] = *p++;
    }
    wbuf[wl] = 0;
    if (wl) { ids[n++] = T_WORDS; n += encode_user(wbuf, ids + n, 60); }
    if (features & 15) {
        static const int ft[4] = {T_DIALOGUE, T_BAD_ENDING, T_MORAL, T_TWIST};
        ids[n++] = T_FEATURES;
        for (int i = 0; i < 4; i++) if (features >> i & 1) ids[n++] = ft[i];
    }
    ids[n++] = T_ASSISTANT;
    return n;
}

// order != 0: an order from words and features; otherwise prompt is the start of a story to continue
static GenStats generate(int order, const char *words, int features, const char *prompt, int steps, float temp,
                         int topk, uint32_t seed, TokenCb cb) {
    GenStats st = {0};
    st.seed = seed;
    static MQWordBias *wb; static MQWordFSM *fsm; static char *text; static int *gen, *ids;
    enum { TEXTN = 4096, GENN = 512 };
    if (!fsm) {                                  // all in PSRAM: internal SRAM is short once Wi-Fi runs
        wb = a_slow(sizeof *wb); fsm = a_slow(sizeof *fsm); text = a_slow(TEXTN);
        gen = a_slow(GENN * sizeof(int)); ids = a_slow(400 * sizeof(int));
    }
    int n = order ? order_ids(words, features, ids) : 0;
    if (!order) { ids[0] = 0; n = 1 + encode_user(prompt, ids + 1, 300); }
    const char *push = order ? words : "";       // completion: no words are pushed, the model on its own
    mq_wb_init(wb, &T, push, WB_BASE, WB_TAU, WB_START);
    mq_fsm_init(fsm, &T, wb, FSM_LOCK, FSM_BONUS);
    mq4_reset(&M);
    for (int i = 0; i < n - 1; i++) mq4_step(&M, ids[i], i);
    uint64_t rng = seed ? seed : 1;
    int tl = 0, ng = 0, V = M.c.vocab, tok = ids[n - 1], pos = n - 1;
    int64_t t1 = esp_timer_get_time();
    while (st.n < steps && pos < M.c.max_pos - 1) {
        float *lg = mq4_step(&M, tok, pos++);
        for (int t = 1; t < V; t++) if (!T.tok_len[t]) lg[t] = -1e30f;   // service and reserved ids are not text
        int bt[8]; float bb[8]; int nb = 0, form = -1, forced = -1;
        if (wb->n) forced = mq_fsm_step(fsm, wb, &T, text, tl, gen, ng, bt, bb, &nb, 8, &form);
        if (forced < 0) {
            for (int q = 0; q < nb; q++) lg[bt[q]] += bb[q];
            if (form >= 0) {   // a requested word was just completed: do not continue it with letters
                int nx[16], nn = mq_fsm_next(fsm, form, nx, 16);
                for (int t = 0; t < V; t++) {
                    if (!mq_tok_letter(&T, t)) continue;
                    int ok = 0;
                    for (int i = 0; i < nn; i++) ok |= nx[i] == t;
                    if (!ok) lg[t] = -1e30f;
                }
            }
        }
        tok = forced >= 0 ? forced : mq_sample(&T, temp, topk, &rng);   // spelling a word: the automaton sets the piece
        if (tok == 0) break;                                             // <|endoftext|>: the story is over
        st.n++;
        int bl; const uint8_t *b = mq4_token_bytes(&X, tok, &bl);
        if (ng < GENN) gen[ng++] = tok;
        if (tl + bl < TEXTN - 1) { memcpy(text + tl, b, bl); tl += bl; text[tl] = 0; }
        if (cb && !cb(b, bl)) break;
        if ((st.n & 15) == 0) vTaskDelay(1);
    }
    st.seconds = (esp_timer_get_time() - t1) / 1e6;
    st.tps = st.seconds > 0 ? st.n / st.seconds : 0;
    st.words_total = wb->n;
    st.words_used = mq_wb_used(wb, text, tl);
    return st;
}

// ---------------------------------------------------------------- generation task (core 1)
typedef struct { int order, features, steps, topk, to_console; float temp; uint32_t seed; char words[80]; char prompt[640]; } GenJob;
static QueueHandle_t job_q;               // jobs (core 0 -> core 1)
static MessageBufferHandle_t tok_mb;      // token bytes (core 1 -> core 0): one message = one token
static volatile int gen_cancel, gen_done;
static GenStats gen_last;

static int to_buffer(const uint8_t *b, int len) {
    if (gen_cancel) return 0;
    xMessageBufferSend(tok_mb, b, len, portMAX_DELAY);   // buffer full means a slow client, so wait
    return !gen_cancel;
}
static int to_console(const uint8_t *b, int len) { fwrite(b, 1, len, stdout); fflush(stdout); return 1; }

static void gen_worker(void *arg) {
    (void)arg;
    GenJob *jp = a_slow(sizeof *jp);
    for (;;) {
        xQueueReceive(job_q, jp, portMAX_DELAY);
        gen_cancel = 0;
        // seed 0 means "pick one": a random seed from the chip. A given seed repeats the same story exactly.
        uint32_t seed = jp->seed ? jp->seed : 1 + esp_random() % 99999;
        gen_last = generate(jp->order, jp->words, jp->features, jp->prompt, jp->steps, jp->temp, jp->topk, seed,
                            jp->to_console ? to_console : to_buffer);
        gen_done = 1;
    }
}

// queue a job; called with model_lock held
static void submit(const GenJob *j) {
    xMessageBufferReset(tok_mb);
    gen_done = 0;
    xQueueSend(job_q, j, portMAX_DELAY);
}

// ---------------------------------------------------------------- HTTP (core 0)
static esp_err_t h_index(httpd_req_t *req) {
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, index_html_start, index_html_end - index_html_start);
}

static esp_err_t h_info(httpd_req_t *req) {
    char buf[320];
    const MQ4Config *c = &M.c;
    snprintf(buf, sizeof buf,
             "{\"chip\":\"ESP32-S3\",\"cpu_mhz\":240,\"format\":\"int4 W4R\",\"image_mb\":%.2f,\"vocab\":%d,\"hidden\":%d,"
             "\"layers\":%d,\"experts\":%d,\"top_k\":%d,\"loops\":%d,\"context\":%d,\"free_internal_kb\":%u,\"free_psram_kb\":%u}",
             image_bytes / 1e6, c->vocab, c->dim, c->layers, c->n_exp, c->top_k, c->loops, c->max_pos, free_kb(),
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, buf);
}

static void url_decode(char *s) {
    char *o = s;
    for (; *s; s++, o++) {
        if (*s == '+') *o = ' ';
        else if (*s == '%' && s[1] && s[2]) { char h[3] = {s[1], s[2], 0}; *o = (char)strtol(h, NULL, 16); s += 2; }
        else *o = *s;
    }
    *o = 0;
}

// a piece of text as an SSE event: data: ["<json string>", token count]\n\n
static int sse_send(httpd_req_t *req, const uint8_t *b, int len, int ntok) {
    static char *out; enum { OUTN = 6400 };
    if (!out) out = heap_caps_malloc(OUTN, MALLOC_CAP_SPIRAM);
    int o = snprintf(out, OUTN, "data: [\"");
    for (int i = 0; i < len && o < (int)OUTN - 24; i++) {
        unsigned char ch = b[i];
        if (ch == '"' || ch == '\\') { out[o++] = '\\'; out[o++] = ch; }
        else if (ch == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (ch == '\r') { out[o++] = '\\'; out[o++] = 'r'; }
        else if (ch == '\t') { out[o++] = '\\'; out[o++] = 't'; }
        else if (ch < 0x20) o += snprintf(out + o, OUTN - o, "\\u%04x", ch);
        else out[o++] = ch;
    }
    o += snprintf(out + o, OUTN - o, "\",%d]\n\n", ntok);
    return httpd_resp_send_chunk(req, out, o) == ESP_OK;
}

// ---- a queue like Gradio's: tickets in order, the client gets its position while it waits
#define MAX_WAITING 2
static SemaphoreHandle_t q_mutex;
static uint32_t next_ticket, now_serving;
static int waiting;
typedef struct { httpd_req_t *req; GenJob job; uint32_t ticket; } WebJob;

static void web_job_task(void *arg) {
    WebJob *j = arg;
    httpd_req_t *req = j->req;
    int alive = 1;
    for (;;) {                                    // 1) wait for our turn, reporting the position every half second
        xSemaphoreTake(q_mutex, portMAX_DELAY);
        uint32_t ahead = j->ticket - now_serving;
        xSemaphoreGive(q_mutex);
        if (ahead == 0) break;
        if (alive) {
            char ev[64];
            snprintf(ev, sizeof ev, "event: queue\ndata: {\"pos\":%lu}\n\n", (unsigned long)ahead + 1);
            if (httpd_resp_sendstr_chunk(req, ev) != ESP_OK) alive = 0;   // left the queue: we still skip its turn
        }
        vTaskDelay(pdMS_TO_TICKS(500));
    }
    GenStats st = {0};
    if (alive) {                                  // 2) our turn: the story on core 1, the stream to the browser
        xSemaphoreTake(model_lock, portMAX_DELAY);
        if (j->job.order) printf("[web] ticket %lu: words \"%s\", features %d\n", (unsigned long)j->ticket, j->job.words, j->job.features);
        else printf("[web] ticket %lu: \"%s\"\n", (unsigned long)j->ticket, j->job.prompt);
        submit(&j->job);
        int one = 1;
        setsockopt(httpd_req_to_sockfd(req), IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);   // each batch goes out at once
        uint8_t tokb[64]; static uint8_t *acc; enum { ACCN = 2048 };
        if (!acc) acc = heap_caps_malloc(ACCN, MALLOC_CAP_SPIRAM);
        int acc_len = 0, acc_tok = 0;
        int64_t last = esp_timer_get_time();
        for (;;) {
            size_t got = xMessageBufferReceive(tok_mb, tokb, sizeof tokb, pdMS_TO_TICKS(SEND_MS));
            if (got) {
                if (acc_len + (int)got > ACCN) {
                    if (alive && !sse_send(req, acc, acc_len, acc_tok)) { alive = 0; gen_cancel = 1; }
                    acc_len = acc_tok = 0;
                }
                memcpy(acc + acc_len, tokb, got); acc_len += got; acc_tok++;
            }
            int finished = gen_done && xMessageBufferIsEmpty(tok_mb);
            int64_t now = esp_timer_get_time();
            if (acc_tok && (finished || now - last >= SEND_MS * 1000)) {
                if (alive && !sse_send(req, acc, acc_len, acc_tok)) { alive = 0; gen_cancel = 1; }   // "Stop"
                acc_len = acc_tok = 0; last = now;
            }
            if (finished) break;
        }
        st = gen_last;
        xSemaphoreGive(model_lock);
        printf("[web] %d tokens in %.2f s = %.1f tok/s%s\n", st.n, st.seconds, st.tps, alive ? "" : " (stopped)");
    }
    xSemaphoreTake(q_mutex, portMAX_DELAY);       // 3) pass the turn on and close the request
    now_serving++;
    waiting--;
    xSemaphoreGive(q_mutex);
    if (alive) {
        char done[160];
        snprintf(done, sizeof done, "event: done\ndata: {\"n\":%d,\"s\":%.3f,\"tps\":%.2f,\"wu\":%d,\"wn\":%d,\"seed\":%lu}\n\n",
                 st.n, st.seconds, st.tps, st.words_used, st.words_total, (unsigned long)st.seed);
        httpd_resp_sendstr_chunk(req, done);
        httpd_resp_send_chunk(req, NULL, 0);
    }
    // one connection per story: a kept-alive socket was reused for the next request and reset (micro-qwen3 v1.2.1)
    httpd_handle_t hd = req->handle;
    int fd = httpd_req_to_sockfd(req);
    httpd_req_async_handler_complete(req);
    httpd_sess_trigger_close(hd, fd);
    free(j);
    vTaskDeleteWithCaps(NULL);
}

// GET /api/generate?w=dragon,cookie,school&f=5&t=0.6&k=40&n=320&seed=278   (an order: words w, features f as bits
// 1 dialogue, 2 bad ending, 4 moral, 8 twist) or ?prompt=Once upon a time (a story to continue)
static esp_err_t h_generate(httpd_req_t *req) {
    WebJob *j = heap_caps_calloc(1, sizeof *j, MALLOC_CAP_SPIRAM);
    const size_t QN = 1024;
    char *q = heap_caps_calloc(1, QN, MALLOC_CAP_SPIRAM), v[16];
    GenJob *g = &j->job;
    g->temp = TEMP; g->topk = TOP_K; g->steps = MAX_NEW;
    if (q && httpd_req_get_url_query_str(req, q, QN) == ESP_OK) {
        if (httpd_query_key_value(q, "w", g->words, sizeof g->words) == ESP_OK) url_decode(g->words);
        if (httpd_query_key_value(q, "f", v, sizeof v) == ESP_OK) g->features = atoi(v) & 15;
        if (httpd_query_key_value(q, "prompt", g->prompt, sizeof g->prompt) == ESP_OK) url_decode(g->prompt);
        if (httpd_query_key_value(q, "t", v, sizeof v) == ESP_OK) g->temp = strtof(v, NULL);
        if (httpd_query_key_value(q, "k", v, sizeof v) == ESP_OK) g->topk = atoi(v);
        if (httpd_query_key_value(q, "n", v, sizeof v) == ESP_OK) g->steps = atoi(v);
        if (httpd_query_key_value(q, "seed", v, sizeof v) == ESP_OK) g->seed = (uint32_t)strtoul(v, NULL, 10);   // 0 or absent: random
    }
    free(q);
    g->order = !g->prompt[0];
    if (g->steps < 1) g->steps = 1;
    if (g->steps > MAX_NEW) g->steps = MAX_NEW;
    if (g->topk < 1 || g->topk > 64) g->topk = TOP_K;
    httpd_resp_set_type(req, "text/event-stream");
    httpd_resp_set_hdr(req, "Cache-Control", "no-cache");
    httpd_resp_set_hdr(req, "Connection", "close");
    xSemaphoreTake(q_mutex, portMAX_DELAY);
    int full = waiting >= MAX_WAITING;
    if (!full) { j->ticket = next_ticket++; waiting++; }
    xSemaphoreGive(q_mutex);
    if (full) {
        free(j);
        httpd_resp_sendstr_chunk(req, "event: busy\ndata: {}\n\n");
        return httpd_resp_send_chunk(req, NULL, 0);
    }
    // the rest runs in its own task: the server stays free to serve the page to others while this client waits
    httpd_req_t *copy = NULL;
    httpd_req_async_handler_begin(req, &copy);
    j->req = copy;
    xTaskCreatePinnedToCoreWithCaps(web_job_task, "mq_web", 6144, j, 5, NULL, 0, MALLOC_CAP_SPIRAM);
    return ESP_OK;
}

#ifdef MQ_STA_SSID
// home Wi-Fi (a build with firmware/.env): join, reconnect when dropped, print the address once we have it
static esp_netif_t *sta_netif;
static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data) {
    // an IPv6 link-local address too: without it a Mac waits 5 s for an IPv6 answer to micro-qwen.local
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) { esp_netif_create_ip6_linklocal(sta_netif); return; }
    if (base == WIFI_EVENT && (id == WIFI_EVENT_STA_START || id == WIFI_EVENT_STA_DISCONNECTED)) {
        if (id == WIFI_EVENT_STA_DISCONNECTED) printf("Wi-Fi: not connected to your network, retrying\n");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        printf("\nWi-Fi: joined your network -> open http://" IPSTR " or http://micro-qwen.local\n", IP2STR(&e->ip_info.ip));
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
    if (mdns_init() == ESP_OK) {            // the page by name: http://micro-qwen.local
        mdns_hostname_set("micro-qwen");
        mdns_instance_name_set("micro-qwen4 board");
        mdns_service_add(NULL, "_http", "_tcp", 80, NULL, 0);
    }
#else
    esp_netif_create_default_wifi_ap();
    ESP_ERROR_CHECK(esp_wifi_init(&wcfg));
    wifi_config_t ap = {.ap = {.ssid = AP_SSID, .ssid_len = sizeof(AP_SSID) - 1, .password = AP_PASS,
                               .channel = 6, .max_connection = 2, .authmode = WIFI_AUTH_WPA2_PSK}};
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());
#endif
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 6144; cfg.core_id = 0; cfg.lru_purge_enable = true;
    cfg.max_open_sockets = 4;               // up to 2 people: page, info and a story stream each
    httpd_handle_t srv = NULL;
    ESP_ERROR_CHECK(httpd_start(&srv, &cfg));
    httpd_uri_t u1 = {.uri = "/", .method = HTTP_GET, .handler = h_index};
    httpd_uri_t u2 = {.uri = "/api/info", .method = HTTP_GET, .handler = h_info};
    httpd_uri_t u3 = {.uri = "/api/generate", .method = HTTP_GET, .handler = h_generate};
    httpd_register_uri_handler(srv, &u1);
    httpd_register_uri_handler(srv, &u2);
    httpd_register_uri_handler(srv, &u3);
#ifndef MQ_STA_SSID
    printf("\nWi-Fi: network \"%s\", password \"%s\" -> open http://192.168.4.1\n", AP_SSID, AP_PASS);
#endif
}

// ---------------------------------------------------------------- startup and the console
static int load_model(void) {
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    int32_t h[4];
    if (!part || esp_partition_read(part, 0, h, 16) != ESP_OK || memcmp(h, "MQ4W", 4)) {
        printf("no micro-qwen4 image in the model partition (flash one at 0x210000)\n"); return 1;
    }
    image_bytes = h[2];
    uint8_t *img = a_slow(image_bytes);
    if (!img) { printf("no %u KB of PSRAM for the image\n", (unsigned)(image_bytes / 1024)); return 1; }
    for (size_t o = 0; o < image_bytes; o += 65536) esp_partition_read(part, o, img + o, image_bytes - o < 65536 ? image_bytes - o : 65536);
    int rc = mq4_image_load(&M, img, image_bytes, &X, a_small);
    if (rc) { printf("image load failed: %d\n", rc); return 1; }
    if (!X.n_str || !X.n_merges) { printf("the image has no token texts or no BPE merges: pack it with scripts/pack_mq4w.py\n"); return 1; }
    mq4_alloc_fast = a_fast; mq4_alloc_slow = a_slow;
    mq4_par = par_esp;                       // the other core's scratch is allocated by mq4_init
    if (mq4_init(&M, MQ4_STATE_Q16)) { printf("engine init failed\n"); return 1; }
    int V = M.c.vocab;                       // the tokenizer side for microqwen.c, pointing into the image
    T.vocab = V;
    T.tok_bytes = a_slow(sizeof(uint8_t *) * V); T.tok_len = a_slow(V);
    for (int i = 0; i < V; i++) { int l; T.tok_bytes[i] = mq4_token_bytes(&X, i, &l); T.tok_len[i] = (uint8_t)l; }
    T.n_merges = X.n_merges; T.merges = (uint16_t *)X.merges;
    T.logits = M.logits;
    printf("model: %d layers x %d, %d experts (top %d), loops %d; image %.2f MB; state %u KB SRAM, %u KB PSRAM\n",
           M.c.layers, M.c.dim, M.c.n_exp, M.c.top_k, M.c.loops, image_bytes / 1e6,
           (unsigned)(M.state_internal / 1024), (unsigned)(M.state_external / 1024));
    return 0;
}

static void shared_experts_to_sram(void) {   // first layers first, keeping RESERVE_KB free (as generate-wifi)
    size_t hot = 0; int layers = 0;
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
        hot += need; layers++;
    }
    printf("shared experts in internal SRAM: %d layers, %u KB\n", layers, (unsigned)(hot / 1024));
}

static void run_console(GenJob *g) {
    xSemaphoreTake(model_lock, portMAX_DELAY);
    g->to_console = 1;
    submit(g);
    while (!gen_done) vTaskDelay(pdMS_TO_TICKS(20));
    GenStats st = gen_last;
    xSemaphoreGive(model_lock);
    if (st.words_total) printf("\n[%d tokens, %.1f tok/s, words %d/%d, seed %lu]\n", st.n, st.tps, st.words_used, st.words_total, (unsigned long)st.seed);
    else printf("\n[%d tokens, %.1f tok/s, seed %lu]\n", st.n, st.tps, (unsigned long)st.seed);
}

void app_main(void) {
    usb_serial_jtag_driver_config_t ucfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb_serial_jtag_driver_install(&ucfg);
    usb_serial_jtag_vfs_use_driver();
    setvbuf(stdin, NULL, _IONBF, 0);
    vTaskDelay(pdMS_TO_TICKS(1000));
    printf("\n=== micro-qwen4-UMoLT on ESP32-S3: web demo ===\n");
    heap_report("start");
    if (load_model()) return;
    heap_report("after the model");
    model_lock = xSemaphoreCreateMutex();
    q_mutex = xSemaphoreCreateMutex();
    job_q = xQueueCreateWithCaps(1, sizeof(GenJob), MALLOC_CAP_SPIRAM);
    tok_mb = xMessageBufferCreateWithCaps(4096, MALLOC_CAP_SPIRAM);
    start_web();
    heap_report("after Wi-Fi and the server");
    shared_experts_to_sram();
    heap_report("after the shared experts");
    mq4_par_mask = MQ4_PAR_MAT | MQ4_PAR_HEAD | MQ4_PAR_GDN | MQ4_PAR_ATTN;
    xTaskCreatePinnedToCore(worker, "core0 worker", 6144, NULL, 2, &worker_h, 0);
    xTaskCreatePinnedToCore(gen_worker, "mq_gen", 8192, NULL, configMAX_PRIORITIES - 3, NULL, 1);
    printf("the model runs on core 1 with a helper on core 0; Wi-Fi, the web server and the console on core 0\n");

    xSemaphoreTake(model_lock, portMAX_DELAY);   // the reference: the engine against the exporter's logits
    int agree = 0;
    for (int p = 0; p < X.n_ref; p++) agree += argmax(mq4_step(&M, X.ref[p], p), M.c.vocab) == X.ref_argmax[p];
    xSemaphoreGive(model_lock);
    printf("reference: the next token agrees with the exporter at %d of %d positions\n", agree, X.n_ref);

    GenJob *gp = a_slow(sizeof *gp);
    memset(gp, 0, sizeof *gp);
    gp->order = 1; strcpy(gp->words, "dragon cookie school"); gp->temp = TEMP; gp->topk = TOP_K; gp->steps = 96; gp->seed = 278;
    printf("\n[order] dragon cookie school\n");
    run_console(gp);

    printf("\nConsole: type the start of a story and press Enter, or \"/words cat moon cake\" to order one;\n"
           "add dialogue, bad-ending, moral or twist after the words; \"/seed 278\" fixes the seed of the next story.\n> ");
    fflush(stdout);
    char line[200];
    uint32_t next_seed = 0;
    for (;;) {
        if (!fgets(line, sizeof line, stdin)) { vTaskDelay(pdMS_TO_TICKS(50)); continue; }
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0]) { printf("> "); fflush(stdout); continue; }
        if (!strncmp(line, "/seed ", 6)) {
            next_seed = (uint32_t)strtoul(line + 6, NULL, 10);
            printf("seed %lu for the next story\n> ", (unsigned long)next_seed); fflush(stdout); continue;
        }
        memset(gp, 0, sizeof *gp);
        gp->temp = TEMP; gp->topk = TOP_K; gp->steps = MAX_NEW; gp->seed = next_seed; next_seed = 0;
        if (!strncmp(line, "/words ", 7)) {           // words and feature names, in any order
            static const char *fn[4] = {"dialogue", "bad-ending", "moral", "twist"};
            gp->order = 1;
            int nw = 0;
            for (char *w = strtok(line + 7, " ,"); w; w = strtok(NULL, " ,")) {
                int f = -1;
                for (int i = 0; i < 4; i++) if (!strcmp(w, fn[i])) f = i;
                if (f >= 0) gp->features |= 1 << f;
                else if (nw < 3) { if (nw++) strlcat(gp->words, " ", sizeof gp->words); strlcat(gp->words, w, sizeof gp->words); }
            }
            printf("[order] %s%s%s%s%s\n", gp->words, gp->features & F_DIALOGUE ? " +dialogue" : "",
                   gp->features & F_BAD_ENDING ? " +bad ending" : "", gp->features & F_MORAL ? " +moral" : "",
                   gp->features & F_TWIST ? " +twist" : "");
        } else {
            strlcpy(gp->prompt, line, sizeof gp->prompt);
            printf("%s", line);
        }
        run_console(gp);
        printf("> "); fflush(stdout);
    }
}
