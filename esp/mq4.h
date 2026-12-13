// micro-qwen4: one-token decode of the Qwen4-style hybrid (Gated DeltaNet + gated full attention) in plain C,
// for the Mac (checks against MLX) and the ESP32-S3 (speed and memory on the board).
// Weights: W4R (4-bit nibbles, one scale per row; the board format), W8 (int8, one scale per row; the browser studio)
// or f32 (host checks). Activations are quantized
// to int8 at the input of every W4R matrix (the PIE vector unit multiplies int8). Everything else is float32.
// Same math as micro_qwen4/model.py Model.step (GatedDeltaNet.step, Attention.step).
#pragma once
#include <stddef.h>
#include <stdint.h>

#define MQ4_MAXL 32
#define MQ4_MAXE 64

typedef struct {
    int vocab, dim, layers, inter;
    int nk, nv, dk, dv, conv_k;          // GDN: key heads, value heads, head sizes, conv taps
    int heads, kv_heads, hd, rot;        // full attention: query heads, KV heads, head size, rotary dims
    int max_pos;
    int n_exp, top_k, exp_inter;         // MoE in every layer's MLP when n_exp > 0: softmax router, top-k experts
    int shared_inter, norm_topk;         // MoE: shared expert width (0: none, sigmoid-gated), renormalize the picked weights
    float theta, eps;
    int full[MQ4_MAXL];                  // 1: full attention layer, 0: GDN, 2: U-MoLT decoder (cross-only attention)
    // n-gram layer (micro_qwen4/model.py NGram) before layer ng_layer when ng_n > 0: for every order and hash head
    // one row of ng_dim numbers; rows per head of each order (powers of two); ng_pad: context before the story start
    // is <|endoftext|>; ng_sqrt: gate sigmoid(sign sqrt|s|); ng_conv: taps of the dilated conv (0: none)
    int ng_n, ng_order[4], ng_rows[4], ng_heads, ng_dim, ng_layer, ng_pad, ng_sqrt, ng_conv;
    // loops (micro_qwen4/model.py, plan V6) when loops > 1. loop_mode 0, MoLT-KV: one pass per token; the attention
    // layers with reader[l] read memory keys/values of the earlier tokens (written into their KV cache after each
    // token's pass, projected from the final normed output or, with loop_exit >= 0, from the output after loop_exit
    // layers through mem_norm) plus their own key/value at the token. loop_mode 1, residual: `loops` passes per
    // token, pass r > 0 starts from the previous pass's normed output, every pass has its own state.
    // GDN readers keep an f32 memory state (own decay and write strength) read with the layer's query; writer[l]
    // (MoDA): the layer's normed input gives a key/value at the token that the attention readers also see;
    // decoder layers (full 2) take keys/values from the memory source (loop_exit = the encoder's end).
    int loops, loop_mode, loop_exit, reader[MQ4_MAXL], writer[MQ4_MAXL];
} MQ4Config;

// y = W x, W: [out][in]. bits 4 (W4R): q4 [out][in/32][16] nibbles (u = q + 8; low nibbles are inputs 0..15 of a
// group of 32, high nibbles 16..31), s [out] f32. bits 8 (W8, the studio): q8 [out][in] int8 in [-127, 127], s [out].
// bits 32: f [out][in].
typedef struct { const float *f; const uint8_t *q4; const float *s; int out, in, bits; const int8_t *q8; } MQ4Mat;

// F32: float state [nv][dk][dv]. I16: int16 [nv][dk][dv], float math per element (the first version, slow on the
// board). Q16: int16 transposed [nv][dv][dk] with integer math per element and PIE dot products (the board format).
enum { MQ4_STATE_F32 = 0, MQ4_STATE_I16 = 1, MQ4_STATE_Q16 = 2 };

typedef struct {
    // weights. Norm weights are the effective ones: 1 + w for the zero-centered RMSNorms, w for the GDN gated norm.
    const float *in_norm, *post_norm;
    MQ4Mat mix_in, mix_out, gate_up, down;   // GDN mix_in rows: qkv, z, b, a; attention: q+gate (per head), k, v
    const float *conv_w, *A_log, *dt_bias, *gnorm;   // GDN: conv [C][K], [nv], [nv], [dv]
    const float *q_norm, *k_norm;                    // attention: [hd]
    // MoE (arrays of n_exp, allocated with the weights): router rows in int8 with a scale per row (router_f: f32 rows
    // instead, host checks), experts gate+up [2·exp_inter][dim] and down [dim][exp_inter], shared expert and its
    // sigmoid gate [dim], picks per expert (board stats)
    const int8_t *router_q; const float *router_s, *router_f;
    MQ4Mat *e_gu, *e_down;
    MQ4Mat sh_gu, sh_down; const float *sh_gate;
    uint32_t *picks;
    // decode state
    float *conv_hist;                    // GDN: last K-1 pre-conv rows [K-1][C], oldest first
    void *S;                             // GDN: [nv][dk][dv] f32 or int16; Q16: [nv][dv][dk] int16
    float *S_scale; int32_t *S_max;      // int16 state: S = scale * Ŝ per value head; max |Ŝ|
    int8_t *kq, *vT; float *ks, *vs;     // attention: int8 K [pos][kvh][hd], V transposed [kvh][hd][max_pos], scales
    MQ4Mat mem_kv; const float *mem_k_norm;  // loop memory readers: k and v rows [2·kvh·hd][dim], key norm [hd];
                                             // decoder layers: their k and v rows (from the memory source)
    MQ4Mat gmem_in; const float *gmem_A_log, *gmem_dt_bias; float *Sm;   // GDN reader: k v b a rows, memory state f32
    MQ4Mat depth_kv; const float *depth_k_norm;   // MoDA writer: k and v rows [2·kvh·hd][dim], key norm [hd]
} MQ4Layer;

typedef struct {
    MQ4Config c;
    MQ4Mat emb;                          // embeddings; also the output layer (tied)
    const float *final_norm;
    MQ4Layer L[MQ4_MAXL];
    int state_fmt;
    // n-gram layer: the table, rows in the order of the orders, then the hash heads. f32 [rows][dim] (host), or int8
    // [rows][dim] with a scale per table (order and head) and column, ng_scale [tables][dim]: in memory (ng_tab_q) or
    // read with mq4_ng_read (board: straight from flash). Key and value [dim][tables·ng_dim], norms (effective),
    // conv [dim][ng_conv]
    const float *ng_tab_f, *ng_scale; const int8_t *ng_tab_q;
    MQ4Mat ng_key, ng_value;
    const float *ng_hnorm, *ng_knorm, *ng_cnorm, *ng_conv_w;
    int32_t ng_hist[8]; float *ng_chist, *ng_e, *ng_k, *ng_v; int8_t *ng_row;
    // loops: memory norm (loop_exit), memory source buffer [dim]; residual loops: layers of passes 1.. (weights
    // shared with L, own state), [(loops-1)·layers]
    const float *mem_norm; float *zmem; MQ4Layer *loopL;
    // loop passes, MoLT-KV (the studio replays a story pass by pass, as in training, micro_qwen4/model.py
    // forward_loops): loop_pass 0, generation: the memory of a token comes from its own pass; 1, the first loop: no
    // memory, the readers keep the token's own key/value; 2 and on: the memory of token pos comes from loop_prev
    // [pos][dim], the memory sources of the previous loop. Decoder layers read the source of this pass in every case.
    int loop_pass; const float *loop_prev;
    float *depth, *xkv; int n_depth;     // MoDA: k and v of every writer at this token [writers][2·kvh·hd]; scratch
    // work buffers
    float *x, *xn, *y, *hb, *qkv, *att, *logits, *scores, *gdn_out, *kv, *delta, *ey;
    int8_t *xq, *qq, *wq, *xq2;
    int16_t *k16, *q16;                  // Q16 state: k and q of one head in int16
    size_t state_internal, state_external;   // bytes of decode state placed in fast / slow memory (board report)
    // second core (ADR-027): the other core's scratch for its half of the GDN and attention heads (with mq4_par)
    int16_t *k16b, *q16b; float *kvb, *deltab, *scoresb; int8_t *qqb, *wqb;
} MQ4Model;

// Allocator hooks for the decode state (board: internal SRAM first, PSRAM when it runs out). Return 16-aligned.
extern void *(*mq4_alloc_fast)(size_t n);
extern void *(*mq4_alloc_slow)(size_t n);

// Work buffers and decode state for a model whose config and weights are already filled in. 0 on success.
int mq4_init(MQ4Model *m, int state_fmt);
void mq4_reset(MQ4Model *m);             // clear the state (a new story); pos 0 also resets it
float *mq4_step(MQ4Model *m, int token, int pos);
float mq4_exp(float x);                  // the engine's fast exp (board: ~16x faster than expf)

// Profiling: microseconds per part, accumulated over calls (if mq4_now_us is set).
enum { MQ4P_MAT, MQ4P_GDN, MQ4P_ATTN, MQ4P_HEAD, MQ4P_OTHER, MQ4P_NGRAM, MQ4P_LOOP, MQ4P_N };
// n-gram rows from outside memory: copy n bytes at offset off of the int8 table into dst; 0 on success. NULL: ng_tab_q.
extern int (*mq4_ng_read)(size_t off, void *dst, size_t n);
extern uint64_t mq4_prof_us[MQ4P_N];
extern uint64_t (*mq4_now_us)(void);
extern int mq4_pie;                      // board: 1 uses the PIE vector kernels (built with MQ_PIE)
extern int mq4_moe_force0;               // board speed tests: expert 0 is always among the picked
extern int mq4_pie_rows;                 // board: 1 uses the PIE Q16 state update (with mq4_pie)
// Second core (ADR-027): the platform's parallel for. It runs fn(arg, n/2, n, 1) on the other core and
// fn(arg, 0, n/2, 0) on the calling one and returns when both are done. Set before mq4_init (the other core's
// scratch is allocated there). NULL: everything on one core. mq4_par_mask says what is split.
extern void (*mq4_par)(void (*fn)(void *arg, int lo, int hi, int w), void *arg, int n);
enum { MQ4_PAR_MAT = 1, MQ4_PAR_GDN = 2, MQ4_PAR_ATTN = 4, MQ4_PAR_HEAD = 8 };
extern int mq4_par_mask;

// Trace for the browser studio (builds with -DMQ_TRACE only; the board has none of this code): when mq4_trace is set,
// mq4_step copies what happened at this token into it. L layers, d dim, H attention heads, E experts, K top_k.
#ifdef MQ_TRACE
typedef struct {
    float *resid;      // [L+1][d]: residual stream before every layer and after the last
    float *mix_out;    // [L][d]: the mixer's contribution (GDN or attention, after its out projection)
    float *mlp_out;    // [L][d]: the MoE MLP's contribution
    float *attn_p;     // [L][H][max_pos]: attention weights of this token over positions 0..pos (attention layers)
    float *head_out;   // [L][H*hd]: gated head outputs before the out projection (attention layers)
    float *attn_gate;  // [L][H*hd]: each head's output gate, sigmoid (attention layers): head_out = gate · Σ p·v
    float *v_out;      // [L][kvh*hd]: the value this token puts into the cache (attention layers; decoder: from memory)
    float *gdn_beta;   // [L][nv]: write strength of every value head (GDN layers)
    float *gdn_decay;  // [L][nv]: how much of the state it keeps, a = exp(g)
    float *gdn_out;    // [L][nv*dv]: head outputs after the gated norm, before the out projection
    float *gdn_state;  // [L][nv][dk][dv]: the state after this token (F32 state only)
    float *gdn_k;      // [L][nk*dk]: the key written at this token, after the short conv and l2norm (GDN layers)
    float *gdn_v;      // [L][nv*dv]: the value written at this token. With beta and decay they unroll the state:
                       //   S_t = sum_j P_tj (beta_j k_j v_j^T), P_tj = M_t ... M_j+1, M_i = a_i (I - beta_i k_i k_i^T)
    float *router_p;   // [L][E]: router probabilities
    int *pick;         // [L][K]: the experts picked, best first
    float *pick_w;     // [L][K]: their weights in the sum
    float *shared_g;   // [L]: the shared expert's gate
    float *exp_out;    // [L][K+1][d]: what each picked expert (best first) and then the shared one adds, weighted:
                       //   the K+1 rows sum to mlp_out
    float *exp_act;    // [L][K+1][I]: their hidden activations silu(gate)·up (I: the wider of expert and shared)
    float *mem;        // [d]: this token's loop memory (the source the later tokens' decoder layers read)
    float *final_norm; // [d]: input of the output layer
} MQ4Trace;
extern MQ4Trace *mq4_trace;
// Logit lens: final RMSNorm + the output layer on any residual-stream vector (out: vocab numbers).
void mq4_project(MQ4Model *m, const float *x, float *out);
#endif
