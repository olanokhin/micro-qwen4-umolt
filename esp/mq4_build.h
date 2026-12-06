#pragma once
#include "mq4.h"

// Layout with the micro-qwen4 defaults (vocab 4128, one GDN key head, value heads dim/64, 4 query heads, 1 KV head,
// head 64, rotary 16, MLP 3·dim, context 512); full_layers lists the full attention layers.
void mq4_layout(MQ4Config *c, int dim, int layers, const int *full_layers, int n_full);
// Random W4R weights and f32 vectors for m->c, allocated with alloc_w; returns the bytes allocated (0: out of memory).
size_t mq4_build_random(MQ4Model *m, void *(*alloc_w)(size_t), uint32_t seed);
// W4R copy of an f32 matrix (host): symmetric, one scale per row, q in [-8, 7].
MQ4Mat mq4_quant_w4r(const MQ4Mat *F);
// W8 copy of an f32 matrix (host, the studio format): symmetric, one scale per row (max|row| / 127), q in [-127, 127].
MQ4Mat mq4_quant_w8(const MQ4Mat *F);
// The board n-gram table (host): int8 rows from m->ng_tab_f, one scale per table (order and head) and column.
void mq4_quant_ngram(MQ4Model *m);
// Bytes of weights read per token (all matrices, the output layer once, MoE: top_k experts and the router;
// the embedding row is not counted).
size_t mq4_weight_bytes(const MQ4Model *m);
