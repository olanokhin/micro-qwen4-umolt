// The board image of a trained micro-qwen4: W4R weights (as the engine reads them) and the tables the board needs to
// print text, in one flat file that the firmware copies from the "model" flash partition into PSRAM and uses in place.
//
// Layout (little endian, every tensor at a 16-byte aligned offset from the start):
//   "MQ4W", int32 version 4 (W4R matrices; version 5: W8 matrices, int8 [out][in], for the browser studio), int32 total bytes, int32 offset of the extras,
//   int32 config [vocab dim layers inter nk nv dk dv conv_k heads kv_heads hd rot max_pos n_exp top_k exp_inter
//   shared_inter norm_topk ng_n ng_order[4] ng_rows[4] ng_heads ng_dim ng_layer ng_pad ng_sqrt ng_conv loops loop_mode loop_exit],
//   f32 [theta eps], int32 full[32] (bits 0-1 layer kind 0 GDN 1 attention 2 decoder, bit 2 memory reader, bit 3 MoDA writer),
//   then the tensors in the order of esp/host_check.c load(): matrices as q4 nibbles then f32 row scales, the router as
//   int8 rows then f32 row scales, vectors f32; then the n-gram layer (scales [tables][dim], key, value, norms, conv); the loop memory (per reader k+v rows and key
//   norm, then mem_norm when loop_exit >= 0);
//   the n-gram table (int8 rows) is not in the image: host_check pack writes it to <out>.ngram, the board reads it
//   from its own flash partition and the firmware sets ng_tab_q or mq4_ng_read;
//   extras (written by scripts/pack_mq4w.py): int32 n, int32 off[n+1], bytes (the text of every token id),
//   int32 prompts, then per prompt int32 len and the ids, then int32 len and the ids of the reference tokens and
//   int32 [len] the MLX argmax after each (from scripts/export_mq4.py); studio images (pack_mq4w.py --studio) then
//   int32 n and n uint16 triples: the BPE merges (left id, right id, merged id) by rank.
#pragma once
#include <stdio.h>
#include "mq4.h"

typedef struct {
    int n_str; const int32_t *str_off; const uint8_t *str;   // token texts
    int n_prompts; const int32_t *prompt_len; const int32_t *prompt[8];
    int n_ref; const int32_t *ref, *ref_argmax;
    int n_merges; const uint16_t *merges;                    // studio images: BPE merges (left, right, merged) by rank
} MQ4Extras;

// Points m's weights into img (len bytes, 16-aligned; it must outlive m); small arrays (experts) with alloc.
// Returns 0, or a negative code: -1 magic, -2 version, -3 too short, -4 no memory.
int mq4_image_load(MQ4Model *m, const uint8_t *img, size_t len, MQ4Extras *x, void *(*alloc)(size_t));
// Host: writes the model part of the image for a W4R model (bits 4 matrices, int8 router); extras offset = end.
int mq4_image_write(const MQ4Model *m, FILE *f);
// The bytes of token t (empty for ids without text).
const uint8_t *mq4_token_bytes(const MQ4Extras *x, int t, int *len);
