#ifndef MALI_TOKENIZER_H
#define MALI_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TOK_INVALID_ID 0xFFFFFFFFu

typedef struct {
    uint32_t offset;
    uint16_t len;
} TokPiece;

typedef struct {
    uint32_t id;
    uint32_t offset;
    uint16_t len;
} TokSpecial;

typedef struct {
    uint64_t key;       /* ((uint64_t)left << 32) | right; UINT64_MAX = empty */
    uint32_t rank;
    uint32_t merged_id;
} TokMergeEntry;

#define TOK_PRETOK_QWEN     0u
#define TOK_PRETOK_MINICPM5 1u

#define TOK_CHAT_QWEN       0u
#define TOK_CHAT_MINICPM5   1u

typedef struct {
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_special;

    uint32_t pretok_mode;     /* TOK_PRETOK_QWEN (0) or TOK_PRETOK_MINICPM5 (1) */
    uint32_t chat_mode;       /* TOK_CHAT_QWEN (0) or TOK_CHAT_MINICPM5 (1) */

    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
    uint32_t im_start_id;
    uint32_t im_end_id;
    uint32_t think_start_id;
    uint32_t think_end_id;

    TokPiece   *pieces;       /* [vocab_size] */
    uint8_t    *vocab_arena;  /* raw bytes for all vocab tokens */
    size_t      vocab_arena_len;

    TokSpecial *specials;     /* [num_special], sorted longest-first */
    uint8_t    *special_arena;
    size_t      special_arena_len;

    uint32_t    byte_to_id[256];

    TokMergeEntry *merge_tab; /* open-addressing hash table */
    uint32_t       merge_mask;
} Tokenizer;

typedef struct {
    const char *role;         /* "system", "user", "assistant" */
    const char *content;
} ChatMessage;

int  tok_load(Tokenizer *tok, const char *path);
void tok_free(Tokenizer *tok);

/* Encode UTF-8 string into token IDs (matches special tokens + byte-level BPE).
 * Returns number of tokens written, or -1 on error. */
int  tok_encode(const Tokenizer *tok, const char *text, size_t text_len,
                uint32_t *out_ids, size_t max_ids);

/* Decode a single token ID into raw UTF-8 bytes (pointer valid while tok is alive). */
const char *tok_decode_piece(const Tokenizer *tok, uint32_t id, size_t *out_len);

/* Look up a special token by exact string (e.g. "<|im_start|>"). */
uint32_t tok_find_special(const Tokenizer *tok, const char *str);

/* Returns true if token ID terminates generation (eos / <|im_end|> / <|endoftext|> / </s>). */
bool tok_is_stop(const Tokenizer *tok, uint32_t id);

/* Format messages using Qwen3 ChatML template (backwards-compatible helper). */
char *tok_format_chat(const ChatMessage *msgs, size_t num_msgs,
                      bool enable_thinking, size_t *out_len);

/* Format messages using the loaded tokenizer's exact chat_mode (Qwen3 or MiniCPM5). */
char *tok_format_chat_ex(const Tokenizer *tok, const ChatMessage *msgs, size_t num_msgs,
                         bool enable_thinking, size_t *out_len);

#endif /* MALI_TOKENIZER_H */
