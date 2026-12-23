#include "tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct __attribute__((packed)) {
    char     magic[4];    /* "MTOK" */
    uint32_t version;     /* 1 */
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_special;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
} MtokHeader;

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static int cmp_special_desc(const void *a, const void *b) {
    const TokSpecial *sa = (const TokSpecial *)a;
    const TokSpecial *sb = (const TokSpecial *)b;
    if (sb->len != sa->len) return (int)sb->len - (int)sa->len;
    return (int)sa->id - (int)sb->id;
}

static bool merge_lookup(const Tokenizer *tok, uint32_t left, uint32_t right,
                         uint32_t *out_rank, uint32_t *out_merged) {
    if (!tok->merge_tab) return false;
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    uint32_t slot = (uint32_t)hash_u64(key) & tok->merge_mask;
    for (;;) {
        uint64_t k = tok->merge_tab[slot].key;
        if (k == UINT64_MAX) return false;
        if (k == key) {
            *out_rank = tok->merge_tab[slot].rank;
            *out_merged = tok->merge_tab[slot].merged_id;
            return true;
        }
        slot = (slot + 1u) & tok->merge_mask;
    }
}

int tok_load(Tokenizer *tok, const char *path) {
    memset(tok, 0, sizeof(*tok));
    tok->bos_id = TOK_INVALID_ID;
    tok->eos_id = TOK_INVALID_ID;
    tok->pad_id = TOK_INVALID_ID;
    tok->im_start_id = TOK_INVALID_ID;
    tok->im_end_id = TOK_INVALID_ID;
    tok->think_start_id = TOK_INVALID_ID;
    tok->think_end_id = TOK_INVALID_ID;
    for (int i = 0; i < 256; i++) tok->byte_to_id[i] = TOK_INVALID_ID;

    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[tok] failed to open '%s'\n", path);
        return -1;
    }

    MtokHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        memcmp(hdr.magic, "MTOK", 4) != 0 ||
        hdr.version != 1) {
        fprintf(stderr, "[tok] invalid MTOK header in '%s'\n", path);
        fclose(f);
        return -1;
    }

    tok->vocab_size  = hdr.vocab_size;
    tok->num_merges  = hdr.num_merges;
    tok->num_special = hdr.num_special;
    tok->bos_id      = hdr.bos_id;
    tok->eos_id      = hdr.eos_id;
    tok->pad_id      = hdr.pad_id;

    /* 1. Read vocab pieces into a growing contiguous byte arena */
    tok->pieces = (TokPiece *)calloc(tok->vocab_size, sizeof(TokPiece));
    if (!tok->pieces) { fclose(f); tok_free(tok); return -1; }

    size_t cap = (size_t)tok->vocab_size * 8u + 1024u;
    tok->vocab_arena = (uint8_t *)malloc(cap);
    if (!tok->vocab_arena) { fclose(f); tok_free(tok); return -1; }

    size_t pos = 0;
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        uint16_t len = 0;
        if (fread(&len, sizeof(len), 1, f) != 1) {
            fprintf(stderr, "[tok] truncated vocab at token %u\n", i);
            fclose(f);
            tok_free(tok);
            return -1;
        }
        if (pos + len + 1u > cap) {
            while (pos + len + 1u > cap) cap *= 2u;
            uint8_t *nb = (uint8_t *)realloc(tok->vocab_arena, cap);
            if (!nb) { fclose(f); tok_free(tok); return -1; }
            tok->vocab_arena = nb;
        }
        tok->pieces[i].offset = (uint32_t)pos;
        tok->pieces[i].len    = len;
        if (len > 0) {
            if (fread(tok->vocab_arena + pos, 1, len, f) != len) {
                fprintf(stderr, "[tok] truncated vocab bytes at token %u\n", i);
                fclose(f);
                tok_free(tok);
                return -1;
            }
            if (len == 1) {
                uint8_t b = tok->vocab_arena[pos];
                if (tok->byte_to_id[b] == TOK_INVALID_ID) {
                    tok->byte_to_id[b] = i;
                }
            }
        }
        tok->vocab_arena[pos + len] = '\0';
        pos += (size_t)len + 1u;
    }
    tok->vocab_arena_len = pos;

    /* 2. Read merges and populate open-addressing hash table */
    if (tok->num_merges > 0) {
        uint32_t tab_sz = 1u;
        while (tab_sz < tok->num_merges * 2u) tab_sz <<= 1u;
        tok->merge_tab = (TokMergeEntry *)malloc((size_t)tab_sz * sizeof(TokMergeEntry));
        if (!tok->merge_tab) { fclose(f); tok_free(tok); return -1; }
        tok->merge_mask = tab_sz - 1u;
        for (uint32_t i = 0; i < tab_sz; i++) {
            tok->merge_tab[i].key = UINT64_MAX;
        }

        for (uint32_t r = 0; r < tok->num_merges; r++) {
            uint32_t tri[3];
            if (fread(tri, sizeof(uint32_t), 3, f) != 3) {
                fprintf(stderr, "[tok] truncated merges at rank %u\n", r);
                fclose(f);
                tok_free(tok);
                return -1;
            }
            uint64_t key = ((uint64_t)tri[0] << 32) | (uint64_t)tri[1];
            uint32_t slot = (uint32_t)hash_u64(key) & tok->merge_mask;
            while (tok->merge_tab[slot].key != UINT64_MAX &&
                   tok->merge_tab[slot].key != key) {
                slot = (slot + 1u) & tok->merge_mask;
            }
            if (tok->merge_tab[slot].key == UINT64_MAX) {
                tok->merge_tab[slot].key = key;
                tok->merge_tab[slot].rank = r;
                tok->merge_tab[slot].merged_id = tri[2];
            }
        }
    }

    /* 3. Read special tokens */
    if (tok->num_special > 0) {
        tok->specials = (TokSpecial *)calloc(tok->num_special, sizeof(TokSpecial));
        size_t scap = (size_t)tok->num_special * 24u + 256u;
        tok->special_arena = (uint8_t *)malloc(scap);
        if (!tok->specials || !tok->special_arena) {
            fclose(f);
            tok_free(tok);
            return -1;
        }
        size_t spos = 0;
        for (uint32_t i = 0; i < tok->num_special; i++) {
            uint32_t tid = 0;
            uint16_t len = 0;
            if (fread(&tid, sizeof(tid), 1, f) != 1 ||
                fread(&len, sizeof(len), 1, f) != 1) {
                fprintf(stderr, "[tok] truncated special token %u\n", i);
                fclose(f);
                tok_free(tok);
                return -1;
            }
            if (spos + len + 1u > scap) {
                while (spos + len + 1u > scap) scap *= 2u;
                uint8_t *nb = (uint8_t *)realloc(tok->special_arena, scap);
                if (!nb) { fclose(f); tok_free(tok); return -1; }
                tok->special_arena = nb;
            }
            if (len > 0 && fread(tok->special_arena + spos, 1, len, f) != len) {
                fclose(f);
                tok_free(tok);
                return -1;
            }
            tok->special_arena[spos + len] = '\0';
            tok->specials[i].id     = tid;
            tok->specials[i].offset = (uint32_t)spos;
            tok->specials[i].len    = len;
            spos += (size_t)len + 1u;
        }
        tok->special_arena_len = spos;
        qsort(tok->specials, tok->num_special, sizeof(TokSpecial), cmp_special_desc);
    }

    fclose(f);

    tok->im_start_id    = tok_find_special(tok, "<|im_start|>");
    tok->im_end_id      = tok_find_special(tok, "<|im_end|>");
    tok->think_start_id = tok_find_special(tok, "<think>");
    tok->think_end_id   = tok_find_special(tok, "</think>");
    if (tok->eos_id == TOK_INVALID_ID && tok->im_end_id != TOK_INVALID_ID) {
        tok->eos_id = tok->im_end_id;
    }
    return 0;
}

void tok_free(Tokenizer *tok) {
    if (!tok) return;
    free(tok->pieces);
    free(tok->vocab_arena);
    free(tok->specials);
    free(tok->special_arena);
    free(tok->merge_tab);
    memset(tok, 0, sizeof(*tok));
}

uint32_t tok_find_special(const Tokenizer *tok, const char *str) {
    if (!tok || !str) return TOK_INVALID_ID;
    size_t slen = strlen(str);
    for (uint32_t i = 0; i < tok->num_special; i++) {
        if (tok->specials[i].len == slen &&
            memcmp(tok->special_arena + tok->specials[i].offset, str, slen) == 0) {
            return tok->specials[i].id;
        }
    }
    return TOK_INVALID_ID;
}

bool tok_is_stop(const Tokenizer *tok, uint32_t id) {
    if (!tok) return false;
    if (id == tok->eos_id && id != TOK_INVALID_ID) return true;
    if (id == tok->im_end_id && id != TOK_INVALID_ID) return true;
    if (id == tok->pad_id && id != TOK_INVALID_ID) return true;
    return false;
}

const char *tok_decode_piece(const Tokenizer *tok, uint32_t id, size_t *out_len) {
    if (!tok || id >= tok->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = tok->pieces[id].len;
    return (const char *)(tok->vocab_arena + tok->pieces[id].offset);
}

/* Classify bytes for lightweight Qwen/GPT-2-style pre-tokenization. */
static inline bool is_ascii_letter(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static inline bool is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}
static inline bool is_utf8_nonascii(uint8_t c) {
    return (c & 0x80u) != 0;
}
static inline bool is_word_byte(uint8_t c) {
    return is_ascii_letter(c) || is_utf8_nonascii(c);
}
static inline bool is_horiz_space(uint8_t c) {
    return c == ' ' || c == '\t';
}

/* Encode one pre-tokenized byte chunk using lowest-rank BPE merges. */
static int bpe_encode_chunk(const Tokenizer *tok, const uint8_t *chunk, size_t len,
                            uint32_t *out_ids, size_t *out_count, size_t max_ids) {
    if (len == 0) return 0;

    uint32_t stack_buf[256];
    uint32_t *syms = (len <= 256) ? stack_buf : (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!syms) return -1;

    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t id = tok->byte_to_id[chunk[i]];
        if (id == TOK_INVALID_ID) continue;
        syms[n++] = id;
    }

    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_merged = TOK_INVALID_ID;
        size_t   best_pos = 0;

        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t rank = 0, merged = 0;
            if (merge_lookup(tok, syms[i], syms[i + 1], &rank, &merged)) {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_merged = merged;
                    best_pos = i;
                }
            }
        }
        if (best_rank == UINT32_MAX) break;

        /* Apply all non-overlapping occurrences of the winning pair?
         * Standard BPE merges the winning pair (syms[best_pos], syms[best_pos+1])
         * wherever it appears left-to-right at this rank. */
        uint32_t a = syms[best_pos];
        uint32_t b = syms[best_pos + 1];
        size_t w = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && syms[i] == a && syms[i + 1] == b) {
                syms[w++] = best_merged;
                i += 2;
            } else {
                syms[w++] = syms[i++];
            }
        }
        n = w;
    }

    if (*out_count + n > max_ids) {
        if (syms != stack_buf) free(syms);
        return -1;
    }
    memcpy(out_ids + *out_count, syms, n * sizeof(uint32_t));
    *out_count += n;

    if (syms != stack_buf) free(syms);
    return 0;
}

/* Pre-tokenize a plain segment (no special tokens inside) into Qwen-compatible chunks. */
static int encode_plain_segment(const Tokenizer *tok, const uint8_t *s, size_t len,
                                uint32_t *out_ids, size_t *out_count, size_t max_ids) {
    size_t i = 0;
    while (i < len) {
        size_t start = i;
        uint8_t c = s[i];

        /* 1. Contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive) */
        if (c == '\'' && i + 1 < len) {
            uint8_t n1 = (uint8_t)tolower(s[i + 1]);
            uint8_t n2 = (i + 2 < len) ? (uint8_t)tolower(s[i + 2]) : 0;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                i += 2;
            } else if ((n1 == 'r' && n2 == 'e') ||
                       (n1 == 'v' && n2 == 'e') ||
                       (n1 == 'l' && n2 == 'l')) {
                i += 3;
            } else {
                i += 1;
            }
        }
        /* 2. Single ASCII digit (Qwen splits digits 1-by-1!) */
        else if (is_ascii_digit(c)) {
            i += 1;
        }
        /* 3. Optional single leading space + letters/UTF-8 word */
        else if (c == ' ' && i + 1 < len && is_word_byte(s[i + 1])) {
            i += 2;
            while (i < len && is_word_byte(s[i])) i++;
        }
        /* 4. Letters / UTF-8 word */
        else if (is_word_byte(c)) {
            i += 1;
            while (i < len && is_word_byte(s[i])) i++;
        }
        /* 5. Newline / CR runs */
        else if (c == '\n' || c == '\r') {
            i += 1;
            while (i < len && (s[i] == '\n' || s[i] == '\r')) i++;
        }
        /* 6. Optional single leading space + punctuation run */
        else if (c == ' ' && i + 1 < len &&
                 !is_horiz_space(s[i + 1]) && s[i + 1] != '\n' && s[i + 1] != '\r' &&
                 !is_ascii_digit(s[i + 1]) && !is_word_byte(s[i + 1])) {
            i += 2;
            while (i < len && !is_horiz_space(s[i]) && s[i] != '\n' && s[i] != '\r' &&
                   !is_ascii_digit(s[i]) && !is_word_byte(s[i])) {
                i++;
            }
        }
        /* 7. Whitespace runs (keep final space separate if followed by non-whitespace) */
        else if (is_horiz_space(c)) {
            while (i < len && is_horiz_space(s[i])) i++;
            if (i - start > 1 && i < len && s[i] != '\n' && s[i] != '\r') {
                i--; /* leave one space to attach to next token */
            }
        }
        /* 8. Punctuation / symbol run */
        else {
            i += 1;
            while (i < len && !is_horiz_space(s[i]) && s[i] != '\n' && s[i] != '\r' &&
                   !is_ascii_digit(s[i]) && !is_word_byte(s[i])) {
                i++;
            }
        }

        if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) {
            return -1;
        }
    }
    return 0;
}

int tok_encode(const Tokenizer *tok, const char *text, size_t text_len,
               uint32_t *out_ids, size_t max_ids) {
    if (!tok || !text || !out_ids) return -1;
    const uint8_t *s = (const uint8_t *)text;
    size_t out_count = 0;
    size_t seg_start = 0;
    size_t i = 0;

    while (i < text_len) {
        /* Check if a special token matches at position i (specials sorted longest-first) */
        int matched_special = -1;
        for (uint32_t k = 0; k < tok->num_special; k++) {
            uint16_t slen = tok->specials[k].len;
            if (slen > 0 && i + slen <= text_len &&
                memcmp(s + i, tok->special_arena + tok->specials[k].offset, slen) == 0) {
                matched_special = (int)k;
                break;
            }
        }

        if (matched_special >= 0) {
            if (i > seg_start) {
                if (encode_plain_segment(tok, s + seg_start, i - seg_start,
                                         out_ids, &out_count, max_ids) != 0) {
                    return -1;
                }
            }
            if (out_count >= max_ids) return -1;
            out_ids[out_count++] = tok->specials[matched_special].id;
            i += tok->specials[matched_special].len;
            seg_start = i;
        } else {
            i++;
        }
    }

    if (text_len > seg_start) {
        if (encode_plain_segment(tok, s + seg_start, text_len - seg_start,
                                 out_ids, &out_count, max_ids) != 0) {
            return -1;
        }
    }

    return (int)out_count;
}

char *tok_format_chat(const ChatMessage *msgs, size_t num_msgs,
                      bool enable_thinking, size_t *out_len) {
    size_t total = 64;
    for (size_t i = 0; i < num_msgs; i++) {
        total += strlen(msgs[i].role) + strlen(msgs[i].content) + 32;
    }
    char *buf = (char *)malloc(total);
    if (!buf) return NULL;

    size_t off = 0;
    for (size_t i = 0; i < num_msgs; i++) {
        int w = snprintf(buf + off, total - off, "<|im_start|>%s\n%s<|im_end|>\n",
                         msgs[i].role, msgs[i].content);
        if (w < 0) { free(buf); return NULL; }
        off += (size_t)w;
    }
    int w = snprintf(buf + off, total - off,
                     enable_thinking
                         ? "<|im_start|>assistant\n"
                         : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if (w < 0) { free(buf); return NULL; }
    off += (size_t)w;

    if (out_len) *out_len = off;
    return buf;
}
