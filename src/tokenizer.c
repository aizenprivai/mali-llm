#include "tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct __attribute__((packed)) {
    char     magic[4];    /* "MTOK" */
    uint32_t version;     /* 1 or 2 */
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_special;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
} MtokHeaderV1;

typedef struct __attribute__((packed)) {
    uint32_t pretok_mode; /* 0 = Qwen, 1 = MiniCPM5/Llama3 */
    uint32_t chat_mode;   /* 0 = Qwen, 1 = MiniCPM5 */
} MtokExtV2;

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
    tok->pretok_mode = TOK_PRETOK_QWEN;
    tok->chat_mode   = TOK_CHAT_QWEN;
    for (int i = 0; i < 256; i++) tok->byte_to_id[i] = TOK_INVALID_ID;

    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[tok] failed to open '%s'\n", path);
        return -1;
    }

    MtokHeaderV1 hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        memcmp(hdr.magic, "MTOK", 4) != 0 ||
        (hdr.version != 1u && hdr.version != 2u)) {
        fprintf(stderr, "[tok] invalid MTOK header in '%s'\n", path);
        fclose(f);
        return -1;
    }

    if (hdr.version == 2u) {
        MtokExtV2 ext;
        if (fread(&ext, sizeof(ext), 1, f) != 1) {
            fprintf(stderr, "[tok] truncated MTOK v2 extension in '%s'\n", path);
            fclose(f);
            return -1;
        }
        tok->pretok_mode = ext.pretok_mode;
        tok->chat_mode   = ext.chat_mode;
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

/* ==================== UTF-8 & Unicode Category Helpers ==================== */

static inline size_t utf8_decode(const uint8_t *s, size_t len, uint32_t *out_cp) {
    if (len == 0) { *out_cp = 0; return 0; }
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2 && (s[1] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        return 2;
    }
    if ((b0 & 0xF0u) == 0xE0u && len >= 3 &&
        (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                  ((uint32_t)(s[1] & 0x3Fu) << 6) |
                  (uint32_t)(s[2] & 0x3Fu);
        return 3;
    }
    if ((b0 & 0xF8u) == 0xF0u && len >= 4 &&
        (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) |
                  ((uint32_t)(s[1] & 0x3Fu) << 12) |
                  ((uint32_t)(s[2] & 0x3Fu) << 6) |
                  (uint32_t)(s[3] & 0x3Fu);
        return 4;
    }
    *out_cp = b0;
    return 1;
}

static inline bool is_unicode_space(uint32_t cp) {
    if (cp <= 0x20u) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    }
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u ||
        cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    if (cp >= 0x2000u && cp <= 0x200Au) return true;
    return false;
}

static inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
        (cp >= 0x00BCu && cp <= 0x00BEu)) return true; /* ²³¹¼½¾ */
    if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u)) return true;
    if (cp >= 0x0966u && cp <= 0x096Fu) return true;
    if (cp >= 0x2070u && cp <= 0x2089u && cp != 0x2071u && cp != 0x2072u && cp != 0x2073u) return true;
    if (cp >= 0x2150u && cp <= 0x2189u) return true;
    if (cp >= 0x2460u && cp <= 0x249Bu) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true; /* Fullwidth digits */
    return false;
}

static inline bool is_unicode_letter(uint32_t cp) {
    if (cp < 0x80u) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    /* Latin-1 Supplement letters (exclude punctuation/symbols like « » ° ± × ÷ ¡ ¿ £ § ©) */
    if (cp <= 0x00FFu) {
        if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return true;
        if (cp >= 0x00C0u && cp <= 0x00D6u) return true;
        if (cp >= 0x00D8u && cp <= 0x00F6u) return true;
        if (cp >= 0x00F8u && cp <= 0x00FFu) return true;
        return false;
    }
    /* Latin Extended-A, Extended-B, IPA, Spacing Modifier Letters */
    if (cp >= 0x0100u && cp <= 0x02FFu) return true;
    /* Greek & Coptic */
    if (cp >= 0x0370u && cp <= 0x03FFu) {
        return (cp != 0x037Eu && cp != 0x0384u && cp != 0x0385u && cp != 0x0387u);
    }
    /* Cyrillic */
    if (cp >= 0x0400u && cp <= 0x052Fu) return (cp < 0x0482u || cp > 0x0489u);
    /* Armenian, Hebrew, Arabic */
    if (cp >= 0x0531u && cp <= 0x065Fu) return true;
    if (cp >= 0x066Eu && cp <= 0x06D5u) return true;
    if (cp >= 0x0904u && cp <= 0x109Fu) return !is_unicode_number(cp);
    /* Latin Extended Additional & Greek Extended */
    if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;
    /* Hiragana, Katakana, Bopomofo, Hangul, CJK Unified Ideographs */
    if (cp >= 0x3041u && cp <= 0x3096u) return true;
    if (cp >= 0x309Du && cp <= 0x309Fu) return true;
    if (cp >= 0x30A1u && cp <= 0x30FAu) return true;
    if (cp >= 0x30FCu && cp <= 0x30FFu) return true;
    if (cp >= 0x3105u && cp <= 0x312Fu) return true;
    if (cp >= 0x3131u && cp <= 0x318Eu) return true;
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;
    /* Fullwidth Latin letters */
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
    if (cp >= 0xFF66u && cp <= 0xFFDCu) return true;
    /* CJK Extension B+ */
    if (cp >= 0x20000u && cp <= 0x2CEAFu) return true;
    return false;
}

/* Classify bytes for legacy Qwen/GPT-2-style pre-tokenization (MTOK v1). */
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

/* ==================== Core BPE Chunk Encoder ==================== */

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

/* ==================== Qwen3 Pre-Tokenizer (MTOK v1) ==================== */

static int encode_plain_qwen(const Tokenizer *tok, const uint8_t *s, size_t len,
                             uint32_t *out_ids, size_t *out_count, size_t max_ids) {
    size_t i = 0;
    while (i < len) {
        size_t start = i;
        uint8_t c = s[i];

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
        } else if (is_ascii_digit(c)) {
            i += 1;
        } else if (c == ' ' && i + 1 < len && is_word_byte(s[i + 1])) {
            i += 2;
            while (i < len && is_word_byte(s[i])) i++;
        } else if (is_word_byte(c)) {
            i += 1;
            while (i < len && is_word_byte(s[i])) i++;
        } else if (c == '\n' || c == '\r') {
            i += 1;
            while (i < len && (s[i] == '\n' || s[i] == '\r')) i++;
        } else if (c == ' ' && i + 1 < len &&
                   !is_horiz_space(s[i + 1]) && s[i + 1] != '\n' && s[i + 1] != '\r' &&
                   !is_ascii_digit(s[i + 1]) && !is_word_byte(s[i + 1])) {
            i += 2;
            while (i < len && !is_horiz_space(s[i]) && s[i] != '\n' && s[i] != '\r' &&
                   !is_ascii_digit(s[i]) && !is_word_byte(s[i])) {
                i++;
            }
        } else if (is_horiz_space(c)) {
            while (i < len && is_horiz_space(s[i])) i++;
            if (i - start > 1 && i < len && s[i] != '\n' && s[i] != '\r') {
                i--;
            }
        } else {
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

/* ==================== MiniCPM5 / Llama-3 Exact Pre-Tokenizer (MTOK v2) ====================
 * Matches HuggingFace tokenizer.json Sequence:
 *   1. Split(Regex("\\p{N}{1,3}"), Isolated)
 *   2. Split(Regex("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+"
 *                  "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"), Isolated)
 *   3. ByteLevel(add_prefix_space=false, use_regex=false)
 */

static int encode_non_digit_span_minicpm5(const Tokenizer *tok, const uint8_t *s, size_t len,
                                          uint32_t *out_ids, size_t *out_count, size_t max_ids) {
    size_t i = 0;
    while (i < len) {
        size_t start = i;
        uint32_t cp = 0;
        size_t clen = utf8_decode(s + i, len - i, &cp);

        /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if (cp == '\'' && i + 1 < len) {
            uint8_t n1 = (uint8_t)tolower(s[i + 1]);
            uint8_t n2 = (i + 2 < len) ? (uint8_t)tolower(s[i + 2]) : 0;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                i += 2;
                if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
                continue;
            }
            if ((n1 == 'r' && n2 == 'e') ||
                (n1 == 'v' && n2 == 'e') ||
                (n1 == 'l' && n2 == 'l')) {
                i += 3;
                if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
                continue;
            }
        }

        /* Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (is_unicode_letter(cp)) {
            i += clen;
            while (i < len) {
                uint32_t ncp = 0;
                size_t nlen = utf8_decode(s + i, len - i, &ncp);
                if (!is_unicode_letter(ncp)) break;
                i += nlen;
            }
            if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !is_unicode_number(cp) && i + clen < len) {
            uint32_t ncp = 0;
            size_t nlen = utf8_decode(s + i + clen, len - (i + clen), &ncp);
            if (is_unicode_letter(ncp)) {
                i += clen + nlen;
                while (i < len) {
                    uint32_t tcp = 0;
                    size_t tlen = utf8_decode(s + i, len - i, &tcp);
                    if (!is_unicode_letter(tcp)) break;
                    i += tlen;
                }
                if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
                continue;
            }
        }

        /* Alt 3: \p{N}+ (safety fallback; Split #1 already isolated \p{N}{1,3}) */
        if (is_unicode_number(cp)) {
            i += clen;
            while (i < len) {
                uint32_t ncp = 0;
                size_t nlen = utf8_decode(s + i, len - i, &ncp);
                if (!is_unicode_number(ncp)) break;
                i += nlen;
            }
            if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
            continue;
        }

        /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
        {
            size_t p = i;
            bool ok = false;
            if (cp == ' ' && i + 1 < len) {
                uint32_t ncp = 0;
                size_t nlen = utf8_decode(s + i + 1, len - (i + 1), &ncp);
                if (!is_unicode_space(ncp) && !is_unicode_letter(ncp) && !is_unicode_number(ncp)) {
                    p = i + 1 + nlen;
                    ok = true;
                }
            } else if (!is_unicode_space(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp)) {
                p = i + clen;
                ok = true;
            }
            if (ok) {
                while (p < len) {
                    uint32_t ncp = 0;
                    size_t nlen = utf8_decode(s + p, len - p, &ncp);
                    if (is_unicode_space(ncp) || is_unicode_letter(ncp) || is_unicode_number(ncp)) break;
                    p += nlen;
                }
                while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
                i = p;
                if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
                continue;
            }
        }

        /* Alt 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+) */
        if (is_unicode_space(cp)) {
            size_t run_end = i;
            size_t last_nl_end = 0;
            size_t prev_end = i;
            size_t n_spaces = 0;
            while (run_end < len) {
                uint32_t ncp = 0;
                size_t nlen = utf8_decode(s + run_end, len - run_end, &ncp);
                if (!is_unicode_space(ncp)) break;
                prev_end = run_end;
                run_end += nlen;
                n_spaces++;
                if (ncp == '\r' || ncp == '\n') {
                    last_nl_end = run_end;
                }
            }
            if (last_nl_end > 0) {
                /* Alt 5: \s*[\r\n]+ */
                i = last_nl_end;
            } else if (run_end < len && n_spaces > 1) {
                /* Alt 6: \s+(?!\S) leaves final space for next token */
                i = prev_end;
            } else {
                /* Alt 6 (at end of span) or Alt 7 (single space before \S) */
                i = run_end;
            }
            if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
            continue;
        }

        /* Fallback: single codepoint */
        i += clen;
        if (bpe_encode_chunk(tok, s + start, i - start, out_ids, out_count, max_ids) != 0) return -1;
    }
    return 0;
}

static int encode_plain_minicpm5(const Tokenizer *tok, const uint8_t *s, size_t len,
                                 uint32_t *out_ids, size_t *out_count, size_t max_ids) {
    /* Stage 1: Split(Regex("\\p{N}{1,3}"), Isolated) */
    size_t i = 0;
    size_t span_start = 0;
    while (i < len) {
        uint32_t cp = 0;
        size_t clen = utf8_decode(s + i, len - i, &cp);
        if (is_unicode_number(cp)) {
            if (i > span_start) {
                if (encode_non_digit_span_minicpm5(tok, s + span_start, i - span_start,
                                                   out_ids, out_count, max_ids) != 0) {
                    return -1;
                }
            }
            /* Emit 1..3 consecutive \p{N} codepoints as an isolated chunk */
            size_t d_start = i;
            int d_cnt = 0;
            while (i < len && d_cnt < 3) {
                uint32_t dcp = 0;
                size_t dlen = utf8_decode(s + i, len - i, &dcp);
                if (!is_unicode_number(dcp)) break;
                i += dlen;
                d_cnt++;
            }
            if (bpe_encode_chunk(tok, s + d_start, i - d_start, out_ids, out_count, max_ids) != 0) {
                return -1;
            }
            span_start = i;
        } else {
            i += clen;
        }
    }
    if (len > span_start) {
        if (encode_non_digit_span_minicpm5(tok, s + span_start, len - span_start,
                                           out_ids, out_count, max_ids) != 0) {
            return -1;
        }
    }
    return 0;
}

static int encode_plain_segment(const Tokenizer *tok, const uint8_t *s, size_t len,
                                uint32_t *out_ids, size_t *out_count, size_t max_ids) {
    if (tok->pretok_mode == TOK_PRETOK_MINICPM5) {
        return encode_plain_minicpm5(tok, s, len, out_ids, out_count, max_ids);
    }
    return encode_plain_qwen(tok, s, len, out_ids, out_count, max_ids);
}

int tok_encode(const Tokenizer *tok, const char *text, size_t text_len,
               uint32_t *out_ids, size_t max_ids) {
    if (!tok || !text || !out_ids) return -1;
    const uint8_t *s = (const uint8_t *)text;
    size_t out_count = 0;
    size_t seg_start = 0;
    size_t i = 0;

    while (i < text_len) {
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

/* ==================== ChatML Formatting (Qwen3 & MiniCPM5) ==================== */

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

char *tok_format_chat_ex(const Tokenizer *tok, const ChatMessage *msgs, size_t num_msgs,
                         bool enable_thinking, size_t *out_len) {
    if (!tok || tok->chat_mode != TOK_CHAT_MINICPM5) {
        return tok_format_chat(msgs, num_msgs, enable_thinking, out_len);
    }

    /* Official MiniCPM5-2B chat_template.jinja:
     *   - Starts with <s> (bos_token)
     *   - system / user: <|im_start|>role\ncontent<|im_end|>\n
     *   - assistant history without <think>/</think>:
     *       <|im_start|>assistant\n<think>\n\n</think>\n\n<content.lstrip('\n')><|im_end|>\n
     *   - assistant generation prompt:
     *       enable_thinking=true  -> <|im_start|>assistant\n<think>\n
     *       enable_thinking=false -> <|im_start|>assistant\n<think>\n\n</think>\n\n
     */
    size_t total = 128;
    for (size_t i = 0; i < num_msgs; i++) {
        total += strlen(msgs[i].role) + strlen(msgs[i].content) + 64;
    }
    char *buf = (char *)malloc(total);
    if (!buf) return NULL;

    size_t off = 0;
    int w = snprintf(buf + off, total - off, "<s>");
    if (w < 0) { free(buf); return NULL; }
    off += (size_t)w;

    for (size_t i = 0; i < num_msgs; i++) {
        const char *role = msgs[i].role;
        const char *content = msgs[i].content;
        if (strcmp(role, "assistant") == 0 &&
            strstr(content, "<think>") == NULL &&
            strstr(content, "</think>") == NULL) {
            while (*content == '\n') content++;
            w = snprintf(buf + off, total - off,
                         "<|im_start|>assistant\n<think>\n\n</think>\n\n%s<|im_end|>\n",
                         content);
        } else {
            w = snprintf(buf + off, total - off, "<|im_start|>%s\n%s<|im_end|>\n",
                         role, content);
        }
        if (w < 0) { free(buf); return NULL; }
        off += (size_t)w;
    }

    w = snprintf(buf + off, total - off,
                 enable_thinking
                     ? "<|im_start|>assistant\n<think>\n"
                     : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if (w < 0) { free(buf); return NULL; }
    off += (size_t)w;

    if (out_len) *out_len = off;
    return buf;
}
