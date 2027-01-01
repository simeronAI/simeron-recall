/*
 * simeron_recall/_fast_cpu_lexical.h
 *
 * Portable, zero-external-dependency, multi-threaded C99 lexical indexing &
 * compaction kernels included by simeron_recall/_fast_cpu.c (right before
 * fast_cpu_methods[]):
 *   1. py_kbm25_build_batch      (parallel PEP-393 tokenize + BLAKE2b + 256-bucket radix + BMW encode)
 *   2. py_kbm25_tokenize_batch   (parallel PEP-393 tokenize + BLAKE2b -> deterministic postings arrays)
 *   3. py_kbm25_compact_merge    (parallel 256-bucket streaming 2-way BMW block merge & re-encode)
 *   4. py_lexbloom_encode_batch  (parallel PEP-393 LexBloom tokenizer + BLAKE2b-128 -> packed u8)
 *
 * Safety & parity invariants (matching _fast_cpu.c & _fast_cpu_kernels.h):
 *   - Strict C99, zero warnings under -Wall -Wextra -Werror -Wcast-align -Wundef -Wshadow
 *   - Stack frames strictly <= 8 KiB (-Wframe-larger-than=8192)
 *   - Zero VLAs, zero <ctype.h>, zero `long` (fixed-width uint64_t/int64_t/size_t only)
 *   - Zero malloc/realloc/free while holding g_owner_mu
 *   - Byte-wise memcpy loads/stores on all raw buffers (zero alignment/aliasing UB)
 *   - Direct PEP-393 PyUnicode snapshots (Py_INCREF before GIL release, Py_DECREF after)
 *   - 100.000% bit-exact parity with Python keyed_bm25.py & lexbloom.py + 1T == 4T == 8T determinism
 */

#ifndef SIMERON_FAST_CPU_LEXICAL_H
#define SIMERON_FAST_CPU_LEXICAL_H

/* -------------------------------------------------------------------------
 * Constants, character flags, and safe unaligned memcpy helpers
 * ------------------------------------------------------------------------- */

#define SR_LEX_F_WORD        0x01U  /* matches [^\W_] under re.UNICODE */
#define SR_LEX_F_SPACE       0x02U  /* matches \s under re.UNICODE */
#define SR_LEX_F_DIGIT       0x04U  /* Python str.isdigit() (includes U+00B2 superscript 2) */
#define SR_LEX_F_ALPHA       0x08U  /* Python str.isalpha() */
#define SR_LEX_F_RE_DIGIT    0x10U  /* matches \d under re.UNICODE (Nd decimal digits only) */
#define SR_LEX_F_CJK         0x20U  /* CJK ideographs & Kana ranges */
#define SR_LEX_F_GREEK_LOWER 0x40U  /* 0x03B1..0x03C9 ([α-ω]) */
#define SR_LEX_F_DELIM       0x80U  /* '-', '/', '.', '_' */

#define SR_LEX_FOLD_DROP     0xFFFEU
#define SR_LEX_FOLD_FALLBACK 0xFFFFU

#define SR_LEX_KBM25_MAX_INPUT_CHARS 262144U
#define SR_LEX_BLOOM_MAX_INPUT_CHARS  65536U
#define SR_LEX_MAX_TOK_CP              4096U
#define SR_LEX_MAX_PORTER2_LEN          240U
#define SR_LEX_MAX_DOC_UNIQUE          8192U
#define SR_LEX_DOC_HT_CAP             16384U
#define SR_LEX_DOC_HT_MASK            16383U
#define SR_LEX_UTF8_BUF_CAP           12304U
#define SR_LEX_BMW_BLOCK_SIZE           128U

#define SR_LEX_OK        0
#define SR_LEX_FALLBACK  1
#define SR_LEX_OVERFLOW  2

static SR_INLINE uint16_t sr_lex_load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(uint16_t));
    return v;
}

static SR_INLINE uint32_t sr_lex_load_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(uint32_t));
    return v;
}

static SR_INLINE uint64_t sr_lex_load_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(uint64_t));
    return v;
}

static SR_INLINE void sr_lex_store_u16(uint8_t *p, uint16_t v) {
    memcpy(p, &v, sizeof(uint16_t));
}

static SR_INLINE void sr_lex_store_u32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, sizeof(uint32_t));
}

static SR_INLINE void sr_lex_store_u64(uint8_t *p, uint64_t v) {
    memcpy(p, &v, sizeof(uint64_t));
}

/* Exact ASCII flags matching Python 3 re.UNICODE + str.isdigit/isalpha (cp 0..127) */
static const uint8_t SR_LEX_ASCII_FLAGS[128] = {
    /* 0x00..0x0F: \t(9) \n(10) \v(11) \f(12) \r(13) are \s */
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x02U, 0x02U, 0x02U, 0x02U, 0x02U, 0x00U, 0x00U,
    /* 0x10..0x1F: 28,29,30,31 are \s */
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x00U, 0x00U, 0x02U, 0x02U, 0x02U, 0x02U,
    /* 0x20..0x2F: ' '(32)=\s, '-'(45)=DELIM, '.'(46)=DELIM, '/'(47)=DELIM */
    0x02U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x80U, 0x80U, 0x80U,
    /* 0x30..0x3F: '0'..'9' = WORD | DIGIT | RE_DIGIT (0x15) */
    0x15U, 0x15U, 0x15U, 0x15U, 0x15U, 0x15U, 0x15U, 0x15U,
    0x15U, 0x15U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    /* 0x40..0x4F: 'A'..'O' = WORD | ALPHA (0x09) */
    0x00U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U,
    0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U,
    /* 0x50..0x5F: 'P'..'Z' = 0x09, '_'(95) = DELIM (0x80) */
    0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U,
    0x09U, 0x09U, 0x09U, 0x00U, 0x00U, 0x00U, 0x00U, 0x80U,
    /* 0x60..0x6F: 'a'..'o' = 0x09 */
    0x00U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U,
    0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U,
    /* 0x70..0x7F: 'p'..'z' = 0x09 */
    0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U, 0x09U,
    0x09U, 0x09U, 0x09U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U
};

static SR_INLINE uint8_t sr_lex_flags_of(uint16_t cp, const uint8_t *flags_lut) {
    if (flags_lut != NULL) {
        return flags_lut[cp];
    }
    return (cp < 128U) ? SR_LEX_ASCII_FLAGS[cp] : 0U;
}

static SR_INLINE int sr_lex_is_word_re(uint16_t cp, const uint8_t *flags_lut) {
    /* Matches \w under re.UNICODE: [^\W_] OR '_' */
    return ((sr_lex_flags_of(cp, flags_lut) & SR_LEX_F_WORD) != 0U) || (cp == (uint16_t)'_');
}

static SR_INLINE int sr_lex_is_delim(uint16_t cp) {
    return cp == (uint16_t)'-' || cp == (uint16_t)'/' || cp == (uint16_t)'.' || cp == (uint16_t)'_';
}

/* -------------------------------------------------------------------------
 * Exact RFC 7693 BLAKE2b (key_len 0..64, digest_size 8 or 16, pre-keyed fast path)
 * ------------------------------------------------------------------------- */

static const uint64_t SR_B2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
};

static const uint8_t SR_B2B_SIGMA[12][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3},
    {11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4},
    { 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8},
    { 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13},
    { 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9},
    {12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11},
    {13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10},
    { 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5},
    {10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0},
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3}
};

static SR_INLINE uint64_t sr_b2b_rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64U - n));
}

static SR_INLINE uint64_t sr_b2b_le64(const uint8_t *p) {
    return ((uint64_t)p[0])
         | ((uint64_t)p[1] << 8)
         | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24)
         | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40)
         | ((uint64_t)p[6] << 48)
         | ((uint64_t)p[7] << 56);
}

#define SR_B2B_G(vv, ia, ib, ic, id, mx, my) do { \
    (vv)[(ia)] = (vv)[(ia)] + (vv)[(ib)] + (mx); \
    (vv)[(id)] = sr_b2b_rotr64((vv)[(id)] ^ (vv)[(ia)], 32U); \
    (vv)[(ic)] = (vv)[(ic)] + (vv)[(id)]; \
    (vv)[(ib)] = sr_b2b_rotr64((vv)[(ib)] ^ (vv)[(ic)], 24U); \
    (vv)[(ia)] = (vv)[(ia)] + (vv)[(ib)] + (my); \
    (vv)[(id)] = sr_b2b_rotr64((vv)[(id)] ^ (vv)[(ia)], 16U); \
    (vv)[(ic)] = (vv)[(ic)] + (vv)[(id)]; \
    (vv)[(ib)] = sr_b2b_rotr64((vv)[(ib)] ^ (vv)[(ic)], 63U); \
} while (0)

static void sr_b2b_compress(
    uint64_t h[8], const uint8_t block[128], uint64_t t_lo, uint64_t t_hi, int is_last
) {
    uint64_t m[16];
    uint64_t v[16];
    for (int i = 0; i < 16; ++i) {
        m[i] = sr_b2b_le64(block + (size_t)i * 8U);
    }
    for (int i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = SR_B2B_IV[i];
    }
    v[12] ^= t_lo;
    v[13] ^= t_hi;
    if (is_last) {
        v[14] ^= 0xFFFFFFFFFFFFFFFFULL;
    }
    for (int r = 0; r < 12; ++r) {
        const uint8_t *s = SR_B2B_SIGMA[r];
        SR_B2B_G(v, 0, 4,  8, 12, m[s[0]],  m[s[1]]);
        SR_B2B_G(v, 1, 5,  9, 13, m[s[2]],  m[s[3]]);
        SR_B2B_G(v, 2, 6, 10, 14, m[s[4]],  m[s[5]]);
        SR_B2B_G(v, 3, 7, 11, 15, m[s[6]],  m[s[7]]);
        SR_B2B_G(v, 0, 5, 10, 15, m[s[8]],  m[s[9]]);
        SR_B2B_G(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        SR_B2B_G(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
        SR_B2B_G(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; ++i) {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

typedef struct {
    uint64_t h_init[8];
    uint64_t h_after_key[8];
    uint8_t  key_block[128];
    size_t   key_len;
    uint8_t  digest_size;
} sr_b2b_key_t;

static void sr_b2b_prepare_key(
    sr_b2b_key_t *bk, const uint8_t *key, size_t key_len, uint8_t digest_size
) {
    if (key_len > 64U) {
        key_len = 64U;
    }
    memset(bk, 0, sizeof(*bk));
    bk->key_len = key_len;
    bk->digest_size = digest_size;
    for (int i = 0; i < 8; ++i) {
        bk->h_init[i] = SR_B2B_IV[i];
    }
    bk->h_init[0] ^= 0x01010000ULL ^ ((uint64_t)key_len << 8) ^ (uint64_t)digest_size;
    if (key_len > 0U) {
        memcpy(bk->key_block, key, key_len);
        memcpy(bk->h_after_key, bk->h_init, sizeof(bk->h_after_key));
        sr_b2b_compress(bk->h_after_key, bk->key_block, 128ULL, 0ULL, 0);
    } else {
        memcpy(bk->h_after_key, bk->h_init, sizeof(bk->h_after_key));
    }
}

/* Exact RFC 7693 BLAKE2b returning first two little-endian uint64 state words (h0, h1). */
static void sr_b2b_hash_128(
    const sr_b2b_key_t *bk, const uint8_t *msg, size_t msg_len, uint64_t *out_h0, uint64_t *out_h1
) {
    uint64_t h[8];
    uint8_t last_blk[128];

    if (msg_len == 0U) {
        memcpy(h, bk->h_init, sizeof(h));
        if (bk->key_len > 0U) {
            sr_b2b_compress(h, bk->key_block, 128ULL, 0ULL, 1);
        } else {
            memset(last_blk, 0, sizeof(last_blk));
            sr_b2b_compress(h, last_blk, 0ULL, 0ULL, 1);
        }
        *out_h0 = h[0];
        if (out_h1 != NULL) *out_h1 = h[1];
        return;
    }

    uint64_t t_lo = (bk->key_len > 0U) ? 128ULL : 0ULL;
    memcpy(h, bk->h_after_key, sizeof(h));

    /* 1-compression fast path for 1..128 byte messages (99.999% of all lexical tokens) */
    if (msg_len <= 128U) {
        memset(last_blk, 0, sizeof(last_blk));
        memcpy(last_blk, msg, msg_len);
        t_lo += (uint64_t)msg_len;
        sr_b2b_compress(h, last_blk, t_lo, 0ULL, 1);
        *out_h0 = h[0];
        if (out_h1 != NULL) *out_h1 = h[1];
        return;
    }

    uint64_t t_hi = 0ULL;
    size_t pos = 0U;
    /* Strictly '>' 128 so exact multiples of 128 compress their final block with is_last=1 */
    while (msg_len - pos > 128U) {
        uint64_t prev_lo = t_lo;
        t_lo += 128ULL;
        if (t_lo < prev_lo) t_hi += 1ULL;
        sr_b2b_compress(h, msg + pos, t_lo, t_hi, 0);
        pos += 128U;
    }
    size_t rem = msg_len - pos;
    memset(last_blk, 0, sizeof(last_blk));
    memcpy(last_blk, msg + pos, rem);
    {
        uint64_t prev_lo = t_lo;
        t_lo += (uint64_t)rem;
        if (t_lo < prev_lo) t_hi += 1ULL;
    }
    sr_b2b_compress(h, last_blk, t_lo, t_hi, 1);
    *out_h0 = h[0];
    if (out_h1 != NULL) *out_h1 = h[1];
}

static SR_INLINE uint64_t sr_b2b_hash_u64(
    const sr_b2b_key_t *bk, const uint8_t *msg, size_t msg_len
) {
    uint64_t h0 = 0ULL;
    sr_b2b_hash_128(bk, msg, msg_len, &h0, NULL);
    return h0;
}

/* Encode BMP uint16_t slice to UTF-8 into dst (caller guarantees dst_cap >= len*3). */
static SR_INLINE size_t sr_lex_u16_to_utf8(
    const uint16_t *src, size_t len, uint8_t *dst
) {
    size_t o = 0U;
    for (size_t i = 0U; i < len; ++i) {
        uint16_t cp = src[i];
        if (cp < 0x80U) {
            dst[o++] = (uint8_t)cp;
        } else if (cp < 0x800U) {
            dst[o++] = (uint8_t)(0xC0U | (cp >> 6));
            dst[o++] = (uint8_t)(0x80U | (cp & 0x3FU));
        } else {
            dst[o++] = (uint8_t)(0xE0U | (cp >> 12));
            dst[o++] = (uint8_t)(0x80U | ((cp >> 6) & 0x3FU));
            dst[o++] = (uint8_t)(0x80U | (cp & 0x3FU));
        }
    }
    return o;
}

/* -------------------------------------------------------------------------
 * Exact Stopwords (109 English + 81 Greek, first-letter bucketed)
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *s;
    uint8_t     len;
} sr_lex_sw_ascii_t;

static const sr_lex_sw_ascii_t SR_LEX_SW_ASCII[109] = {
    {"about", 5U},     {"after", 5U},     {"against", 7U},   {"all", 3U},       {"also", 4U},      {"among", 5U},
    {"an", 2U},        {"and", 3U},       {"any", 3U},       {"are", 3U},       {"around", 6U},    {"as", 2U},
    {"at", 2U},        {"be", 2U},        {"been", 4U},      {"before", 6U},    {"being", 5U},     {"between", 7U},
    {"but", 3U},       {"by", 2U},        {"can", 3U},       {"could", 5U},     {"did", 3U},       {"do", 2U},
    {"does", 4U},      {"doing", 5U},     {"done", 4U},      {"during", 6U},    {"each", 4U},      {"first", 5U},
    {"for", 3U},       {"from", 4U},      {"had", 3U},       {"has", 3U},       {"have", 4U},      {"her", 3U},
    {"him", 3U},       {"his", 3U},       {"how", 3U},       {"if", 2U},        {"in", 2U},        {"into", 4U},
    {"is", 2U},        {"it", 2U},        {"its", 3U},       {"just", 4U},      {"made", 4U},      {"make", 4U},
    {"many", 4U},      {"may", 3U},       {"might", 5U},     {"more", 4U},      {"most", 4U},      {"much", 4U},
    {"must", 4U},      {"no", 2U},        {"not", 3U},       {"of", 2U},        {"on", 2U},        {"one", 3U},
    {"only", 4U},      {"onto", 4U},      {"or", 2U},        {"other", 5U},     {"our", 3U},       {"over", 4U},
    {"shall", 5U},     {"she", 3U},       {"should", 6U},    {"so", 2U},        {"some", 4U},      {"such", 4U},
    {"than", 4U},      {"that", 4U},      {"the", 3U},       {"their", 5U},     {"them", 4U},      {"then", 4U},
    {"there", 5U},     {"these", 5U},     {"they", 4U},      {"this", 4U},      {"those", 5U},     {"three", 5U},
    {"through", 7U},   {"to", 2U},        {"two", 3U},       {"under", 5U},     {"upon", 4U},      {"used", 4U},
    {"using", 5U},     {"very", 4U},      {"was", 3U},       {"well", 4U},      {"were", 4U},      {"what", 4U},
    {"when", 4U},      {"where", 5U},     {"which", 5U},     {"who", 3U},       {"whom", 4U},      {"why", 3U},
    {"will", 4U},      {"with", 4U},      {"within", 6U},    {"without", 7U},   {"would", 5U},     {"you", 3U},
    {"your", 4U}
};

static const uint8_t SR_LEX_SW_ASCII_OFF[27] = {
    0, 13, 20, 22, 28, 29, 32, 32, 39, 45, 46, 46, 46,
    55, 57, 66, 66, 66, 66, 72, 87, 91, 92, 107, 107, 109, 109
};

typedef struct {
    uint16_t cp[6];
    uint8_t  len;
} sr_lex_sw_greek_t;

static const sr_lex_sw_greek_t SR_LEX_SW_GREEK[81] = {
    {{0x03B1U, 0x03B9U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03B1U, 0x03BBU, 0x03BBU, 0x03B1U, 0U, 0U}, 4U},
    {{0x03B1U, 0x03BBU, 0x03BBU, 0x03B7U, 0U, 0U}, 4U},
    {{0x03B1U, 0x03BBU, 0x03BBU, 0x03BFU, 0U, 0U}, 4U},
    {{0x03B1U, 0x03BDU, 0U, 0U, 0U, 0U}, 2U},
    {{0x03B1U, 0x03BDU, 0x03C4U, 0x03B9U, 0U, 0U}, 4U},
    {{0x03B1U, 0x03C0U, 0x03BFU, 0U, 0U, 0U}, 3U},
    {{0x03B1U, 0x03C1U, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03B1U, 0x03C5U, 0x03C4U, 0x03B1U, 0U, 0U}, 4U},
    {{0x03B1U, 0x03C5U, 0x03C4U, 0x03B7U, 0U, 0U}, 4U},
    {{0x03B1U, 0x03C5U, 0x03C4U, 0x03BFU, 0U, 0U}, 4U},
    {{0x03B1U, 0x03C5U, 0x03C4U, 0x03BFU, 0x03B9U, 0U}, 5U},
    {{0x03B1U, 0x03C5U, 0x03C4U, 0x03BFU, 0x03C3U, 0U}, 5U},
    {{0x03B3U, 0x03B9U, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03B4U, 0x03B5U, 0x03BDU, 0U, 0U, 0U}, 3U},
    {{0x03B4U, 0x03B9U, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03B4U, 0x03B9U, 0x03BFU, 0x03C4U, 0x03B9U, 0U}, 5U},
    {{0x03B5U, 0x03B9U, 0x03BDU, 0x03B1U, 0x03B9U, 0U}, 5U},
    {{0x03B5U, 0x03BDU, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03B5U, 0x03BDU, 0x03B1U, 0x03C3U, 0U, 0U}, 4U},
    {{0x03B5U, 0x03BDU, 0x03C9U, 0U, 0U, 0U}, 3U},
    {{0x03B5U, 0x03C0U, 0x03B5U, 0x03B9U, 0x03B4U, 0x03B7U}, 6U},
    {{0x03B5U, 0x03C0U, 0x03B9U, 0U, 0U, 0U}, 3U},
    {{0x03B5U, 0x03C0U, 0x03B9U, 0x03C3U, 0x03B7U, 0x03C3U}, 6U},
    {{0x03B5U, 0x03C9U, 0x03C3U, 0U, 0U, 0U}, 3U},
    {{0x03B7U, 0x03C4U, 0x03B1U, 0x03BDU, 0U, 0U}, 4U},
    {{0x03B8U, 0x03B1U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03BAU, 0x03B1U, 0x03B8U, 0x03B5U, 0U, 0U}, 4U},
    {{0x03BAU, 0x03B1U, 0x03B9U, 0U, 0U, 0U}, 3U},
    {{0x03BAU, 0x03B1U, 0x03C4U, 0x03B1U, 0U, 0U}, 4U},
    {{0x03BBU, 0x03BFU, 0x03B9U, 0x03C0U, 0x03BFU, 0x03BDU}, 6U},
    {{0x03BCU, 0x03B5U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03BCU, 0x03B5U, 0x03C4U, 0x03B1U, 0U, 0U}, 4U},
    {{0x03BCU, 0x03B5U, 0x03C7U, 0x03C1U, 0x03B9U, 0U}, 5U},
    {{0x03BCU, 0x03B7U, 0x03BDU, 0U, 0U, 0U}, 3U},
    {{0x03BCU, 0x03B9U, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03BCU, 0x03BFU, 0x03BDU, 0x03BFU, 0U, 0U}, 4U},
    {{0x03BDU, 0x03B1U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03BFU, 0x03B9U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03BFU, 0x03BBU, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03BFU, 0x03BBU, 0x03BFU, 0U, 0U, 0U}, 3U},
    {{0x03BFU, 0x03BBU, 0x03BFU, 0x03B9U, 0U, 0U}, 4U},
    {{0x03BFU, 0x03BCU, 0x03C9U, 0x03C3U, 0U, 0U}, 4U},
    {{0x03BFU, 0x03C4U, 0x03B1U, 0x03BDU, 0U, 0U}, 4U},
    {{0x03BFU, 0x03C4U, 0x03B9U, 0U, 0U, 0U}, 3U},
    {{0x03C0U, 0x03B1U, 0x03C1U, 0x03B1U, 0U, 0U}, 4U},
    {{0x03C0U, 0x03B5U, 0x03C1U, 0x03B9U, 0U, 0U}, 4U},
    {{0x03C0U, 0x03B9U, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03C0U, 0x03BFU, 0x03B9U, 0x03B1U, 0U, 0U}, 4U},
    {{0x03C0U, 0x03BFU, 0x03B9U, 0x03B5U, 0x03C3U, 0U}, 5U},
    {{0x03C0U, 0x03BFU, 0x03B9U, 0x03BFU, 0U, 0U}, 4U},
    {{0x03C0U, 0x03BFU, 0x03B9U, 0x03BFU, 0x03B9U, 0U}, 5U},
    {{0x03C0U, 0x03BFU, 0x03B9U, 0x03BFU, 0x03C3U, 0U}, 5U},
    {{0x03C0U, 0x03BFU, 0x03C3U, 0x03B1U, 0U, 0U}, 4U},
    {{0x03C0U, 0x03BFU, 0x03C3U, 0x03BFU, 0U, 0U}, 4U},
    {{0x03C0U, 0x03BFU, 0x03C4U, 0x03B5U, 0U, 0U}, 4U},
    {{0x03C0U, 0x03BFU, 0x03C5U, 0U, 0U, 0U}, 3U},
    {{0x03C0U, 0x03C1U, 0x03BFU, 0x03C3U, 0U, 0U}, 4U},
    {{0x03C0U, 0x03C9U, 0x03C3U, 0U, 0U, 0U}, 3U},
    {{0x03C3U, 0x03B5U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03C3U, 0x03C4U, 0x03B1U, 0U, 0U, 0U}, 3U},
    {{0x03C3U, 0x03C4U, 0x03B7U, 0U, 0U, 0U}, 3U},
    {{0x03C3U, 0x03C4U, 0x03B7U, 0x03BDU, 0U, 0U}, 4U},
    {{0x03C3U, 0x03C4U, 0x03B9U, 0x03C3U, 0U, 0U}, 4U},
    {{0x03C3U, 0x03C4U, 0x03BFU, 0U, 0U, 0U}, 3U},
    {{0x03C3U, 0x03C4U, 0x03BFU, 0x03BDU, 0U, 0U}, 4U},
    {{0x03C3U, 0x03C4U, 0x03BFU, 0x03C5U, 0x03C3U, 0U}, 5U},
    {{0x03C4U, 0x03B1U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03C4U, 0x03B7U, 0x03BDU, 0U, 0U, 0U}, 3U},
    {{0x03C4U, 0x03B7U, 0x03C3U, 0U, 0U, 0U}, 3U},
    {{0x03C4U, 0x03B9U, 0U, 0U, 0U, 0U}, 2U},
    {{0x03C4U, 0x03B9U, 0x03C3U, 0U, 0U, 0U}, 3U},
    {{0x03C4U, 0x03BFU, 0U, 0U, 0U, 0U}, 2U},
    {{0x03C4U, 0x03BFU, 0x03BDU, 0U, 0U, 0U}, 3U},
    {{0x03C4U, 0x03BFU, 0x03C5U, 0U, 0U, 0U}, 3U},
    {{0x03C4U, 0x03BFU, 0x03C5U, 0x03C3U, 0U, 0U}, 4U},
    {{0x03C4U, 0x03C9U, 0x03BDU, 0U, 0U, 0U}, 3U},
    {{0x03C5U, 0x03C0U, 0x03B5U, 0x03C1U, 0U, 0U}, 4U},
    {{0x03C5U, 0x03C0U, 0x03BFU, 0U, 0U, 0U}, 3U},
    {{0x03C7U, 0x03C9U, 0x03C1U, 0x03B9U, 0x03C3U, 0U}, 5U},
    {{0x03C9U, 0x03C3U, 0U, 0U, 0U, 0U}, 2U}
};

static const uint8_t SR_LEX_SW_GREEK_OFF[26] = {
    0, 13, 13, 14, 17, 25, 25, 26, 27, 27, 30, 31, 37,
    38, 38, 45, 59, 59, 59, 67, 77, 79, 79, 80, 80, 81
};

static SR_INLINE int sr_lex_is_stopword_u16(const uint16_t *tok, size_t len) {
    if (len < 2U || len > 7U) {
        return 0;
    }
    uint16_t c0 = tok[0];
    if (c0 >= (uint16_t)'a' && c0 <= (uint16_t)'z') {
        unsigned bi = (unsigned)(c0 - (uint16_t)'a');
        unsigned lo = SR_LEX_SW_ASCII_OFF[bi];
        unsigned hi = SR_LEX_SW_ASCII_OFF[bi + 1U];
        for (unsigned idx = lo; idx < hi; ++idx) {
            if ((size_t)SR_LEX_SW_ASCII[idx].len != len) {
                continue;
            }
            const char *sw = SR_LEX_SW_ASCII[idx].s;
            int eq = 1;
            for (size_t k = 1U; k < len; ++k) {
                if (tok[k] != (uint16_t)(uint8_t)sw[k]) {
                    eq = 0;
                    break;
                }
            }
            if (eq) return 1;
        }
        return 0;
    }
    if (c0 >= 0x03B1U && c0 <= 0x03C9U && len <= 6U) {
        unsigned bi = (unsigned)(c0 - 0x03B1U);
        unsigned lo = SR_LEX_SW_GREEK_OFF[bi];
        unsigned hi = SR_LEX_SW_GREEK_OFF[bi + 1U];
        for (unsigned idx = lo; idx < hi; ++idx) {
            if ((size_t)SR_LEX_SW_GREEK[idx].len != len) {
                continue;
            }
            const uint16_t *sw = SR_LEX_SW_GREEK[idx].cp;
            int eq = 1;
            for (size_t k = 1U; k < len; ++k) {
                if (tok[k] != sw[k]) {
                    eq = 0;
                    break;
                }
            }
            if (eq) return 1;
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Exact Snowball English (Porter2) Stemmer (matching keyed_bm25.porter2_stem)
 * ------------------------------------------------------------------------- */

static SR_INLINE int sr_p2_is_vowel(uint8_t c) {
    return c == (uint8_t)'a' || c == (uint8_t)'e' || c == (uint8_t)'i'
        || c == (uint8_t)'o' || c == (uint8_t)'u' || c == (uint8_t)'y';
}

static SR_INLINE int sr_p2_has_vowel(const uint8_t *w, size_t n) {
    for (size_t i = 0U; i < n; ++i) {
        if (sr_p2_is_vowel(w[i])) return 1;
    }
    return 0;
}

static SR_INLINE int sr_p2_ends_short_syllable(const uint8_t *w, size_t n) {
    if (n == 2U) {
        return sr_p2_is_vowel(w[0]) && !sr_p2_is_vowel(w[1]);
    }
    if (n >= 3U) {
        uint8_t c = w[n - 1U];
        return !sr_p2_is_vowel(w[n - 3U])
            && sr_p2_is_vowel(w[n - 2U])
            && !sr_p2_is_vowel(c)
            && c != (uint8_t)'w' && c != (uint8_t)'x' && c != (uint8_t)'Y';
    }
    return 0;
}

static SR_INLINE size_t sr_p2_find_region(const uint8_t *w, size_t n, size_t start) {
    size_t i = start;
    while (i < n && !sr_p2_is_vowel(w[i])) ++i;
    while (i < n && sr_p2_is_vowel(w[i])) ++i;
    return (i < n) ? (i + 1U) : n;
}

static SR_INLINE int sr_p2_endswith(const uint8_t *w, size_t n, const char *suf, size_t slen) {
    if (n < slen) return 0;
    return memcmp(w + (n - slen), suf, slen) == 0;
}

static SR_INLINE int sr_p2_eq(const uint8_t *w, size_t n, const char *s, size_t slen) {
    return (n == slen) && (memcmp(w, s, slen) == 0);
}

static SR_INLINE int sr_p2_is_double(uint8_t a, uint8_t b_ch) {
    if (a != b_ch) return 0;
    return a == (uint8_t)'b' || a == (uint8_t)'d' || a == (uint8_t)'f'
        || a == (uint8_t)'g' || a == (uint8_t)'m' || a == (uint8_t)'n'
        || a == (uint8_t)'p' || a == (uint8_t)'r' || a == (uint8_t)'t';
}

static SR_INLINE int sr_p2_is_li_ending(uint8_t c) {
    return c == (uint8_t)'c' || c == (uint8_t)'d' || c == (uint8_t)'e'
        || c == (uint8_t)'g' || c == (uint8_t)'h' || c == (uint8_t)'k'
        || c == (uint8_t)'m' || c == (uint8_t)'n' || c == (uint8_t)'r'
        || c == (uint8_t)'t';
}

typedef struct {
    const char *word;
    uint8_t     wlen;
    const char *stem;
    uint8_t     slen;
} sr_p2_pair_t;

static const sr_p2_pair_t SR_P2_SPECIAL[18] = {
    {"skis", 4U, "ski", 3U},       {"skies", 5U, "sky", 3U},
    {"dying", 5U, "die", 3U},      {"lying", 5U, "lie", 3U},
    {"tying", 5U, "tie", 3U},      {"idly", 4U, "idl", 3U},
    {"gently", 6U, "gentl", 5U},   {"ugly", 4U, "ugli", 4U},
    {"early", 5U, "earli", 5U},    {"only", 4U, "onli", 4U},
    {"singly", 6U, "singl", 5U},   {"sky", 3U, "sky", 3U},
    {"news", 4U, "news", 4U},      {"howe", 4U, "howe", 4U},
    {"atlas", 5U, "atlas", 5U},    {"cosmos", 6U, "cosmos", 6U},
    {"bias", 4U, "bias", 4U},      {"andes", 5U, "andes", 5U}
};

static const sr_lex_sw_ascii_t SR_P2_POST_1A[8] = {
    {"inning", 6U},  {"outing", 6U},  {"canning", 7U}, {"herring", 7U},
    {"earring", 7U}, {"proceed", 7U}, {"exceed", 6U},  {"succeed", 7U}
};

static const sr_p2_pair_t SR_P2_STEP2[24] = {
    {"ational", 7U, "ate", 3U},  {"ization", 7U, "ize", 3U},
    {"fulness", 7U, "ful", 3U},  {"ousness", 7U, "ous", 3U},
    {"iveness", 7U, "ive", 3U},  {"tional", 6U, "tion", 4U},
    {"biliti", 6U, "ble", 3U},   {"lessli", 6U, "less", 4U},
    {"entli", 5U, "ent", 3U},    {"ation", 5U, "ate", 3U},
    {"alism", 5U, "al", 2U},     {"aliti", 5U, "al", 2U},
    {"ousli", 5U, "ous", 3U},    {"iviti", 5U, "ive", 3U},
    {"fulli", 5U, "ful", 3U},    {"enci", 4U, "ence", 4U},
    {"anci", 4U, "ance", 4U},    {"abli", 4U, "able", 4U},
    {"izer", 4U, "ize", 3U},     {"ator", 4U, "ate", 3U},
    {"alli", 4U, "al", 2U},      {"bli", 3U, "ble", 3U},
    {"ogi", 3U, "og", 2U},       {"li", 2U, "", 0U}
};

static const sr_p2_pair_t SR_P2_STEP3[9] = {
    {"ational", 7U, "ate", 3U},  {"tional", 6U, "tion", 4U},
    {"alize", 5U, "al", 2U},     {"icate", 5U, "ic", 2U},
    {"iciti", 5U, "ic", 2U},     {"ative", 5U, "", 0U},
    {"ical", 4U, "ic", 2U},      {"ness", 4U, "", 0U},
    {"ful", 3U, "", 0U}
};

static const sr_lex_sw_ascii_t SR_P2_STEP4[18] = {
    {"ement", 5U}, {"ance", 4U}, {"ence", 4U}, {"able", 4U},
    {"ible", 4U},  {"ment", 4U}, {"ant", 3U},  {"ent", 3U},
    {"ism", 3U},   {"ate", 3U},  {"iti", 3U},  {"ous", 3U},
    {"ive", 3U},   {"ize", 3U},  {"ion", 3U},  {"al", 2U},
    {"er", 2U},    {"ic", 2U}
};

/* Stem lowercase ASCII word (3 <= n <= SR_LEX_MAX_PORTER2_LEN) in place in `w` (capacity >= 256). */
static size_t sr_p2_stem_inplace(uint8_t *w, size_t n) {
    if (n <= 2U) {
        return n;
    }
    if (n <= 6U) {
        for (size_t i = 0U; i < 18U; ++i) {
            if (sr_p2_eq(w, n, SR_P2_SPECIAL[i].word, SR_P2_SPECIAL[i].wlen)) {
                memcpy(w, SR_P2_SPECIAL[i].stem, SR_P2_SPECIAL[i].slen);
                return SR_P2_SPECIAL[i].slen;
            }
        }
    }

    /* Mark consonant 'y' as 'Y' */
    if (w[0] == (uint8_t)'y') {
        w[0] = (uint8_t)'Y';
    }
    for (size_t i = 1U; i < n; ++i) {
        if (w[i] == (uint8_t)'y' && sr_p2_is_vowel(w[i - 1U])) {
            w[i] = (uint8_t)'Y';
        }
    }

    /* Regions R1 and R2 */
    size_t r1;
    if (n >= 5U && memcmp(w, "gener", 5U) == 0) {
        r1 = 5U;
    } else if (n >= 6U && memcmp(w, "commun", 6U) == 0) {
        r1 = 6U;
    } else if (n >= 5U && memcmp(w, "arsen", 5U) == 0) {
        r1 = 5U;
    } else {
        r1 = sr_p2_find_region(w, n, 0U);
    }
    size_t r2 = sr_p2_find_region(w, n, r1);

    /* Step 1a */
    if (sr_p2_endswith(w, n, "sses", 4U)) {
        n -= 2U;
    } else if (sr_p2_endswith(w, n, "ied", 3U) || sr_p2_endswith(w, n, "ies", 3U)) {
        if (n > 4U) {
            w[n - 3U] = (uint8_t)'i';
            n -= 2U;
        } else {
            w[n - 3U] = (uint8_t)'i';
            w[n - 2U] = (uint8_t)'e';
            n -= 1U;
        }
    } else if (sr_p2_endswith(w, n, "us", 2U) || sr_p2_endswith(w, n, "ss", 2U)) {
        /* no-op */
    } else if (n >= 2U && w[n - 1U] == (uint8_t)'s') {
        if (sr_p2_has_vowel(w, n - 2U)) {
            n -= 1U;
        }
    }

    if (n == 6U || n == 7U) {
        for (size_t i = 0U; i < 8U; ++i) {
            if (sr_p2_eq(w, n, SR_P2_POST_1A[i].s, SR_P2_POST_1A[i].len)) {
                for (size_t k = 0U; k < n; ++k) {
                    if (w[k] == (uint8_t)'Y') w[k] = (uint8_t)'y';
                }
                return n;
            }
        }
    }

    /* Step 1b */
    if (sr_p2_endswith(w, n, "eedly", 5U)) {
        if (n - 5U >= r1) {
            n -= 3U;
        }
    } else if (sr_p2_endswith(w, n, "eed", 3U)) {
        if (n - 3U >= r1) {
            n -= 1U;
        }
    } else {
        static const sr_lex_sw_ascii_t k_ed_ing[4] = {
            {"ingly", 5U}, {"edly", 4U}, {"ing", 3U}, {"ed", 2U}
        };
        for (size_t i = 0U; i < 4U; ++i) {
            size_t slen = k_ed_ing[i].len;
            if (sr_p2_endswith(w, n, k_ed_ing[i].s, slen)) {
                size_t stem_len = n - slen;
                if (sr_p2_has_vowel(w, stem_len)) {
                    n = stem_len;
                    if (sr_p2_endswith(w, n, "at", 2U)
                        || sr_p2_endswith(w, n, "bl", 2U)
                        || sr_p2_endswith(w, n, "iz", 2U)) {
                        w[n++] = (uint8_t)'e';
                    } else if (n >= 2U && sr_p2_is_double(w[n - 2U], w[n - 1U])) {
                        n -= 1U;
                    } else if (r1 >= n && sr_p2_ends_short_syllable(w, n)) {
                        w[n++] = (uint8_t)'e';
                    }
                }
                break;
            }
        }
    }

    /* Step 1c */
    if (n > 2U && (w[n - 1U] == (uint8_t)'y' || w[n - 1U] == (uint8_t)'Y') && !sr_p2_is_vowel(w[n - 2U])) {
        w[n - 1U] = (uint8_t)'i';
    }

    /* Step 2 */
    for (size_t i = 0U; i < 24U; ++i) {
        size_t slen = SR_P2_STEP2[i].wlen;
        if (sr_p2_endswith(w, n, SR_P2_STEP2[i].word, slen)) {
            size_t pos = n - slen;
            if (pos >= r1) {
                if (i == 22U) { /* "ogi" */
                    if (pos > 0U && w[pos - 1U] == (uint8_t)'l') {
                        memcpy(w + pos, SR_P2_STEP2[i].stem, SR_P2_STEP2[i].slen);
                        n = pos + SR_P2_STEP2[i].slen;
                    }
                } else if (i == 23U) { /* "li" */
                    if (pos > 0U && sr_p2_is_li_ending(w[pos - 1U])) {
                        n = pos;
                    }
                } else {
                    if (SR_P2_STEP2[i].slen > 0U) {
                        memcpy(w + pos, SR_P2_STEP2[i].stem, SR_P2_STEP2[i].slen);
                    }
                    n = pos + SR_P2_STEP2[i].slen;
                }
            }
            break;
        }
    }

    /* Step 3 */
    for (size_t i = 0U; i < 9U; ++i) {
        size_t slen = SR_P2_STEP3[i].wlen;
        if (sr_p2_endswith(w, n, SR_P2_STEP3[i].word, slen)) {
            size_t pos = n - slen;
            if (i == 5U) { /* "ative" */
                if (pos >= r2) {
                    n = pos;
                }
            } else if (pos >= r1) {
                if (SR_P2_STEP3[i].slen > 0U) {
                    memcpy(w + pos, SR_P2_STEP3[i].stem, SR_P2_STEP3[i].slen);
                }
                n = pos + SR_P2_STEP3[i].slen;
            }
            break;
        }
    }

    /* Step 4 */
    for (size_t i = 0U; i < 18U; ++i) {
        size_t slen = SR_P2_STEP4[i].len;
        if (sr_p2_endswith(w, n, SR_P2_STEP4[i].s, slen)) {
            size_t pos = n - slen;
            if (pos >= r2) {
                if (i == 14U) { /* "ion" */
                    if (pos > 0U && (w[pos - 1U] == (uint8_t)'s' || w[pos - 1U] == (uint8_t)'t')) {
                        n = pos;
                    }
                } else {
                    n = pos;
                }
            }
            break;
        }
    }

    /* Step 5 */
    if (n > 0U && w[n - 1U] == (uint8_t)'e') {
        size_t pos = n - 1U;
        if (pos >= r2 || (pos >= r1 && !sr_p2_ends_short_syllable(w, pos))) {
            n = pos;
        }
    } else if (n > 0U && w[n - 1U] == (uint8_t)'l') {
        size_t pos = n - 1U;
        if (pos >= r2 && pos > 0U && w[n - 2U] == (uint8_t)'l') {
            n = pos;
        }
    }

    for (size_t k = 0U; k < n; ++k) {
        if (w[k] == (uint8_t)'Y') w[k] = (uint8_t)'y';
    }
    return n;
}

/* -------------------------------------------------------------------------
 * Exact Regex Matchers (_DATE_RE, _LAW_NUM_RE, _EMBEDDED_LAW_NUM_RE, is_code_token)
 * ------------------------------------------------------------------------- */

static SR_INLINE int sr_lex_is_19_or_20(uint16_t a, uint16_t b_ch) {
    return (a == (uint16_t)'1' && b_ch == (uint16_t)'9')
        || (a == (uint16_t)'2' && b_ch == (uint16_t)'0');
}

/* ^\d{1,2}[/.]\d{1,2}[/.](?:19|20)\d{2}$ */
static int sr_lex_match_date(const uint16_t *s, size_t len, const uint8_t *flags_lut) {
    if (len < 8U || len > 10U) return 0;
    size_t i = 0U;
    size_t d1 = 0U;
    while (i < len && d1 < 2U && (sr_lex_flags_of(s[i], flags_lut) & SR_LEX_F_RE_DIGIT)) {
        ++i; ++d1;
    }
    if (d1 == 0U || i >= len || (s[i] != (uint16_t)'/' && s[i] != (uint16_t)'.')) return 0;
    ++i;
    size_t d2 = 0U;
    while (i < len && d2 < 2U && (sr_lex_flags_of(s[i], flags_lut) & SR_LEX_F_RE_DIGIT)) {
        ++i; ++d2;
    }
    if (d2 == 0U || i >= len || (s[i] != (uint16_t)'/' && s[i] != (uint16_t)'.')) return 0;
    ++i;
    if (i + 4U != len) return 0;
    if (!sr_lex_is_19_or_20(s[i], s[i + 1U])) return 0;
    if (!(sr_lex_flags_of(s[i + 2U], flags_lut) & SR_LEX_F_RE_DIGIT)) return 0;
    if (!(sr_lex_flags_of(s[i + 3U], flags_lut) & SR_LEX_F_RE_DIGIT)) return 0;
    return 1;
}

/* ^(?:\d{3,5}/(?:19|20)\d{2}|(?:19|20)\d{2}/\d{2,5})$ */
static int sr_lex_match_law_num(const uint16_t *s, size_t len, const uint8_t *flags_lut) {
    if (len < 7U || len > 10U) return 0;
    size_t slash = len;
    for (size_t i = 0U; i < len; ++i) {
        if (s[i] == (uint16_t)'/') {
            if (slash != len) return 0; /* >1 slash */
            slash = i;
        }
    }
    if (slash == len) return 0;
    size_t right_len = len - slash - 1U;
    /* Branch 1: \d{3,5}/(?:19|20)\d{2} */
    if (slash >= 3U && slash <= 5U && right_len == 4U) {
        int ok = sr_lex_is_19_or_20(s[slash + 1U], s[slash + 2U])
              && ((sr_lex_flags_of(s[slash + 3U], flags_lut) & SR_LEX_F_RE_DIGIT) != 0U)
              && ((sr_lex_flags_of(s[slash + 4U], flags_lut) & SR_LEX_F_RE_DIGIT) != 0U);
        for (size_t i = 0U; ok && i < slash; ++i) {
            if (!(sr_lex_flags_of(s[i], flags_lut) & SR_LEX_F_RE_DIGIT)) ok = 0;
        }
        if (ok) return 1;
    }
    /* Branch 2: (?:19|20)\d{2}/\d{2,5} */
    if (slash == 4U && right_len >= 2U && right_len <= 5U) {
        int ok = sr_lex_is_19_or_20(s[0], s[1])
              && ((sr_lex_flags_of(s[2], flags_lut) & SR_LEX_F_RE_DIGIT) != 0U)
              && ((sr_lex_flags_of(s[3], flags_lut) & SR_LEX_F_RE_DIGIT) != 0U);
        for (size_t i = slash + 1U; ok && i < len; ++i) {
            if (!(sr_lex_flags_of(s[i], flags_lut) & SR_LEX_F_RE_DIGIT)) ok = 0;
        }
        if (ok) return 1;
    }
    return 0;
}

static int sr_lex_is_code_token(const uint16_t *s, size_t len, const uint8_t *flags_lut) {
    int has_digit = 0;
    int has_alpha = 0;
    for (size_t i = 0U; i < len; ++i) {
        uint8_t fl = sr_lex_flags_of(s[i], flags_lut);
        if (fl & SR_LEX_F_DIGIT) has_digit = 1;
        if (fl & SR_LEX_F_ALPHA) has_alpha = 1;
    }
    if (!has_digit) return 0;
    if (sr_lex_match_date(s, len, flags_lut)) return 0;
    if (sr_lex_match_law_num(s, len, flags_lut)) return 1;
    return has_alpha;
}

/* Try next _EMBEDDED_LAW_NUM_RE match starting at or after *io_pos.
 * Returns 1 if matched ([*out_s, *out_e)), advancing *io_pos = *out_e. */
static int sr_lex_next_embedded_law(
    const uint16_t *s, size_t len, const uint8_t *flags_lut,
    size_t *io_pos, size_t *out_s, size_t *out_e
) {
    size_t pos = *io_pos;
    while (pos + 7U <= len) {
        if (!(sr_lex_flags_of(s[pos], flags_lut) & SR_LEX_F_RE_DIGIT)) {
            ++pos;
            continue;
        }
        /* Alt 1: \d{3,5}/(?:19|20)\d{2} */
        size_t d = 0U;
        while (pos + d < len && d < 6U && (sr_lex_flags_of(s[pos + d], flags_lut) & SR_LEX_F_RE_DIGIT)) {
            ++d;
        }
        if (d >= 3U && d <= 5U && pos + d + 5U <= len && s[pos + d] == (uint16_t)'/'
            && sr_lex_is_19_or_20(s[pos + d + 1U], s[pos + d + 2U])
            && (sr_lex_flags_of(s[pos + d + 3U], flags_lut) & SR_LEX_F_RE_DIGIT)
            && (sr_lex_flags_of(s[pos + d + 4U], flags_lut) & SR_LEX_F_RE_DIGIT)) {
            *out_s = pos;
            *out_e = pos + d + 5U;
            *io_pos = *out_e;
            return 1;
        }
        /* Alt 2: (?:19|20)\d{2}/\d{2,5} */
        if (sr_lex_is_19_or_20(s[pos], s[pos + 1U])
            && (sr_lex_flags_of(s[pos + 2U], flags_lut) & SR_LEX_F_RE_DIGIT)
            && (sr_lex_flags_of(s[pos + 3U], flags_lut) & SR_LEX_F_RE_DIGIT)
            && s[pos + 4U] == (uint16_t)'/') {
            size_t d2 = 0U;
            while (pos + 5U + d2 < len && d2 < 5U
                   && (sr_lex_flags_of(s[pos + 5U + d2], flags_lut) & SR_LEX_F_RE_DIGIT)) {
                ++d2;
            }
            if (d2 >= 2U) {
                *out_s = pos;
                *out_e = pos + 5U + d2;
                *io_pos = *out_e;
                return 1;
            }
        }
        ++pos;
    }
    *io_pos = len;
    return 0;
}

/* -------------------------------------------------------------------------
 * PEP-393 Unicode Snapshot & Folding into uint16_t Buffer
 * ------------------------------------------------------------------------- */

typedef struct {
    PyObject   *obj;      /* Py_INCREF'd while GIL released (NULL if non-str fallback) */
    const void *data;
    size_t      len_cp;   /* already clamped to max_input_chars */
    int         kind;     /* PyUnicode_1BYTE/2BYTE/4BYTE_KIND */
    uint8_t     is_ascii;
    uint8_t     valid;    /* 1 if str, 0 => must route to fallback_fn */
} sr_lex_str_snap_t;

/* Fold one snapshot into `dst[0..*out_len)`.
 * Returns SR_LEX_OK or SR_LEX_FALLBACK. */
static int sr_lex_fold_snap(
    const sr_lex_str_snap_t *snap,
    const uint8_t *fold_u16_bytes,
    const uint8_t *flags_u8_lut,
    uint16_t *dst,
    size_t *out_len,
    int *out_is_ascii,
    int *out_has_greek,
    int *out_has_cjk
) {
    if (!snap->valid) {
        return SR_LEX_FALLBACK;
    }
    size_t n = snap->len_cp;
    if (n == 0U) {
        *out_len = 0U;
        *out_is_ascii = 1;
        *out_has_greek = 0;
        *out_has_cjk = 0;
        return SR_LEX_OK;
    }
    if (snap->is_ascii) {
        const uint8_t *p = (const uint8_t *)snap->data;
        for (size_t i = 0U; i < n; ++i) {
            uint8_t ch = p[i];
            if (ch >= (uint8_t)'A' && ch <= (uint8_t)'Z') {
                ch = (uint8_t)(ch + 32U);
            }
            dst[i] = (uint16_t)ch;
        }
        *out_len = n;
        *out_is_ascii = 1;
        *out_has_greek = 0;
        *out_has_cjk = 0;
        return SR_LEX_OK;
    }
    if (fold_u16_bytes == NULL || flags_u8_lut == NULL) {
        return SR_LEX_FALLBACK;
    }

    size_t o = 0U;
    int all_ascii = 1;
    int has_greek = 0;
    int has_cjk = 0;
    const uint8_t *raw = (const uint8_t *)snap->data;

    if (snap->kind == PyUnicode_1BYTE_KIND) {
        for (size_t i = 0U; i < n; ++i) {
            uint16_t cp = (uint16_t)raw[i];
            uint16_t f = sr_lex_load_u16(fold_u16_bytes + (size_t)cp * 2U);
            if (f == SR_LEX_FOLD_FALLBACK) return SR_LEX_FALLBACK;
            if (f == SR_LEX_FOLD_DROP) continue;
            dst[o++] = f;
            if (f >= 128U) {
                all_ascii = 0;
                uint8_t fl = flags_u8_lut[f];
                if (fl & SR_LEX_F_GREEK_LOWER) has_greek = 1;
                if (fl & SR_LEX_F_CJK) has_cjk = 1;
            }
        }
    } else if (snap->kind == PyUnicode_2BYTE_KIND) {
        for (size_t i = 0U; i < n; ++i) {
            uint16_t cp = sr_lex_load_u16(raw + i * 2U);
            uint16_t f = sr_lex_load_u16(fold_u16_bytes + (size_t)cp * 2U);
            if (f == SR_LEX_FOLD_FALLBACK) return SR_LEX_FALLBACK;
            if (f == SR_LEX_FOLD_DROP) continue;
            dst[o++] = f;
            if (f >= 128U) {
                all_ascii = 0;
                uint8_t fl = flags_u8_lut[f];
                if (fl & SR_LEX_F_GREEK_LOWER) has_greek = 1;
                if (fl & SR_LEX_F_CJK) has_cjk = 1;
            }
        }
    } else if (snap->kind == PyUnicode_4BYTE_KIND) {
        for (size_t i = 0U; i < n; ++i) {
            uint32_t cp32 = sr_lex_load_u32(raw + i * 4U);
            if (cp32 >= 0x10000U) return SR_LEX_FALLBACK;
            uint16_t f = sr_lex_load_u16(fold_u16_bytes + (size_t)cp32 * 2U);
            if (f == SR_LEX_FOLD_FALLBACK) return SR_LEX_FALLBACK;
            if (f == SR_LEX_FOLD_DROP) continue;
            dst[o++] = f;
            if (f >= 128U) {
                all_ascii = 0;
                uint8_t fl = flags_u8_lut[f];
                if (fl & SR_LEX_F_GREEK_LOWER) has_greek = 1;
                if (fl & SR_LEX_F_CJK) has_cjk = 1;
            }
        }
    } else {
        return SR_LEX_FALLBACK;
    }

    *out_len = o;
    *out_is_ascii = all_ascii;
    *out_has_greek = has_greek;
    *out_has_cjk = has_cjk;
    return SR_LEX_OK;
}

/* -------------------------------------------------------------------------
 * Per-Doc Hash Table (KeyedBM25) & Token Set (LexBloom)
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t *keys;          /* [SR_LEX_DOC_HT_CAP] */
    uint8_t  *vals;          /* [SR_LEX_DOC_HT_CAP], 0 = empty, 1..255 = saturated tf */
    uint16_t *used_slots;    /* [SR_LEX_MAX_DOC_UNIQUE] */
    uint32_t  count;
    uint16_t *folded;        /* [folded_cap] */
    uint8_t  *utf8_buf;      /* [SR_LEX_UTF8_BUF_CAP] */
} sr_lex_bm25_ws_t;

static SR_INLINE void sr_lex_bm25_ws_clear(sr_lex_bm25_ws_t *ws) {
    uint32_t cnt = ws->count;
    for (uint32_t i = 0U; i < cnt; ++i) {
        ws->vals[ws->used_slots[i]] = 0U;
    }
    ws->count = 0U;
}

/* Insert/increment hash in per-doc table; returns SR_LEX_OK or SR_LEX_FALLBACK if > 8192 unique */
static SR_INLINE int sr_lex_bm25_ht_inc(sr_lex_bm25_ws_t *ws, uint64_t h) {
    uint32_t slot = (uint32_t)(h & (uint64_t)SR_LEX_DOC_HT_MASK);
    for (;;) {
        uint8_t v = ws->vals[slot];
        if (v == 0U) {
            if (ws->count >= SR_LEX_MAX_DOC_UNIQUE) {
                return SR_LEX_FALLBACK;
            }
            ws->keys[slot] = h;
            ws->vals[slot] = 1U;
            ws->used_slots[ws->count++] = (uint16_t)slot;
            return SR_LEX_OK;
        }
        if (ws->keys[slot] == h) {
            if (v < 255U) {
                ws->vals[slot] = (uint8_t)(v + 1U);
            }
            return SR_LEX_OK;
        }
        slot = (slot + 1U) & SR_LEX_DOC_HT_MASK;
    }
}

static SR_INLINE int sr_lex_bm25_emit_raw(
    sr_lex_bm25_ws_t *ws, const sr_b2b_key_t *bk, int is_code,
    const uint16_t *tok, size_t len
) {
    if (len > SR_LEX_MAX_TOK_CP) {
        return SR_LEX_FALLBACK;
    }
    ws->utf8_buf[0] = is_code ? (uint8_t)'C' : (uint8_t)'W';
    ws->utf8_buf[1] = (uint8_t)':';
    size_t ulen = sr_lex_u16_to_utf8(tok, len, ws->utf8_buf + 2U);
    uint64_t h = sr_b2b_hash_u64(bk, ws->utf8_buf, 2U + ulen);
    return sr_lex_bm25_ht_inc(ws, h);
}

static SR_INLINE int sr_lex_bm25_emit_u8_raw(
    sr_lex_bm25_ws_t *ws, const sr_b2b_key_t *bk, int is_code,
    const uint8_t *tok, size_t len
) {
    if (len + 2U > SR_LEX_UTF8_BUF_CAP) {
        return SR_LEX_FALLBACK;
    }
    ws->utf8_buf[0] = is_code ? (uint8_t)'C' : (uint8_t)'W';
    ws->utf8_buf[1] = (uint8_t)':';
    memcpy(ws->utf8_buf + 2U, tok, len);
    uint64_t h = sr_b2b_hash_u64(bk, ws->utf8_buf, 2U + len);
    return sr_lex_bm25_ht_inc(ws, h);
}

static int sr_lex_bm25_inc_word(
    sr_lex_bm25_ws_t *ws, const sr_b2b_key_t *bk, const uint16_t *tok, size_t len
) {
    if (len < 2U || sr_lex_is_stopword_u16(tok, len)) {
        return SR_LEX_OK;
    }
    if (len > SR_LEX_MAX_TOK_CP) {
        return SR_LEX_FALLBACK;
    }
    if (len >= 3U) {
        int all_ascii_alpha = 1;
        for (size_t i = 0U; i < len; ++i) {
            uint16_t c = tok[i];
            if (c < (uint16_t)'a' || c > (uint16_t)'z') {
                all_ascii_alpha = 0;
                break;
            }
        }
        if (all_ascii_alpha) {
            if (len > SR_LEX_MAX_PORTER2_LEN) {
                return SR_LEX_FALLBACK;
            }
            uint8_t stem[256];
            for (size_t i = 0U; i < len; ++i) {
                stem[i] = (uint8_t)tok[i];
            }
            size_t slen = sr_p2_stem_inplace(stem, len);
            if (slen < 2U) {
                return SR_LEX_OK;
            }
            return sr_lex_bm25_emit_u8_raw(ws, bk, 0, stem, slen);
        }
    }
    return sr_lex_bm25_emit_raw(ws, bk, 0, tok, len);
}

static SR_INLINE int sr_lex_bm25_inc_code(
    sr_lex_bm25_ws_t *ws, const sr_b2b_key_t *bk, const uint16_t *tok, size_t len
) {
    if (len < 2U || sr_lex_is_stopword_u16(tok, len)) {
        return SR_LEX_OK;
    }
    return sr_lex_bm25_emit_raw(ws, bk, 1, tok, len);
}

static int sr_lex_bm25_emit_code_subparts(
    sr_lex_bm25_ws_t *ws, const sr_b2b_key_t *bk, const uint16_t *tok, size_t len
) {
    int has_del = 0;
    for (size_t i = 0U; i < len; ++i) {
        if (sr_lex_is_delim(tok[i])) {
            has_del = 1;
            break;
        }
    }
    if (has_del) {
        size_t i = 0U;
        while (i < len) {
            while (i < len && sr_lex_is_delim(tok[i])) ++i;
            size_t s = i;
            while (i < len && !sr_lex_is_delim(tok[i])) ++i;
            size_t slen = i - s;
            if (slen >= 2U && !sr_lex_is_stopword_u16(tok + s, slen)) {
                int rc = sr_lex_bm25_inc_word(ws, bk, tok + s, slen);
                if (rc != SR_LEX_OK) return rc;
            }
        }
    } else {
        if (len >= 2U && !sr_lex_is_stopword_u16(tok, len)) {
            int rc = sr_lex_bm25_emit_raw(ws, bk, 0, tok, len);
            if (rc != SR_LEX_OK) return rc;
        }
    }
    return SR_LEX_OK;
}

/* -------------------------------------------------------------------------
 * Exact Greek Pre-Passes (shared helper logic for KeyedBM25 & LexBloom)
 * ------------------------------------------------------------------------- */

static SR_INLINE int sr_lex_u16_match_lit(
    const uint16_t *s, size_t len, size_t pos, const uint16_t *lit, size_t lit_len
) {
    if (pos + lit_len > len) return 0;
    for (size_t i = 0U; i < lit_len; ++i) {
        if (s[pos + i] != lit[i]) return 0;
    }
    return 1;
}

/* Helper: emit Greek prefix + num as UTF-8 into a KeyedBM25 workspace (word and/or code). */
static int sr_lex_bm25_emit_pref_num(
    sr_lex_bm25_ws_t *ws, const sr_b2b_key_t *bk,
    const uint16_t *pref, size_t plen, int add_dot,
    const uint16_t *num, size_t nlen,
    int emit_code, int emit_word_direct
) {
    size_t tot_cp = plen + (add_dot ? 1U : 0U) + nlen;
    if (tot_cp < 2U) return SR_LEX_OK;
    if (tot_cp > SR_LEX_MAX_TOK_CP) return SR_LEX_FALLBACK;
    /* None of the Greek legal/ordinal synthetic tokens are in _STOPWORDS (all contain digits or '.') */
    size_t o = 2U;
    o += sr_lex_u16_to_utf8(pref, plen, ws->utf8_buf + o);
    if (add_dot) {
        ws->utf8_buf[o++] = (uint8_t)'.';
    }
    o += sr_lex_u16_to_utf8(num, nlen, ws->utf8_buf + o);
    if (emit_code) {
        ws->utf8_buf[0] = (uint8_t)'C';
        ws->utf8_buf[1] = (uint8_t)':';
        uint64_t hc = sr_b2b_hash_u64(bk, ws->utf8_buf, o);
        int rc = sr_lex_bm25_ht_inc(ws, hc);
        if (rc != SR_LEX_OK) return rc;
    }
    if (emit_word_direct) {
        ws->utf8_buf[0] = (uint8_t)'W';
        ws->utf8_buf[1] = (uint8_t)':';
        uint64_t hw = sr_b2b_hash_u64(bk, ws->utf8_buf, o);
        int rc = sr_lex_bm25_ht_inc(ws, hw);
        if (rc != SR_LEX_OK) return rc;
    }
    return SR_LEX_OK;
}

/* Match Greek code-space pattern at `pos` (caller ensures word-start boundary at `pos`).
 * Pattern: \b(ν|πολ|δεδ|α|ε|φεκ|κυα|πδ|αρθρ\w*)\.?\s+(\d+(?:[-/.]\d+)?[α-ω]?)\b */
static int sr_lex_match_greek_code_space_at(
    const uint16_t *s, size_t n, const uint8_t *flags_lut, size_t pos,
    int *out_is_arthro, size_t *out_pref_len,
    size_t *out_num_s, size_t *out_num_e, size_t *out_match_e
) {
    static const uint16_t k_pol[3]   = {0x03C0U, 0x03BFU, 0x03BBU};
    static const uint16_t k_ded[3]   = {0x03B4U, 0x03B5U, 0x03B4U};
    static const uint16_t k_fek[3]   = {0x03C6U, 0x03B5U, 0x03BAU};
    static const uint16_t k_kya[3]   = {0x03BAU, 0x03C5U, 0x03B1U};
    static const uint16_t k_pd[2]    = {0x03C0U, 0x03B4U};
    static const uint16_t k_arthr[4] = {0x03B1U, 0x03C1U, 0x03B8U, 0x03C1U};

    uint16_t c0 = s[pos];
    size_t plen = 0U;
    int is_arthro = 0;

    if (c0 == 0x03BDU) { /* ν */
        plen = 1U;
    } else if (c0 == 0x03B5U) { /* ε */
        plen = 1U;
    } else if (c0 == 0x03B1U) { /* α OR αρθρ\w* */
        if (sr_lex_u16_match_lit(s, n, pos, k_arthr, 4U)) {
            plen = 4U;
            while (pos + plen < n && sr_lex_is_word_re(s[pos + plen], flags_lut)) {
                ++plen;
            }
            is_arthro = 1;
        } else {
            plen = 1U;
        }
    } else if (c0 == 0x03C0U) { /* πολ OR πδ */
        if (sr_lex_u16_match_lit(s, n, pos, k_pol, 3U)) {
            plen = 3U;
        } else if (sr_lex_u16_match_lit(s, n, pos, k_pd, 2U)) {
            plen = 2U;
        } else {
            return 0;
        }
    } else if (c0 == 0x03B4U && sr_lex_u16_match_lit(s, n, pos, k_ded, 3U)) {
        plen = 3U;
    } else if (c0 == 0x03C6U && sr_lex_u16_match_lit(s, n, pos, k_fek, 3U)) {
        plen = 3U;
    } else if (c0 == 0x03BAU && sr_lex_u16_match_lit(s, n, pos, k_kya, 3U)) {
        plen = 3U;
    } else {
        return 0;
    }

    size_t q = pos + plen;
    if (q < n && s[q] == (uint16_t)'.') {
        ++q;
    }
    size_t sp0 = q;
    while (q < n && (sr_lex_flags_of(s[q], flags_lut) & SR_LEX_F_SPACE)) {
        ++q;
    }
    if (q == sp0 || q >= n) return 0;

    /* (\d+(?:[-/.]\d+)?[α-ω]?)\b with exact Python backtracking out of (?:[-/.]\d+)? */
    size_t num_s = q;
    size_t d1_e = q;
    while (d1_e < n && (sr_lex_flags_of(s[d1_e], flags_lut) & SR_LEX_F_RE_DIGIT)) {
        ++d1_e;
    }
    if (d1_e == num_s) return 0;

    /* Try with optional [-/.]\d+ first (greedy) */
    if (d1_e + 1U < n
        && (s[d1_e] == (uint16_t)'-' || s[d1_e] == (uint16_t)'/' || s[d1_e] == (uint16_t)'.')
        && (sr_lex_flags_of(s[d1_e + 1U], flags_lut) & SR_LEX_F_RE_DIGIT)) {
        size_t d2_e = d1_e + 1U;
        while (d2_e < n && (sr_lex_flags_of(s[d2_e], flags_lut) & SR_LEX_F_RE_DIGIT)) {
            ++d2_e;
        }
        size_t cand_e = d2_e;
        if (cand_e < n && (sr_lex_flags_of(s[cand_e], flags_lut) & SR_LEX_F_GREEK_LOWER)) {
            ++cand_e;
        }
        if (cand_e == n || !sr_lex_is_word_re(s[cand_e], flags_lut)) {
            *out_is_arthro = is_arthro;
            *out_pref_len = plen;
            *out_num_s = num_s;
            *out_num_e = cand_e;
            *out_match_e = cand_e;
            return 1;
        }
        /* Backtrack optional [α-ω]? after d2_e (if d2_e itself were non-word next it'd have failed Greek check) */
        if (d2_e == n || !sr_lex_is_word_re(s[d2_e], flags_lut)) {
            *out_is_arthro = is_arthro;
            *out_pref_len = plen;
            *out_num_s = num_s;
            *out_num_e = d2_e;
            *out_match_e = d2_e;
            return 1;
        }
        /* Backtrack out of (?:[-/.]\d+)? to just d1_e: s[d1_e] is '-', '/', or '.' which is NOT \w -> \b succeeds! */
        *out_is_arthro = is_arthro;
        *out_pref_len = plen;
        *out_num_s = num_s;
        *out_num_e = d1_e;
        *out_match_e = d1_e;
        return 1;
    }

    /* Without [-/.]\d+: try optional [α-ω]? */
    size_t cand_e = d1_e;
    if (cand_e < n && (sr_lex_flags_of(s[cand_e], flags_lut) & SR_LEX_F_GREEK_LOWER)) {
        ++cand_e;
    }
    if (cand_e == n || !sr_lex_is_word_re(s[cand_e], flags_lut)) {
        *out_is_arthro = is_arthro;
        *out_pref_len = plen;
        *out_num_s = num_s;
        *out_num_e = cand_e;
        *out_match_e = cand_e;
        return 1;
    }
    return 0;
}

/* Match \b(\d{1,2})(ησ|η|οσ|ο|ον|ου|οι|εσ|ων|α)\b at `pos` (word-start boundary at `pos`). */
static int sr_lex_match_greek_ord_at(
    const uint16_t *s, size_t n, const uint8_t *flags_lut, size_t pos,
    size_t *out_dig_len, size_t *out_match_e
) {
    size_t d = 0U;
    while (pos + d < n && d < 3U && (sr_lex_flags_of(s[pos + d], flags_lut) & SR_LEX_F_RE_DIGIT)) {
        ++d;
    }
    if (d == 0U || d > 2U || pos + d >= n) return 0;

    size_t q = pos + d;
    uint16_t c1 = s[q];
    size_t suf_len = 0U;
    /* Check 2-char suffixes first, then 1-char suffixes (uniquely determined by trailing \b) */
    if (q + 1U < n) {
        uint16_t c2 = s[q + 1U];
        if ((c1 == 0x03B7U && c2 == 0x03C3U)       /* ησ */
            || (c1 == 0x03BFU && (c2 == 0x03C3U || c2 == 0x03BDU || c2 == 0x03C5U || c2 == 0x03B9U)) /* οσ,ον,ου,οι */
            || (c1 == 0x03B5U && c2 == 0x03C3U)    /* εσ */
            || (c1 == 0x03C9U && c2 == 0x03BDU)) { /* ων */
            if (q + 2U == n || !sr_lex_is_word_re(s[q + 2U], flags_lut)) {
                suf_len = 2U;
            }
        }
    }
    if (suf_len == 0U) {
        if (c1 == 0x03B7U || c1 == 0x03BFU || c1 == 0x03B1U) { /* η, ο, α */
            if (q + 1U == n || !sr_lex_is_word_re(s[q + 1U], flags_lut)) {
                suf_len = 1U;
            }
        }
    }
    if (suf_len == 0U) return 0;
    *out_dig_len = d;
    *out_match_e = q + suf_len;
    return 1;
}

/* Match \b(κατηγορια\w*|κλιμακι\w*|παρ|παραγρ\w*)\.?\s+(\d{1,2}[α-ω]?)\b at `pos`.
 * out_kind: 1 = κατηγορια, 2 = κλιμακιο, 3 = παρ. */
static int sr_lex_match_greek_class_at(
    const uint16_t *s, size_t n, const uint8_t *flags_lut, size_t pos,
    int *out_kind, size_t *out_num_s, size_t *out_num_e, size_t *out_match_e
) {
    static const uint16_t k_katig[9]  = {0x03BAU, 0x03B1U, 0x03C4U, 0x03B7U, 0x03B3U, 0x03BFU, 0x03C1U, 0x03B9U, 0x03B1U};
    static const uint16_t k_klim[7]   = {0x03BAU, 0x03BBU, 0x03B9U, 0x03BCU, 0x03B1U, 0x03BAU, 0x03B9U};
    static const uint16_t k_paragr[6] = {0x03C0U, 0x03B1U, 0x03C1U, 0x03B1U, 0x03B3U, 0x03C1U};
    static const uint16_t k_par[3]    = {0x03C0U, 0x03B1U, 0x03C1U};

    int kind = 0;
    size_t plen = 0U;
    uint16_t c0 = s[pos];
    if (c0 == 0x03BAU) {
        if (sr_lex_u16_match_lit(s, n, pos, k_katig, 9U)) {
            kind = 1;
            plen = 9U;
            while (pos + plen < n && sr_lex_is_word_re(s[pos + plen], flags_lut)) ++plen;
        } else if (sr_lex_u16_match_lit(s, n, pos, k_klim, 7U)) {
            kind = 2;
            plen = 7U;
            while (pos + plen < n && sr_lex_is_word_re(s[pos + plen], flags_lut)) ++plen;
        } else {
            return 0;
        }
    } else if (c0 == 0x03C0U) {
        if (sr_lex_u16_match_lit(s, n, pos, k_paragr, 6U)) {
            kind = 3;
            plen = 6U;
            while (pos + plen < n && sr_lex_is_word_re(s[pos + plen], flags_lut)) ++plen;
        } else if (sr_lex_u16_match_lit(s, n, pos, k_par, 3U)) {
            kind = 3;
            plen = 3U;
        } else {
            return 0;
        }
    } else {
        return 0;
    }

    size_t q = pos + plen;
    if (q < n && s[q] == (uint16_t)'.') ++q;
    size_t sp0 = q;
    while (q < n && (sr_lex_flags_of(s[q], flags_lut) & SR_LEX_F_SPACE)) ++q;
    if (q == sp0 || q >= n) return 0;

    size_t num_s = q;
    size_t d = 0U;
    while (q + d < n && d < 3U && (sr_lex_flags_of(s[q + d], flags_lut) & SR_LEX_F_RE_DIGIT)) {
        ++d;
    }
    if (d == 0U || d > 2U) return 0;
    size_t num_e = q + d;
    if (num_e < n && (sr_lex_flags_of(s[num_e], flags_lut) & SR_LEX_F_GREEK_LOWER)) {
        ++num_e;
    }
    if (num_e < n && sr_lex_is_word_re(s[num_e], flags_lut)) {
        return 0;
    }
    *out_kind = kind;
    *out_num_s = num_s;
    *out_num_e = num_e;
    *out_match_e = num_e;
    return 1;
}

/* -------------------------------------------------------------------------
 * Full KeyedBM25 Document Tokenizer (100% Parity with extract_bm25_tokens)
 * ------------------------------------------------------------------------- */

static int sr_lex_bm25_tokenize_doc(
    const sr_lex_str_snap_t *snap,
    const sr_b2b_key_t *bk,
    size_t max_tokens,
    const uint8_t *fold_u16_bytes,
    const uint8_t *flags_u8_lut,
    sr_lex_bm25_ws_t *ws,
    uint16_t *out_dl
) {
    static const uint16_t k_arthro[5]   = {0x03B1U, 0x03C1U, 0x03B8U, 0x03C1U, 0x03BFU};
    static const uint16_t k_ord[3]      = {(uint16_t)'o', (uint16_t)'r', (uint16_t)'d'};
    static const uint16_t k_katig[9]    = {0x03BAU, 0x03B1U, 0x03C4U, 0x03B7U, 0x03B3U, 0x03BFU, 0x03C1U, 0x03B9U, 0x03B1U};
    static const uint16_t k_klimakio[8] = {0x03BAU, 0x03BBU, 0x03B9U, 0x03BCU, 0x03B1U, 0x03BAU, 0x03B9U, 0x03BFU};
    static const uint16_t k_par[3]      = {0x03C0U, 0x03B1U, 0x03C1U};

    sr_lex_bm25_ws_clear(ws);
    if (max_tokens == 0U || (snap->valid && snap->len_cp == 0U)) {
        *out_dl = 0U;
        return SR_LEX_OK;
    }

    size_t flen = 0U;
    int is_ascii = 1;
    int has_greek = 0;
    int has_cjk = 0;
    if (sr_lex_fold_snap(snap, fold_u16_bytes, flags_u8_lut, ws->folded, &flen,
                         &is_ascii, &has_greek, &has_cjk) != SR_LEX_OK) {
        return SR_LEX_FALLBACK;
    }
    if (flen == 0U) {
        *out_dl = 0U;
        return SR_LEX_OK;
    }

    const uint16_t *s = ws->folded;
    const uint8_t *flut = is_ascii ? NULL : flags_u8_lut;

    /* Greek pre-passes (only possible when folded text contains Greek lowercase letters) */
    if (!is_ascii && has_greek) {
        /* 1. _GREEK_CODE_SPACE_RE */
        size_t pos = 0U;
        while (pos < flen) {
            if (sr_lex_is_word_re(s[pos], flut) && (pos == 0U || !sr_lex_is_word_re(s[pos - 1U], flut))) {
                int is_arthro = 0;
                size_t plen = 0U, num_s = 0U, num_e = 0U, match_e = 0U;
                if (sr_lex_match_greek_code_space_at(s, flen, flut, pos,
                                                     &is_arthro, &plen, &num_s, &num_e, &match_e)) {
                    int rc;
                    if (is_arthro) {
                        rc = sr_lex_bm25_emit_pref_num(ws, bk, k_arthro, 5U, 0, s + num_s, num_e - num_s, 1, 1);
                    } else {
                        rc = sr_lex_bm25_emit_pref_num(ws, bk, s + pos, plen, 1, s + num_s, num_e - num_s, 1, 0);
                    }
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                    pos = match_e;
                    continue;
                }
            }
            ++pos;
        }
        /* 2. _GREEK_ORD_RE */
        pos = 0U;
        while (pos < flen) {
            if ((sr_lex_flags_of(s[pos], flut) & SR_LEX_F_RE_DIGIT)
                && (pos == 0U || !sr_lex_is_word_re(s[pos - 1U], flut))) {
                size_t dig_len = 0U, match_e = 0U;
                if (sr_lex_match_greek_ord_at(s, flen, flut, pos, &dig_len, &match_e)) {
                    int rc = sr_lex_bm25_emit_pref_num(ws, bk, k_ord, 3U, 0, s + pos, dig_len, 1, 1);
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                    pos = match_e;
                    continue;
                }
            }
            ++pos;
        }
        /* 3. _GREEK_CLASS_RE */
        pos = 0U;
        while (pos < flen) {
            if ((s[pos] == 0x03BAU || s[pos] == 0x03C0U)
                && (pos == 0U || !sr_lex_is_word_re(s[pos - 1U], flut))) {
                int kind = 0;
                size_t num_s = 0U, num_e = 0U, match_e = 0U;
                if (sr_lex_match_greek_class_at(s, flen, flut, pos, &kind, &num_s, &num_e, &match_e)) {
                    size_t nlen = num_e - num_s;
                    int rc = SR_LEX_OK;
                    if (kind == 1) {
                        rc = sr_lex_bm25_emit_pref_num(ws, bk, k_katig, 9U, 0, s + num_s, nlen, 1, 1);
                        if (rc == SR_LEX_OK) {
                            rc = sr_lex_bm25_emit_pref_num(ws, bk, k_ord, 3U, 0, s + num_s, nlen, 1, 1);
                        }
                    } else if (kind == 2) {
                        rc = sr_lex_bm25_emit_pref_num(ws, bk, k_klimakio, 8U, 0, s + num_s, nlen, 1, 1);
                        if (rc == SR_LEX_OK) {
                            rc = sr_lex_bm25_emit_pref_num(ws, bk, k_ord, 3U, 0, s + num_s, nlen, 1, 1);
                        }
                    } else {
                        rc = sr_lex_bm25_emit_pref_num(ws, bk, k_par, 3U, 0, s + num_s, nlen, 1, 1);
                    }
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                    pos = match_e;
                    continue;
                }
            }
            ++pos;
        }
    }

    /* Main _TOK_CODE_RE scan: [^\W_]+(?:[-/._][^\W_]+)* */
    size_t total = 0U;
    size_t i = 0U;
    while (i < flen) {
        while (i < flen && !(sr_lex_flags_of(s[i], flut) & SR_LEX_F_WORD)) {
            ++i;
        }
        if (i >= flen) break;
        if (total >= max_tokens) break;

        size_t m_s = i;
        while (i < flen && (sr_lex_flags_of(s[i], flut) & SR_LEX_F_WORD)) {
            ++i;
        }
        while (i + 1U < flen && sr_lex_is_delim(s[i]) && (sr_lex_flags_of(s[i + 1U], flut) & SR_LEX_F_WORD)) {
            i += 2U;
            while (i < flen && (sr_lex_flags_of(s[i], flut) & SR_LEX_F_WORD)) {
                ++i;
            }
        }
        size_t m_len = i - m_s;
        if (m_len < 2U) continue;
        if (m_len > SR_LEX_MAX_TOK_CP) {
            sr_lex_bm25_ws_clear(ws);
            return SR_LEX_FALLBACK;
        }
        const uint16_t *m = s + m_s;
        if (sr_lex_is_stopword_u16(m, m_len)) continue;

        /* CJK handling (only possible when has_cjk) */
        if (!is_ascii && has_cjk) {
            int m_has_cjk = 0;
            for (size_t k = 0U; k < m_len; ++k) {
                if (sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK) {
                    m_has_cjk = 1;
                    break;
                }
            }
            if (m_has_cjk) {
                if (m_len <= 6U) {
                    int rc;
                    if (sr_lex_is_code_token(m, m_len, flut)) {
                        rc = sr_lex_bm25_inc_code(ws, bk, m, m_len);
                    } else {
                        rc = sr_lex_bm25_emit_raw(ws, bk, 0, m, m_len);
                    }
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                }
                /* CJK runs -> bigrams or single-char run */
                size_t k = 0U;
                while (k < m_len) {
                    while (k < m_len && !(sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                    if (k >= m_len) break;
                    size_t rs = k;
                    while (k < m_len && (sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                    size_t rlen = k - rs;
                    if (rlen >= 2U) {
                        for (size_t j = 0U; j + 1U < rlen; ++j) {
                            if (total >= max_tokens) break;
                            int rc = sr_lex_bm25_emit_raw(ws, bk, 0, m + rs + j, 2U);
                            if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                            ++total;
                        }
                    } else {
                        int rc = sr_lex_bm25_emit_raw(ws, bk, 0, m + rs, 1U);
                        if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                        ++total;
                    }
                    if (total >= max_tokens) break;
                }
                /* Non-CJK sub-segments from _CJK_SPLIT_RE.split(m) */
                k = 0U;
                while (k < m_len) {
                    while (k < m_len && (sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                    if (k >= m_len) break;
                    size_t ss = k;
                    while (k < m_len && !(sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                    size_t se = k;
                    while (ss < se && sr_lex_is_delim(m[ss])) ++ss;
                    while (se > ss && sr_lex_is_delim(m[se - 1U])) --se;
                    size_t sub_len = se - ss;
                    if (sub_len < 2U || sr_lex_is_stopword_u16(m + ss, sub_len)) continue;
                    const uint16_t *sub = m + ss;
                    if (sr_lex_is_code_token(sub, sub_len, flut)) {
                        int rc = sr_lex_bm25_inc_code(ws, bk, sub, sub_len);
                        if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                        size_t lp = 0U, ls = 0U, le = 0U;
                        while (sr_lex_next_embedded_law(sub, sub_len, flut, &lp, &ls, &le)) {
                            if (!(ls == 0U && le == sub_len)) {
                                rc = sr_lex_bm25_inc_code(ws, bk, sub + ls, le - ls);
                                if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                            }
                        }
                        rc = sr_lex_bm25_emit_code_subparts(ws, bk, sub, sub_len);
                        if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                    } else {
                        int rc = sr_lex_bm25_inc_word(ws, bk, sub, sub_len);
                        if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                        if (sub_len >= 4U) {
                            int sub_del = 0;
                            for (size_t d = 0U; d < sub_len; ++d) {
                                if (sr_lex_is_delim(sub[d])) { sub_del = 1; break; }
                            }
                            if (sub_del) {
                                size_t p = 0U;
                                while (p < sub_len) {
                                    while (p < sub_len && sr_lex_is_delim(sub[p])) ++p;
                                    size_t ps = p;
                                    while (p < sub_len && !sr_lex_is_delim(sub[p])) ++p;
                                    rc = sr_lex_bm25_inc_word(ws, bk, sub + ps, p - ps);
                                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                                }
                            }
                        }
                    }
                }
                continue;
            }
        }

        /* Non-CJK branches */
        if (sr_lex_is_code_token(m, m_len, flut)) {
            int rc = sr_lex_bm25_inc_code(ws, bk, m, m_len);
            if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
            size_t lp = 0U, ls = 0U, le = 0U;
            while (sr_lex_next_embedded_law(m, m_len, flut, &lp, &ls, &le)) {
                if (!(ls == 0U && le == m_len)) {
                    rc = sr_lex_bm25_inc_code(ws, bk, m + ls, le - ls);
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                }
            }
            rc = sr_lex_bm25_emit_code_subparts(ws, bk, m, m_len);
            if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
            ++total;
        } else if (sr_lex_match_date(m, m_len, flut)) {
            int rc = sr_lex_bm25_emit_raw(ws, bk, 0, m, m_len);
            if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
            size_t p = 0U;
            while (p < m_len) {
                while (p < m_len && sr_lex_is_delim(m[p])) ++p;
                size_t ps = p;
                while (p < m_len && !sr_lex_is_delim(m[p])) ++p;
                if (p - ps >= 2U) {
                    rc = sr_lex_bm25_emit_raw(ws, bk, 0, m + ps, p - ps);
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                }
            }
            ++total;
        } else {
            int has_del = 0;
            for (size_t k = 0U; k < m_len; ++k) {
                if (sr_lex_is_delim(m[k])) { has_del = 1; break; }
            }
            if (has_del) {
                int added_sub = 0;
                size_t p = 0U;
                while (p < m_len) {
                    while (p < m_len && sr_lex_is_delim(m[p])) ++p;
                    size_t ps = p;
                    while (p < m_len && !sr_lex_is_delim(m[p])) ++p;
                    size_t plen = p - ps;
                    if (plen >= 2U && !sr_lex_is_stopword_u16(m + ps, plen)) {
                        int rc = sr_lex_bm25_inc_word(ws, bk, m + ps, plen);
                        if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                        added_sub = 1;
                    }
                }
                if (!added_sub) {
                    int rc = sr_lex_bm25_emit_raw(ws, bk, 0, m, m_len);
                    if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                }
                ++total;
            } else {
                int rc = sr_lex_bm25_inc_word(ws, bk, m, m_len);
                if (rc != SR_LEX_OK) { sr_lex_bm25_ws_clear(ws); return SR_LEX_FALLBACK; }
                ++total;
            }
        }
    }

    if (total == 0U && ws->count > 0U) {
        total = 1U;
    }
    *out_dl = (total > 65535U) ? (uint16_t)65535U : (uint16_t)total;
    return SR_LEX_OK;
}

/* -------------------------------------------------------------------------
 * Full LexBloom Document Encoder (100% Parity with extract_lex_tokens)
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t *seen_h0;
    uint64_t *seen_h1;
    uint8_t  *seen_occ;
    uint32_t *seen_used;
    size_t    seen_cap;   /* power of 2 */
    size_t    seen_mask;
    size_t    count;
    size_t    max_tokens;
    uint16_t *folded;
    uint8_t  *utf8_buf;
} sr_lex_bloom_ws_t;

static SR_INLINE void sr_lex_bloom_ws_clear(sr_lex_bloom_ws_t *ws) {
    size_t cnt = ws->count;
    for (size_t i = 0U; i < cnt; ++i) {
        ws->seen_occ[ws->seen_used[i]] = 0U;
    }
    ws->count = 0U;
}

static SR_INLINE int sr_lex_bloom_add_utf8(
    sr_lex_bloom_ws_t *ws, const sr_b2b_key_t *bk,
    const uint8_t *utf8, size_t ulen,
    uint8_t *row_out, uint32_t bit_mask
) {
    if (ws->count >= ws->max_tokens) {
        return SR_LEX_OK;
    }
    uint64_t h0 = 0ULL, h1 = 0ULL;
    sr_b2b_hash_128(bk, utf8, ulen, &h0, &h1);
    size_t slot = (size_t)(h0 & (uint64_t)ws->seen_mask);
    for (;;) {
        if (!ws->seen_occ[slot]) {
            ws->seen_occ[slot] = 1U;
            ws->seen_h0[slot] = h0;
            ws->seen_h1[slot] = h1;
            ws->seen_used[ws->count++] = (uint32_t)slot;
            uint32_t b0 = (uint32_t)(h0 & 0xFFFFULL) & bit_mask;
            uint32_t b1 = (uint32_t)((h0 >> 16) & 0xFFFFULL) & bit_mask;
            uint32_t b2 = (uint32_t)((h0 >> 32) & 0xFFFFULL) & bit_mask;
            uint32_t b3 = (uint32_t)((h0 >> 48) & 0xFFFFULL) & bit_mask;
            row_out[b0 >> 3] |= (uint8_t)(1U << (b0 & 7U));
            row_out[b1 >> 3] |= (uint8_t)(1U << (b1 & 7U));
            row_out[b2 >> 3] |= (uint8_t)(1U << (b2 & 7U));
            row_out[b3 >> 3] |= (uint8_t)(1U << (b3 & 7U));
            return SR_LEX_OK;
        }
        if (ws->seen_h0[slot] == h0 && ws->seen_h1[slot] == h1) {
            return SR_LEX_OK;
        }
        slot = (slot + 1U) & ws->seen_mask;
    }
}

static SR_INLINE int sr_lex_bloom_add_u16(
    sr_lex_bloom_ws_t *ws, const sr_b2b_key_t *bk,
    const uint16_t *tok, size_t len,
    uint8_t *row_out, uint32_t bit_mask
) {
    if (len < 2U || ws->count >= ws->max_tokens || sr_lex_is_stopword_u16(tok, len)) {
        return SR_LEX_OK;
    }
    if (len > SR_LEX_MAX_TOK_CP) {
        return SR_LEX_FALLBACK;
    }
    size_t ulen = sr_lex_u16_to_utf8(tok, len, ws->utf8_buf);
    return sr_lex_bloom_add_utf8(ws, bk, ws->utf8_buf, ulen, row_out, bit_mask);
}

static int sr_lex_bloom_add_pref_num(
    sr_lex_bloom_ws_t *ws, const sr_b2b_key_t *bk,
    const uint16_t *pref, size_t plen, int add_dot,
    const uint16_t *num, size_t nlen,
    uint8_t *row_out, uint32_t bit_mask
) {
    size_t tot_cp = plen + (add_dot ? 1U : 0U) + nlen;
    if (tot_cp < 2U || ws->count >= ws->max_tokens) return SR_LEX_OK;
    if (tot_cp > SR_LEX_MAX_TOK_CP) return SR_LEX_FALLBACK;
    size_t o = sr_lex_u16_to_utf8(pref, plen, ws->utf8_buf);
    if (add_dot) ws->utf8_buf[o++] = (uint8_t)'.';
    o += sr_lex_u16_to_utf8(num, nlen, ws->utf8_buf + o);
    return sr_lex_bloom_add_utf8(ws, bk, ws->utf8_buf, o, row_out, bit_mask);
}

static int sr_lex_bloom_encode_doc(
    const sr_lex_str_snap_t *snap,
    const sr_b2b_key_t *bk,
    uint32_t n_bits,
    const uint8_t *fold_u16_bytes,
    const uint8_t *flags_u8_lut,
    sr_lex_bloom_ws_t *ws,
    uint8_t *row_out
) {
    static const uint16_t k_arthro[5]   = {0x03B1U, 0x03C1U, 0x03B8U, 0x03C1U, 0x03BFU};
    static const uint16_t k_ord[3]      = {(uint16_t)'o', (uint16_t)'r', (uint16_t)'d'};
    static const uint16_t k_katig[9]    = {0x03BAU, 0x03B1U, 0x03C4U, 0x03B7U, 0x03B3U, 0x03BFU, 0x03C1U, 0x03B9U, 0x03B1U};
    static const uint16_t k_klimakio[8] = {0x03BAU, 0x03BBU, 0x03B9U, 0x03BCU, 0x03B1U, 0x03BAU, 0x03B9U, 0x03BFU};
    static const uint16_t k_par[3]      = {0x03C0U, 0x03B1U, 0x03C1U};

    size_t n_bytes = (size_t)(n_bits >> 3);
    memset(row_out, 0, n_bytes);
    sr_lex_bloom_ws_clear(ws);

    if (ws->max_tokens == 0U || (snap->valid && snap->len_cp == 0U)) {
        return SR_LEX_OK;
    }

    size_t flen = 0U;
    int is_ascii = 1;
    int has_greek = 0;
    int has_cjk = 0;
    if (sr_lex_fold_snap(snap, fold_u16_bytes, flags_u8_lut, ws->folded, &flen,
                         &is_ascii, &has_greek, &has_cjk) != SR_LEX_OK) {
        return SR_LEX_FALLBACK;
    }
    if (flen == 0U) {
        return SR_LEX_OK;
    }

    uint32_t bit_mask = n_bits - 1U;
    const uint16_t *s = ws->folded;
    const uint8_t *flut = is_ascii ? NULL : flags_u8_lut;

    if (!is_ascii && has_greek) {
        /* 1. _GREEK_CODE_SPACE_RE */
        size_t pos = 0U;
        while (pos < flen && ws->count < ws->max_tokens) {
            if (sr_lex_is_word_re(s[pos], flut) && (pos == 0U || !sr_lex_is_word_re(s[pos - 1U], flut))) {
                int is_arthro = 0;
                size_t plen = 0U, num_s = 0U, num_e = 0U, match_e = 0U;
                if (sr_lex_match_greek_code_space_at(s, flen, flut, pos,
                                                     &is_arthro, &plen, &num_s, &num_e, &match_e)) {
                    int rc;
                    if (is_arthro) {
                        rc = sr_lex_bloom_add_pref_num(ws, bk, k_arthro, 5U, 0, s + num_s, num_e - num_s, row_out, bit_mask);
                    } else {
                        rc = sr_lex_bloom_add_pref_num(ws, bk, s + pos, plen, 1, s + num_s, num_e - num_s, row_out, bit_mask);
                        if (rc == SR_LEX_OK) {
                            rc = sr_lex_bloom_add_u16(ws, bk, s + num_s, num_e - num_s, row_out, bit_mask);
                        }
                    }
                    if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                    pos = match_e;
                    continue;
                }
            }
            ++pos;
        }
        /* 2. _GREEK_ORD_RE */
        pos = 0U;
        while (pos < flen && ws->count < ws->max_tokens) {
            if ((sr_lex_flags_of(s[pos], flut) & SR_LEX_F_RE_DIGIT)
                && (pos == 0U || !sr_lex_is_word_re(s[pos - 1U], flut))) {
                size_t dig_len = 0U, match_e = 0U;
                if (sr_lex_match_greek_ord_at(s, flen, flut, pos, &dig_len, &match_e)) {
                    int rc = sr_lex_bloom_add_pref_num(ws, bk, k_ord, 3U, 0, s + pos, dig_len, row_out, bit_mask);
                    if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                    pos = match_e;
                    continue;
                }
            }
            ++pos;
        }
        /* 3. _GREEK_CLASS_RE */
        pos = 0U;
        while (pos < flen && ws->count < ws->max_tokens) {
            if ((s[pos] == 0x03BAU || s[pos] == 0x03C0U)
                && (pos == 0U || !sr_lex_is_word_re(s[pos - 1U], flut))) {
                int kind = 0;
                size_t num_s = 0U, num_e = 0U, match_e = 0U;
                if (sr_lex_match_greek_class_at(s, flen, flut, pos, &kind, &num_s, &num_e, &match_e)) {
                    size_t nlen = num_e - num_s;
                    int rc = SR_LEX_OK;
                    if (kind == 1) {
                        rc = sr_lex_bloom_add_pref_num(ws, bk, k_katig, 9U, 0, s + num_s, nlen, row_out, bit_mask);
                        if (rc == SR_LEX_OK) {
                            rc = sr_lex_bloom_add_pref_num(ws, bk, k_ord, 3U, 0, s + num_s, nlen, row_out, bit_mask);
                        }
                    } else if (kind == 2) {
                        rc = sr_lex_bloom_add_pref_num(ws, bk, k_klimakio, 8U, 0, s + num_s, nlen, row_out, bit_mask);
                        if (rc == SR_LEX_OK) {
                            rc = sr_lex_bloom_add_pref_num(ws, bk, k_ord, 3U, 0, s + num_s, nlen, row_out, bit_mask);
                        }
                    } else {
                        rc = sr_lex_bloom_add_pref_num(ws, bk, k_par, 3U, 0, s + num_s, nlen, row_out, bit_mask);
                    }
                    if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                    pos = match_e;
                    continue;
                }
            }
            ++pos;
        }
    }

    size_t i = 0U;
    while (i < flen && ws->count < ws->max_tokens) {
        while (i < flen && !(sr_lex_flags_of(s[i], flut) & SR_LEX_F_WORD)) ++i;
        if (i >= flen) break;

        size_t m_s = i;
        while (i < flen && (sr_lex_flags_of(s[i], flut) & SR_LEX_F_WORD)) ++i;
        while (i + 1U < flen && sr_lex_is_delim(s[i]) && (sr_lex_flags_of(s[i + 1U], flut) & SR_LEX_F_WORD)) {
            i += 2U;
            while (i < flen && (sr_lex_flags_of(s[i], flut) & SR_LEX_F_WORD)) ++i;
        }
        size_t m_len = i - m_s;
        if (m_len > SR_LEX_MAX_TOK_CP) {
            sr_lex_bloom_ws_clear(ws);
            return SR_LEX_FALLBACK;
        }
        const uint16_t *m = s + m_s;

        /* Unconditional embedded law numbers first (matching lexbloom.py) */
        size_t lp = 0U, ls = 0U, le = 0U;
        while (sr_lex_next_embedded_law(m, m_len, flut, &lp, &ls, &le)) {
            int rc = sr_lex_bloom_add_u16(ws, bk, m + ls, le - ls, row_out, bit_mask);
            if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
        }

        int m_has_cjk = 0;
        if (!is_ascii && has_cjk) {
            for (size_t k = 0U; k < m_len; ++k) {
                if (sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK) { m_has_cjk = 1; break; }
            }
        }

        if (m_has_cjk) {
            if (m_len <= 6U) {
                int rc = sr_lex_bloom_add_u16(ws, bk, m, m_len, row_out, bit_mask);
                if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
            }
            size_t k = 0U;
            while (k < m_len) {
                while (k < m_len && !(sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                if (k >= m_len) break;
                size_t rs = k;
                while (k < m_len && (sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                size_t rlen = k - rs;
                if (rlen >= 2U) {
                    for (size_t j = 0U; j + 1U < rlen; ++j) {
                        int rc = sr_lex_bloom_add_u16(ws, bk, m + rs + j, 2U, row_out, bit_mask);
                        if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                        if (ws->count >= ws->max_tokens) break;
                    }
                }
            }
            k = 0U;
            while (k < m_len) {
                while (k < m_len && (sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                if (k >= m_len) break;
                size_t ss = k;
                while (k < m_len && !(sr_lex_flags_of(m[k], flut) & SR_LEX_F_CJK)) ++k;
                size_t se = k;
                while (ss < se && sr_lex_is_delim(m[ss])) ++ss;
                while (se > ss && sr_lex_is_delim(m[se - 1U])) --se;
                size_t sub_len = se - ss;
                if (sub_len > 0U) {
                    const uint16_t *sub = m + ss;
                    int rc = sr_lex_bloom_add_u16(ws, bk, sub, sub_len, row_out, bit_mask);
                    if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                    if (sub_len >= 4U) {
                        int sdel = 0;
                        for (size_t d = 0U; d < sub_len; ++d) {
                            if (sr_lex_is_delim(sub[d])) { sdel = 1; break; }
                        }
                        if (sdel) {
                            size_t p = 0U;
                            while (p < sub_len) {
                                while (p < sub_len && sr_lex_is_delim(sub[p])) ++p;
                                size_t ps = p;
                                while (p < sub_len && !sr_lex_is_delim(sub[p])) ++p;
                                rc = sr_lex_bloom_add_u16(ws, bk, sub + ps, p - ps, row_out, bit_mask);
                                if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                            }
                        }
                    }
                }
            }
        } else {
            int rc = sr_lex_bloom_add_u16(ws, bk, m, m_len, row_out, bit_mask);
            if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
            if (m_len >= 4U) {
                int mdel = 0;
                for (size_t d = 0U; d < m_len; ++d) {
                    if (sr_lex_is_delim(m[d])) { mdel = 1; break; }
                }
                if (mdel) {
                    size_t p = 0U;
                    while (p < m_len) {
                        while (p < m_len && sr_lex_is_delim(m[p])) ++p;
                        size_t ps = p;
                        while (p < m_len && !sr_lex_is_delim(m[p])) ++p;
                        rc = sr_lex_bloom_add_u16(ws, bk, m + ps, p - ps, row_out, bit_mask);
                        if (rc != SR_LEX_OK) { sr_lex_bloom_ws_clear(ws); return SR_LEX_FALLBACK; }
                    }
                }
            }
        }
    }

    sr_lex_bloom_ws_clear(ws);
    return SR_LEX_OK;
}

/* -------------------------------------------------------------------------
 * Posting Records, Iterative Introsort (Zero Recursion, Zero Malloc), BMW Encoder
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t hash;
    uint32_t doc_id;
    uint8_t  tf;
    uint8_t  pad[3];
} sr_lex_post_t;

typedef struct {
    uint32_t doc_id;
    uint8_t  tf;
    uint8_t  pad[3];
} sr_lex_doc_tf_t;

static SR_INLINE int sr_lex_post_lt(sr_lex_post_t a, sr_lex_post_t b_item) {
    return (a.hash < b_item.hash) || (a.hash == b_item.hash && a.doc_id < b_item.doc_id);
}

static void sr_lex_heapsort_posts(sr_lex_post_t *a, size_t n) {
    if (n <= 1U) return;
    for (size_t start = n >> 1; start > 0U; ) {
        --start;
        size_t root = start;
        sr_lex_post_t val = a[root];
        for (;;) {
            size_t child = (root << 1) + 1U;
            if (child >= n) break;
            if (child + 1U < n && sr_lex_post_lt(a[child], a[child + 1U])) {
                ++child;
            }
            if (!sr_lex_post_lt(val, a[child])) break;
            a[root] = a[child];
            root = child;
        }
        a[root] = val;
    }
    for (size_t end = n; end > 1U; ) {
        --end;
        sr_lex_post_t tmp = a[end];
        a[end] = a[0];
        size_t root = 0U;
        for (;;) {
            size_t child = (root << 1) + 1U;
            if (child >= end) break;
            if (child + 1U < end && sr_lex_post_lt(a[child], a[child + 1U])) {
                ++child;
            }
            if (!sr_lex_post_lt(tmp, a[child])) break;
            a[root] = a[child];
            root = child;
        }
        a[root] = tmp;
    }
}

/* Iterative introsort for sr_lex_post_t by (hash ASC, doc_id ASC): O(n log n) worst case, <= 1.2 KiB stack */
static void sr_lex_sort_posts(sr_lex_post_t *a, size_t n) {
    if (n <= 1U) return;
    size_t st_lo[64];
    size_t st_hi[64];
    unsigned st_depth[64];
    int top = 0;

    unsigned max_d = 0U;
    for (size_t t = n; t > 1U; t >>= 1) ++max_d;
    max_d = (max_d << 1) + 2U;

    size_t lo = 0U, hi = n;
    unsigned depth = max_d;

    for (;;) {
        size_t len = hi - lo;
        if (len <= 24U) {
            for (size_t i = lo + 1U; i < hi; ++i) {
                sr_lex_post_t key = a[i];
                size_t j = i;
                while (j > lo && sr_lex_post_lt(key, a[j - 1U])) {
                    a[j] = a[j - 1U];
                    --j;
                }
                a[j] = key;
            }
            if (top == 0) break;
            --top;
            lo = st_lo[top];
            hi = st_hi[top];
            depth = st_depth[top];
            continue;
        }
        if (depth == 0U) {
            sr_lex_heapsort_posts(a + lo, len);
            if (top == 0) break;
            --top;
            lo = st_lo[top];
            hi = st_hi[top];
            depth = st_depth[top];
            continue;
        }
        --depth;
        /* Median-of-three pivot */
        size_t mid = lo + (len >> 1);
        size_t last = hi - 1U;
        if (sr_lex_post_lt(a[mid], a[lo]))   { sr_lex_post_t t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (sr_lex_post_lt(a[last], a[lo]))  { sr_lex_post_t t = a[lo]; a[lo] = a[last]; a[last] = t; }
        if (sr_lex_post_lt(a[last], a[mid])) { sr_lex_post_t t = a[mid]; a[mid] = a[last]; a[last] = t; }
        sr_lex_post_t pivot = a[mid];

        /* Hoare partition */
        size_t i = lo;
        size_t j = hi - 1U;
        for (;;) {
            while (sr_lex_post_lt(a[i], pivot)) ++i;
            while (sr_lex_post_lt(pivot, a[j])) --j;
            if (i >= j) break;
            sr_lex_post_t t = a[i];
            a[i] = a[j];
            a[j] = t;
            ++i;
            --j;
        }
        size_t split = j + 1U;
        size_t left_n = split - lo;
        size_t right_n = hi - split;
        /* Push larger side, loop on smaller side => guaranteed stack <= 64 */
        if (left_n > right_n) {
            if (left_n > 1U && top < 64) {
                st_lo[top] = lo; st_hi[top] = split; st_depth[top] = depth; ++top;
            }
            lo = split;
        } else {
            if (right_n > 1U && top < 64) {
                st_lo[top] = split; st_hi[top] = hi; st_depth[top] = depth; ++top;
            }
            hi = split;
        }
    }
}

/* Sort per-doc (hash, tf) pairs by ascending hash for 100% deterministic 1T==4T==8T order */
typedef struct {
    uint64_t hash;
    uint8_t  tf;
    uint8_t  pad[7];
} sr_lex_ht_item_t;

static void sr_lex_sort_ht_items(sr_lex_ht_item_t *a, size_t n) {
    if (n <= 1U) return;
    size_t st_lo[32];
    size_t st_hi[32];
    int top = 0;
    size_t lo = 0U, hi = n;
    for (;;) {
        size_t len = hi - lo;
        if (len <= 20U) {
            for (size_t i = lo + 1U; i < hi; ++i) {
                sr_lex_ht_item_t key = a[i];
                size_t j = i;
                while (j > lo && key.hash < a[j - 1U].hash) {
                    a[j] = a[j - 1U];
                    --j;
                }
                a[j] = key;
            }
            if (top == 0) break;
            --top;
            lo = st_lo[top];
            hi = st_hi[top];
            continue;
        }
        size_t mid = lo + (len >> 1);
        size_t last = hi - 1U;
        if (a[mid].hash < a[lo].hash)   { sr_lex_ht_item_t t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[last].hash < a[lo].hash)  { sr_lex_ht_item_t t = a[lo]; a[lo] = a[last]; a[last] = t; }
        if (a[last].hash < a[mid].hash) { sr_lex_ht_item_t t = a[mid]; a[mid] = a[last]; a[last] = t; }
        uint64_t pivot = a[mid].hash;
        size_t i = lo, j = last;
        for (;;) {
            while (a[i].hash < pivot) ++i;
            while (pivot < a[j].hash) --j;
            if (i >= j) break;
            sr_lex_ht_item_t t = a[i]; a[i] = a[j]; a[j] = t;
            ++i; --j;
        }
        size_t split = j + 1U;
        if (split - lo > hi - split) {
            if (split - lo > 1U && top < 32) { st_lo[top] = lo; st_hi[top] = split; ++top; }
            lo = split;
        } else {
            if (hi - split > 1U && top < 32) { st_lo[top] = split; st_hi[top] = hi; ++top; }
            hi = split;
        }
    }
}

static SR_INLINE size_t sr_lex_varint_len(uint64_t v) {
    size_t c = 1U;
    while (v >= 0x80ULL) {
        v >>= 7;
        ++c;
    }
    return c;
}

static SR_INLINE size_t sr_lex_bmw_block_size_posts(const sr_lex_post_t *blk, size_t n_docs) {
    size_t pay = 0U;
    int64_t prev = -1;
    for (size_t i = 0U; i < n_docs; ++i) {
        uint64_t delta = (uint64_t)((int64_t)blk[i].doc_id - prev - 1);
        prev = (int64_t)blk[i].doc_id;
        uint8_t tf = (blk[i].tf < 1U) ? 1U : blk[i].tf;
        uint64_t flag = (tf > 1U) ? 1ULL : 0ULL;
        pay += sr_lex_varint_len((delta << 1) | flag) + (size_t)flag;
    }
    return 8U + pay;
}

static SR_INLINE size_t sr_lex_bmw_block_size_dt(const sr_lex_doc_tf_t *blk, size_t n_docs) {
    size_t pay = 0U;
    int64_t prev = -1;
    for (size_t i = 0U; i < n_docs; ++i) {
        uint64_t delta = (uint64_t)((int64_t)blk[i].doc_id - prev - 1);
        prev = (int64_t)blk[i].doc_id;
        uint8_t tf = (blk[i].tf < 1U) ? 1U : blk[i].tf;
        uint64_t flag = (tf > 1U) ? 1ULL : 0ULL;
        pay += sr_lex_varint_len((delta << 1) | flag) + (size_t)flag;
    }
    return 8U + pay;
}

/* Exact IEEE-754 unfused BMW block encoder (bit-exact parity with keyed_bm25._encode_bmw_block) */
static SR_NOINLINE size_t sr_lex_encode_bmw_block_dt(
    const sr_lex_doc_tf_t *blk, size_t n_docs,
    const uint8_t *dl_u16_bytes,
    double k1, double b_val, double avgdl,
    uint8_t *dst
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    double k1_p1 = k1 + 1.0;
    double one_m_b = 1.0 - b_val;
    double avgdl_c = (avgdl < 1.0) ? 1.0 : avgdl;
    double inv_avgdl = b_val / avgdl_c;
    double max_tf_norm = 0.0;
    int64_t prev = -1;
    uint8_t *p = dst + 8U;

    for (size_t i = 0U; i < n_docs; ++i) {
        uint32_t doc_id = blk[i].doc_id;
        uint8_t tf = (blk[i].tf < 1U) ? 1U : blk[i].tf;
        uint16_t dl = sr_lex_load_u16(dl_u16_bytes + (size_t)doc_id * 2U);
        double tf_d = (double)tf;
        double dl_d = (double)dl;
        double dl_term = dl_d * inv_avgdl;
        double norm_part = one_m_b + dl_term;
        double k1_norm = k1 * norm_part;
        double denom = tf_d + k1_norm;
        double tf_norm = (tf_d * k1_p1) / denom;
        if (tf_norm > max_tf_norm) {
            max_tf_norm = tf_norm;
        }
        uint64_t delta = (uint64_t)((int64_t)doc_id - prev - 1);
        prev = (int64_t)doc_id;
        uint64_t flag = (tf > 1U) ? 1ULL : 0ULL;
        uint64_t v = (delta << 1) | flag;
        while (v >= 0x80ULL) {
            *p++ = (uint8_t)((v & 0x7FULL) | 0x80ULL);
            v >>= 7;
        }
        *p++ = (uint8_t)v;
        if (flag != 0ULL) {
            *p++ = tf;
        }
    }

    size_t pay_len = (size_t)(p - (dst + 8U));
    uint32_t max_doc_id = blk[n_docs - 1U].doc_id;
    double scaled = (255.0 * max_tf_norm) / k1_p1;
    double cval = ceil(scaled);
    uint8_t max_q8 = (cval >= 255.0) ? (uint8_t)255U : ((cval <= 0.0) ? (uint8_t)0U : (uint8_t)cval);

    sr_lex_store_u32(dst + 0U, max_doc_id);
    dst[4] = max_q8;
    dst[5] = (uint8_t)n_docs;
    sr_lex_store_u16(dst + 6U, (uint16_t)pay_len);
    return 8U + pay_len;
}

static SR_NOINLINE size_t sr_lex_encode_bmw_block_posts(
    const sr_lex_post_t *blk, size_t n_docs,
    const uint8_t *dl_u16_bytes,
    double k1, double b_val, double avgdl,
    uint8_t *dst
) {
    sr_lex_doc_tf_t tmp[SR_LEX_BMW_BLOCK_SIZE];
    for (size_t i = 0U; i < n_docs; ++i) {
        tmp[i].doc_id = blk[i].doc_id;
        tmp[i].tf = blk[i].tf;
    }
    return sr_lex_encode_bmw_block_dt(tmp, n_docs, dl_u16_bytes, k1, b_val, avgdl, dst);
}

/* -------------------------------------------------------------------------
 * Shared Parallel Chunked Tokenization Driver (Zero Malloc Under g_owner_mu)
 * ------------------------------------------------------------------------- */

typedef struct {
    const sr_lex_str_snap_t *snaps;
    const sr_b2b_key_t      *bk;
    const uint8_t           *fold_u16_bytes;
    const uint8_t           *flags_u8_lut;
    size_t                   max_tokens;
    size_t                   c0;
    size_t                   c1;
    uint32_t                 start_rid;
    int                      sort_within_doc;
    sr_lex_bm25_ws_t        *workers;
    sr_lex_ht_item_t        *worker_sort_bufs; /* [plan_t * SR_LEX_MAX_DOC_UNIQUE] */
    sr_lex_post_t           *chunk_posts;      /* contiguous chunk slab */
    size_t                   slab_off[SR_MAX_THREADS + 1];
    size_t                   out_len[SR_MAX_THREADS];
    uint16_t                *dl_u16;
    uint8_t                 *fallback_flags;
    sr_atomic_i32_t          any_overflow;
} sr_lex_tok_chunk_ctx_t;

static void sr_lex_task_tokenize_chunk(void *raw, int tid, int n_threads) {
    sr_lex_tok_chunk_ctx_t *ctx = (sr_lex_tok_chunk_ctx_t *)raw;
    size_t n_chunk = ctx->c1 - ctx->c0;
    size_t s0 = 0U, s1 = 0U;
    sr_partition_range(n_chunk, tid, n_threads, &s0, &s1);

    sr_lex_bm25_ws_t *ws = &ctx->workers[tid];
    sr_lex_ht_item_t *sbuf = ctx->worker_sort_bufs + (size_t)tid * SR_LEX_MAX_DOC_UNIQUE;
    size_t cap = ctx->slab_off[tid + 1] - ctx->slab_off[tid];
    sr_lex_post_t *dst = ctx->chunk_posts + ctx->slab_off[tid];
    size_t written = 0U;

    for (size_t k = s0; k < s1; ++k) {
        if (sr_atomic_load_i32_acq(&ctx->any_overflow) != 0) {
            break;
        }
        size_t doc_i = ctx->c0 + k;
        uint16_t dl = 0U;
        int rc = sr_lex_bm25_tokenize_doc(
            &ctx->snaps[doc_i], ctx->bk, ctx->max_tokens,
            ctx->fold_u16_bytes, ctx->flags_u8_lut, ws, &dl
        );
        if (rc == SR_LEX_FALLBACK) {
            ctx->fallback_flags[doc_i] = 1U;
            ctx->dl_u16[doc_i] = 0U;
            continue;
        }
        uint32_t u = ws->count;
        if (written + (size_t)u > cap) {
            sr_lex_bm25_ws_clear(ws);
            sr_atomic_store_i32_sc(&ctx->any_overflow, 1);
            break;
        }
        ctx->fallback_flags[doc_i] = 0U;
        ctx->dl_u16[doc_i] = dl;
        uint32_t rid = ctx->start_rid + (uint32_t)doc_i;
        if (u > 0U) {
            if (ctx->sort_within_doc) {
                for (uint32_t j = 0U; j < u; ++j) {
                    uint16_t slot = ws->used_slots[j];
                    sbuf[j].hash = ws->keys[slot];
                    sbuf[j].tf = ws->vals[slot];
                    ws->vals[slot] = 0U;
                }
                ws->count = 0U;
                sr_lex_sort_ht_items(sbuf, (size_t)u);
                for (uint32_t j = 0U; j < u; ++j) {
                    dst[written].hash = sbuf[j].hash;
                    dst[written].doc_id = rid;
                    dst[written].tf = sbuf[j].tf;
                    ++written;
                }
            } else {
                for (uint32_t j = 0U; j < u; ++j) {
                    uint16_t slot = ws->used_slots[j];
                    dst[written].hash = ws->keys[slot];
                    dst[written].doc_id = rid;
                    dst[written].tf = ws->vals[slot];
                    ws->vals[slot] = 0U;
                    ++written;
                }
                ws->count = 0U;
            }
        }
    }
    ctx->out_len[tid] = written;
}

/* Helper: allocate and free per-worker BM25 workspaces (OUTSIDE g_owner_mu). */
static int sr_lex_alloc_bm25_workers(
    int plan_t, size_t folded_cap,
    sr_lex_bm25_ws_t **out_workers, sr_lex_ht_item_t **out_sbufs
) {
    if (folded_cap < 16U) folded_cap = 16U;
    sr_lex_bm25_ws_t *ws = (sr_lex_bm25_ws_t *)calloc((size_t)plan_t, sizeof(sr_lex_bm25_ws_t));
    sr_lex_ht_item_t *sb = (sr_lex_ht_item_t *)malloc(
        (size_t)plan_t * SR_LEX_MAX_DOC_UNIQUE * sizeof(sr_lex_ht_item_t)
    );
    if (ws == NULL || sb == NULL) {
        free(ws);
        free(sb);
        return 0;
    }
    for (int t = 0; t < plan_t; ++t) {
        ws[t].keys       = (uint64_t *)malloc(SR_LEX_DOC_HT_CAP * sizeof(uint64_t));
        ws[t].vals       = (uint8_t  *)calloc(SR_LEX_DOC_HT_CAP, sizeof(uint8_t));
        ws[t].used_slots = (uint16_t *)malloc(SR_LEX_MAX_DOC_UNIQUE * sizeof(uint16_t));
        ws[t].folded     = (uint16_t *)malloc(folded_cap * sizeof(uint16_t));
        ws[t].utf8_buf   = (uint8_t  *)malloc(SR_LEX_UTF8_BUF_CAP);
        if (!ws[t].keys || !ws[t].vals || !ws[t].used_slots || !ws[t].folded || !ws[t].utf8_buf) {
            for (int j = 0; j <= t; ++j) {
                free(ws[j].keys);
                free(ws[j].vals);
                free(ws[j].used_slots);
                free(ws[j].folded);
                free(ws[j].utf8_buf);
            }
            free(ws);
            free(sb);
            return 0;
        }
    }
    *out_workers = ws;
    *out_sbufs = sb;
    return 1;
}

static void sr_lex_free_bm25_workers(
    int plan_t, sr_lex_bm25_ws_t *ws, sr_lex_ht_item_t *sb
) {
    if (ws != NULL) {
        for (int t = 0; t < plan_t; ++t) {
            free(ws[t].keys);
            free(ws[t].vals);
            free(ws[t].used_slots);
            free(ws[t].folded);
            free(ws[t].utf8_buf);
        }
        free(ws);
    }
    free(sb);
}

static SR_INLINE size_t sr_lex_est_doc_posts(size_t len_cp, size_t max_tokens, size_t mult) {
    size_t base = (len_cp / 2U) + 16U;
    if (base > max_tokens + 64U) {
        /* Greek pre-passes can add tokens beyond max_tokens, cap safely at 8192 */
        base = (len_cp + 16U);
    }
    size_t e = (base > SR_LEX_MAX_DOC_UNIQUE / mult) ? SR_LEX_MAX_DOC_UNIQUE : (base * mult);
    if (e > SR_LEX_MAX_DOC_UNIQUE) e = SR_LEX_MAX_DOC_UNIQUE;
    if (e < 8U) e = 8U;
    return e;
}

/* Snapshot Python tuple of texts under GIL (Py_INCREF each str). */
static sr_lex_str_snap_t *sr_lex_snapshot_texts(
    PyObject *seq_tuple, size_t n_docs, size_t max_input_chars, size_t *out_max_len_cp
) {
    sr_lex_str_snap_t *snaps = (sr_lex_str_snap_t *)calloc(n_docs > 0U ? n_docs : 1U, sizeof(sr_lex_str_snap_t));
    if (snaps == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    size_t max_l = 0U;
    for (size_t i = 0U; i < n_docs; ++i) {
        PyObject *item = PyTuple_GET_ITEM(seq_tuple, (Py_ssize_t)i);
        if (PyUnicode_Check(item)) {
#if PY_VERSION_HEX < 0x030C0000
            if (PyUnicode_READY(item) != 0) {
                for (size_t j = 0U; j < i; ++j) Py_XDECREF(snaps[j].obj);
                free(snaps);
                return NULL;
            }
#endif
            Py_INCREF(item);
            Py_ssize_t slen = PyUnicode_GET_LENGTH(item);
            size_t clen = (slen > 0) ? (size_t)slen : 0U;
            if (clen > max_input_chars) clen = max_input_chars;
            snaps[i].obj      = item;
            snaps[i].data     = PyUnicode_DATA(item);
            snaps[i].len_cp   = clen;
            snaps[i].kind     = PyUnicode_KIND(item);
            snaps[i].is_ascii = (uint8_t)(PyUnicode_IS_ASCII(item) ? 1U : 0U);
            snaps[i].valid    = 1U;
            if (clen > max_l) max_l = clen;
        } else {
            snaps[i].valid = 0U;
        }
    }
    *out_max_len_cp = max_l;
    return snaps;
}

static void sr_lex_release_snaps(sr_lex_str_snap_t *snaps, size_t n_docs) {
    if (snaps == NULL) return;
    for (size_t i = 0U; i < n_docs; ++i) {
        Py_XDECREF(snaps[i].obj);
    }
    free(snaps);
}

/* Parse optional (fold_u16_obj, flags_u8_obj) LUT buffers under GIL. */
static int sr_lex_acquire_luts(
    PyObject *fold_obj, PyObject *flags_obj,
    Py_buffer *fold_buf, int *has_fold,
    Py_buffer *flags_buf, int *has_flags,
    const uint8_t **out_fold_ptr, const uint8_t **out_flags_ptr
) {
    *has_fold = 0;
    *has_flags = 0;
    *out_fold_ptr = NULL;
    *out_flags_ptr = NULL;
    if (fold_obj == Py_None || flags_obj == Py_None) {
        return 1;
    }
    if (sr_get_buffer(fold_obj, fold_buf) < 0) {
        return 0;
    }
    *has_fold = 1;
    if (sr_get_buffer(flags_obj, flags_buf) < 0) {
        PyBuffer_Release(fold_buf);
        *has_fold = 0;
        return 0;
    }
    *has_flags = 1;
    if (fold_buf->len != (Py_ssize_t)(65536U * 2U) || flags_buf->len != (Py_ssize_t)65536U) {
        PyBuffer_Release(flags_buf);
        PyBuffer_Release(fold_buf);
        *has_fold = 0;
        *has_flags = 0;
        PyErr_SetString(PyExc_ValueError, "fold_u16 must be 131072 bytes and flags_u8 must be 65536 bytes.");
        return 0;
    }
    *out_fold_ptr = sr_buf_ptr(fold_buf);
    *out_flags_ptr = sr_buf_ptr(flags_buf);
    return 1;
}

/* Run parallel chunked BM25 tokenization across [0..n_docs), returning all C-processed postings.
 * Runs GIL-free; allocates/grows buffers strictly OUTSIDE g_owner_mu! */
static int sr_lex_run_bm25_tokenize_all(
    const sr_lex_str_snap_t *snaps, size_t n_docs,
    const sr_b2b_key_t *bk,
    size_t max_tokens, uint32_t start_rid, int sort_within_doc,
    const uint8_t *fold_u16_bytes, const uint8_t *flags_u8_lut,
    size_t max_len_cp,
    uint16_t *dl_u16, uint8_t *fallback_flags,
    sr_lex_post_t **out_posts, size_t *out_n_posts, size_t *out_posts_cap
) {
    int max_t = (n_docs >= 64U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    sr_lex_bm25_ws_t *workers = NULL;
    sr_lex_ht_item_t *sbufs = NULL;
    if (!sr_lex_alloc_bm25_workers(plan_t, max_len_cp + 16U, &workers, &sbufs)) {
        return 0;
    }

    size_t posts_cap = (n_docs > 0U) ? (n_docs * 32U) : 16U;
    if (posts_cap > 4194304U) posts_cap = 4194304U;
    sr_lex_post_t *all_posts = (sr_lex_post_t *)malloc(posts_cap * sizeof(sr_lex_post_t));
    sr_lex_post_t *chunk_posts = NULL;
    size_t chunk_cap = 0U;
    size_t n_posts = 0U;

    if (all_posts == NULL) {
        sr_lex_free_bm25_workers(plan_t, workers, sbufs);
        return 0;
    }

    int ok = 1;
    sr_lex_tok_chunk_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.snaps = snaps;
    ctx.bk = bk;
    ctx.fold_u16_bytes = fold_u16_bytes;
    ctx.flags_u8_lut = flags_u8_lut;
    ctx.max_tokens = max_tokens;
    ctx.start_rid = start_rid;
    ctx.sort_within_doc = sort_within_doc;
    ctx.workers = workers;
    ctx.worker_sort_bufs = sbufs;
    ctx.dl_u16 = dl_u16;
    ctx.fallback_flags = fallback_flags;

    const size_t k_target_chunk_posts = 1500000U;
    size_t c0 = 0U;
    while (c0 < n_docs && ok) {
        /* Choose chunk [c0, c1) whose estimated postings <= 1.5M (at least 1 doc) */
        size_t c1 = c0;
        size_t est_sum = 0U;
        while (c1 < n_docs) {
            size_t e = sr_lex_est_doc_posts(snaps[c1].len_cp, max_tokens, 1U);
            if (c1 > c0 && est_sum + e > k_target_chunk_posts) break;
            est_sum += e;
            ++c1;
        }
        size_t mult = 1U;
        for (;;) {
            size_t need_cap = 0U;
            for (size_t i = c0; i < c1; ++i) {
                need_cap += sr_lex_est_doc_posts(snaps[i].len_cp, max_tokens, mult);
            }
            if (need_cap > chunk_cap) {
                sr_lex_post_t *np = (sr_lex_post_t *)realloc(chunk_posts, need_cap * sizeof(sr_lex_post_t));
                if (np == NULL) {
                    ok = 0;
                    break;
                }
                chunk_posts = np;
                chunk_cap = need_cap;
            }
            ctx.c0 = c0;
            ctx.c1 = c1;
            ctx.chunk_posts = chunk_posts;
            sr_atomic_store_i32_sc(&ctx.any_overflow, 0);

            int n_threads = (plan_t > 1 && (c1 - c0) >= 64U) ? sr_pool_try_begin(plan_t) : 1;
            size_t off = 0U;
            for (int t = 0; t < n_threads; ++t) {
                size_t s0 = 0U, s1 = 0U;
                sr_partition_range(c1 - c0, t, n_threads, &s0, &s1);
                ctx.slab_off[t] = off;
                for (size_t k = s0; k < s1; ++k) {
                    off += sr_lex_est_doc_posts(snaps[c0 + k].len_cp, max_tokens, mult);
                }
            }
            ctx.slab_off[n_threads] = off;

            if (n_threads == 1) {
                sr_lex_task_tokenize_chunk(&ctx, 0, 1);
            } else {
                sr_pool_run_locked(sr_lex_task_tokenize_chunk, &ctx, n_threads);
                sr_pool_end();
            }

            if (sr_atomic_load_i32_acq(&ctx.any_overflow) == 0) {
                size_t chunk_total = 0U;
                for (int t = 0; t < n_threads; ++t) chunk_total += ctx.out_len[t];
                if (n_posts + chunk_total > posts_cap) {
                    size_t new_cap = posts_cap;
                    while (new_cap < n_posts + chunk_total) {
                        new_cap = (new_cap < 1048576U) ? (new_cap * 2U) : (new_cap + (new_cap >> 1) + 1024U);
                    }
                    sr_lex_post_t *np = (sr_lex_post_t *)realloc(all_posts, new_cap * sizeof(sr_lex_post_t));
                    if (np == NULL) {
                        ok = 0;
                        break;
                    }
                    all_posts = np;
                    posts_cap = new_cap;
                }
                for (int t = 0; t < n_threads; ++t) {
                    size_t cnt = ctx.out_len[t];
                    if (cnt > 0U) {
                        memcpy(all_posts + n_posts, chunk_posts + ctx.slab_off[t], cnt * sizeof(sr_lex_post_t));
                        n_posts += cnt;
                    }
                }
                break;
            }
            /* Overflow occurred (rare dense synthetic doc): double estimate OUTSIDE g_owner_mu and retry */
            if (mult >= SR_LEX_MAX_DOC_UNIQUE) {
                ok = 0;
                break;
            }
            mult *= 2U;
        }
        c0 = c1;
    }

    free(chunk_posts);
    sr_lex_free_bm25_workers(plan_t, workers, sbufs);
    if (!ok) {
        free(all_posts);
        return 0;
    }
    *out_posts = all_posts;
    *out_n_posts = n_posts;
    *out_posts_cap = posts_cap;
    return 1;
}

/* Parse Python fallback_fn(text) -> (dict[hash_u64 -> tf] or sequence of (h, tf), doc_len) under GIL.
 * Appends sorted (hash ASC) postings for `rid` into (*io_posts, *io_n, *io_cap). */
static int sr_lex_call_bm25_fallback(
    PyObject *fallback_fn, PyObject *text_obj, uint32_t rid,
    sr_lex_post_t **io_posts, size_t *io_n, size_t *io_cap,
    uint16_t *out_dl
) {
    if (fallback_fn == NULL || !PyCallable_Check(fallback_fn)) {
        PyErr_SetString(PyExc_TypeError, "fallback_fn must be callable when a document requires Python fallback.");
        return 0;
    }
    PyObject *res = PyObject_CallFunctionObjArgs(fallback_fn, text_obj, NULL);
    if (res == NULL) return 0;

    if (!PyTuple_Check(res) || PyTuple_GET_SIZE(res) != 2) {
        Py_DECREF(res);
        PyErr_SetString(PyExc_TypeError, "fallback_fn must return (hash_tf_dict, doc_len).");
        return 0;
    }
    PyObject *map_obj = PyTuple_GET_ITEM(res, 0);
    PyObject *dl_obj  = PyTuple_GET_ITEM(res, 1);
    long long dl_ll = PyLong_AsLongLong(dl_obj);
    if (dl_ll == -1LL && PyErr_Occurred()) {
        Py_DECREF(res);
        return 0;
    }
    if (dl_ll < 0LL) dl_ll = 0LL;
    if (dl_ll > 65535LL) dl_ll = 65535LL;
    *out_dl = (uint16_t)dl_ll;

    size_t start_n = *io_n;
    if (PyDict_Check(map_obj)) {
        Py_ssize_t dlen = PyDict_Size(map_obj);
        if (dlen > 0) {
            if ((size_t)dlen > (SIZE_MAX / sizeof(sr_lex_post_t)) - start_n) {
                Py_DECREF(res);
                PyErr_NoMemory();
                return 0;
            }
            size_t need = start_n + (size_t)dlen;
            if (need > *io_cap) {
                size_t nc = (*io_cap > 0U) ? *io_cap : 64U;
                while (nc < need) {
                    if (nc > (SIZE_MAX / sizeof(sr_lex_post_t)) / 2U) {
                        nc = need;
                        break;
                    }
                    nc = (nc < 1048576U) ? (nc * 2U) : (nc + (nc >> 1) + 64U);
                }
                sr_lex_post_t *np = (sr_lex_post_t *)realloc(*io_posts, nc * sizeof(sr_lex_post_t));
                if (np == NULL) {
                    Py_DECREF(res);
                    PyErr_NoMemory();
                    return 0;
                }
                *io_posts = np;
                *io_cap = nc;
            }
            Py_ssize_t pos = 0;
            PyObject *k_obj = NULL, *v_obj = NULL;
            while (PyDict_Next(map_obj, &pos, &k_obj, &v_obj)) {
                Py_INCREF(k_obj);
                Py_INCREF(v_obj);
                unsigned long long h_ull = PyLong_AsUnsignedLongLong(k_obj);
                if (h_ull == (unsigned long long)-1 && PyErr_Occurred()) {
                    Py_DECREF(k_obj);
                    Py_DECREF(v_obj);
                    Py_DECREF(res);
                    return 0;
                }
                long long tf_ll = PyLong_AsLongLong(v_obj);
                Py_DECREF(k_obj);
                Py_DECREF(v_obj);
                if (tf_ll == -1LL && PyErr_Occurred()) {
                    Py_DECREF(res);
                    return 0;
                }
                if (tf_ll <= 0LL) continue;
                if (*io_n >= *io_cap) {
                    size_t nc = (*io_cap > 0U) ? *io_cap : 64U;
                    if (nc > (SIZE_MAX / sizeof(sr_lex_post_t)) / 2U) {
                        if (*io_n >= (SIZE_MAX / sizeof(sr_lex_post_t)) - 64U) {
                            Py_DECREF(res);
                            PyErr_NoMemory();
                            return 0;
                        }
                        nc = *io_n + 64U;
                    } else {
                        nc = (nc < 1048576U) ? (nc * 2U) : (nc + (nc >> 1) + 64U);
                        if (nc <= *io_n) {
                            nc = *io_n + 64U;
                        }
                    }
                    sr_lex_post_t *np = (sr_lex_post_t *)realloc(*io_posts, nc * sizeof(sr_lex_post_t));
                    if (np == NULL) {
                        Py_DECREF(res);
                        PyErr_NoMemory();
                        return 0;
                    }
                    *io_posts = np;
                    *io_cap = nc;
                }
                uint8_t tf_u8 = (tf_ll > 255LL) ? (uint8_t)255U : (uint8_t)tf_ll;
                sr_lex_post_t *dst = &(*io_posts)[(*io_n)++];
                dst->hash = (uint64_t)h_ull;
                dst->doc_id = rid;
                dst->tf = tf_u8;
            }
        }
    } else {
        PyObject *seq = PySequence_Tuple(map_obj);
        if (seq == NULL) {
            Py_DECREF(res);
            return 0;
        }
        Py_ssize_t slen = PyTuple_GET_SIZE(seq);
        if (slen > 0) {
            if ((size_t)slen > (SIZE_MAX / sizeof(sr_lex_post_t)) - start_n) {
                Py_DECREF(seq);
                Py_DECREF(res);
                PyErr_NoMemory();
                return 0;
            }
            size_t need = start_n + (size_t)slen;
            if (need > *io_cap) {
                size_t nc = (*io_cap > 0U) ? *io_cap : 64U;
                while (nc < need) {
                    if (nc > (SIZE_MAX / sizeof(sr_lex_post_t)) / 2U) {
                        nc = need;
                        break;
                    }
                    nc = (nc < 1048576U) ? (nc * 2U) : (nc + (nc >> 1) + 64U);
                }
                sr_lex_post_t *np = (sr_lex_post_t *)realloc(*io_posts, nc * sizeof(sr_lex_post_t));
                if (np == NULL) {
                    Py_DECREF(seq);
                    Py_DECREF(res);
                    PyErr_NoMemory();
                    return 0;
                }
                *io_posts = np;
                *io_cap = nc;
            }
            for (Py_ssize_t i = 0; i < slen; ++i) {
                PyObject *pair = PySequence_Tuple(PyTuple_GET_ITEM(seq, i));
                if (pair == NULL || PyTuple_GET_SIZE(pair) != 2) {
                    Py_XDECREF(pair);
                    Py_DECREF(seq);
                    Py_DECREF(res);
                    if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "fallback item must be (hash, tf).");
                    return 0;
                }
                unsigned long long h_ull = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair, 0));
                long long tf_ll = PyLong_AsLongLong(PyTuple_GET_ITEM(pair, 1));
                Py_DECREF(pair);
                if (PyErr_Occurred()) {
                    Py_DECREF(seq);
                    Py_DECREF(res);
                    return 0;
                }
                if (tf_ll <= 0LL) continue;
                if (*io_n >= *io_cap) {
                    Py_DECREF(seq);
                    Py_DECREF(res);
                    PyErr_NoMemory();
                    return 0;
                }
                uint8_t tf_u8 = (tf_ll > 255LL) ? (uint8_t)255U : (uint8_t)tf_ll;
                sr_lex_post_t *dst = &(*io_posts)[(*io_n)++];
                dst->hash = (uint64_t)h_ull;
                dst->doc_id = rid;
                dst->tf = tf_u8;
            }
        }
        Py_DECREF(seq);
    }

    /* Sort & deduplicate this fallback doc's postings by ascending hash for deterministic output */
    if (*io_n - start_n > 1U) {
        sr_lex_sort_posts(*io_posts + start_n, *io_n - start_n);
        size_t wr = start_n;
        for (size_t i = start_n; i < *io_n; ++i) {
            if (wr > start_n && (*io_posts)[i].hash == (*io_posts)[wr - 1U].hash) {
                uint32_t sum = (uint32_t)(*io_posts)[wr - 1U].tf + (uint32_t)(*io_posts)[i].tf;
                (*io_posts)[wr - 1U].tf = (sum > 255U) ? (uint8_t)255U : (uint8_t)sum;
            } else {
                (*io_posts)[wr++] = (*io_posts)[i];
            }
        }
        *io_n = wr;
    }
    Py_DECREF(res);
    return 1;
}

/* -------------------------------------------------------------------------
 * Parallel 256-Bucket MSB Radix Sort + BMW Build Tasks (py_kbm25_build_batch)
 * ------------------------------------------------------------------------- */

typedef struct {
    const sr_lex_post_t *src_posts;
    sr_lex_post_t       *sorted_posts;
    size_t               n_posts;
    size_t               local_counts[SR_MAX_THREADS][256];
    size_t               local_offs[SR_MAX_THREADS][256];
    size_t               bucket_offs[257];
    size_t               bucket_n_terms[256];
    size_t               bucket_bmw_bytes[256];
    size_t               bucket_term_base[257];
    size_t               bucket_byte_base[257];
    const uint8_t       *dl_u16_bytes;
    double               k1;
    double               b_val;
    double               avgdl;
    uint8_t             *out_term_hashes;
    uint8_t             *out_term_offsets;
    uint8_t             *out_term_df;
    uint8_t             *out_postings;
    sr_atomic_i32_t      next_bucket;
} sr_lex_build_ctx_t;

static void sr_lex_task_radix_hist(void *raw, int tid, int n_threads) {
    sr_lex_build_ctx_t *ctx = (sr_lex_build_ctx_t *)raw;
    size_t s0 = 0U, s1 = 0U;
    sr_partition_range(ctx->n_posts, tid, n_threads, &s0, &s1);
    size_t *cnt = ctx->local_counts[tid];
    memset(cnt, 0, 256U * sizeof(size_t));
    const sr_lex_post_t *src = ctx->src_posts;
    for (size_t i = s0; i < s1; ++i) {
        cnt[src[i].hash >> 56]++;
    }
}

static void sr_lex_task_radix_scatter(void *raw, int tid, int n_threads) {
    sr_lex_build_ctx_t *ctx = (sr_lex_build_ctx_t *)raw;
    size_t s0 = 0U, s1 = 0U;
    sr_partition_range(ctx->n_posts, tid, n_threads, &s0, &s1);
    size_t *offs = ctx->local_offs[tid];
    const sr_lex_post_t *src = ctx->src_posts;
    sr_lex_post_t *dst = ctx->sorted_posts;
    for (size_t i = s0; i < s1; ++i) {
        size_t bkt = (size_t)(src[i].hash >> 56);
        dst[offs[bkt]++] = src[i];
    }
}

static void sr_lex_task_bucket_sort_size(void *raw, int tid, int n_threads) {
    (void)tid;
    (void)n_threads;
    sr_lex_build_ctx_t *ctx = (sr_lex_build_ctx_t *)raw;
    for (;;) {
        int32_t bi = sr_atomic_fetch_add_i32_sc(&ctx->next_bucket, 1);
        if (bi >= 256) break;
        size_t p0 = ctx->bucket_offs[bi];
        size_t p1 = ctx->bucket_offs[bi + 1];
        if (p0 >= p1) {
            ctx->bucket_n_terms[bi] = 0U;
            ctx->bucket_bmw_bytes[bi] = 0U;
            continue;
        }
        sr_lex_post_t *arr = ctx->sorted_posts + p0;
        size_t n = p1 - p0;
        sr_lex_sort_posts(arr, n);

        size_t n_terms = 0U;
        size_t total_bytes = 0U;
        size_t i = 0U;
        while (i < n) {
            uint64_t h = arr[i].hash;
            size_t j = i + 1U;
            while (j < n && arr[j].hash == h) ++j;
            size_t df = j - i;
            for (size_t s = 0U; s < df; s += SR_LEX_BMW_BLOCK_SIZE) {
                size_t bn = (df - s < SR_LEX_BMW_BLOCK_SIZE) ? (df - s) : SR_LEX_BMW_BLOCK_SIZE;
                total_bytes += sr_lex_bmw_block_size_posts(arr + i + s, bn);
            }
            ++n_terms;
            i = j;
        }
        ctx->bucket_n_terms[bi] = n_terms;
        ctx->bucket_bmw_bytes[bi] = total_bytes;
    }
}

static void sr_lex_task_bucket_encode(void *raw, int tid, int n_threads) {
    (void)tid;
    (void)n_threads;
    sr_lex_build_ctx_t *ctx = (sr_lex_build_ctx_t *)raw;
    for (;;) {
        int32_t bi = sr_atomic_fetch_add_i32_sc(&ctx->next_bucket, 1);
        if (bi >= 256) break;
        size_t p0 = ctx->bucket_offs[bi];
        size_t p1 = ctx->bucket_offs[bi + 1];
        if (p0 >= p1) continue;

        const sr_lex_post_t *arr = ctx->sorted_posts + p0;
        size_t n = p1 - p0;
        size_t ti = ctx->bucket_term_base[bi];
        size_t byte_pos = ctx->bucket_byte_base[bi];

        size_t i = 0U;
        while (i < n) {
            uint64_t h = arr[i].hash;
            size_t j = i + 1U;
            while (j < n && arr[j].hash == h) ++j;
            size_t df = j - i;

            sr_lex_store_u64(ctx->out_term_hashes + ti * 8U, h);
            sr_lex_store_u64(ctx->out_term_offsets + ti * 8U, (uint64_t)byte_pos);
            sr_lex_store_u32(ctx->out_term_df + ti * 4U, (uint32_t)df);

            for (size_t s = 0U; s < df; s += SR_LEX_BMW_BLOCK_SIZE) {
                size_t bn = (df - s < SR_LEX_BMW_BLOCK_SIZE) ? (df - s) : SR_LEX_BMW_BLOCK_SIZE;
                byte_pos += sr_lex_encode_bmw_block_posts(
                    arr + i + s, bn, ctx->dl_u16_bytes,
                    ctx->k1, ctx->b_val, ctx->avgdl,
                    ctx->out_postings + byte_pos
                );
            }
            ++ti;
            i = j;
        }
    }
}

/* -------------------------------------------------------------------------
 * (1) py_kbm25_build_batch
 * Args: (texts, key_salt_bytes, k1, b, max_doc_tokens, fold_u16_obj, flags_u8_obj, fallback_fn)
 * Returns: (term_hashes_b, term_offsets_b, term_df_b, postings_b, dl_u16_b, total_dl_int)
 * ------------------------------------------------------------------------- */

static PyObject *py_kbm25_build_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *texts_obj = NULL;
    PyObject *salt_obj = NULL;
    double k1 = 1.2, b_val = 0.75;
    Py_ssize_t max_doc_tokens_ss = 4096;
    PyObject *fold_obj = Py_None;
    PyObject *flags_obj = Py_None;
    PyObject *fallback_fn = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOddnOOO:kbm25_build_batch",
            &texts_obj, &salt_obj, &k1, &b_val, &max_doc_tokens_ss,
            &fold_obj, &flags_obj, &fallback_fn)) {
        return NULL;
    }

    if (!isfinite(k1) || k1 < 0.0 || !isfinite(b_val) || b_val < 0.0 || b_val > 1.0) {
        PyErr_SetString(PyExc_ValueError, "Invalid k1 or b parameter.");
        return NULL;
    }

    Py_buffer salt_buf;
    if (sr_get_buffer(salt_obj, &salt_buf) < 0) {
        return NULL;
    }
    if (salt_buf.len > 64) {
        PyBuffer_Release(&salt_buf);
        PyErr_SetString(PyExc_ValueError, "key_salt length must be <= 64 bytes.");
        return NULL;
    }

    Py_buffer fold_buf, flags_buf;
    int has_fold = 0, has_flags = 0;
    const uint8_t *fold_ptr = NULL, *flags_ptr = NULL;
    if (!sr_lex_acquire_luts(fold_obj, flags_obj, &fold_buf, &has_fold, &flags_buf, &has_flags, &fold_ptr, &flags_ptr)) {
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    PyObject *seq = PySequence_Tuple(texts_obj);
    if (seq == NULL) {
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    size_t n_docs = (size_t)PyTuple_GET_SIZE(seq);
    if (n_docs > 0x7FFFFFFEU || n_docs > (size_t)PY_SSIZE_T_MAX / 2U) {
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        PyErr_SetString(PyExc_ValueError, "Too many documents in single batch.");
        return NULL;
    }

    /* Fast return for empty batch or max_doc_tokens <= 0 */
    if (n_docs == 0U || max_doc_tokens_ss <= 0) {
        PyObject *th_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *to_b = PyBytes_FromStringAndSize(NULL, 8);
        PyObject *df_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *po_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *dl_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_docs * 2U));
        PyObject *td_i = PyLong_FromUnsignedLongLong(0ULL);
        PyObject *tup  = (th_b && to_b && df_b && po_b && dl_b && td_i) ? PyTuple_New(6) : NULL;
        if (to_b != NULL) memset(PyBytes_AS_STRING(to_b), 0, 8U);
        if (dl_b != NULL && n_docs > 0U) memset(PyBytes_AS_STRING(dl_b), 0, n_docs * 2U);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        if (tup == NULL) {
            Py_XDECREF(th_b); Py_XDECREF(to_b); Py_XDECREF(df_b);
            Py_XDECREF(po_b); Py_XDECREF(dl_b); Py_XDECREF(td_i);
            return NULL;
        }
        PyTuple_SET_ITEM(tup, 0, th_b);
        PyTuple_SET_ITEM(tup, 1, to_b);
        PyTuple_SET_ITEM(tup, 2, df_b);
        PyTuple_SET_ITEM(tup, 3, po_b);
        PyTuple_SET_ITEM(tup, 4, dl_b);
        PyTuple_SET_ITEM(tup, 5, td_i);
        return tup;
    }

    sr_pool_ensure_init();
    size_t max_tokens = (size_t)max_doc_tokens_ss;
    sr_b2b_key_t bk;
    sr_b2b_prepare_key(&bk, sr_buf_ptr(&salt_buf), (size_t)salt_buf.len, 8U);

    size_t max_len_cp = 0U;
    sr_lex_str_snap_t *snaps = sr_lex_snapshot_texts(seq, n_docs, SR_LEX_KBM25_MAX_INPUT_CHARS, &max_len_cp);
    if (snaps == NULL) {
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    PyObject *dl_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_docs * 2U));
    uint16_t *dl_arr = (uint16_t *)calloc(n_docs, sizeof(uint16_t));
    uint8_t  *fb_flags = (uint8_t *)calloc(n_docs, sizeof(uint8_t));
    if (dl_b == NULL || dl_arr == NULL || fb_flags == NULL) {
        Py_XDECREF(dl_b);
        free(dl_arr);
        free(fb_flags);
        sr_lex_release_snaps(snaps, n_docs);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        if (!PyErr_Occurred()) PyErr_NoMemory();
        return NULL;
    }

    sr_lex_post_t *all_posts = NULL;
    size_t n_posts = 0U, posts_cap = 0U;
    int tok_ok = 0;

    Py_BEGIN_ALLOW_THREADS
    tok_ok = sr_lex_run_bm25_tokenize_all(
        snaps, n_docs, &bk, max_tokens, 0U, 0,
        fold_ptr, flags_ptr, max_len_cp,
        dl_arr, fb_flags, &all_posts, &n_posts, &posts_cap
    );
    Py_END_ALLOW_THREADS

    sr_lex_release_snaps(snaps, n_docs);

    if (!tok_ok) {
        Py_DECREF(dl_b);
        free(dl_arr);
        free(fb_flags);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return PyErr_NoMemory();
    }

    /* Run Python fallback for any flagged docs under GIL (using immutable tuple snapshot) */
    for (size_t i = 0U; i < n_docs; ++i) {
        if (fb_flags[i] != 0U) {
            uint16_t fb_dl = 0U;
            if (!sr_lex_call_bm25_fallback(fallback_fn, PyTuple_GET_ITEM(seq, (Py_ssize_t)i), (uint32_t)i,
                                           &all_posts, &n_posts, &posts_cap, &fb_dl)) {
                free(all_posts);
                Py_DECREF(dl_b);
                free(dl_arr);
                free(fb_flags);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                return NULL;
            }
            dl_arr[i] = fb_dl;
        }
    }

    Py_DECREF(seq);
    free(fb_flags);
    if (has_flags) PyBuffer_Release(&flags_buf);
    if (has_fold) PyBuffer_Release(&fold_buf);
    PyBuffer_Release(&salt_buf);

    /* Copy dl_arr -> dl_b and compute exact total_dl + avgdl */
    uint8_t *dl_bytes = (uint8_t *)PyBytes_AS_STRING(dl_b);
    uint64_t total_dl = 0ULL;
    for (size_t i = 0U; i < n_docs; ++i) {
        sr_lex_store_u16(dl_bytes + i * 2U, dl_arr[i]);
        total_dl += (uint64_t)dl_arr[i];
    }
    free(dl_arr);

    if (n_posts == 0U) {
        free(all_posts);
        PyObject *th_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *to_b = PyBytes_FromStringAndSize(NULL, 8);
        PyObject *df_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *po_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *td_i = PyLong_FromUnsignedLongLong((unsigned long long)total_dl);
        PyObject *tup  = (th_b && to_b && df_b && po_b && td_i) ? PyTuple_New(6) : NULL;
        if (to_b != NULL) memset(PyBytes_AS_STRING(to_b), 0, 8U);
        if (tup == NULL) {
            Py_XDECREF(th_b); Py_XDECREF(to_b); Py_XDECREF(df_b);
            Py_XDECREF(po_b); Py_XDECREF(td_i); Py_DECREF(dl_b);
            return NULL;
        }
        PyTuple_SET_ITEM(tup, 0, th_b);
        PyTuple_SET_ITEM(tup, 1, to_b);
        PyTuple_SET_ITEM(tup, 2, df_b);
        PyTuple_SET_ITEM(tup, 3, po_b);
        PyTuple_SET_ITEM(tup, 4, dl_b);
        PyTuple_SET_ITEM(tup, 5, td_i);
        return tup;
    }

    double avgdl = (total_dl > 0ULL) ? ((double)total_dl / (double)n_docs) : 1.0;
    if (avgdl < 1.0) avgdl = 1.0;

    /* Allocate build context & radix-sorted buffer on heap (OUTSIDE g_owner_mu) */
    sr_lex_build_ctx_t *bctx = (sr_lex_build_ctx_t *)calloc(1U, sizeof(sr_lex_build_ctx_t));
    sr_lex_post_t *sorted_posts = (sr_lex_post_t *)malloc(n_posts * sizeof(sr_lex_post_t));
    if (bctx == NULL || sorted_posts == NULL) {
        free(bctx);
        free(sorted_posts);
        free(all_posts);
        Py_DECREF(dl_b);
        return PyErr_NoMemory();
    }
    bctx->src_posts = all_posts;
    bctx->sorted_posts = sorted_posts;
    bctx->n_posts = n_posts;
    bctx->dl_u16_bytes = dl_bytes;
    bctx->k1 = k1;
    bctx->b_val = b_val;
    bctx->avgdl = avgdl;

    int max_t = (n_posts >= 16384U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);

    /* Stage 3a + 3b: Parallel 256-way MSB radix partition + per-bucket sort & exact BMW sizing */
    Py_BEGIN_ALLOW_THREADS
    int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (nt == 1) {
        sr_lex_task_radix_hist(bctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_lex_task_radix_hist, bctx, nt);
    }
    size_t running = 0U;
    for (int bi = 0; bi < 256; ++bi) {
        bctx->bucket_offs[bi] = running;
        for (int t = 0; t < nt; ++t) {
            bctx->local_offs[t][bi] = running;
            running += bctx->local_counts[t][bi];
        }
    }
    bctx->bucket_offs[256] = running;

    if (nt == 1) {
        sr_lex_task_radix_scatter(bctx, 0, 1);
        sr_atomic_store_i32_sc(&bctx->next_bucket, 0);
        sr_lex_task_bucket_sort_size(bctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_lex_task_radix_scatter, bctx, nt);
        sr_atomic_store_i32_sc(&bctx->next_bucket, 0);
        sr_pool_run_locked(sr_lex_task_bucket_sort_size, bctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    free(all_posts);
    all_posts = NULL;

    size_t total_terms = 0U;
    size_t total_bytes = 0U;
    for (int bi = 0; bi < 256; ++bi) {
        bctx->bucket_term_base[bi] = total_terms;
        bctx->bucket_byte_base[bi] = total_bytes;
        if (bctx->bucket_n_terms[bi] > SIZE_MAX - total_terms
            || bctx->bucket_bmw_bytes[bi] > SIZE_MAX - total_bytes) {
            Py_DECREF(dl_b);
            free(sorted_posts);
            free(bctx);
            PyErr_SetString(PyExc_OverflowError, "Build output size overflow.");
            return NULL;
        }
        total_terms += bctx->bucket_n_terms[bi];
        total_bytes += bctx->bucket_bmw_bytes[bi];
    }
    bctx->bucket_term_base[256] = total_terms;
    bctx->bucket_byte_base[256] = total_bytes;

    if (total_terms > ((size_t)PY_SSIZE_T_MAX / 8U) - 1U
        || total_bytes > (size_t)PY_SSIZE_T_MAX) {
        Py_DECREF(dl_b);
        free(sorted_posts);
        free(bctx);
        PyErr_SetString(PyExc_OverflowError, "Build output exceeds Py_ssize_t limit.");
        return NULL;
    }

    /* Allocate exact output PyBytes under GIL (zero extra copy!) */
    PyObject *th_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(total_terms * 8U));
    PyObject *to_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((total_terms + 1U) * 8U));
    PyObject *df_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(total_terms * 4U));
    PyObject *po_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)total_bytes);
    PyObject *td_i = PyLong_FromUnsignedLongLong((unsigned long long)total_dl);
    PyObject *tup  = (th_b && to_b && df_b && po_b && td_i) ? PyTuple_New(6) : NULL;
    if (tup == NULL) {
        Py_XDECREF(th_b); Py_XDECREF(to_b); Py_XDECREF(df_b);
        Py_XDECREF(po_b); Py_XDECREF(td_i); Py_DECREF(dl_b);
        free(sorted_posts);
        free(bctx);
        return NULL;
    }

    bctx->out_term_hashes  = (uint8_t *)PyBytes_AS_STRING(th_b);
    bctx->out_term_offsets = (uint8_t *)PyBytes_AS_STRING(to_b);
    bctx->out_term_df      = (uint8_t *)PyBytes_AS_STRING(df_b);
    bctx->out_postings     = (uint8_t *)PyBytes_AS_STRING(po_b);

    /* Stage 3d: Parallel BMW block encoding directly into final PyBytes */
    Py_BEGIN_ALLOW_THREADS
    sr_atomic_store_i32_sc(&bctx->next_bucket, 0);
    int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (nt == 1) {
        sr_lex_task_bucket_encode(bctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_lex_task_bucket_encode, bctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    sr_lex_store_u64(bctx->out_term_offsets + total_terms * 8U, (uint64_t)total_bytes);

    free(sorted_posts);
    free(bctx);

    PyTuple_SET_ITEM(tup, 0, th_b);
    PyTuple_SET_ITEM(tup, 1, to_b);
    PyTuple_SET_ITEM(tup, 2, df_b);
    PyTuple_SET_ITEM(tup, 3, po_b);
    PyTuple_SET_ITEM(tup, 4, dl_b);
    PyTuple_SET_ITEM(tup, 5, td_i);
    return tup;
}

/* -------------------------------------------------------------------------
 * (2) py_kbm25_tokenize_batch
 * Args: (texts, key_salt_bytes, max_doc_tokens, start_rid, fold_u16_obj, flags_u8_obj, fallback_fn)
 * Returns: (post_hashes_u64_b, post_doc_ids_u32_b, post_tfs_u8_b, dl_u16_b, total_dl_int)
 * ------------------------------------------------------------------------- */

static PyObject *py_kbm25_tokenize_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *texts_obj = NULL;
    PyObject *salt_obj = NULL;
    Py_ssize_t max_doc_tokens_ss = 4096;
    long long start_rid_ll = 0LL;
    PyObject *fold_obj = Py_None;
    PyObject *flags_obj = Py_None;
    PyObject *fallback_fn = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOnLOOO:kbm25_tokenize_batch",
            &texts_obj, &salt_obj, &max_doc_tokens_ss, &start_rid_ll,
            &fold_obj, &flags_obj, &fallback_fn)) {
        return NULL;
    }

    if (start_rid_ll < 0LL) {
        PyErr_SetString(PyExc_ValueError, "start_rid must be non-negative.");
        return NULL;
    }

    Py_buffer salt_buf;
    if (sr_get_buffer(salt_obj, &salt_buf) < 0) {
        return NULL;
    }
    if (salt_buf.len > 64) {
        PyBuffer_Release(&salt_buf);
        PyErr_SetString(PyExc_ValueError, "key_salt length must be <= 64 bytes.");
        return NULL;
    }

    Py_buffer fold_buf, flags_buf;
    int has_fold = 0, has_flags = 0;
    const uint8_t *fold_ptr = NULL, *flags_ptr = NULL;
    if (!sr_lex_acquire_luts(fold_obj, flags_obj, &fold_buf, &has_fold, &flags_buf, &has_flags, &fold_ptr, &flags_ptr)) {
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    PyObject *seq = PySequence_Tuple(texts_obj);
    if (seq == NULL) {
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    size_t n_docs = (size_t)PyTuple_GET_SIZE(seq);
    if ((uint64_t)start_rid_ll + (uint64_t)n_docs > 0x7FFFFFFFULL || n_docs > (size_t)PY_SSIZE_T_MAX / 2U) {
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        PyErr_SetString(PyExc_ValueError, "start_rid + len(texts) exceeds uint32/int32 limit.");
        return NULL;
    }

    if (n_docs == 0U || max_doc_tokens_ss <= 0) {
        PyObject *ph_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *pd_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *pt_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *dl_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_docs * 2U));
        PyObject *td_i = PyLong_FromUnsignedLongLong(0ULL);
        PyObject *tup  = (ph_b && pd_b && pt_b && dl_b && td_i) ? PyTuple_New(5) : NULL;
        if (dl_b != NULL && n_docs > 0U) memset(PyBytes_AS_STRING(dl_b), 0, n_docs * 2U);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        if (tup == NULL) {
            Py_XDECREF(ph_b); Py_XDECREF(pd_b); Py_XDECREF(pt_b); Py_XDECREF(dl_b); Py_XDECREF(td_i);
            return NULL;
        }
        PyTuple_SET_ITEM(tup, 0, ph_b);
        PyTuple_SET_ITEM(tup, 1, pd_b);
        PyTuple_SET_ITEM(tup, 2, pt_b);
        PyTuple_SET_ITEM(tup, 3, dl_b);
        PyTuple_SET_ITEM(tup, 4, td_i);
        return tup;
    }

    sr_pool_ensure_init();
    uint32_t start_rid = (uint32_t)start_rid_ll;
    size_t max_tokens = (size_t)max_doc_tokens_ss;
    sr_b2b_key_t bk;
    sr_b2b_prepare_key(&bk, sr_buf_ptr(&salt_buf), (size_t)salt_buf.len, 8U);

    size_t max_len_cp = 0U;
    sr_lex_str_snap_t *snaps = sr_lex_snapshot_texts(seq, n_docs, SR_LEX_KBM25_MAX_INPUT_CHARS, &max_len_cp);
    if (snaps == NULL) {
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    uint16_t *dl_arr = (uint16_t *)calloc(n_docs, sizeof(uint16_t));
    uint8_t  *fb_flags = (uint8_t *)calloc(n_docs, sizeof(uint8_t));
    if (dl_arr == NULL || fb_flags == NULL) {
        free(dl_arr);
        free(fb_flags);
        sr_lex_release_snaps(snaps, n_docs);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return PyErr_NoMemory();
    }

    sr_lex_post_t *c_posts = NULL;
    size_t n_c = 0U, cap_c = 0U;
    int tok_ok = 0;

    /* sort_within_doc = 1 -> strictly deterministic (doc_id ASC, hash ASC) across 1T==4T==8T */
    Py_BEGIN_ALLOW_THREADS
    tok_ok = sr_lex_run_bm25_tokenize_all(
        snaps, n_docs, &bk, max_tokens, start_rid, 1,
        fold_ptr, flags_ptr, max_len_cp,
        dl_arr, fb_flags, &c_posts, &n_c, &cap_c
    );
    Py_END_ALLOW_THREADS

    sr_lex_release_snaps(snaps, n_docs);

    if (!tok_ok) {
        free(dl_arr);
        free(fb_flags);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return PyErr_NoMemory();
    }

    /* Collect fallback postings in ascending doc_id order so 2-way merge is O(M) */
    sr_lex_post_t *fb_posts = NULL;
    size_t n_fb = 0U, cap_fb = 0U;
    for (size_t i = 0U; i < n_docs; ++i) {
        if (fb_flags[i] != 0U) {
            uint16_t fb_dl = 0U;
            if (!sr_lex_call_bm25_fallback(fallback_fn, PyTuple_GET_ITEM(seq, (Py_ssize_t)i), start_rid + (uint32_t)i,
                                           &fb_posts, &n_fb, &cap_fb, &fb_dl)) {
                free(fb_posts);
                free(c_posts);
                free(dl_arr);
                free(fb_flags);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                return NULL;
            }
            dl_arr[i] = fb_dl;
        }
    }

    Py_DECREF(seq);
    free(fb_flags);
    if (has_flags) PyBuffer_Release(&flags_buf);
    if (has_fold) PyBuffer_Release(&fold_buf);
    PyBuffer_Release(&salt_buf);

    if (n_fb > SIZE_MAX - n_c) {
        free(fb_posts);
        free(c_posts);
        free(dl_arr);
        PyErr_SetString(PyExc_OverflowError, "Tokenize output count overflow.");
        return NULL;
    }
    size_t total_m = n_c + n_fb;
    if (total_m > (size_t)PY_SSIZE_T_MAX / 8U) {
        free(fb_posts);
        free(c_posts);
        free(dl_arr);
        PyErr_SetString(PyExc_OverflowError, "Tokenize output exceeds Py_ssize_t limit.");
        return NULL;
    }
    PyObject *ph_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(total_m * 8U));
    PyObject *pd_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(total_m * 4U));
    PyObject *pt_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)total_m);
    PyObject *dl_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_docs * 2U));

    uint64_t total_dl = 0ULL;
    for (size_t i = 0U; i < n_docs; ++i) total_dl += (uint64_t)dl_arr[i];
    PyObject *td_i = PyLong_FromUnsignedLongLong((unsigned long long)total_dl);
    PyObject *tup  = (ph_b && pd_b && pt_b && dl_b && td_i) ? PyTuple_New(5) : NULL;
    if (tup == NULL) {
        Py_XDECREF(ph_b); Py_XDECREF(pd_b); Py_XDECREF(pt_b); Py_XDECREF(dl_b); Py_XDECREF(td_i);
        free(fb_posts);
        free(c_posts);
        free(dl_arr);
        return NULL;
    }

    uint8_t *dl_dst = (uint8_t *)PyBytes_AS_STRING(dl_b);
    for (size_t i = 0U; i < n_docs; ++i) {
        sr_lex_store_u16(dl_dst + i * 2U, dl_arr[i]);
    }
    free(dl_arr);

    /* Linear 2-way merge of c_posts (doc_id ASC) and fb_posts (doc_id ASC) -> exact ascending (doc_id, hash) */
    uint8_t *ph_dst = (uint8_t *)PyBytes_AS_STRING(ph_b);
    uint8_t *pd_dst = (uint8_t *)PyBytes_AS_STRING(pd_b);
    uint8_t *pt_dst = (uint8_t *)PyBytes_AS_STRING(pt_b);
    size_t ic = 0U, ifb = 0U, out_i = 0U;
    while (ic < n_c && ifb < n_fb) {
        sr_lex_post_t rec;
        if (c_posts[ic].doc_id <= fb_posts[ifb].doc_id) {
            rec = c_posts[ic++];
        } else {
            rec = fb_posts[ifb++];
        }
        sr_lex_store_u64(ph_dst + out_i * 8U, rec.hash);
        sr_lex_store_u32(pd_dst + out_i * 4U, rec.doc_id);
        pt_dst[out_i] = rec.tf;
        ++out_i;
    }
    while (ic < n_c) {
        sr_lex_post_t rec = c_posts[ic++];
        sr_lex_store_u64(ph_dst + out_i * 8U, rec.hash);
        sr_lex_store_u32(pd_dst + out_i * 4U, rec.doc_id);
        pt_dst[out_i] = rec.tf;
        ++out_i;
    }
    while (ifb < n_fb) {
        sr_lex_post_t rec = fb_posts[ifb++];
        sr_lex_store_u64(ph_dst + out_i * 8U, rec.hash);
        sr_lex_store_u32(pd_dst + out_i * 4U, rec.doc_id);
        pt_dst[out_i] = rec.tf;
        ++out_i;
    }

    free(fb_posts);
    free(c_posts);

    PyTuple_SET_ITEM(tup, 0, ph_b);
    PyTuple_SET_ITEM(tup, 1, pd_b);
    PyTuple_SET_ITEM(tup, 2, pt_b);
    PyTuple_SET_ITEM(tup, 3, dl_b);
    PyTuple_SET_ITEM(tup, 4, td_i);
    return tup;
}

/* -------------------------------------------------------------------------
 * (3) py_kbm25_compact_merge (Streaming 2-Way BMW Block Merge, Zero Malloc in Pool)
 * Args: (term_hashes_obj, term_offsets_obj, term_df_obj, postings_obj, n_terms,
 *        dl_u16_obj, n_docs, k1, b, avgdl, superseded_mask_obj, erased_mask_obj,
 *        delta_hashes_obj, delta_doc_ids_obj, delta_tfs_obj)
 * Returns: (new_term_hashes_b, new_term_offsets_b, new_term_df_b, new_postings_b)
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t  *pos;
    const uint8_t  *end;
    const uint8_t  *sup_mask;
    const uint8_t  *erased_mask;
    size_t          n_docs;
    int64_t         prev_block_max_doc;
    sr_lex_doc_tf_t buf[SR_LEX_BMW_BLOCK_SIZE];
    uint32_t        buf_len;
    uint32_t        buf_idx;
    int             has_cur;
    int             corrupt;
} sr_lex_bmw_stream_t;

static int sr_lex_bmw_stream_refill(sr_lex_bmw_stream_t *st) {
    st->buf_idx = 0U;
    st->buf_len = 0U;
    while (st->pos < st->end) {
        if ((size_t)(st->end - st->pos) < 8U) {
            st->corrupt = 1;
            st->has_cur = 0;
            return 0;
        }
        uint32_t hdr_max_doc = sr_lex_load_u32(st->pos);
        uint8_t blk_n = st->pos[5];
        uint16_t pay_len = sr_lex_load_u16(st->pos + 6U);
        const uint8_t *p = st->pos + 8U;
        if (blk_n < 1U || blk_n > SR_LEX_BMW_BLOCK_SIZE || (size_t)(st->end - p) < (size_t)pay_len) {
            st->corrupt = 1;
            st->has_cur = 0;
            return 0;
        }
        const uint8_t *p_end = p + (size_t)pay_len;
        int64_t prev = -1;
        uint32_t kept = 0U;
        for (uint32_t k = 0U; k < (uint32_t)blk_n; ++k) {
            uint64_t code = 0ULL;
            unsigned shift = 0U;
            int got = 0;
            while (p < p_end && shift < 63U) {
                uint8_t byte = *p++;
                code |= ((uint64_t)(byte & 0x7FU)) << shift;
                if ((byte & 0x80U) == 0U) { got = 1; break; }
                shift += 7U;
            }
            if (!got) {
                st->corrupt = 1;
                st->has_cur = 0;
                return 0;
            }
            uint64_t flag = code & 1ULL;
            uint64_t delta = code >> 1;
            uint64_t base_doc = (uint64_t)(prev + 1);
            if (delta >= (uint64_t)st->n_docs || base_doc > (uint64_t)st->n_docs - 1ULL - delta) {
                st->corrupt = 1;
                st->has_cur = 0;
                return 0;
            }
            uint32_t doc_id = (uint32_t)(base_doc + delta);
            if (k == 0U && (int64_t)doc_id <= st->prev_block_max_doc) {
                st->corrupt = 1;
                st->has_cur = 0;
                return 0;
            }
            prev = (int64_t)doc_id;
            uint8_t tf = 1U;
            if (flag != 0ULL) {
                if (p >= p_end) {
                    st->corrupt = 1;
                    st->has_cur = 0;
                    return 0;
                }
                tf = *p++;
                if (tf < 1U) tf = 1U;
            }
            if ((st->sup_mask == NULL || st->sup_mask[doc_id] == 0U)
                && (st->erased_mask == NULL || st->erased_mask[doc_id] == 0U)) {
                st->buf[kept].doc_id = doc_id;
                st->buf[kept].tf = tf;
                ++kept;
            }
        }
        if (prev != (int64_t)hdr_max_doc || p != p_end) {
            st->corrupt = 1;
            st->has_cur = 0;
            return 0;
        }
        st->prev_block_max_doc = (int64_t)hdr_max_doc;
        st->pos = p_end;
        if (kept > 0U) {
            st->buf_len = kept;
            st->has_cur = 1;
            return 1;
        }
    }
    st->has_cur = 0;
    return 0;
}

static SR_INLINE void sr_lex_bmw_stream_init(
    sr_lex_bmw_stream_t *st,
    const uint8_t *start, const uint8_t *end,
    const uint8_t *sup_mask, const uint8_t *erased_mask, size_t n_docs
) {
    st->pos = start;
    st->end = end;
    st->sup_mask = sup_mask;
    st->erased_mask = erased_mask;
    st->n_docs = n_docs;
    st->prev_block_max_doc = -1;
    st->buf_len = 0U;
    st->buf_idx = 0U;
    st->has_cur = 0;
    st->corrupt = 0;
    if (start < end) {
        (void)sr_lex_bmw_stream_refill(st);
    }
}

static SR_INLINE void sr_lex_bmw_stream_advance(sr_lex_bmw_stream_t *st) {
    if (!st->has_cur) return;
    st->buf_idx++;
    if (st->buf_idx >= st->buf_len) {
        (void)sr_lex_bmw_stream_refill(st);
    }
}

typedef struct {
    const uint8_t       *old_hashes;
    const uint8_t       *old_offsets;
    const uint8_t       *old_postings;
    size_t               n_old_terms;
    const uint8_t       *dl_u16_bytes;
    size_t               n_docs;
    double               k1;
    double               b_val;
    double               avgdl;
    const uint8_t       *sup_mask;
    const uint8_t       *erased_mask;
    const sr_lex_post_t *delta_sorted;
    size_t               n_delta;
    size_t               old_bkt_off[257];
    size_t               del_bkt_off[257];
    size_t               new_bkt_terms[256];
    size_t               new_bkt_bytes[256];
    size_t               new_term_base[257];
    size_t               new_byte_base[257];
    uint8_t             *out_hashes;
    uint8_t             *out_offsets;
    uint8_t             *out_df;
    uint8_t             *out_postings;
    sr_atomic_i32_t      next_bucket;
    sr_atomic_i32_t      corrupt_flag;
} sr_lex_compact_ctx_t;

/* Process one MSB hash bucket in pass=0 (size only) or pass=1 (encode into outputs). */
static void sr_lex_compact_one_bucket(sr_lex_compact_ctx_t *ctx, int bi, int encode_pass) {
    size_t oi = ctx->old_bkt_off[bi];
    size_t o_end = ctx->old_bkt_off[bi + 1];
    size_t di = ctx->del_bkt_off[bi];
    size_t d_end = ctx->del_bkt_off[bi + 1];

    size_t out_ti = encode_pass ? ctx->new_term_base[bi] : 0U;
    size_t out_ti_end = encode_pass ? ctx->new_term_base[bi + 1] : 0U;
    size_t byte_pos = encode_pass ? ctx->new_byte_base[bi] : 0U;
    size_t byte_end = encode_pass ? ctx->new_byte_base[bi + 1] : 0U;
    size_t n_terms = 0U;
    size_t n_bytes = 0U;

    sr_lex_bmw_stream_t st;
    sr_lex_doc_tf_t out_blk[SR_LEX_BMW_BLOCK_SIZE];

    while (oi < o_end || di < d_end) {
        if (sr_atomic_load_i32_acq(&ctx->corrupt_flag) != 0) return;

        int has_old = (oi < o_end);
        int has_del = (di < d_end);
        uint64_t h_old = has_old ? sr_lex_load_u64(ctx->old_hashes + oi * 8U) : 0ULL;
        uint64_t h_del = has_del ? ctx->delta_sorted[di].hash : 0ULL;

        int take_old = 0, take_del = 0;
        uint64_t h = 0ULL;
        if (has_old && (!has_del || h_old < h_del)) {
            take_old = 1; h = h_old;
        } else if (has_del && (!has_old || h_del < h_old)) {
            take_del = 1; h = h_del;
        } else {
            take_old = 1; take_del = 1; h = h_old;
        }

        size_t dj = di;
        if (take_del) {
            while (dj < d_end && ctx->delta_sorted[dj].hash == h) ++dj;
        }

        if (take_old) {
            uint64_t off0 = sr_lex_load_u64(ctx->old_offsets + oi * 8U);
            uint64_t off1 = sr_lex_load_u64(ctx->old_offsets + (oi + 1U) * 8U);
            sr_lex_bmw_stream_init(
                &st, ctx->old_postings + off0, ctx->old_postings + off1,
                ctx->sup_mask, ctx->erased_mask, ctx->n_docs
            );
            if (st.corrupt) {
                sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
                return;
            }
            ++oi;
        } else {
            st.has_cur = 0;
            st.corrupt = 0;
        }

        size_t term_start_byte = byte_pos;
        uint32_t term_df = 0U;
        size_t out_n = 0U;
        size_t dp = di;

        while (st.has_cur || dp < dj) {
            sr_lex_doc_tf_t item;
            if (st.has_cur && (dp >= dj || st.buf[st.buf_idx].doc_id < ctx->delta_sorted[dp].doc_id)) {
                item = st.buf[st.buf_idx];
                sr_lex_bmw_stream_advance(&st);
                if (st.corrupt) {
                    sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
                    return;
                }
            } else if (dp < dj && (!st.has_cur || ctx->delta_sorted[dp].doc_id < st.buf[st.buf_idx].doc_id)) {
                item.doc_id = ctx->delta_sorted[dp].doc_id;
                item.tf = ctx->delta_sorted[dp].tf;
                ++dp;
            } else {
                /* Same doc_id in both: prefer delta, advance both */
                item.doc_id = ctx->delta_sorted[dp].doc_id;
                item.tf = ctx->delta_sorted[dp].tf;
                ++dp;
                sr_lex_bmw_stream_advance(&st);
                if (st.corrupt) {
                    sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
                    return;
                }
            }
            out_blk[out_n++] = item;
            ++term_df;
            if (out_n == SR_LEX_BMW_BLOCK_SIZE) {
                size_t blk_sz = sr_lex_bmw_block_size_dt(out_blk, out_n);
                if (encode_pass) {
                    if (blk_sz > byte_end - byte_pos) {
                        sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
                        return;
                    }
                    byte_pos += sr_lex_encode_bmw_block_dt(
                        out_blk, out_n, ctx->dl_u16_bytes,
                        ctx->k1, ctx->b_val, ctx->avgdl,
                        ctx->out_postings + byte_pos
                    );
                } else {
                    n_bytes += blk_sz;
                }
                out_n = 0U;
            }
        }

        if (out_n > 0U) {
            size_t blk_sz = sr_lex_bmw_block_size_dt(out_blk, out_n);
            if (encode_pass) {
                if (blk_sz > byte_end - byte_pos) {
                    sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
                    return;
                }
                byte_pos += sr_lex_encode_bmw_block_dt(
                    out_blk, out_n, ctx->dl_u16_bytes,
                    ctx->k1, ctx->b_val, ctx->avgdl,
                    ctx->out_postings + byte_pos
                );
            } else {
                n_bytes += blk_sz;
            }
        }

        if (term_df > 0U) {
            if (encode_pass) {
                if (out_ti >= out_ti_end) {
                    sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
                    return;
                }
                sr_lex_store_u64(ctx->out_hashes + out_ti * 8U, h);
                sr_lex_store_u64(ctx->out_offsets + out_ti * 8U, (uint64_t)term_start_byte);
                sr_lex_store_u32(ctx->out_df + out_ti * 4U, term_df);
                ++out_ti;
            } else {
                ++n_terms;
            }
        }
        di = dj;
    }

    if (encode_pass) {
        if (out_ti != out_ti_end || byte_pos != byte_end) {
            sr_atomic_store_i32_sc(&ctx->corrupt_flag, 1);
        }
    } else {
        ctx->new_bkt_terms[bi] = n_terms;
        ctx->new_bkt_bytes[bi] = n_bytes;
    }
}

static void sr_lex_task_compact_size(void *raw, int tid, int n_threads) {
    (void)tid; (void)n_threads;
    sr_lex_compact_ctx_t *ctx = (sr_lex_compact_ctx_t *)raw;
    for (;;) {
        int32_t bi = sr_atomic_fetch_add_i32_sc(&ctx->next_bucket, 1);
        if (bi >= 256 || sr_atomic_load_i32_acq(&ctx->corrupt_flag) != 0) break;
        sr_lex_compact_one_bucket(ctx, bi, 0);
    }
}

static void sr_lex_task_compact_encode(void *raw, int tid, int n_threads) {
    (void)tid; (void)n_threads;
    sr_lex_compact_ctx_t *ctx = (sr_lex_compact_ctx_t *)raw;
    for (;;) {
        int32_t bi = sr_atomic_fetch_add_i32_sc(&ctx->next_bucket, 1);
        if (bi >= 256 || sr_atomic_load_i32_acq(&ctx->corrupt_flag) != 0) break;
        sr_lex_compact_one_bucket(ctx, bi, 1);
    }
}

static PyObject *py_kbm25_compact_merge(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *th_obj = NULL, *to_obj = NULL, *tdf_obj = NULL, *post_obj = NULL, *dl_obj = NULL;
    Py_ssize_t n_terms_ss = 0, n_docs_ss = 0;
    double k1 = 1.2, b_val = 0.75, avgdl = 1.0;
    PyObject *sup_obj = Py_None, *erased_obj = Py_None;
    PyObject *dh_obj = Py_None, *dd_obj = Py_None, *dt_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOOOnOndddOOOOO:kbm25_compact_merge",
            &th_obj, &to_obj, &tdf_obj, &post_obj, &n_terms_ss,
            &dl_obj, &n_docs_ss, &k1, &b_val, &avgdl,
            &sup_obj, &erased_obj, &dh_obj, &dd_obj, &dt_obj)) {
        return NULL;
    }

    if (n_terms_ss < 0 || n_docs_ss < 0
        || !isfinite(k1) || k1 < 0.0
        || !isfinite(b_val) || b_val < 0.0 || b_val > 1.0
        || !isfinite(avgdl) || avgdl <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "Invalid scalar arguments to kbm25_compact_merge.");
        return NULL;
    }

    size_t n_terms = (size_t)n_terms_ss;
    size_t n_docs  = (size_t)n_docs_ss;
    if (n_terms > (SIZE_MAX / 8U) - 1U || n_docs > 0x7FFFFFFFU) {
        PyErr_SetString(PyExc_OverflowError, "n_terms or n_docs exceeds maximum supported bounds.");
        return NULL;
    }

    Py_buffer th_buf, to_buf, tdf_buf, post_buf, dl_buf;
    Py_buffer sup_buf, erased_buf, dh_buf, dd_buf, dt_buf;
    int has_th = 0, has_to = 0, has_tdf = 0, has_post = 0, has_dl = 0;
    int has_sup = 0, has_erased = 0, has_dh = 0, has_dd = 0, has_dt = 0;
    uint8_t *old_hashes_snap   = NULL;
    uint8_t *old_offsets_snap  = NULL;
    uint8_t *old_postings_snap = NULL;
    uint8_t *dl_snap           = NULL;
    uint8_t *sup_snap          = NULL;
    uint8_t *erased_snap       = NULL;
    PyObject *ret = NULL;
    sr_lex_post_t *delta_sorted = NULL;
    sr_lex_compact_ctx_t *cctx = NULL;

    if (sr_get_buffer(th_obj, &th_buf) < 0) goto cleanup;
    has_th = 1;
    if (sr_get_buffer(to_obj, &to_buf) < 0) goto cleanup;
    has_to = 1;
    if (sr_get_buffer(tdf_obj, &tdf_buf) < 0) goto cleanup;
    has_tdf = 1;
    if (sr_get_buffer(post_obj, &post_buf) < 0) goto cleanup;
    has_post = 1;
    if (sr_get_buffer(dl_obj, &dl_buf) < 0) goto cleanup;
    has_dl = 1;

    if ((size_t)th_buf.len / 8U < n_terms
        || (size_t)to_buf.len / 8U < n_terms + 1U
        || (size_t)tdf_buf.len / 4U < n_terms
        || (size_t)dl_buf.len / 2U < n_docs) {
        PyErr_SetString(PyExc_ValueError, "Compact merge input buffer too small.");
        goto cleanup;
    }

    if (sr_get_opt_buffer(sup_obj, &sup_buf, &has_sup) < 0) goto cleanup;
    if (has_sup && (size_t)sup_buf.len < n_docs) {
        PyErr_SetString(PyExc_ValueError, "superseded_mask buffer smaller than n_docs.");
        goto cleanup;
    }
    if (sr_get_opt_buffer(erased_obj, &erased_buf, &has_erased) < 0) goto cleanup;
    if (has_erased && (size_t)erased_buf.len < n_docs) {
        PyErr_SetString(PyExc_ValueError, "erased_mask buffer smaller than n_docs.");
        goto cleanup;
    }

    size_t n_delta_raw = 0U;
    int any_del = (dh_obj != Py_None || dd_obj != Py_None || dt_obj != Py_None);
    if (any_del) {
        if (dh_obj == Py_None || dd_obj == Py_None || dt_obj == Py_None) {
            PyErr_SetString(PyExc_ValueError, "delta_hashes, delta_doc_ids, and delta_tfs must all be provided or all None.");
            goto cleanup;
        }
        if (sr_get_buffer(dh_obj, &dh_buf) < 0) goto cleanup;
        has_dh = 1;
        if (sr_get_buffer(dd_obj, &dd_buf) < 0) goto cleanup;
        has_dd = 1;
        if (sr_get_buffer(dt_obj, &dt_buf) < 0) goto cleanup;
        has_dt = 1;
        if (((size_t)dh_buf.len % 8U) != 0U || ((size_t)dd_buf.len % 4U) != 0U
            || ((size_t)dh_buf.len / 8U) != ((size_t)dd_buf.len / 4U)
            || ((size_t)dh_buf.len / 8U) != (size_t)dt_buf.len) {
            PyErr_SetString(PyExc_ValueError, "Mismatched delta posting buffer lengths.");
            goto cleanup;
        }
        n_delta_raw = (size_t)dt_buf.len;
        if (n_delta_raw > SIZE_MAX / sizeof(sr_lex_post_t)) {
            PyErr_SetString(PyExc_OverflowError, "Delta postings count exceeds memory limits.");
            goto cleanup;
        }
    }

    /* Snapshot mutable input buffers into private heap copies under the GIL (zero TOCTOU across Pass 1 & Pass 2) */
    size_t old_hashes_sz   = n_terms * 8U;
    size_t old_offsets_sz  = (n_terms + 1U) * 8U;
    size_t old_postings_sz = (size_t)post_buf.len;
    size_t dl_sz           = n_docs * 2U;

    if (old_hashes_sz > 0U) {
        old_hashes_snap = (uint8_t *)malloc(old_hashes_sz);
        if (old_hashes_snap == NULL) { PyErr_NoMemory(); goto cleanup; }
        memcpy(old_hashes_snap, sr_buf_ptr(&th_buf), old_hashes_sz);
    }
    old_offsets_snap = (uint8_t *)malloc(old_offsets_sz);
    if (old_offsets_snap == NULL) { PyErr_NoMemory(); goto cleanup; }
    memcpy(old_offsets_snap, sr_buf_ptr(&to_buf), old_offsets_sz);

    if (old_postings_sz > 0U) {
        old_postings_snap = (uint8_t *)malloc(old_postings_sz);
        if (old_postings_snap == NULL) { PyErr_NoMemory(); goto cleanup; }
        memcpy(old_postings_snap, sr_buf_ptr(&post_buf), old_postings_sz);
    }
    if (dl_sz > 0U) {
        dl_snap = (uint8_t *)malloc(dl_sz);
        if (dl_snap == NULL) { PyErr_NoMemory(); goto cleanup; }
        memcpy(dl_snap, sr_buf_ptr(&dl_buf), dl_sz);
    }
    if (has_sup && n_docs > 0U) {
        sup_snap = (uint8_t *)malloc(n_docs);
        if (sup_snap == NULL) { PyErr_NoMemory(); goto cleanup; }
        memcpy(sup_snap, sr_buf_ptr(&sup_buf), n_docs);
    }
    if (has_erased && n_docs > 0U) {
        erased_snap = (uint8_t *)malloc(n_docs);
        if (erased_snap == NULL) { PyErr_NoMemory(); goto cleanup; }
        memcpy(erased_snap, sr_buf_ptr(&erased_buf), n_docs);
    }

    const uint8_t *old_hashes   = (old_hashes_snap != NULL)   ? old_hashes_snap   : &k_sr_empty_byte;
    const uint8_t *old_offsets  = old_offsets_snap;
    const uint8_t *old_postings = (old_postings_snap != NULL) ? old_postings_snap : &k_sr_empty_byte;
    const uint8_t *dl_bytes     = (dl_snap != NULL)           ? dl_snap           : &k_sr_empty_byte;
    const uint8_t *sup_ptr      = sup_snap;
    const uint8_t *erased_ptr   = erased_snap;

    /* Validate compacted term_offsets & term_hashes monotonicity on PRIVATE snapshots fail-closed */
    uint64_t prev_off = sr_lex_load_u64(old_offsets);
    if (prev_off != 0ULL || prev_off > (uint64_t)old_postings_sz) {
        PyErr_SetString(PyExc_ValueError, "Corrupted term_offsets[0] in kbm25_compact_merge.");
        goto cleanup;
    }
    uint64_t prev_h = 0ULL;
    for (size_t i = 0U; i < n_terms; ++i) {
        uint64_t cur_h = sr_lex_load_u64(old_hashes + i * 8U);
        if (i > 0U && cur_h <= prev_h) {
            PyErr_SetString(PyExc_ValueError, "term_hashes must be strictly increasing in kbm25_compact_merge.");
            goto cleanup;
        }
        prev_h = cur_h;
        uint64_t nxt_off = sr_lex_load_u64(old_offsets + (i + 1U) * 8U);
        if (nxt_off < prev_off || nxt_off > (uint64_t)old_postings_sz) {
            PyErr_SetString(PyExc_ValueError, "Corrupted term_offsets bounds in kbm25_compact_merge.");
            goto cleanup;
        }
        prev_off = nxt_off;
    }

    if (n_terms == 0U && n_delta_raw == 0U) {
        PyObject *th_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *to_b = PyBytes_FromStringAndSize(NULL, 8);
        PyObject *df_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *po_b = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *tup  = (th_b && to_b && df_b && po_b) ? PyTuple_New(4) : NULL;
        if (to_b != NULL) memset(PyBytes_AS_STRING(to_b), 0, 8U);
        if (tup == NULL) {
            Py_XDECREF(th_b); Py_XDECREF(to_b); Py_XDECREF(df_b); Py_XDECREF(po_b);
            goto cleanup;
        }
        PyTuple_SET_ITEM(tup, 0, th_b);
        PyTuple_SET_ITEM(tup, 1, to_b);
        PyTuple_SET_ITEM(tup, 2, df_b);
        PyTuple_SET_ITEM(tup, 3, po_b);
        ret = tup;
        goto cleanup;
    }

    sr_pool_ensure_init();

    cctx = (sr_lex_compact_ctx_t *)calloc(1U, sizeof(sr_lex_compact_ctx_t));
    if (cctx == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }

    size_t n_delta_live = 0U;
    int bad_delta_doc = 0;
    if (n_delta_raw > 0U) {
        delta_sorted = (sr_lex_post_t *)malloc(n_delta_raw * sizeof(sr_lex_post_t));
        if (delta_sorted == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
        const uint8_t *dh_p = sr_buf_ptr(&dh_buf);
        const uint8_t *dd_p = sr_buf_ptr(&dd_buf);
        const uint8_t *dt_p = sr_buf_ptr(&dt_buf);

        Py_BEGIN_ALLOW_THREADS
        for (size_t i = 0U; i < n_delta_raw; ++i) {
            uint32_t did = sr_load_u32_once(dd_p + i * 4U);
            if ((size_t)did >= n_docs) {
                bad_delta_doc = 1;
                break;
            }
            if (erased_ptr != NULL && erased_ptr[did] != 0U) continue;
            uint8_t tf = dt_p[i];
            if (tf < 1U) tf = 1U;
            delta_sorted[n_delta_live].hash = sr_lex_load_u64(dh_p + i * 8U);
            delta_sorted[n_delta_live].doc_id = did;
            delta_sorted[n_delta_live].tf = tf;
            ++n_delta_live;
        }
        if (!bad_delta_doc && n_delta_live > 1U) {
            sr_lex_sort_posts(delta_sorted, n_delta_live);
            /* Deduplicate identical (hash, doc_id) keeping latest */
            size_t wr = 0U;
            for (size_t i = 0U; i < n_delta_live; ++i) {
                if (wr > 0U && delta_sorted[i].hash == delta_sorted[wr - 1U].hash
                    && delta_sorted[i].doc_id == delta_sorted[wr - 1U].doc_id) {
                    delta_sorted[wr - 1U].tf = delta_sorted[i].tf;
                } else {
                    delta_sorted[wr++] = delta_sorted[i];
                }
            }
            n_delta_live = wr;
        }
        Py_END_ALLOW_THREADS

        if (bad_delta_doc) {
            PyErr_SetString(PyExc_ValueError, "Out-of-bounds delta doc_id in kbm25_compact_merge.");
            goto cleanup;
        }
    }

    cctx->old_hashes = old_hashes;
    cctx->old_offsets = old_offsets;
    cctx->old_postings = old_postings;
    cctx->n_old_terms = n_terms;
    cctx->dl_u16_bytes = dl_bytes;
    cctx->n_docs = n_docs;
    cctx->k1 = k1;
    cctx->b_val = b_val;
    cctx->avgdl = (avgdl < 1.0) ? 1.0 : avgdl;
    cctx->sup_mask = sup_ptr;
    cctx->erased_mask = erased_ptr;
    cctx->delta_sorted = delta_sorted;
    cctx->n_delta = n_delta_live;

    /* Compute 256 MSB bucket boundaries for sorted old_hashes & sorted delta_sorted */
    for (int bi = 0; bi < 256; ++bi) {
        uint64_t bound = ((uint64_t)(unsigned)bi) << 56;
        size_t lo = 0U, hi = n_terms;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (sr_lex_load_u64(old_hashes + mid * 8U) < bound) lo = mid + 1U;
            else hi = mid;
        }
        cctx->old_bkt_off[bi] = lo;

        lo = 0U; hi = n_delta_live;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (delta_sorted[mid].hash < bound) lo = mid + 1U;
            else hi = mid;
        }
        cctx->del_bkt_off[bi] = lo;
    }
    cctx->old_bkt_off[256] = n_terms;
    cctx->del_bkt_off[256] = n_delta_live;

    int max_t = ((n_terms + n_delta_live) >= 1024U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);

    /* Pass 1: Parallel dry-run merge -> exact term counts & BMW byte sizes */
    Py_BEGIN_ALLOW_THREADS
    sr_atomic_store_i32_sc(&cctx->next_bucket, 0);
    sr_atomic_store_i32_sc(&cctx->corrupt_flag, 0);
    int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (nt == 1) {
        sr_lex_task_compact_size(cctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_lex_task_compact_size, cctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    if (sr_atomic_load_i32_acq(&cctx->corrupt_flag) != 0) {
        PyErr_SetString(PyExc_ValueError, "Corrupted BMW posting block detected during kbm25_compact_merge.");
        goto cleanup;
    }

    size_t total_terms = 0U;
    size_t total_bytes = 0U;
    for (int bi = 0; bi < 256; ++bi) {
        cctx->new_term_base[bi] = total_terms;
        cctx->new_byte_base[bi] = total_bytes;
        if (cctx->new_bkt_terms[bi] > SIZE_MAX - total_terms
            || cctx->new_bkt_bytes[bi] > SIZE_MAX - total_bytes) {
            PyErr_SetString(PyExc_OverflowError, "Compacted output size overflow.");
            goto cleanup;
        }
        total_terms += cctx->new_bkt_terms[bi];
        total_bytes += cctx->new_bkt_bytes[bi];
    }
    cctx->new_term_base[256] = total_terms;
    cctx->new_byte_base[256] = total_bytes;

    if (total_terms > ((size_t)PY_SSIZE_T_MAX / 8U) - 1U
        || total_bytes > (size_t)PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Compacted output exceeds Py_ssize_t limit.");
        goto cleanup;
    }

    PyObject *th_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(total_terms * 8U));
    PyObject *to_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((total_terms + 1U) * 8U));
    PyObject *df_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(total_terms * 4U));
    PyObject *po_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)total_bytes);
    PyObject *tup  = (th_b && to_b && df_b && po_b) ? PyTuple_New(4) : NULL;
    if (tup == NULL) {
        Py_XDECREF(th_b); Py_XDECREF(to_b); Py_XDECREF(df_b); Py_XDECREF(po_b);
        goto cleanup;
    }

    cctx->out_hashes   = (uint8_t *)PyBytes_AS_STRING(th_b);
    cctx->out_offsets  = (uint8_t *)PyBytes_AS_STRING(to_b);
    cctx->out_df       = (uint8_t *)PyBytes_AS_STRING(df_b);
    cctx->out_postings = (uint8_t *)PyBytes_AS_STRING(po_b);

    if (total_terms > 0U) {
        Py_BEGIN_ALLOW_THREADS
        sr_atomic_store_i32_sc(&cctx->next_bucket, 0);
        int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
        if (nt == 1) {
            sr_lex_task_compact_encode(cctx, 0, 1);
        } else {
            sr_pool_run_locked(sr_lex_task_compact_encode, cctx, nt);
            sr_pool_end();
        }
        Py_END_ALLOW_THREADS
    }

    sr_lex_store_u64(cctx->out_offsets + total_terms * 8U, (uint64_t)total_bytes);

    if (sr_atomic_load_i32_acq(&cctx->corrupt_flag) != 0) {
        Py_DECREF(th_b); Py_DECREF(to_b); Py_DECREF(df_b); Py_DECREF(po_b); Py_DECREF(tup);
        PyErr_SetString(PyExc_ValueError, "Corrupted BMW posting block detected during compact encode.");
        goto cleanup;
    }

    PyTuple_SET_ITEM(tup, 0, th_b);
    PyTuple_SET_ITEM(tup, 1, to_b);
    PyTuple_SET_ITEM(tup, 2, df_b);
    PyTuple_SET_ITEM(tup, 3, po_b);
    ret = tup;

cleanup:
    free(cctx);
    free(delta_sorted);
    free(erased_snap);
    free(sup_snap);
    free(dl_snap);
    free(old_postings_snap);
    free(old_offsets_snap);
    free(old_hashes_snap);
    if (has_dt) PyBuffer_Release(&dt_buf);
    if (has_dd) PyBuffer_Release(&dd_buf);
    if (has_dh) PyBuffer_Release(&dh_buf);
    if (has_erased) PyBuffer_Release(&erased_buf);
    if (has_sup) PyBuffer_Release(&sup_buf);
    if (has_dl) PyBuffer_Release(&dl_buf);
    if (has_post) PyBuffer_Release(&post_buf);
    if (has_tdf) PyBuffer_Release(&tdf_buf);
    if (has_to) PyBuffer_Release(&to_buf);
    if (has_th) PyBuffer_Release(&th_buf);
    return ret;
}

/* -------------------------------------------------------------------------
 * (4) py_lexbloom_encode_batch
 * Args: (texts, salt_bytes, n_bits, max_tokens, fold_u16_obj, flags_u8_obj, fallback_fn)
 * Returns: packed_u8_bytes (N * (n_bits // 8) bytes)
 * ------------------------------------------------------------------------- */

typedef struct {
    const sr_lex_str_snap_t *snaps;
    size_t                   n_docs;
    const sr_b2b_key_t      *bk;
    uint32_t                 n_bits;
    size_t                   n_bytes;
    const uint8_t           *fold_u16_bytes;
    const uint8_t           *flags_u8_lut;
    sr_lex_bloom_ws_t       *workers;
    uint8_t                 *out_packed;
    uint8_t                 *fb_flags;
} sr_lex_bloom_ctx_t;

static void sr_lex_task_bloom_encode(void *raw, int tid, int n_threads) {
    sr_lex_bloom_ctx_t *ctx = (sr_lex_bloom_ctx_t *)raw;
    size_t s0 = 0U, s1 = 0U;
    sr_partition_range(ctx->n_docs, tid, n_threads, &s0, &s1);
    sr_lex_bloom_ws_t *ws = &ctx->workers[tid];
    for (size_t i = s0; i < s1; ++i) {
        uint8_t *row = ctx->out_packed + i * ctx->n_bytes;
        int rc = sr_lex_bloom_encode_doc(
            &ctx->snaps[i], ctx->bk, ctx->n_bits,
            ctx->fold_u16_bytes, ctx->flags_u8_lut, ws, row
        );
        ctx->fb_flags[i] = (rc == SR_LEX_FALLBACK) ? 1U : 0U;
    }
}

static int sr_lex_alloc_bloom_workers(
    int plan_t, size_t folded_cap, size_t max_tokens, sr_lex_bloom_ws_t **out_ws
) {
    if (folded_cap < 16U) folded_cap = 16U;
    size_t seen_cap = 256U;
    while (seen_cap < max_tokens * 2U && seen_cap < 32768U) {
        seen_cap <<= 1;
    }
    sr_lex_bloom_ws_t *ws = (sr_lex_bloom_ws_t *)calloc((size_t)plan_t, sizeof(sr_lex_bloom_ws_t));
    if (ws == NULL) return 0;
    for (int t = 0; t < plan_t; ++t) {
        ws[t].seen_cap   = seen_cap;
        ws[t].seen_mask  = seen_cap - 1U;
        ws[t].max_tokens = max_tokens;
        ws[t].seen_h0    = (uint64_t *)malloc(seen_cap * sizeof(uint64_t));
        ws[t].seen_h1    = (uint64_t *)malloc(seen_cap * sizeof(uint64_t));
        ws[t].seen_occ   = (uint8_t  *)calloc(seen_cap, sizeof(uint8_t));
        ws[t].seen_used  = (uint32_t *)malloc(max_tokens * sizeof(uint32_t));
        ws[t].folded     = (uint16_t *)malloc(folded_cap * sizeof(uint16_t));
        ws[t].utf8_buf   = (uint8_t  *)malloc(SR_LEX_UTF8_BUF_CAP);
        if (!ws[t].seen_h0 || !ws[t].seen_h1 || !ws[t].seen_occ
            || !ws[t].seen_used || !ws[t].folded || !ws[t].utf8_buf) {
            for (int j = 0; j <= t; ++j) {
                free(ws[j].seen_h0);
                free(ws[j].seen_h1);
                free(ws[j].seen_occ);
                free(ws[j].seen_used);
                free(ws[j].folded);
                free(ws[j].utf8_buf);
            }
            free(ws);
            return 0;
        }
    }
    *out_ws = ws;
    return 1;
}

static void sr_lex_free_bloom_workers(int plan_t, sr_lex_bloom_ws_t *ws) {
    if (ws == NULL) return;
    for (int t = 0; t < plan_t; ++t) {
        free(ws[t].seen_h0);
        free(ws[t].seen_h1);
        free(ws[t].seen_occ);
        free(ws[t].seen_used);
        free(ws[t].folded);
        free(ws[t].utf8_buf);
    }
    free(ws);
}

static PyObject *py_lexbloom_encode_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *texts_obj = NULL;
    PyObject *salt_obj = NULL;
    int n_bits_i = 1024;
    Py_ssize_t max_tokens_ss = 96;
    PyObject *fold_obj = Py_None;
    PyObject *flags_obj = Py_None;
    PyObject *fallback_fn = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOinOOO:lexbloom_encode_batch",
            &texts_obj, &salt_obj, &n_bits_i, &max_tokens_ss,
            &fold_obj, &flags_obj, &fallback_fn)) {
        return NULL;
    }

    if (n_bits_i < 8 || n_bits_i > 65536 || (n_bits_i & (n_bits_i - 1)) != 0) {
        PyErr_SetString(PyExc_ValueError, "n_bits must be a power of 2 in [8, 65536].");
        return NULL;
    }

    Py_buffer salt_buf;
    if (sr_get_buffer(salt_obj, &salt_buf) < 0) {
        return NULL;
    }
    if (salt_buf.len > 64) {
        PyBuffer_Release(&salt_buf);
        PyErr_SetString(PyExc_ValueError, "salt length must be <= 64 bytes.");
        return NULL;
    }

    Py_buffer fold_buf, flags_buf;
    int has_fold = 0, has_flags = 0;
    const uint8_t *fold_ptr = NULL, *flags_ptr = NULL;
    if (!sr_lex_acquire_luts(fold_obj, flags_obj, &fold_buf, &has_fold, &flags_buf, &has_flags, &fold_ptr, &flags_ptr)) {
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    PyObject *seq = PySequence_Tuple(texts_obj);
    if (seq == NULL) {
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    size_t n_docs = (size_t)PyTuple_GET_SIZE(seq);
    uint32_t n_bits = (uint32_t)n_bits_i;
    size_t n_bytes = (size_t)(n_bits >> 3);

    if (n_docs > 0U && n_bytes > (size_t)PY_SSIZE_T_MAX / n_docs) {
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return PyErr_NoMemory();
    }

    PyObject *out_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_docs * n_bytes));
    if (out_b == NULL) {
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }
    if (n_docs == 0U || max_tokens_ss <= 0) {
        if (n_docs > 0U) memset(PyBytes_AS_STRING(out_b), 0, n_docs * n_bytes);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return out_b;
    }

    uint8_t *out_packed = (uint8_t *)PyBytes_AS_STRING(out_b);
    size_t max_tokens = (size_t)max_tokens_ss;

    /* If max_tokens > 8192, delegate cleanly to fallback_fn */
    if (max_tokens > 8192U) {
        if (fallback_fn == NULL || !PyCallable_Check(fallback_fn)) {
            Py_DECREF(out_b);
            Py_DECREF(seq);
            if (has_flags) PyBuffer_Release(&flags_buf);
            if (has_fold) PyBuffer_Release(&fold_buf);
            PyBuffer_Release(&salt_buf);
            PyErr_SetString(PyExc_TypeError, "fallback_fn must be callable when max_tokens > 8192.");
            return NULL;
        }
        for (size_t i = 0U; i < n_docs; ++i) {
            PyObject *row_obj = PyObject_CallFunctionObjArgs(fallback_fn, PyTuple_GET_ITEM(seq, (Py_ssize_t)i), NULL);
            if (row_obj == NULL) {
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                return NULL;
            }
            Py_buffer rb;
            if (sr_get_buffer(row_obj, &rb) < 0) {
                Py_DECREF(row_obj);
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                return NULL;
            }
            if ((size_t)rb.len != n_bytes) {
                PyBuffer_Release(&rb);
                Py_DECREF(row_obj);
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                PyErr_SetString(PyExc_ValueError, "fallback_fn returned row with wrong byte length.");
                return NULL;
            }
            memcpy(out_packed + i * n_bytes, sr_buf_ptr(&rb), n_bytes);
            PyBuffer_Release(&rb);
            Py_DECREF(row_obj);
        }
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return out_b;
    }

    sr_pool_ensure_init();
    sr_b2b_key_t bk;
    sr_b2b_prepare_key(&bk, sr_buf_ptr(&salt_buf), (size_t)salt_buf.len, 16U);

    size_t max_len_cp = 0U;
    sr_lex_str_snap_t *snaps = sr_lex_snapshot_texts(seq, n_docs, SR_LEX_BLOOM_MAX_INPUT_CHARS, &max_len_cp);
    if (snaps == NULL) {
        Py_DECREF(out_b);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return NULL;
    }

    int max_t = (n_docs >= 64U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    sr_lex_bloom_ws_t *workers = NULL;
    uint8_t *fb_flags = (uint8_t *)calloc(n_docs, sizeof(uint8_t));
    if (fb_flags == NULL || !sr_lex_alloc_bloom_workers(plan_t, max_len_cp + 16U, max_tokens, &workers)) {
        free(fb_flags);
        sr_lex_free_bloom_workers(plan_t, workers);
        sr_lex_release_snaps(snaps, n_docs);
        Py_DECREF(out_b);
        Py_DECREF(seq);
        if (has_flags) PyBuffer_Release(&flags_buf);
        if (has_fold) PyBuffer_Release(&fold_buf);
        PyBuffer_Release(&salt_buf);
        return PyErr_NoMemory();
    }

    sr_lex_bloom_ctx_t ctx;
    ctx.snaps = snaps;
    ctx.n_docs = n_docs;
    ctx.bk = &bk;
    ctx.n_bits = n_bits;
    ctx.n_bytes = n_bytes;
    ctx.fold_u16_bytes = fold_ptr;
    ctx.flags_u8_lut = flags_ptr;
    ctx.workers = workers;
    ctx.out_packed = out_packed;
    ctx.fb_flags = fb_flags;

    Py_BEGIN_ALLOW_THREADS
    int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (nt == 1) {
        sr_lex_task_bloom_encode(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_lex_task_bloom_encode, &ctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    sr_lex_free_bloom_workers(plan_t, workers);
    sr_lex_release_snaps(snaps, n_docs);

    /* Fallback docs under GIL (using immutable tuple snapshot) */
    for (size_t i = 0U; i < n_docs; ++i) {
        if (fb_flags[i] != 0U) {
            if (fallback_fn == NULL || !PyCallable_Check(fallback_fn)) {
                free(fb_flags);
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                PyErr_SetString(PyExc_TypeError, "fallback_fn must be callable when a document requires Python fallback.");
                return NULL;
            }
            PyObject *row_obj = PyObject_CallFunctionObjArgs(fallback_fn, PyTuple_GET_ITEM(seq, (Py_ssize_t)i), NULL);
            if (row_obj == NULL) {
                free(fb_flags);
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                return NULL;
            }
            Py_buffer rb;
            if (sr_get_buffer(row_obj, &rb) < 0) {
                Py_DECREF(row_obj);
                free(fb_flags);
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                return NULL;
            }
            if ((size_t)rb.len != n_bytes) {
                PyBuffer_Release(&rb);
                Py_DECREF(row_obj);
                free(fb_flags);
                Py_DECREF(out_b);
                Py_DECREF(seq);
                if (has_flags) PyBuffer_Release(&flags_buf);
                if (has_fold) PyBuffer_Release(&fold_buf);
                PyBuffer_Release(&salt_buf);
                PyErr_SetString(PyExc_ValueError, "fallback_fn returned row with wrong byte length.");
                return NULL;
            }
            memcpy(out_packed + i * n_bytes, sr_buf_ptr(&rb), n_bytes);
            PyBuffer_Release(&rb);
            Py_DECREF(row_obj);
        }
    }

    free(fb_flags);
    Py_DECREF(seq);
    if (has_flags) PyBuffer_Release(&flags_buf);
    if (has_fold) PyBuffer_Release(&fold_buf);
    PyBuffer_Release(&salt_buf);
    return out_b;
}

#endif /* SIMERON_FAST_CPU_LEXICAL_H */
