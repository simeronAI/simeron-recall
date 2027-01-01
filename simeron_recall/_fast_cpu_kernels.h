/*
 * simeron_recall/_fast_cpu_kernels.h
 *
 * Portable C99 SIMD hybrid & residual kernels included by simeron_recall/_fast_cpu.c:
 *   1. Exact 2-pass L1 Histogram Select for Hamming top-k (cuts k=2048 heap thrash 6x)
 *   2. exrabitq4_quantize_batch   (parallel optimal-t* 1b+3b Extended RaBitQ quantizer)
 *   3. fastscan_pack_blocks       (32-vector interleaved nibble FastScan packer)
 *   4. fastscan_ivf_residual_topk (AVX-512BW / AVX2 / ARM64 NEON / scalar 4b-query x 1b-DB FastScan)
 *   5. exrabitq_score_candidates  (orthogonal residual 1b & 1b+3b exact candidate scorer)
 *   6. kbm25_bmw_search           (exact 128-doc Block-Max WAND over keyed BLAKE2b-64 postings)
 *   7. kbm25_score_candidates     (exact O(1)-block-skip gallop candidate scorer)
 *   8. dual_plane_search_cpu      (fused single-dispatch 1-wakeup C99 dual-plane engine)
 *
 * Safety invariants (matching _fast_cpu.c):
 *   - Strict C99, zero warnings under -Wall -Wextra -Werror -Wcast-align -Wundef -Wshadow
 *   - Stack frames strictly <= 8 KiB (-Wframe-larger-than=8192)
 *   - All raw Py_buffer loads/stores use memcpy helpers (zero alignment/aliasing UB)
 *   - All variable-length postings reads strictly bounds-checked (fail closed on malformed data)
 *   - Zero heap allocations while holding pool ownership (all scratch allocated before sr_pool_try_begin)
 */

#ifndef SIMERON_FAST_CPU_KERNELS_H
#define SIMERON_FAST_CPU_KERNELS_H

/* -------------------------------------------------------------------------
 * Byte-wise unaligned helpers & IEEE-754 FP16 <-> FP32 bit-exact conversion
 * ------------------------------------------------------------------------- */

static SR_INLINE uint16_t sr_k_load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(uint16_t));
    return v;
}

static SR_INLINE uint32_t sr_k_load_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(uint32_t));
    return v;
}

static SR_INLINE void sr_k_store_u16(uint8_t *p, uint16_t v) {
    memcpy(p, &v, sizeof(uint16_t));
}

static SR_INLINE float sr_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1FU);
    uint32_t mant = (uint32_t)(h & 0x03FFU);
    uint32_t bits;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

static SR_INLINE uint16_t sr_f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(uint32_t));
    uint32_t sign = (bits >> 16) & 0x8000U;
    uint32_t abs_b = bits & 0x7FFFFFFFU;
    if (abs_b >= 0x7F800000U) {
        if (abs_b > 0x7F800000U) return (uint16_t)(sign | 0x7E00U);
        return (uint16_t)(sign | 0x7C00U);
    }
    if (abs_b >= 0x47800000U) {
        return (uint16_t)(sign | 0x7BFFU);
    }
    if (abs_b < 0x38800000U) {
        if (abs_b < 0x33000000U) return (uint16_t)sign;
        uint32_t exp = (abs_b >> 23);
        uint32_t mant = (abs_b & 0x007FFFFFU) | 0x00800000U;
        uint32_t shift = 126U - exp;
        if (shift > 24U) return (uint16_t)sign;
        uint32_t round_bit = 1U << (shift - 1U);
        uint32_t frac = (mant + round_bit) >> shift;
        return (uint16_t)(sign | frac);
    }
    uint32_t exp = ((abs_b >> 23) - 112U);
    uint32_t mant = abs_b & 0x007FFFFFU;
    uint32_t lsb = (mant >> 13) & 1U;
    uint32_t rounded = mant + 0x0FFFU + lsb;
    if (rounded >= 0x00800000U) {
        rounded = 0U;
        ++exp;
        if (exp >= 31U) return (uint16_t)(sign | 0x7BFFU);
    }
    return (uint16_t)(sign | (exp << 10) | (rounded >> 13));
}

static SR_INLINE void sr_k_dispatch_matvec(
    int isa, const uint8_t *mat, const uint8_t *vec,
    size_t r0, size_t r1, size_t dim, uint8_t *out_bytes
) {
    if (r0 >= r1) return;
#if SR_ARCH_NEON
    (void)isa;
    sr_matvec_range_neon(mat, vec, r0, r1, dim, out_bytes);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        sr_matvec_range_avx512(mat, vec, r0, r1, dim, out_bytes);
    } else
#endif
    if (isa == SR_ISA_AVX2) {
        sr_matvec_range_avx2(mat, vec, r0, r1, dim, out_bytes);
    } else {
        sr_matvec_range_scalar(mat, vec, r0, r1, dim, out_bytes);
    }
#else
    (void)isa;
    sr_matvec_range_scalar(mat, vec, r0, r1, dim, out_bytes);
#endif
}

/* -------------------------------------------------------------------------
 * 1. Exact 2-Pass L1 Histogram Select for Hamming Top-K (bit-exact parity!)
 * ------------------------------------------------------------------------- */

#define SR_HAM_HIST_MAX_DIST 4096U

#if !SR_ARCH_NEON
static void sr_ham_hist_range_scalar(
    const uint8_t *db, size_t r0, size_t r1, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask,
    uint16_t *dists_out, uint32_t *hist, size_t hist_bins
) {
    for (size_t i = r0; i < r1; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            dists_out[i] = 0xFFFFU;
            continue;
        }
        uint16_t d = sr_hamming_row_scalar(db + i * row_bytes, q, row_bytes);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[i] = d;
        if ((size_t)d < hist_bins) hist[d]++;
    }
}

static void sr_ham_hist_indexed_scalar(
    const uint8_t *db, const uint8_t *doc_ids_bytes,
    size_t pos0, size_t pos1, size_t out_off, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask, size_t active_mask_len,
    uint16_t *dists_out, int32_t *doc_ids_out, uint32_t *hist, size_t hist_bins
) {
    for (size_t pos = pos0; pos < pos1; ++pos) {
        size_t o = out_off + (pos - pos0);
        int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
            dists_out[o] = 0xFFFFU;
            doc_ids_out[o] = -1;
            continue;
        }
        uint16_t d = sr_hamming_row_scalar(db + pos * row_bytes, q, row_bytes);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[o] = d;
        doc_ids_out[o] = did;
        if ((size_t)d < hist_bins) hist[d]++;
    }
}
#endif

#if SR_ARCH_NEON
static void sr_ham_hist_range_neon(
    const uint8_t *db, size_t r0, size_t r1, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask,
    uint16_t *dists_out, uint32_t *hist, size_t hist_bins
) {
    if (row_bytes == 128U) {
        uint8x16_t q0 = vld1q_u8(q + 0),  q1 = vld1q_u8(q + 16);
        uint8x16_t q2 = vld1q_u8(q + 32), q3 = vld1q_u8(q + 48);
        uint8x16_t q4 = vld1q_u8(q + 64), q5 = vld1q_u8(q + 80);
        uint8x16_t q6 = vld1q_u8(q + 96), q7 = vld1q_u8(q + 112);
        for (size_t i = r0; i < r1; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                dists_out[i] = 0xFFFFU;
                continue;
            }
            const uint8_t *r = db + (i << 7);
            if (i + 4U < r1) SR_PREFETCH_R(db + ((i + 4U) << 7));
            uint8x16_t a0 = vcntq_u8(veorq_u8(vld1q_u8(r + 0),   q0));
            uint8x16_t a1 = vcntq_u8(veorq_u8(vld1q_u8(r + 16),  q1));
            uint8x16_t a2 = vcntq_u8(veorq_u8(vld1q_u8(r + 32),  q2));
            uint8x16_t a3 = vcntq_u8(veorq_u8(vld1q_u8(r + 48),  q3));
            uint8x16_t a4 = vcntq_u8(veorq_u8(vld1q_u8(r + 64),  q4));
            uint8x16_t a5 = vcntq_u8(veorq_u8(vld1q_u8(r + 80),  q5));
            uint8x16_t a6 = vcntq_u8(veorq_u8(vld1q_u8(r + 96),  q6));
            uint8x16_t a7 = vcntq_u8(veorq_u8(vld1q_u8(r + 112), q7));
            uint8x16_t s = vaddq_u8(
                vaddq_u8(vaddq_u8(a0, a1), vaddq_u8(a2, a3)),
                vaddq_u8(vaddq_u8(a4, a5), vaddq_u8(a6, a7))
            );
            uint16_t d = vaddlvq_u8(s);
            dists_out[i] = d;
            if ((size_t)d < hist_bins) hist[d]++;
        }
        return;
    }
    for (size_t i = r0; i < r1; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            dists_out[i] = 0xFFFFU;
            continue;
        }
        uint16_t d = sr_hamming_row_neon_gen(db + i * row_bytes, q, row_bytes);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[i] = d;
        if ((size_t)d < hist_bins) hist[d]++;
    }
}

static void sr_ham_hist_indexed_neon(
    const uint8_t *db, const uint8_t *doc_ids_bytes,
    size_t pos0, size_t pos1, size_t out_off, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask, size_t active_mask_len,
    uint16_t *dists_out, int32_t *doc_ids_out, uint32_t *hist, size_t hist_bins
) {
    if (row_bytes == 128U) {
        uint8x16_t q0 = vld1q_u8(q + 0),  q1 = vld1q_u8(q + 16);
        uint8x16_t q2 = vld1q_u8(q + 32), q3 = vld1q_u8(q + 48);
        uint8x16_t q4 = vld1q_u8(q + 64), q5 = vld1q_u8(q + 80);
        uint8x16_t q6 = vld1q_u8(q + 96), q7 = vld1q_u8(q + 112);
        for (size_t pos = pos0; pos < pos1; ++pos) {
            size_t o = out_off + (pos - pos0);
            int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
                dists_out[o] = 0xFFFFU;
                doc_ids_out[o] = -1;
                continue;
            }
            const uint8_t *r = db + (pos << 7);
            if (pos + 4U < pos1) SR_PREFETCH_R(db + ((pos + 4U) << 7));
            uint8x16_t a0 = vcntq_u8(veorq_u8(vld1q_u8(r + 0),   q0));
            uint8x16_t a1 = vcntq_u8(veorq_u8(vld1q_u8(r + 16),  q1));
            uint8x16_t a2 = vcntq_u8(veorq_u8(vld1q_u8(r + 32),  q2));
            uint8x16_t a3 = vcntq_u8(veorq_u8(vld1q_u8(r + 48),  q3));
            uint8x16_t a4 = vcntq_u8(veorq_u8(vld1q_u8(r + 64),  q4));
            uint8x16_t a5 = vcntq_u8(veorq_u8(vld1q_u8(r + 80),  q5));
            uint8x16_t a6 = vcntq_u8(veorq_u8(vld1q_u8(r + 96),  q6));
            uint8x16_t a7 = vcntq_u8(veorq_u8(vld1q_u8(r + 112), q7));
            uint8x16_t s = vaddq_u8(
                vaddq_u8(vaddq_u8(a0, a1), vaddq_u8(a2, a3)),
                vaddq_u8(vaddq_u8(a4, a5), vaddq_u8(a6, a7))
            );
            uint16_t d = vaddlvq_u8(s);
            dists_out[o] = d;
            doc_ids_out[o] = did;
            if ((size_t)d < hist_bins) hist[d]++;
        }
        return;
    }
    for (size_t pos = pos0; pos < pos1; ++pos) {
        size_t o = out_off + (pos - pos0);
        int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
            dists_out[o] = 0xFFFFU;
            doc_ids_out[o] = -1;
            continue;
        }
        uint16_t d = sr_hamming_row_neon_gen(db + pos * row_bytes, q, row_bytes);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[o] = d;
        doc_ids_out[o] = did;
        if ((size_t)d < hist_bins) hist[d]++;
    }
}
#endif

#if SR_ARCH_X86
SR_TARGET_AVX2
static void sr_ham_hist_range_avx2(
    const uint8_t *db, size_t r0, size_t r1, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask,
    uint16_t *dists_out, uint32_t *hist, size_t hist_bins
) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    if (row_bytes == 128U) {
        __m256i q0, q1, q2, q3;
        SR_LOADU_SI256(q0, q + 0);  SR_LOADU_SI256(q1, q + 32);
        SR_LOADU_SI256(q2, q + 64); SR_LOADU_SI256(q3, q + 96);
        for (size_t i = r0; i < r1; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                dists_out[i] = 0xFFFFU;
                continue;
            }
            const uint8_t *r = db + (i << 7);
            if (i + 4U < r1) SR_PREFETCH_R(db + ((i + 4U) << 7));
            __m256i r0v, r1v, r2v, r3v;
            SR_LOADU_SI256(r0v, r + 0);  SR_LOADU_SI256(r1v, r + 32);
            SR_LOADU_SI256(r2v, r + 64); SR_LOADU_SI256(r3v, r + 96);
            __m256i acc8 = zero;
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r0v, q0), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r1v, q1), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r2v, q2), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r3v, q3), lut, low_mask);
            __m256i sad = _mm256_sad_epu8(acc8, zero);
            uint64_t d64 = 0;
            SR_AVX2_HSUM_SAD_U64(sad, d64);
            uint16_t d = (uint16_t)d64;
            dists_out[i] = d;
            if ((size_t)d < hist_bins) hist[d]++;
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t i = r0; i < r1; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            dists_out[i] = 0xFFFFU;
            continue;
        }
        uint16_t d = 0;
        SR_AVX2_HAMMING_ROW_GEN(db + i * row_bytes, q, row_bytes, lut, low_mask, zero, d);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[i] = d;
        if ((size_t)d < hist_bins) hist[d]++;
    }
    SR_MSVC_VZEROUPPER();
}

SR_TARGET_AVX2
static void sr_ham_hist_indexed_avx2(
    const uint8_t *db, const uint8_t *doc_ids_bytes,
    size_t pos0, size_t pos1, size_t out_off, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask, size_t active_mask_len,
    uint16_t *dists_out, int32_t *doc_ids_out, uint32_t *hist, size_t hist_bins
) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    if (row_bytes == 128U) {
        __m256i q0, q1, q2, q3;
        SR_LOADU_SI256(q0, q + 0);  SR_LOADU_SI256(q1, q + 32);
        SR_LOADU_SI256(q2, q + 64); SR_LOADU_SI256(q3, q + 96);
        for (size_t pos = pos0; pos < pos1; ++pos) {
            size_t o = out_off + (pos - pos0);
            int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
                dists_out[o] = 0xFFFFU;
                doc_ids_out[o] = -1;
                continue;
            }
            const uint8_t *r = db + (pos << 7);
            if (pos + 4U < pos1) SR_PREFETCH_R(db + ((pos + 4U) << 7));
            __m256i r0v, r1v, r2v, r3v;
            SR_LOADU_SI256(r0v, r + 0);  SR_LOADU_SI256(r1v, r + 32);
            SR_LOADU_SI256(r2v, r + 64); SR_LOADU_SI256(r3v, r + 96);
            __m256i acc8 = zero;
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r0v, q0), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r1v, q1), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r2v, q2), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r3v, q3), lut, low_mask);
            __m256i sad = _mm256_sad_epu8(acc8, zero);
            uint64_t d64 = 0;
            SR_AVX2_HSUM_SAD_U64(sad, d64);
            uint16_t d = (uint16_t)d64;
            dists_out[o] = d;
            doc_ids_out[o] = did;
            if ((size_t)d < hist_bins) hist[d]++;
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t pos = pos0; pos < pos1; ++pos) {
        size_t o = out_off + (pos - pos0);
        int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
            dists_out[o] = 0xFFFFU;
            doc_ids_out[o] = -1;
            continue;
        }
        uint16_t d = 0;
        SR_AVX2_HAMMING_ROW_GEN(db + pos * row_bytes, q, row_bytes, lut, low_mask, zero, d);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[o] = d;
        doc_ids_out[o] = did;
        if ((size_t)d < hist_bins) hist[d]++;
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512
SR_TARGET_AVX512
static void sr_ham_hist_range_avx512(
    const uint8_t *db, size_t r0, size_t r1, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask,
    uint16_t *dists_out, uint32_t *hist, size_t hist_bins
) {
    if (row_bytes == 128U) {
        __m512i q0, q1;
        SR_LOADU_SI512(q0, q + 0);
        SR_LOADU_SI512(q1, q + 64);
        for (size_t i = r0; i < r1; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                dists_out[i] = 0xFFFFU;
                continue;
            }
            const uint8_t *r = db + (i << 7);
            if (i + 4U < r1) {
                SR_PREFETCH_R(db + ((i + 4U) << 7));
                SR_PREFETCH_R(db + ((i + 4U) << 7) + 64U);
            }
            __m512i r0v, r1v;
            SR_LOADU_SI512(r0v, r + 0);
            SR_LOADU_SI512(r1v, r + 64);
            __m512i sum = _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_xor_si512(r0v, q0)),
                _mm512_popcnt_epi64(_mm512_xor_si512(r1v, q1))
            );
            uint64_t d64 = 0;
            SR_AVX512_HSUM_EPI64(sum, d64);
            uint16_t d = (uint16_t)d64;
            dists_out[i] = d;
            if ((size_t)d < hist_bins) hist[d]++;
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t i = r0; i < r1; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            dists_out[i] = 0xFFFFU;
            continue;
        }
        const uint8_t *r = db + i * row_bytes;
        __m512i acc = _mm512_setzero_si512();
        size_t j = 0;
        for (; j + 64U <= row_bytes; j += 64U) {
            __m512i rv, qv;
            SR_LOADU_SI512(rv, r + j);
            SR_LOADU_SI512(qv, q + j);
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(rv, qv)));
        }
        uint64_t d64 = 0;
        SR_AVX512_HSUM_EPI64(acc, d64);
        for (; j + 8U <= row_bytes; j += 8U) {
            d64 += (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + j) ^ sr_load_u64(q + j));
        }
        for (; j < row_bytes; ++j) {
            d64 += (uint64_t)sr_popcnt8((uint8_t)(r[j] ^ q[j]));
        }
        uint16_t d = sr_clamp_u16(d64);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[i] = d;
        if ((size_t)d < hist_bins) hist[d]++;
    }
    SR_MSVC_VZEROUPPER();
}

SR_TARGET_AVX512
static void sr_ham_hist_indexed_avx512(
    const uint8_t *db, const uint8_t *doc_ids_bytes,
    size_t pos0, size_t pos1, size_t out_off, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask, size_t active_mask_len,
    uint16_t *dists_out, int32_t *doc_ids_out, uint32_t *hist, size_t hist_bins
) {
    if (row_bytes == 128U) {
        __m512i q0, q1;
        SR_LOADU_SI512(q0, q + 0);
        SR_LOADU_SI512(q1, q + 64);
        for (size_t pos = pos0; pos < pos1; ++pos) {
            size_t o = out_off + (pos - pos0);
            int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
                dists_out[o] = 0xFFFFU;
                doc_ids_out[o] = -1;
                continue;
            }
            const uint8_t *r = db + (pos << 7);
            if (pos + 4U < pos1) {
                SR_PREFETCH_R(db + ((pos + 4U) << 7));
                SR_PREFETCH_R(db + ((pos + 4U) << 7) + 64U);
            }
            __m512i r0v, r1v;
            SR_LOADU_SI512(r0v, r + 0);
            SR_LOADU_SI512(r1v, r + 64);
            __m512i sum = _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_xor_si512(r0v, q0)),
                _mm512_popcnt_epi64(_mm512_xor_si512(r1v, q1))
            );
            uint64_t d64 = 0;
            SR_AVX512_HSUM_EPI64(sum, d64);
            uint16_t d = (uint16_t)d64;
            dists_out[o] = d;
            doc_ids_out[o] = did;
            if ((size_t)d < hist_bins) hist[d]++;
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t pos = pos0; pos < pos1; ++pos) {
        size_t o = out_off + (pos - pos0);
        int32_t did = sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (did < 0 || (active_mask != NULL && ((uint64_t)did >= (uint64_t)active_mask_len || active_mask[(size_t)did] == 0))) {
            dists_out[o] = 0xFFFFU;
            doc_ids_out[o] = -1;
            continue;
        }
        const uint8_t *r = db + pos * row_bytes;
        __m512i acc = _mm512_setzero_si512();
        size_t j = 0;
        for (; j + 64U <= row_bytes; j += 64U) {
            __m512i rv, qv;
            SR_LOADU_SI512(rv, r + j);
            SR_LOADU_SI512(qv, q + j);
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(rv, qv)));
        }
        uint64_t d64 = 0;
        SR_AVX512_HSUM_EPI64(acc, d64);
        for (; j + 8U <= row_bytes; j += 8U) {
            d64 += (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + j) ^ sr_load_u64(q + j));
        }
        for (; j < row_bytes; ++j) {
            d64 += (uint64_t)sr_popcnt8((uint8_t)(r[j] ^ q[j]));
        }
        uint16_t d = sr_clamp_u16(d64);
        if (d >= 0xFFFFU) d = 0xFFFEU;
        dists_out[o] = d;
        doc_ids_out[o] = did;
        if ((size_t)d < hist_bins) hist[d]++;
    }
    SR_MSVC_VZEROUPPER();
}
#endif
#endif

static void sr_dispatch_ham_hist_range(
    int isa, const uint8_t *db, size_t r0, size_t r1, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask,
    uint16_t *dists_out, uint32_t *hist, size_t hist_bins
) {
#if SR_ARCH_NEON
    (void)isa;
    sr_ham_hist_range_neon(db, r0, r1, row_bytes, q, active_mask, dists_out, hist, hist_bins);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        sr_ham_hist_range_avx512(db, r0, r1, row_bytes, q, active_mask, dists_out, hist, hist_bins);
    } else
#endif
    if (isa == SR_ISA_AVX2) {
        sr_ham_hist_range_avx2(db, r0, r1, row_bytes, q, active_mask, dists_out, hist, hist_bins);
    } else {
        sr_ham_hist_range_scalar(db, r0, r1, row_bytes, q, active_mask, dists_out, hist, hist_bins);
    }
#else
    (void)isa;
    sr_ham_hist_range_scalar(db, r0, r1, row_bytes, q, active_mask, dists_out, hist, hist_bins);
#endif
}

static void sr_dispatch_ham_hist_indexed(
    int isa, const uint8_t *db, const uint8_t *doc_ids_bytes,
    size_t pos0, size_t pos1, size_t out_off, size_t row_bytes,
    const uint8_t *q, const uint8_t *active_mask, size_t active_mask_len,
    uint16_t *dists_out, int32_t *doc_ids_out, uint32_t *hist, size_t hist_bins
) {
#if SR_ARCH_NEON
    (void)isa;
    sr_ham_hist_indexed_neon(
        db, doc_ids_bytes, pos0, pos1, out_off, row_bytes, q,
        active_mask, active_mask_len, dists_out, doc_ids_out, hist, hist_bins
    );
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        sr_ham_hist_indexed_avx512(
            db, doc_ids_bytes, pos0, pos1, out_off, row_bytes, q,
            active_mask, active_mask_len, dists_out, doc_ids_out, hist, hist_bins
        );
    } else
#endif
    if (isa == SR_ISA_AVX2) {
        sr_ham_hist_indexed_avx2(
            db, doc_ids_bytes, pos0, pos1, out_off, row_bytes, q,
            active_mask, active_mask_len, dists_out, doc_ids_out, hist, hist_bins
        );
    } else {
        sr_ham_hist_indexed_scalar(
            db, doc_ids_bytes, pos0, pos1, out_off, row_bytes, q,
            active_mask, active_mask_len, dists_out, doc_ids_out, hist, hist_bins
        );
    }
#else
    (void)isa;
    sr_ham_hist_indexed_scalar(
        db, doc_ids_bytes, pos0, pos1, out_off, row_bytes, q,
        active_mask, active_mask_len, dists_out, doc_ids_out, hist, hist_bins
    );
#endif
}

typedef struct {
    int isa;
    const uint8_t *db;
    const uint8_t *ids;        /* NULL for dense 0..n_rows-1 */
    const size_t  *starts_copy;
    const size_t  *prefix;
    size_t n_slices;
    const uint8_t *delta_db;
    const uint8_t *delta_ids;
    size_t n_delta;
    size_t total_scan;
    size_t row_bytes;
    const uint8_t *q;
    const uint8_t *active_mask;
    size_t active_mask_len;
    uint16_t *dists_out;       /* [total_scan] */
    int32_t  *doc_ids_out;     /* NULL for dense, [total_scan] for slices */
    uint32_t *hists;           /* [n_threads * hist_stride] (64-byte padded per thread) */
    size_t hist_bins;
    size_t hist_stride;
} sr_ham_hist_ctx_t;

static void sr_task_ham_hist_dense(void *raw, int tid, int n_threads) {
    sr_ham_hist_ctx_t *c = (sr_ham_hist_ctx_t *)raw;
    size_t s0 = 0, s1 = 0;
    sr_partition_range(c->total_scan, tid, n_threads, &s0, &s1);
    uint32_t *hist = c->hists + (size_t)tid * c->hist_stride;
    memset(hist, 0, c->hist_bins * sizeof(uint32_t));
    if (s0 < s1) {
        sr_dispatch_ham_hist_range(
            c->isa, c->db, s0, s1, c->row_bytes, c->q, c->active_mask,
            c->dists_out, hist, c->hist_bins
        );
    }
}

static void sr_task_ham_hist_slices(void *raw, int tid, int n_threads) {
    sr_ham_hist_ctx_t *c = (sr_ham_hist_ctx_t *)raw;
    size_t g0 = 0, g1 = 0;
    sr_partition_range(c->total_scan, tid, n_threads, &g0, &g1);
    uint32_t *hist = c->hists + (size_t)tid * c->hist_stride;
    memset(hist, 0, c->hist_bins * sizeof(uint32_t));
    if (g0 >= g1) return;

    size_t n_segs = c->n_slices + (c->n_delta > 0 ? 1U : 0U);
    size_t lo = 0, hi = n_segs;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (c->prefix[mid + 1] <= g0) lo = mid + 1U;
        else hi = mid;
    }

    size_t cur = g0;
    for (size_t seg = lo; seg < n_segs && cur < g1; ++seg) {
        size_t seg_p0 = c->prefix[seg];
        size_t seg_p1 = c->prefix[seg + 1];
        if (seg_p1 <= cur) continue;
        size_t seg_end = (g1 < seg_p1) ? g1 : seg_p1;
        size_t off0 = cur - seg_p0;
        size_t off1 = seg_end - seg_p0;
        if (seg < c->n_slices) {
            size_t s0 = c->starts_copy[seg];
            sr_dispatch_ham_hist_indexed(
                c->isa, c->db, c->ids, s0 + off0, s0 + off1, cur, c->row_bytes,
                c->q, c->active_mask, c->active_mask_len,
                c->dists_out, c->doc_ids_out, hist, c->hist_bins
            );
        } else if (c->n_delta > 0) {
            sr_dispatch_ham_hist_indexed(
                c->isa, c->delta_db, c->delta_ids, off0, off1, cur, c->row_bytes,
                c->q, c->active_mask, c->active_mask_len,
                c->dists_out, c->doc_ids_out, hist, c->hist_bins
            );
        }
        cur = seg_end;
    }
}

static int sr_cmp_ham_item_asc(const void *a, const void *b) {
    const sr_ham_item_t *ia = (const sr_ham_item_t *)a;
    const sr_ham_item_t *ib = (const sr_ham_item_t *)b;
    if (ia->dist != ib->dist) return (ia->dist < ib->dist) ? -1 : 1;
    return (ia->idx < ib->idx) ? -1 : (ia->idx > ib->idx ? 1 : 0);
}

static void sr_ham_sort_slice_asc(sr_ham_item_t *arr, size_t n) {
    if (n <= 1U) return;
    if (n <= 32U) {
        for (size_t i = 1U; i < n; ++i) {
            sr_ham_item_t key = arr[i];
            size_t j = i;
            while (j > 0U && sr_ham_worse(arr[j - 1U], key)) {
                arr[j] = arr[j - 1U];
                --j;
            }
            arr[j] = key;
        }
        return;
    }
    qsort(arr, n, sizeof(sr_ham_item_t), sr_cmp_ham_item_asc);
}

/* Zero large stack arrays: caller passes scratch total_hist[hist_bins] & offsets[hist_bins] */
static size_t sr_ham_hist_collect(
    const uint16_t *dists,
    const int32_t *doc_ids, /* NULL -> dense index i */
    size_t total_scan,
    const uint32_t *hists,
    int n_threads,
    size_t hist_bins,
    size_t hist_stride,
    size_t cap,
    uint32_t *total_hist,
    uint32_t *offsets,
    sr_ham_item_t *out_items
) {
    memset(total_hist, 0, hist_bins * sizeof(uint32_t));
    for (int t = 0; t < n_threads; ++t) {
        const uint32_t *ht = hists + (size_t)t * hist_stride;
        for (size_t b = 0; b < hist_bins; ++b) {
            total_hist[b] += ht[b];
        }
    }

    size_t cum = 0;
    size_t tau = hist_bins;
    size_t below_tau = 0;
    for (size_t b = 0; b < hist_bins; ++b) {
        offsets[b] = (uint32_t)cum;
        if (cum + (size_t)total_hist[b] >= cap) {
            tau = b;
            below_tau = cum;
            break;
        }
        cum += (size_t)total_hist[b];
    }

    if (tau == hist_bins) {
        if (cum == 0) return 0;
        for (size_t i = 0; i < total_scan; ++i) {
            uint16_t d = dists[i];
            if (d == 0xFFFFU || (size_t)d >= hist_bins) continue;
            uint32_t pos = offsets[d]++;
            if ((size_t)pos < cum && (size_t)pos < cap) {
                out_items[pos].dist = d;
                out_items[pos].idx  = (doc_ids != NULL) ? (int64_t)doc_ids[i] : (int64_t)i;
            }
        }
        size_t pos = 0;
        for (size_t b = 0; b < hist_bins; ++b) {
            uint32_t cnt = total_hist[b];
            if (cnt > 1U && doc_ids != NULL) {
                /* For dense scans i is already strictly ascending! Only indexed slices need tie-sort. */
                sr_ham_sort_slice_asc(out_items + pos, (size_t)cnt);
            }
            pos += (size_t)cnt;
        }
        return cum;
    }

    size_t need_tau = cap - below_tau;
    sr_ham_item_t *tau_heap = out_items + below_tau;
    size_t tau_len = 0;

    if (doc_ids == NULL) {
        /* Dense fast path: i is strictly ascending -> first need_tau hits at dist==tau ARE exact lowest idx! */
        for (size_t i = 0; i < total_scan; ++i) {
            uint16_t d = dists[i];
            if (d == 0xFFFFU) continue;
            if ((size_t)d < tau) {
                uint32_t pos = offsets[d]++;
                if ((size_t)pos < below_tau) {
                    out_items[pos].dist = d;
                    out_items[pos].idx  = (int64_t)i;
                }
            } else if ((size_t)d == tau && tau_len < need_tau) {
                tau_heap[tau_len].dist = d;
                tau_heap[tau_len].idx  = (int64_t)i;
                ++tau_len;
            }
        }
        return below_tau + tau_len;
    }

    for (size_t i = 0; i < total_scan; ++i) {
        uint16_t d = dists[i];
        if (d == 0xFFFFU) continue;
        if ((size_t)d < tau) {
            uint32_t pos = offsets[d]++;
            if ((size_t)pos < below_tau) {
                out_items[pos].dist = d;
                out_items[pos].idx  = (int64_t)doc_ids[i];
            }
        } else if ((size_t)d == tau && need_tau > 0) {
            sr_ham_push(tau_heap, &tau_len, need_tau, d, (int64_t)doc_ids[i]);
        }
    }

    size_t pos = 0;
    for (size_t b = 0; b < tau; ++b) {
        uint32_t cnt = total_hist[b];
        if (cnt > 1U) {
            sr_ham_sort_slice_asc(out_items + pos, (size_t)cnt);
        }
        pos += (size_t)cnt;
    }
    if (tau_len > 1U) {
        sr_ham_sort_asc(tau_heap, tau_len);
    }
    return below_tau + tau_len;
}

/* -------------------------------------------------------------------------
 * 2. Extended RaBitQ 1b+3b Optimal-t* Batch Quantizer (C99 MT)
 *    f4b stores r_norm / (dot_4b_raw / sqrt_d) to stay in normal FP16 range
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *r_bytes; /* float32[n_rows, dim] */
    size_t n_rows;
    size_t dim;
    int key_bits;           /* 1 or 4 */
    uint8_t *sign_out;      /* [n_rows, dim/8] */
    uint8_t *ex3_out;       /* [n_rows, 3*dim/8] or NULL if key_bits == 1 */
    uint8_t *f1b_out;       /* fp16[n_rows] */
    uint8_t *f4b_out;       /* fp16[n_rows] or NULL if key_bits == 1 */
} sr_exrq_quant_ctx_t;

static void sr_quant_row_exrq(
    const uint8_t *row_bytes,
    size_t dim,
    int key_bits,
    uint8_t *sign_dst,
    uint8_t *ex3_dst,
    uint8_t *f1b_dst,
    uint8_t *f4b_dst
) {
    size_t row_sign_b = dim / 8U;
    double sq_sum = 0.0;
    double abs_sum = 0.0;
    for (size_t j = 0; j < dim; ++j) {
        float v = sr_load_f32(row_bytes + j * sizeof(float));
        if (!isfinite(v)) v = 0.0f;
        sq_sum += (double)v * (double)v;
        abs_sum += fabs((double)v);
    }
    double r_norm = sqrt(sq_sum);
    if (!(r_norm > 1e-7) || !isfinite(r_norm)) {
        memset(sign_dst, 0, row_sign_b);
        sr_k_store_u16(f1b_dst, 0U);
        if (key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
            memset(ex3_dst, 0, row_sign_b * 3U);
            sr_k_store_u16(f4b_dst, 0U);
        }
        return;
    }

    double inv_norm = 1.0 / r_norm;
    double sqrt_d = sqrt((double)dim);
    for (size_t jb = 0; jb < row_sign_b; ++jb) {
        uint8_t b = 0U;
        for (size_t r = 0; r < 8U; ++r) {
            float v = sr_load_f32(row_bytes + (jb * 8U + r) * sizeof(float));
            if (!isfinite(v)) v = 0.0f;
            if (v >= 0.0f) b |= (uint8_t)(1U << (7U - r));
        }
        sign_dst[jb] = b;
    }

    double dot_1b = (abs_sum * inv_norm) / sqrt_d;
    float f1b = (dot_1b > 1e-7) ? (float)(r_norm / dot_1b) : 0.0f;
    sr_k_store_u16(f1b_dst, sr_f32_to_fp16(f1b));

    if (key_bits != 4 || ex3_dst == NULL || f4b_dst == NULL) {
        return;
    }

    double best_cos = -1.0;
    double best_t = 2.6 * sqrt_d;
    for (int m = 0; m < 16; ++m) {
        double t_raw = (1.8 + 0.16 * (double)m) * sqrt_d;
        double t = t_raw * inv_norm;
        double num = 0.0;
        double den = 0.0;
        for (size_t j = 0; j < dim; ++j) {
            float v = sr_load_f32(row_bytes + j * sizeof(float));
            double a = isfinite(v) ? fabs((double)v) : 0.0;
            double sc = a * t;
            int q = (sc >= 7.0) ? 7 : ((sc <= 0.0) ? 0 : (int)sc);
            double cv = (double)q + 0.5;
            num += a * cv;
            den += cv * cv;
        }
        double cs = (den > 0.0) ? (num / sqrt(den)) : 0.0;
        if (cs > best_cos) {
            best_cos = cs;
            best_t = t_raw;
        }
    }
    double step = 0.08 * sqrt_d;
    for (int it = 0; it < 4; ++it) {
        for (int dir = -1; dir <= 1; dir += 2) {
            double cand_t_raw = best_t + (double)dir * step;
            if (cand_t_raw <= 0.5 * sqrt_d) continue;
            double t = cand_t_raw * inv_norm;
            double num = 0.0;
            double den = 0.0;
            for (size_t j = 0; j < dim; ++j) {
                float v = sr_load_f32(row_bytes + j * sizeof(float));
                double a = isfinite(v) ? fabs((double)v) : 0.0;
                double sc = a * t;
                int q = (sc >= 7.0) ? 7 : ((sc <= 0.0) ? 0 : (int)sc);
                double cv = (double)q + 0.5;
                num += a * cv;
                den += cv * cv;
            }
            double cs = (den > 0.0) ? (num / sqrt(den)) : 0.0;
            if (cs > best_cos) {
                best_cos = cs;
                best_t = cand_t_raw;
            }
        }
        step *= 0.5;
    }

    double t_opt = best_t * inv_norm;
    double dot_4b_raw = 0.0;
    for (size_t jb = 0; jb < row_sign_b; ++jb) {
        uint8_t qv[8];
        for (size_t r = 0; r < 8U; ++r) {
            float v = sr_load_f32(row_bytes + (jb * 8U + r) * sizeof(float));
            double a = isfinite(v) ? fabs((double)v) : 0.0;
            double sc = a * t_opt;
            int q = (sc >= 7.0) ? 7 : ((sc <= 0.0) ? 0 : (int)sc);
            qv[r] = (uint8_t)q;
            dot_4b_raw += (a * inv_norm) * ((double)q + 0.5);
        }
        uint8_t *dst3 = ex3_dst + jb * 3U;
        dst3[0] = (uint8_t)(qv[0] | (qv[1] << 3) | ((qv[2] & 3U) << 6));
        dst3[1] = (uint8_t)((qv[2] >> 2) | (qv[3] << 1) | (qv[4] << 4) | ((qv[5] & 1U) << 7));
        dst3[2] = (uint8_t)((qv[5] >> 1) | (qv[6] << 2) | (qv[7] << 5));
    }
    /* Scale by sqrt_d so f4b stays safely in FP16 normal range [0.01, 2.0] */
    double dot_4b_scaled = dot_4b_raw / sqrt_d;
    float f4b = (dot_4b_scaled > 1e-7) ? (float)(r_norm / dot_4b_scaled) : 0.0f;
    sr_k_store_u16(f4b_dst, sr_f32_to_fp16(f4b));
}

static void sr_task_exrq_quant(void *arg, int tid, int n_threads) {
    sr_exrq_quant_ctx_t *c = (sr_exrq_quant_ctx_t *)arg;
    size_t s0 = 0, s1 = 0;
    sr_partition_range(c->n_rows, tid, n_threads, &s0, &s1);
    size_t rb = c->dim / 8U;
    size_t ex_rb = rb * 3U;
    size_t row_f32_b = c->dim * sizeof(float);
    for (size_t i = s0; i < s1; ++i) {
        sr_quant_row_exrq(
            c->r_bytes + i * row_f32_b,
            c->dim,
            c->key_bits,
            c->sign_out + i * rb,
            (c->ex3_out != NULL) ? (c->ex3_out + i * ex_rb) : NULL,
            c->f1b_out + i * sizeof(uint16_t),
            (c->f4b_out != NULL) ? (c->f4b_out + i * sizeof(uint16_t)) : NULL
        );
    }
}

/* -------------------------------------------------------------------------
 * 3. 32-Vector Interleaved FastScan Block Packer + 4-bit-Query x 1-bit-DB SIMD
 * ------------------------------------------------------------------------- */

static void sr_fastscan_pack_range(
    const uint8_t *packed_sign,
    size_t n_rows,
    size_t row_bytes,
    uint8_t *fs_out
) {
    size_t n_groups = row_bytes * 2U;
    size_t n_blocks = (n_rows + 31U) / 32U;
    size_t block_stride = n_groups * 16U;
    for (size_t b = 0; b < n_blocks; ++b) {
        size_t base = b * 32U;
        uint8_t *blk = fs_out + b * block_stride;
        for (size_t jb = 0; jb < row_bytes; ++jb) {
            uint8_t *g_hi = blk + (2U * jb) * 16U;
            uint8_t *g_lo = blk + (2U * jb + 1U) * 16U;
            for (size_t j = 0; j < 16U; ++j) {
                uint8_t b0 = (base + j < n_rows) ? packed_sign[(base + j) * row_bytes + jb] : 0U;
                uint8_t b1 = (base + 16U + j < n_rows) ? packed_sign[(base + 16U + j) * row_bytes + jb] : 0U;
                g_hi[j] = (uint8_t)(((b0 >> 4) & 0x0FU) | (b1 & 0xF0U));
                g_lo[j] = (uint8_t)((b0 & 0x0FU) | ((b1 & 0x0FU) << 4));
            }
        }
    }
}

static SR_INLINE void sr_fastscan_build_lut(
    const float *zq_perp,
    size_t dim,
    uint8_t *lut_out,    /* [n_groups * 16] */
    float *out_scale_fs,
    float *out_bias_fs
) {
    float max_abs = 0.0f;
    for (size_t j = 0; j < dim; ++j) {
        float zv = isfinite(zq_perp[j]) ? zq_perp[j] : 0.0f;
        float a = fabsf(zv);
        if (a > max_abs) max_abs = a;
    }
    if (!(max_abs > 1e-12f) || !isfinite(max_abs)) {
        memset(lut_out, 0, (dim / 4U) * 16U);
        *out_scale_fs = 0.0f;
        *out_bias_fs = 0.0f;
        return;
    }
    float inv_step = 7.5f / max_abs;
    size_t n_groups = dim / 4U;
    for (size_t g = 0; g < n_groups; ++g) {
        uint8_t qv[4];
        for (size_t r = 0; r < 4U; ++r) {
            float zv = isfinite(zq_perp[g * 4U + r]) ? zq_perp[g * 4U + r] : 0.0f;
            float x = zv * inv_step + 7.5f;
            if (!isfinite(x)) x = 7.5f;
            if (x < 0.0f) x = 0.0f;
            if (x > 15.0f) x = 15.0f;
            int qi = (int)floorf(x + 0.5f);
            if (qi < 0) qi = 0;
            if (qi > 15) qi = 15;
            qv[r] = (uint8_t)qi;
        }
        uint8_t q0 = qv[0], q1 = qv[1], q2 = qv[2], q3 = qv[3];
        uint8_t n0 = (uint8_t)(15U - q0), n1 = (uint8_t)(15U - q1);
        uint8_t n2 = (uint8_t)(15U - q2), n3 = (uint8_t)(15U - q3);
        uint8_t *dst = lut_out + g * 16U;
        for (int m = 0; m < 16; ++m) {
            dst[m] = (uint8_t)(
                ((m & 8) ? q0 : n0) +
                ((m & 4) ? q1 : n1) +
                ((m & 2) ? q2 : n2) +
                ((m & 1) ? q3 : n3)
            );
        }
    }
    *out_scale_fs = (max_abs / 7.5f) / sqrtf((float)dim);
    *out_bias_fs  = 7.5f * (float)dim;
}

#if !SR_ARCH_NEON
static SR_NOINLINE void sr_fastscan_block32_scalar(
    const uint8_t *blk,
    const uint8_t *lut,
    size_t n_groups,
    uint32_t acc32[32]
) {
    memset(acc32, 0, 32U * sizeof(uint32_t));
    for (size_t g = 0; g < n_groups; ++g) {
        const uint8_t *lg = lut + g * 16U;
        const uint8_t *bg = blk + g * 16U;
        for (size_t j = 0; j < 16U; ++j) {
            uint8_t bv = bg[j];
            acc32[j]       += (uint32_t)lg[bv & 0x0FU];
            acc32[j + 16U] += (uint32_t)lg[bv >> 4];
        }
    }
}
#endif

#if SR_ARCH_NEON
static SR_NOINLINE void sr_fastscan_block32_neon(
    const uint8_t *blk,
    const uint8_t *lut,
    size_t n_groups,
    uint32_t acc32[32]
) {
    uint8x16_t mask0f = vdupq_n_u8(0x0FU);
    uint32x4_t tot[8];
    for (int k = 0; k < 8; ++k) tot[k] = vdupq_n_u32(0U);

    size_t g = 0;
    while (g < n_groups) {
        size_t chunk = n_groups - g;
        if (chunk > 512U) chunk = 512U;
        uint16x8_t a_lo0 = vdupq_n_u16(0U), a_lo1 = vdupq_n_u16(0U);
        uint16x8_t a_hi0 = vdupq_n_u16(0U), a_hi1 = vdupq_n_u16(0U);
        for (size_t c = 0; c < chunk; ++c) {
            uint8x16_t lg = vld1q_u8(lut + (g + c) * 16U);
            uint8x16_t bv = vld1q_u8(blk + (g + c) * 16U);
            uint8x16_t lo_res = vqtbl1q_u8(lg, vandq_u8(bv, mask0f));
            uint8x16_t hi_res = vqtbl1q_u8(lg, vshrq_n_u8(bv, 4));
            a_lo0 = vaddw_u8(a_lo0, vget_low_u8(lo_res));
            a_lo1 = vaddw_u8(a_lo1, vget_high_u8(lo_res));
            a_hi0 = vaddw_u8(a_hi0, vget_low_u8(hi_res));
            a_hi1 = vaddw_u8(a_hi1, vget_high_u8(hi_res));
        }
        tot[0] = vaddw_u16(tot[0], vget_low_u16(a_lo0));
        tot[1] = vaddw_u16(tot[1], vget_high_u16(a_lo0));
        tot[2] = vaddw_u16(tot[2], vget_low_u16(a_lo1));
        tot[3] = vaddw_u16(tot[3], vget_high_u16(a_lo1));
        tot[4] = vaddw_u16(tot[4], vget_low_u16(a_hi0));
        tot[5] = vaddw_u16(tot[5], vget_high_u16(a_hi0));
        tot[6] = vaddw_u16(tot[6], vget_low_u16(a_hi1));
        tot[7] = vaddw_u16(tot[7], vget_high_u16(a_hi1));
        g += chunk;
    }
    for (int k = 0; k < 8; ++k) {
        vst1q_u32(acc32 + (size_t)k * 4U, tot[k]);
    }
}
#endif

#if SR_ARCH_X86
#define SR_X86_ADD_M128_U16_TO_U32(v128_expr, dst_ptr)                         \
    do {                                                                       \
        __m128i _v128 = (v128_expr);                                           \
        (dst_ptr)[0] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 0);       \
        (dst_ptr)[1] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 1);       \
        (dst_ptr)[2] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 2);       \
        (dst_ptr)[3] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 3);       \
        (dst_ptr)[4] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 4);       \
        (dst_ptr)[5] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 5);       \
        (dst_ptr)[6] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 6);       \
        (dst_ptr)[7] += (uint32_t)(uint16_t)_mm_extract_epi16(_v128, 7);       \
    } while (0)

static SR_TARGET_AVX2 void sr_fastscan_block32_avx2(
    const uint8_t *blk,
    const uint8_t *lut,
    size_t n_groups,
    uint32_t acc32[32]
) {
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i zero = _mm256_setzero_si256();
    for (int j = 0; j < 32; ++j) acc32[j] = 0U;

    size_t g = 0;
    while (g + 2U <= n_groups) {
        size_t pairs = (n_groups - g) / 2U;
        if (pairs > 128U) pairs = 128U; /* 2 lanes * 128 * 255 = 65280 <= UINT16_MAX */
        __m256i a_lo_l = zero, a_lo_h = zero;
        __m256i a_hi_l = zero, a_hi_h = zero;
        for (size_t p = 0; p < pairs; ++p) {
            __m256i lg, bv;
            SR_LOADU_SI256(lg, lut + (g + 2U * p) * 16U);
            SR_LOADU_SI256(bv, blk + (g + 2U * p) * 16U);
            __m256i lo_idx = _mm256_and_si256(bv, mask0f);
            __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(bv, 4), mask0f);
            __m256i lo_r = _mm256_shuffle_epi8(lg, lo_idx);
            __m256i hi_r = _mm256_shuffle_epi8(lg, hi_idx);
            a_lo_l = _mm256_add_epi16(a_lo_l, _mm256_unpacklo_epi8(lo_r, zero));
            a_lo_h = _mm256_add_epi16(a_lo_h, _mm256_unpackhi_epi8(lo_r, zero));
            a_hi_l = _mm256_add_epi16(a_hi_l, _mm256_unpacklo_epi8(hi_r, zero));
            a_hi_h = _mm256_add_epi16(a_hi_h, _mm256_unpackhi_epi8(hi_r, zero));
        }
        SR_X86_ADD_M128_U16_TO_U32(
            _mm_add_epi16(_mm256_castsi256_si128(a_lo_l), _mm256_extracti128_si256(a_lo_l, 1)), acc32 + 0);
        SR_X86_ADD_M128_U16_TO_U32(
            _mm_add_epi16(_mm256_castsi256_si128(a_lo_h), _mm256_extracti128_si256(a_lo_h, 1)), acc32 + 8);
        SR_X86_ADD_M128_U16_TO_U32(
            _mm_add_epi16(_mm256_castsi256_si128(a_hi_l), _mm256_extracti128_si256(a_hi_l, 1)), acc32 + 16);
        SR_X86_ADD_M128_U16_TO_U32(
            _mm_add_epi16(_mm256_castsi256_si128(a_hi_h), _mm256_extracti128_si256(a_hi_h, 1)), acc32 + 24);
        g += pairs * 2U;
    }
    for (; g < n_groups; ++g) {
        const uint8_t *lg = lut + g * 16U;
        const uint8_t *bg = blk + g * 16U;
        for (size_t j = 0; j < 16U; ++j) {
            uint8_t bv = bg[j];
            acc32[j]       += (uint32_t)lg[bv & 0x0FU];
            acc32[j + 16U] += (uint32_t)lg[bv >> 4];
        }
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512
static SR_TARGET_AVX512 void sr_fastscan_block32_avx512(
    const uint8_t *blk,
    const uint8_t *lut,
    size_t n_groups,
    uint32_t acc32[32]
) {
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512i zero = _mm512_setzero_si512();
    for (int j = 0; j < 32; ++j) acc32[j] = 0U;

    size_t g = 0;
    while (g + 4U <= n_groups) {
        size_t quads = (n_groups - g) / 4U;
        if (quads > 64U) quads = 64U; /* 4 lanes * 64 * 255 = 65280 <= UINT16_MAX */
        __m512i a_lo_l = zero, a_lo_h = zero;
        __m512i a_hi_l = zero, a_hi_h = zero;
        for (size_t q = 0; q < quads; ++q) {
            __m512i lg, bv;
            SR_LOADU_SI512(lg, lut + (g + 4U * q) * 16U);
            SR_LOADU_SI512(bv, blk + (g + 4U * q) * 16U);
            __m512i lo_idx = _mm512_and_si512(bv, mask0f);
            __m512i hi_idx = _mm512_and_si512(_mm512_srli_epi16(bv, 4), mask0f);
            __m512i lo_r = _mm512_shuffle_epi8(lg, lo_idx);
            __m512i hi_r = _mm512_shuffle_epi8(lg, hi_idx);
            a_lo_l = _mm512_add_epi16(a_lo_l, _mm512_unpacklo_epi8(lo_r, zero));
            a_lo_h = _mm512_add_epi16(a_lo_h, _mm512_unpackhi_epi8(lo_r, zero));
            a_hi_l = _mm512_add_epi16(a_hi_l, _mm512_unpacklo_epi8(hi_r, zero));
            a_hi_h = _mm512_add_epi16(a_hi_h, _mm512_unpackhi_epi8(hi_r, zero));
        }
        {
            __m256i s256 = _mm256_add_epi16(_mm512_castsi512_si256(a_lo_l), _mm512_extracti64x4_epi64(a_lo_l, 1));
            SR_X86_ADD_M128_U16_TO_U32(_mm_add_epi16(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1)), acc32 + 0);
        }
        {
            __m256i s256 = _mm256_add_epi16(_mm512_castsi512_si256(a_lo_h), _mm512_extracti64x4_epi64(a_lo_h, 1));
            SR_X86_ADD_M128_U16_TO_U32(_mm_add_epi16(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1)), acc32 + 8);
        }
        {
            __m256i s256 = _mm256_add_epi16(_mm512_castsi512_si256(a_hi_l), _mm512_extracti64x4_epi64(a_hi_l, 1));
            SR_X86_ADD_M128_U16_TO_U32(_mm_add_epi16(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1)), acc32 + 16);
        }
        {
            __m256i s256 = _mm256_add_epi16(_mm512_castsi512_si256(a_hi_h), _mm512_extracti64x4_epi64(a_hi_h, 1));
            SR_X86_ADD_M128_U16_TO_U32(_mm_add_epi16(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1)), acc32 + 24);
        }
        g += quads * 4U;
    }
    for (; g < n_groups; ++g) {
        const uint8_t *lg = lut + g * 16U;
        const uint8_t *bg = blk + g * 16U;
        for (size_t j = 0; j < 16U; ++j) {
            uint8_t bv = bg[j];
            acc32[j]       += (uint32_t)lg[bv & 0x0FU];
            acc32[j + 16U] += (uint32_t)lg[bv >> 4];
        }
    }
    SR_MSVC_VZEROUPPER();
}
#endif
#endif

static SR_INLINE void sr_dispatch_fastscan_block32(
    int isa, const uint8_t *blk, const uint8_t *lut, size_t n_groups, uint32_t acc32[32]
) {
#if SR_ARCH_NEON
    (void)isa;
    sr_fastscan_block32_neon(blk, lut, n_groups, acc32);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        sr_fastscan_block32_avx512(blk, lut, n_groups, acc32);
    } else
#endif
    if (isa == SR_ISA_AVX2) {
        sr_fastscan_block32_avx2(blk, lut, n_groups, acc32);
    } else {
        sr_fastscan_block32_scalar(blk, lut, n_groups, acc32);
    }
#else
    (void)isa;
    sr_fastscan_block32_scalar(blk, lut, n_groups, acc32);
#endif
}

typedef struct {
    int isa;
    const uint8_t *fs_blocks;
    const int64_t *blk_starts;
    const int64_t *doc_starts;
    const int64_t *doc_ends;
    const int32_t *cluster_ids;
    const float   *cluster_dots;
    size_t n_probe;
    const uint8_t *ivf_ids;        /* int32[n_ivf_rows] */
    const uint8_t *ivf_beta_f16;   /* uint16[n_ivf_rows] */
    const uint8_t *ivf_f1b_f16;    /* uint16[n_ivf_rows] */
    const uint8_t *centroids_f32;  /* float32[nlist, dim] */
    size_t nlist;
    const float *zq;               /* float32[dim] */
    size_t dim;
    const uint8_t *delta_sign;     /* [n_delta, dim/8] or NULL */
    const uint8_t *delta_beta_f16; /* uint16[n_delta] or NULL */
    const uint8_t *delta_f1b_f16;  /* uint16[n_delta] or NULL */
    const uint8_t *delta_ids;      /* int32[n_delta] or NULL */
    size_t n_delta;
    const uint8_t *active_mask;
    size_t active_mask_len;
    size_t cap;
    sr_score_item_t *heaps;        /* [n_threads * cap] */
    size_t heap_lens[SR_MAX_THREADS];
    float *scratch_zq_perp;        /* [n_threads * dim] */
    uint8_t *scratch_lut;          /* [n_threads * (dim/4) * 16] */
} sr_fastscan_ivf_ctx_t;

static void sr_fastscan_eval_cluster_blocks(
    const sr_fastscan_ivf_ctx_t *c,
    size_t p,
    size_t b0,
    size_t b1,
    float *zq_perp,
    uint8_t *lut,
    sr_score_item_t *heap,
    size_t *hlen
) {
    int64_t r0 = c->doc_starts[p];
    int64_t r1 = c->doc_ends[p];
    if (r0 >= r1 || b0 >= b1) return;

    size_t dim = c->dim;
    size_t n_groups = dim / 4U;
    size_t block_stride = n_groups * 16U;
    const uint8_t *m = c->active_mask;
    size_t m_len = c->active_mask_len;

    int32_t cid = c->cluster_ids[p];
    float qc = c->cluster_dots[p];
    if (cid >= 0 && (size_t)cid < c->nlist && c->centroids_f32 != NULL) {
        const uint8_t *cp = c->centroids_f32 + (size_t)cid * dim * sizeof(float);
        for (size_t j = 0; j < dim; ++j) {
            zq_perp[j] = c->zq[j] - qc * sr_load_f32(cp + j * sizeof(float));
        }
    } else {
        memcpy(zq_perp, c->zq, dim * sizeof(float));
        qc = 0.0f;
    }
    float scale_fs = 0.0f, bias_fs = 0.0f;
    sr_fastscan_build_lut(zq_perp, dim, lut, &scale_fs, &bias_fs);

    size_t n_rows_c = (size_t)(r1 - r0);
    int64_t b_base = c->blk_starts[p];
    uint32_t acc32[32];

    for (size_t b = b0; b < b1; ++b) {
        const uint8_t *blk = c->fs_blocks + (size_t)(b_base + (int64_t)b) * block_stride;
        if (b + 1U < b1) SR_PREFETCH_R(blk + block_stride);
        sr_dispatch_fastscan_block32(c->isa, blk, lut, n_groups, acc32);
        size_t row_off = b * 32U;
        size_t lim = n_rows_c - row_off;
        if (lim > 32U) lim = 32U;
        for (size_t v = 0; v < lim; ++v) {
            size_t gidx = (size_t)r0 + row_off + v;
            int32_t did = sr_load_i32_once(c->ivf_ids + gidx * sizeof(int32_t));
            if (did < 0 || (m != NULL && ((uint64_t)did >= (uint64_t)m_len || m[(size_t)did] == 0))) {
                continue;
            }
            float beta = sr_fp16_to_f32(sr_k_load_u16(c->ivf_beta_f16 + gidx * sizeof(uint16_t)));
            float f1b  = sr_fp16_to_f32(sr_k_load_u16(c->ivf_f1b_f16 + gidx * sizeof(uint16_t)));
            float sc   = beta * qc + f1b * scale_fs * ((float)acc32[v] - bias_fs);
            if (!isfinite(sc)) sc = -1e9f;
            sr_score_push(heap, hlen, c->cap, sc, (int64_t)did);
        }
    }
}

static void sr_task_fastscan_ivf(void *arg, int tid, int n_threads) {
    sr_fastscan_ivf_ctx_t *c = (sr_fastscan_ivf_ctx_t *)arg;
    sr_score_item_t *heap = c->heaps + (size_t)tid * c->cap;
    size_t hlen = 0;
    size_t dim = c->dim;
    size_t n_groups = dim / 4U;
    float *zq_perp = c->scratch_zq_perp + (size_t)tid * dim;
    uint8_t *lut   = c->scratch_lut + (size_t)tid * (n_groups * 16U);
    const uint8_t *m = c->active_mask;
    size_t m_len = c->active_mask_len;

    if (c->n_probe == 1U) {
        /* Single cluster (e.g., nlist=1 corpus mean on 5K-100K corpora): partition 32-vec blocks across threads! */
        int64_t r0 = c->doc_starts[0];
        int64_t r1 = c->doc_ends[0];
        if (r0 < r1) {
            size_t n_blks = ((size_t)(r1 - r0) + 31U) / 32U;
            size_t b0 = 0, b1 = 0;
            sr_partition_range(n_blks, tid, n_threads, &b0, &b1);
            sr_fastscan_eval_cluster_blocks(c, 0, b0, b1, zq_perp, lut, heap, &hlen);
        }
    } else {
        /* Multi-cluster: round-robin clusters across threads for skew-resistant balance */
        for (size_t p = (size_t)tid; p < c->n_probe; p += (size_t)n_threads) {
            int64_t r0 = c->doc_starts[p];
            int64_t r1 = c->doc_ends[p];
            if (r0 >= r1) continue;
            size_t n_blks = ((size_t)(r1 - r0) + 31U) / 32U;
            sr_fastscan_eval_cluster_blocks(c, p, 0, n_blks, zq_perp, lut, heap, &hlen);
        }
    }

    /* Thread 0 scans unassigned/streaming delta rows using exact float 1-bit dot */
    if (tid == 0 && c->n_delta > 0 && c->delta_sign != NULL && c->delta_f1b_f16 != NULL && c->delta_ids != NULL) {
        size_t rb = dim / 8U;
        float inv_sqrt_d = (dim > 0) ? (1.0f / sqrtf((float)dim)) : 0.0f;
        for (size_t i = 0; i < c->n_delta; ++i) {
            int32_t did = sr_load_i32_once(c->delta_ids + i * sizeof(int32_t));
            if (did < 0 || (m != NULL && ((uint64_t)did >= (uint64_t)m_len || m[(size_t)did] == 0))) continue;
            const uint8_t *sr = c->delta_sign + i * rb;
            float dot = 0.0f;
            for (size_t jb = 0; jb < rb; ++jb) {
                uint8_t byte = sr[jb];
                for (size_t r = 0; r < 8U; ++r) {
                    float s = ((byte >> (7U - r)) & 1U) ? 1.0f : -1.0f;
                    dot += s * c->zq[jb * 8U + r];
                }
            }
            float f1b = sr_fp16_to_f32(sr_k_load_u16(c->delta_f1b_f16 + i * sizeof(uint16_t)));
            float sc = f1b * dot * inv_sqrt_d;
            if (!isfinite(sc)) sc = -1e9f;
            sr_score_push(heap, &hlen, c->cap, sc, (int64_t)did);
        }
    }

    c->heap_lens[tid] = hlen;
}

/* -------------------------------------------------------------------------
 * 4. Orthogonal Residual ExRaBitQ-4b & Residual-1b Exact Candidate Scorers
 * ------------------------------------------------------------------------- */

static const float SR_EX4_VALS[16] = {
    -0.5f, -1.5f, -2.5f, -3.5f, -4.5f, -5.5f, -6.5f, -7.5f,
     0.5f,  1.5f,  2.5f,  3.5f,  4.5f,  5.5f,  6.5f,  7.5f
};

#if !SR_ARCH_NEON
static SR_INLINE float sr_exrq4_row_dot_scalar(
    const uint8_t *sign_row,
    const uint8_t *ex3_row,
    const float *zq,
    const uint8_t *c_bytes,
    float qc,
    size_t dim
) {
    size_t n_bytes = dim / 8U;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (size_t jb = 0; jb < n_bytes; ++jb) {
        uint8_t sb = sign_row[jb];
        const uint8_t *p3 = ex3_row + jb * 3U;
        uint8_t b0 = p3[0], b1 = p3[1], b2 = p3[2];
        float cx[8];
        cx[0] = SR_EX4_VALS[(((sb >> 7) & 1U) << 3) | (b0 & 7U)];
        cx[1] = SR_EX4_VALS[(((sb >> 6) & 1U) << 3) | ((b0 >> 3) & 7U)];
        cx[2] = SR_EX4_VALS[(((sb >> 5) & 1U) << 3) | (((b0 >> 6) & 3U) | ((b1 & 1U) << 2))];
        cx[3] = SR_EX4_VALS[(((sb >> 4) & 1U) << 3) | ((b1 >> 1) & 7U)];
        cx[4] = SR_EX4_VALS[(((sb >> 3) & 1U) << 3) | ((b1 >> 4) & 7U)];
        cx[5] = SR_EX4_VALS[(((sb >> 2) & 1U) << 3) | (((b1 >> 7) & 1U) | ((b2 & 3U) << 1))];
        cx[6] = SR_EX4_VALS[(((sb >> 1) & 1U) << 3) | ((b2 >> 2) & 7U)];
        cx[7] = SR_EX4_VALS[((sb & 1U) << 3)        | ((b2 >> 5) & 7U)];

        size_t base = jb * 8U;
        if (c_bytes != NULL) {
            s0 += (zq[base + 0U] - qc * sr_load_f32(c_bytes + (base + 0U) * 4U)) * cx[0]
                + (zq[base + 4U] - qc * sr_load_f32(c_bytes + (base + 4U) * 4U)) * cx[4];
            s1 += (zq[base + 1U] - qc * sr_load_f32(c_bytes + (base + 1U) * 4U)) * cx[1]
                + (zq[base + 5U] - qc * sr_load_f32(c_bytes + (base + 5U) * 4U)) * cx[5];
            s2 += (zq[base + 2U] - qc * sr_load_f32(c_bytes + (base + 2U) * 4U)) * cx[2]
                + (zq[base + 6U] - qc * sr_load_f32(c_bytes + (base + 6U) * 4U)) * cx[6];
            s3 += (zq[base + 3U] - qc * sr_load_f32(c_bytes + (base + 3U) * 4U)) * cx[3]
                + (zq[base + 7U] - qc * sr_load_f32(c_bytes + (base + 7U) * 4U)) * cx[7];
        } else {
            s0 += zq[base + 0U] * cx[0] + zq[base + 4U] * cx[4];
            s1 += zq[base + 1U] * cx[1] + zq[base + 5U] * cx[5];
            s2 += zq[base + 2U] * cx[2] + zq[base + 6U] * cx[6];
            s3 += zq[base + 3U] * cx[3] + zq[base + 7U] * cx[7];
        }
    }
    return (s0 + s1) + (s2 + s3);
}
#endif

#if SR_ARCH_NEON
static SR_NOINLINE float sr_exrq4_row_dot_neon(
    const uint8_t *sign_row,
    const uint8_t *ex3_row,
    const float *zq,
    const uint8_t *c_bytes,
    float qc,
    size_t dim
) {
    size_t n_bytes = dim / 8U;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t vqc  = vdupq_n_f32(qc);
    for (size_t jb = 0; jb < n_bytes; ++jb) {
        uint8_t sb = sign_row[jb];
        const uint8_t *p3 = ex3_row + jb * 3U;
        uint8_t b0 = p3[0], b1 = p3[1], b2 = p3[2];
        float cx[8];
        cx[0] = SR_EX4_VALS[(((sb >> 7) & 1U) << 3) | (b0 & 7U)];
        cx[1] = SR_EX4_VALS[(((sb >> 6) & 1U) << 3) | ((b0 >> 3) & 7U)];
        cx[2] = SR_EX4_VALS[(((sb >> 5) & 1U) << 3) | (((b0 >> 6) & 3U) | ((b1 & 1U) << 2))];
        cx[3] = SR_EX4_VALS[(((sb >> 4) & 1U) << 3) | ((b1 >> 1) & 7U)];
        cx[4] = SR_EX4_VALS[(((sb >> 3) & 1U) << 3) | ((b1 >> 4) & 7U)];
        cx[5] = SR_EX4_VALS[(((sb >> 2) & 1U) << 3) | (((b1 >> 7) & 1U) | ((b2 & 3U) << 1))];
        cx[6] = SR_EX4_VALS[(((sb >> 1) & 1U) << 3) | ((b2 >> 2) & 7U)];
        cx[7] = SR_EX4_VALS[((sb & 1U) << 3)        | ((b2 >> 5) & 7U)];

        size_t base = jb * 8U;
        float32x4_t z0 = vld1q_f32(zq + base);
        float32x4_t z1 = vld1q_f32(zq + base + 4U);
        if (c_bytes != NULL) {
            float cf0[4], cf1[4];
            memcpy(cf0, c_bytes + base * 4U, 16);
            memcpy(cf1, c_bytes + (base + 4U) * 4U, 16);
            z0 = vmlsq_f32(z0, vqc, vld1q_f32(cf0));
            z1 = vmlsq_f32(z1, vqc, vld1q_f32(cf1));
        }
        acc0 = vfmaq_f32(acc0, z0, vld1q_f32(cx));
        acc1 = vfmaq_f32(acc1, z1, vld1q_f32(cx + 4U));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

#if SR_ARCH_X86
static SR_TARGET_AVX2 float sr_exrq4_row_dot_avx2(
    const uint8_t *sign_row,
    const uint8_t *ex3_row,
    const float *zq,
    const uint8_t *c_bytes,
    float qc,
    size_t dim
) {
    size_t n_bytes = dim / 8U;
    __m256 acc = _mm256_setzero_ps();
    __m256 vqc = _mm256_set1_ps(qc);
    for (size_t jb = 0; jb < n_bytes; ++jb) {
        uint8_t sb = sign_row[jb];
        const uint8_t *p3 = ex3_row + jb * 3U;
        uint8_t b0 = p3[0], b1 = p3[1], b2 = p3[2];
        float cx[8];
        cx[0] = SR_EX4_VALS[(((sb >> 7) & 1U) << 3) | (b0 & 7U)];
        cx[1] = SR_EX4_VALS[(((sb >> 6) & 1U) << 3) | ((b0 >> 3) & 7U)];
        cx[2] = SR_EX4_VALS[(((sb >> 5) & 1U) << 3) | (((b0 >> 6) & 3U) | ((b1 & 1U) << 2))];
        cx[3] = SR_EX4_VALS[(((sb >> 4) & 1U) << 3) | ((b1 >> 1) & 7U)];
        cx[4] = SR_EX4_VALS[(((sb >> 3) & 1U) << 3) | ((b1 >> 4) & 7U)];
        cx[5] = SR_EX4_VALS[(((sb >> 2) & 1U) << 3) | (((b1 >> 7) & 1U) | ((b2 & 3U) << 1))];
        cx[6] = SR_EX4_VALS[(((sb >> 1) & 1U) << 3) | ((b2 >> 2) & 7U)];
        cx[7] = SR_EX4_VALS[((sb & 1U) << 3)        | ((b2 >> 5) & 7U)];

        size_t base = jb * 8U;
        __m256 vz, vcx;
        SR_LOADU_PS256(vz, zq + base);
        SR_LOADU_PS256(vcx, cx);
        if (c_bytes != NULL) {
            __m256 vc;
            SR_LOADU_PS256(vc, c_bytes + base * 4U);
            vz = _mm256_fnmadd_ps(vqc, vc, vz);
        }
        acc = _mm256_fmadd_ps(vz, vcx, acc);
    }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    float out_sum = _mm_cvtss_f32(s128);
    SR_MSVC_VZEROUPPER();
    return out_sum;
}
#endif

static SR_INLINE float sr_resrq1_row_dot_scalar(
    const uint8_t *sign_row,
    const float *zq,
    const uint8_t *c_bytes,
    float qc,
    size_t dim
) {
    size_t n_bytes = dim / 8U;
    float s0 = 0.0f, s1 = 0.0f;
    for (size_t jb = 0; jb < n_bytes; ++jb) {
        uint8_t sb = sign_row[jb];
        size_t base = jb * 8U;
        for (size_t r = 0; r < 8U; ++r) {
            float sign = ((sb >> (7U - r)) & 1U) ? 1.0f : -1.0f;
            float zv = zq[base + r];
            if (c_bytes != NULL) zv -= qc * sr_load_f32(c_bytes + (base + r) * 4U);
            if ((r & 1U) == 0U) s0 += zv * sign; else s1 += zv * sign;
        }
    }
    return s0 + s1;
}

typedef struct {
    int isa;
    int key_bits; /* 1 or 4 */
    const uint8_t *packed_sign;
    const uint8_t *packed_ex3;    /* NULL if key_bits == 1 */
    const uint8_t *beta_f16;
    const uint8_t *f_rescale_f16;
    const uint8_t *doc_clusters;  /* uint16[n_rows] */
    const uint8_t *centroids_f32; /* float32[nlist, dim] */
    const float   *q_dot_c;       /* float32[nlist] */
    size_t nlist;
    size_t n_rows;
    size_t dim;
    const float *zq;
    const int64_t *cands;
    size_t n_cand;
    const uint8_t *erased_mask;
    float *out_scores;
} sr_exrq_cand_ctx_t;

static void sr_exrq_score_slice(const sr_exrq_cand_ctx_t *c, size_t s0, size_t s1) {
    size_t rb = c->dim / 8U;
    size_t ex_rb = rb * 3U;
    size_t c_stride = c->dim * sizeof(float);
    float inv_sqrt_d = (c->dim > 0) ? (1.0f / sqrtf((float)c->dim)) : 0.0f;

    for (size_t i = s0; i < s1; ++i) {
        int64_t rid = c->cands[i];
        if (rid < 0 || (uint64_t)rid >= (uint64_t)c->n_rows ||
            (c->erased_mask != NULL && c->erased_mask[(size_t)rid] != 0)) {
            c->out_scores[i] = -1e9f;
            continue;
        }
        if (i + 4U < s1) {
            int64_t next_id = c->cands[i + 4U];
            if (next_id >= 0 && (uint64_t)next_id < (uint64_t)c->n_rows) {
                SR_PREFETCH_R(c->packed_sign + (size_t)next_id * rb);
                if (c->packed_ex3 != NULL) SR_PREFETCH_R(c->packed_ex3 + (size_t)next_id * ex_rb);
            }
        }
        size_t r = (size_t)rid;
        uint16_t cid = sr_load_u16_once(c->doc_clusters + r * sizeof(uint16_t));
        const uint8_t *cp = NULL;
        float qc = 0.0f;
        if (cid != 0xFFFFU && (size_t)cid < c->nlist && c->centroids_f32 != NULL) {
            cp = c->centroids_f32 + (size_t)cid * c_stride;
            qc = c->q_dot_c[cid];
        }
        float beta = sr_fp16_to_f32(sr_k_load_u16(c->beta_f16 + r * sizeof(uint16_t)));
        float fres = sr_fp16_to_f32(sr_k_load_u16(c->f_rescale_f16 + r * sizeof(uint16_t)));
        float dot = 0.0f;
        if (fres != 0.0f && isfinite(fres)) {
            if (c->key_bits == 4 && c->packed_ex3 != NULL) {
#if SR_ARCH_NEON
                dot = sr_exrq4_row_dot_neon(c->packed_sign + r * rb, c->packed_ex3 + r * ex_rb, c->zq, cp, qc, c->dim);
#elif SR_ARCH_X86
                if (c->isa >= SR_ISA_AVX2) {
                    dot = sr_exrq4_row_dot_avx2(c->packed_sign + r * rb, c->packed_ex3 + r * ex_rb, c->zq, cp, qc, c->dim);
                } else {
                    dot = sr_exrq4_row_dot_scalar(c->packed_sign + r * rb, c->packed_ex3 + r * ex_rb, c->zq, cp, qc, c->dim);
                }
#else
                dot = sr_exrq4_row_dot_scalar(c->packed_sign + r * rb, c->packed_ex3 + r * ex_rb, c->zq, cp, qc, c->dim);
#endif
            } else {
                dot = sr_resrq1_row_dot_scalar(c->packed_sign + r * rb, c->zq, cp, qc, c->dim);
            }
        }
        float sc = beta * qc + fres * (dot * inv_sqrt_d);
        c->out_scores[i] = isfinite(sc) ? sc : -1e9f;
    }
}

static void sr_task_exrq_cands(void *arg, int tid, int n_threads) {
    sr_exrq_cand_ctx_t *c = (sr_exrq_cand_ctx_t *)arg;
    size_t s0 = 0, s1 = 0;
    sr_partition_range(c->n_cand, tid, n_threads, &s0, &s1);
    sr_exrq_score_slice(c, s0, s1);
}

/* -------------------------------------------------------------------------
 * 5. KeyedBM25 Block-Max WAND & O(1)-Block-Skip Candidate Scorer (C99)
 *    Zero malloc inside core functions (caller provides scratch buffers!)
 * ------------------------------------------------------------------------- */

#define SR_BM25_K1   1.2f
#define SR_BM25_B    0.75f
#define SR_BM25_K1P1 2.2f

static SR_INLINE int sr_u64_bsearch(const uint8_t *hashes_bytes, size_t n_terms, uint64_t key, size_t *out_idx) {
    size_t lo = 0, hi = n_terms;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint64_t hv = sr_load_u64_once(hashes_bytes + mid * sizeof(uint64_t));
        if (hv < key) {
            lo = mid + 1U;
        } else if (hv > key) {
            hi = mid;
        } else {
            *out_idx = mid;
            return 1;
        }
    }
    return 0;
}

typedef struct {
    const uint8_t *p_start;
    const uint8_t *p_end;
    const uint8_t *blk_ptr;
    const uint8_t *pay_ptr;
    const uint8_t *pay_end;
    uint32_t blk_max_doc;
    float    blk_max_score;
    float    term_max_score;
    double   idf_w;
    float    avgdl_r;         /* min(1.0, build_avgdl / cur_avgdl) for deletion-safe BMW upper bound */
    uint32_t blk_rem;
    uint32_t cur_doc;         /* 0xFFFFFFFFU when exhausted */
    uint32_t cur_tf;
    int      decoded_block;
} sr_bmw_cursor_t;

static SR_INLINE int sr_read_varint(const uint8_t **pp, const uint8_t *end, uint64_t *out_v) {
    const uint8_t *p = *pp;
    uint64_t val = 0ULL;
    unsigned shift = 0U;
    while (p < end && shift < 63U) {
        uint8_t byte = *p++;
        val |= ((uint64_t)(byte & 0x7FU)) << shift;
        if ((byte & 0x80U) == 0U) {
            *pp = p;
            *out_v = val;
            return 1;
        }
        shift += 7U;
    }
    *pp = p;
    return 0;
}

static SR_INLINE int sr_bmw_load_block_hdr(sr_bmw_cursor_t *cur) {
    if ((size_t)(cur->p_end - cur->blk_ptr) < 8U) {
        cur->cur_doc = 0xFFFFFFFFU;
        return 0;
    }
    uint32_t max_doc = sr_load_u32_once(cur->blk_ptr);
    uint8_t max_q8   = cur->blk_ptr[4];
    uint8_t n_docs   = cur->blk_ptr[5];
    uint16_t pay_len = sr_load_u16_once(cur->blk_ptr + 6U);
    if (n_docs == 0U || (size_t)(cur->p_end - cur->blk_ptr) - 8U < (size_t)pay_len) {
        cur->cur_doc = 0xFFFFFFFFU;
        return 0;
    }
    cur->blk_max_doc = max_doc;
    float x = ((float)max_q8 / 255.0f) * 1.0005f;
    if (x > 1.0f) x = 1.0f;
    float x_adj = x / (cur->avgdl_r + (1.0f - cur->avgdl_r) * x);
    cur->blk_max_score = (float)(cur->idf_w * (double)x_adj);
    cur->pay_ptr       = cur->blk_ptr + 8U;
    cur->pay_end       = cur->pay_ptr + (size_t)pay_len;
    cur->blk_rem       = (uint32_t)n_docs;
    cur->decoded_block = 0;
    return 1;
}

static SR_INLINE int sr_bmw_decode_next_in_block(sr_bmw_cursor_t *cur, int first_in_block) {
    if (cur->blk_rem == 0U) return 0;
    uint64_t code = 0ULL;
    if (!sr_read_varint(&cur->pay_ptr, cur->pay_end, &code)) {
        cur->blk_rem = 0U;
        cur->cur_doc = 0xFFFFFFFFU;
        return 0;
    }
    uint64_t delta = code >> 1;
    uint32_t tf = 1U;
    if ((code & 1ULL) != 0ULL) {
        if (cur->pay_ptr >= cur->pay_end) {
            cur->blk_rem = 0U;
            cur->cur_doc = 0xFFFFFFFFU;
            return 0;
        }
        tf = (uint32_t)(*cur->pay_ptr++);
        if (tf == 0U) tf = 1U;
    }
    if (first_in_block) {
        if (delta >= 0xFFFFFFFFULL) {
            cur->blk_rem = 0U;
            cur->cur_doc = 0xFFFFFFFFU;
            return 0;
        }
        cur->cur_doc = (uint32_t)delta;
    } else {
        uint64_t nxt = (uint64_t)cur->cur_doc + 1ULL + delta;
        if (nxt >= 0xFFFFFFFFULL) {
            cur->blk_rem = 0U;
            cur->cur_doc = 0xFFFFFFFFU;
            return 0;
        }
        cur->cur_doc = (uint32_t)nxt;
    }
    cur->cur_tf = tf;
    cur->blk_rem--;
    return 1;
}

static SR_INLINE void sr_bmw_advance_to(sr_bmw_cursor_t *cur, uint32_t target) {
    if (cur->cur_doc == 0xFFFFFFFFU) return;
    if (cur->decoded_block && cur->cur_doc >= target) return;

    while (cur->blk_max_doc < target) {
        cur->blk_ptr = cur->pay_end;
        if (!sr_bmw_load_block_hdr(cur)) return;
    }
    if (!cur->decoded_block) {
        cur->decoded_block = 1;
        if (!sr_bmw_decode_next_in_block(cur, 1)) {
            cur->cur_doc = 0xFFFFFFFFU;
            return;
        }
    }
    while (cur->cur_doc < target) {
        if (cur->blk_rem == 0U) {
            cur->blk_ptr = cur->pay_end;
            if (!sr_bmw_load_block_hdr(cur)) return;
            while (cur->blk_max_doc < target) {
                cur->blk_ptr = cur->pay_end;
                if (!sr_bmw_load_block_hdr(cur)) return;
            }
            cur->decoded_block = 1;
            if (!sr_bmw_decode_next_in_block(cur, 1)) {
                cur->cur_doc = 0xFFFFFFFFU;
                return;
            }
        } else {
            if (!sr_bmw_decode_next_in_block(cur, 0)) {
                cur->cur_doc = 0xFFFFFFFFU;
                return;
            }
        }
    }
}

static SR_INLINE void sr_bmw_advance_block_to(sr_bmw_cursor_t *cur, uint32_t target) {
    if (cur->cur_doc == 0xFFFFFFFFU) return;
    while (cur->blk_max_doc < target) {
        cur->blk_ptr = cur->pay_end;
        if (!sr_bmw_load_block_hdr(cur)) return;
    }
}

static SR_INLINE double sr_bm25_idf_exact(uint32_t df, size_t n_live) {
    if (n_live == 0U) return 0.0;
    if (df == 0U) {
        /* Singleton-level IDF for OOV query terms so partial matches cannot saturate coverage */
        double v = log(1.0 + ((double)n_live - 0.5) / 1.5);
        return (v > 0.0 && isfinite(v)) ? v : 0.0;
    }
    double df_c = ((size_t)df > n_live) ? (double)n_live : (double)df;
    double v = log(((double)n_live - df_c + 0.5) / (df_c + 0.5) + 1.0);
    return (v > 0.0 && isfinite(v)) ? v : 0.0;
}

static void sr_kbm25_compute_q_idfs(
    const uint8_t *term_hashes,
    const uint8_t *term_df,
    size_t n_terms,
    size_t n_live,
    const uint64_t *q_hashes,
    const float *q_weights,
    size_t n_q,
    float *q_idfs_out
) {
    for (size_t i = 0; i < n_q; ++i) {
        q_idfs_out[i] = 0.0f;
        float w = q_weights[i];
        if (!(w > 0.0f) || !isfinite(w)) continue;
        size_t tidx = 0;
        uint32_t df = 0U;
        if (sr_u64_bsearch(term_hashes, n_terms, q_hashes[i], &tidx)) {
            df = sr_load_u32_once(term_df + tidx * sizeof(uint32_t));
        }
        q_idfs_out[i] = (float)sr_bm25_idf_exact(df, n_live);
    }
}

static size_t sr_kbm25_bmw_core(
    const uint8_t *term_hashes,
    const uint8_t *term_offsets,
    const uint8_t *term_df,
    size_t n_terms,
    const uint8_t *postings,
    size_t postings_len,
    const uint8_t *dl_u16,
    size_t n_docs,
    size_t n_live,
    double avgdl,
    double build_avgdl,
    const uint64_t *q_hashes,
    const float *q_weights,
    size_t n_q,
    size_t topk,
    const uint8_t *active_mask,
    size_t active_mask_len,
    sr_bmw_cursor_t *curs,
    sr_bmw_cursor_t **ptrs,
    size_t max_curs,
    float *q_idfs_out,
    sr_score_item_t *heap
) {
    size_t n_active = 0;
    double inv_avgdl = (avgdl > 1e-6) ? (1.0 / avgdl) : 1.0;
    float avgdl_r = (build_avgdl > 1e-6 && avgdl > build_avgdl) ? (float)(build_avgdl / avgdl) : 1.0f;
    if (!(avgdl_r > 1e-6f) || !isfinite(avgdl_r)) avgdl_r = 1e-6f;
    if (avgdl_r > 1.0f) avgdl_r = 1.0f;

    for (size_t i = 0; i < n_q; ++i) {
        q_idfs_out[i] = 0.0f;
        float w = q_weights[i];
        if (!(w > 0.0f) || !isfinite(w)) continue;
        size_t tidx = 0;
        if (!sr_u64_bsearch(term_hashes, n_terms, q_hashes[i], &tidx)) {
            q_idfs_out[i] = (float)sr_bm25_idf_exact(0U, n_live);
            continue;
        }
        uint32_t df = sr_load_u32_once(term_df + tidx * sizeof(uint32_t));
        double idf_d = sr_bm25_idf_exact(df, n_live);
        q_idfs_out[i] = (float)idf_d;
        if (df == 0U || idf_d == 0.0 || n_active >= max_curs) continue;

        uint64_t off0 = sr_load_u64_once(term_offsets + tidx * sizeof(uint64_t));
        uint64_t off1 = sr_load_u64_once(term_offsets + (tidx + 1U) * sizeof(uint64_t));
        if (off0 >= off1 || off1 > (uint64_t)postings_len) continue;

        sr_bmw_cursor_t *cur = &curs[n_active];
        memset(cur, 0, sizeof(*cur));
        cur->p_start = postings + (size_t)off0;
        cur->p_end   = postings + (size_t)off1;
        cur->blk_ptr = cur->p_start;
        cur->idf_w   = idf_d * (double)w * 2.2;
        cur->avgdl_r = avgdl_r;
        cur->term_max_score = (float)(cur->idf_w * 1.0005);
        if (!sr_bmw_load_block_hdr(cur)) continue;
        cur->decoded_block = 1;
        if (!sr_bmw_decode_next_in_block(cur, 1)) continue;
        ptrs[n_active++] = cur;
    }

    if (n_active == 0 || topk == 0) return 0;

    size_t hlen = 0;
    float threshold = 0.0f;

    for (;;) {
        for (size_t i = 1; i < n_active; ++i) {
            sr_bmw_cursor_t *key = ptrs[i];
            size_t j = i;
            while (j > 0 && ptrs[j - 1]->cur_doc > key->cur_doc) {
                ptrs[j] = ptrs[j - 1];
                --j;
            }
            ptrs[j] = key;
        }
        while (n_active > 0 && ptrs[n_active - 1]->cur_doc == 0xFFFFFFFFU) {
            --n_active;
        }
        if (n_active == 0) break;

        float ub_sum = 0.0f;
        size_t pivot = n_active;
        for (size_t i = 0; i < n_active; ++i) {
            ub_sum += ptrs[i]->term_max_score;
            if (hlen < topk || ub_sum >= threshold) {
                pivot = i;
                break;
            }
        }
        if (pivot == n_active) break;

        uint32_t pivot_doc = ptrs[pivot]->cur_doc;
        if (pivot_doc == 0xFFFFFFFFU) break;
        while (pivot + 1U < n_active && ptrs[pivot + 1U]->cur_doc == pivot_doc) {
            ++pivot;
        }

        if (hlen >= topk) {
            float bmax = 0.0f;
            uint32_t next_blk_min = 0xFFFFFFFFU;
            for (size_t i = 0; i <= pivot; ++i) {
                sr_bmw_advance_block_to(ptrs[i], pivot_doc);
                if (ptrs[i]->cur_doc != 0xFFFFFFFFU) {
                    bmax += ptrs[i]->blk_max_score;
                    if (ptrs[i]->blk_max_doc < next_blk_min) {
                        next_blk_min = ptrs[i]->blk_max_doc;
                    }
                }
            }
            if (bmax < threshold) {
                uint32_t skip_to = (next_blk_min < 0xFFFFFFFEU) ? (next_blk_min + 1U) : 0xFFFFFFFFU;
                if (pivot + 1U < n_active && ptrs[pivot + 1U]->cur_doc < skip_to) {
                    skip_to = ptrs[pivot + 1U]->cur_doc;
                }
                if (skip_to <= pivot_doc) {
                    skip_to = (pivot_doc < 0xFFFFFFFEU) ? (pivot_doc + 1U) : 0xFFFFFFFFU;
                }
                for (size_t i = 0; i <= pivot; ++i) {
                    sr_bmw_advance_to(ptrs[i], skip_to);
                }
                continue;
            }
        }

        if (ptrs[0]->cur_doc == pivot_doc) {
            uint32_t dl = ((size_t)pivot_doc < n_docs)
                ? (uint32_t)sr_k_load_u16(dl_u16 + (size_t)pivot_doc * sizeof(uint16_t))
                : 0U;
            int alive = (dl > 0U && (size_t)pivot_doc < n_docs &&
                         (active_mask == NULL || ((size_t)pivot_doc < active_mask_len && active_mask[(size_t)pivot_doc] != 0)));
            double score_d = 0.0;
            double norm_k = alive ? (1.2 * (0.25 + 0.75 * (double)dl * inv_avgdl)) : 1.0;
            uint32_t nxt_doc = (pivot_doc < 0xFFFFFFFEU) ? (pivot_doc + 1U) : 0xFFFFFFFFU;
            for (size_t i = 0; i <= pivot; ++i) {
                if (ptrs[i]->cur_doc == pivot_doc) {
                    if (alive) {
                        double tf = (double)ptrs[i]->cur_tf;
                        score_d += ptrs[i]->idf_w * (tf / (tf + norm_k));
                    }
                    sr_bmw_advance_to(ptrs[i], nxt_doc);
                }
            }
            float score = (float)score_d;
            if (alive && score > 0.0f && isfinite(score)) {
                sr_score_push(heap, &hlen, topk, score, (int64_t)pivot_doc);
                if (hlen >= topk) {
                    threshold = heap[0].score;
                }
            }
        } else {
            for (size_t i = 0; i < pivot; ++i) {
                if (ptrs[i]->cur_doc < pivot_doc) {
                    sr_bmw_advance_to(ptrs[i], pivot_doc);
                }
            }
        }
    }

    sr_score_sort_desc(heap, hlen);
    return hlen;
}

typedef struct {
    int64_t doc_id;
    size_t  orig_pos;
} sr_doc_pos_t;

static int sr_cmp_doc_pos_asc(const void *a, const void *b) {
    int64_t da = ((const sr_doc_pos_t *)a)->doc_id;
    int64_t db = ((const sr_doc_pos_t *)b)->doc_id;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

/* Zero malloc inside core function: caller passes dp_buf[n_cand] when !already_sorted_unique */
static void sr_kbm25_score_cands_core(
    const uint8_t *term_hashes,
    const uint8_t *term_offsets,
    const uint8_t *term_df,
    size_t n_terms,
    const uint8_t *postings,
    size_t postings_len,
    const uint8_t *dl_u16,
    size_t n_docs,
    size_t n_live,
    double avgdl,
    const uint64_t *q_hashes,
    const float *q_weights,
    size_t n_q,
    const int64_t *cand_ids,
    size_t n_cand,
    int already_sorted_unique,
    sr_doc_pos_t *dp_buf,
    float *out_scores
) {
    memset(out_scores, 0, n_cand * sizeof(float));
    if (n_cand == 0 || n_q == 0 || n_terms == 0 || n_docs == 0) return;

    size_t n_valid = 0;
    if (!already_sorted_unique) {
        if (dp_buf == NULL) return;
        for (size_t i = 0; i < n_cand; ++i) {
            int64_t did = cand_ids[i];
            if (did >= 0 && (uint64_t)did < (uint64_t)n_docs && (uint64_t)did < 0xFFFFFFFFULL) {
                uint16_t dl = sr_k_load_u16(dl_u16 + (size_t)did * sizeof(uint16_t));
                if (dl > 0U) {
                    dp_buf[n_valid].doc_id = did;
                    dp_buf[n_valid].orig_pos = i;
                    ++n_valid;
                }
            }
        }
        if (n_valid == 0) return;
        qsort(dp_buf, n_valid, sizeof(sr_doc_pos_t), sr_cmp_doc_pos_asc);
    }

    if (n_live == 0U) return;
    double inv_avgdl = (avgdl > 1e-6) ? (1.0 / avgdl) : 1.0;

    for (size_t t = 0; t < n_q; ++t) {
        float w = q_weights[t];
        if (!(w > 0.0f) || !isfinite(w)) continue;
        size_t tidx = 0;
        if (!sr_u64_bsearch(term_hashes, n_terms, q_hashes[t], &tidx)) continue;
        uint32_t df = sr_load_u32_once(term_df + tidx * sizeof(uint32_t));
        if (df == 0U) continue;
        double idf_d = sr_bm25_idf_exact(df, n_live);
        if (!(idf_d > 0.0)) continue;

        uint64_t off0 = sr_load_u64_once(term_offsets + tidx * sizeof(uint64_t));
        uint64_t off1 = sr_load_u64_once(term_offsets + (tidx + 1U) * sizeof(uint64_t));
        if (off0 >= off1 || off1 > (uint64_t)postings_len) continue;

        sr_bmw_cursor_t cur;
        memset(&cur, 0, sizeof(cur));
        cur.p_start = postings + (size_t)off0;
        cur.p_end   = postings + (size_t)off1;
        cur.blk_ptr = cur.p_start;
        cur.idf_w   = idf_d * (double)w * 2.2;
        cur.avgdl_r = 1.0f;
        if (!sr_bmw_load_block_hdr(&cur)) continue;

        if (already_sorted_unique) {
            for (size_t k = 0; k < n_cand; ++k) {
                int64_t did = cand_ids[k];
                if (did < 0 || (uint64_t)did >= (uint64_t)n_docs || (uint64_t)did >= 0xFFFFFFFFULL) continue;
                uint32_t dl = (uint32_t)sr_k_load_u16(dl_u16 + (size_t)did * sizeof(uint16_t));
                if (dl == 0U) continue;
                uint32_t target = (uint32_t)did;
                sr_bmw_advance_to(&cur, target);
                if (cur.cur_doc == 0xFFFFFFFFU) break;
                if (cur.cur_doc == target) {
                    double norm_k = 1.2 * (0.25 + 0.75 * (double)dl * inv_avgdl);
                    double tf = (double)cur.cur_tf;
                    out_scores[k] = (float)((double)out_scores[k] + cur.idf_w * (tf / (tf + norm_k)));
                }
            }
        } else {
            for (size_t k = 0; k < n_valid; ++k) {
                uint32_t target = (uint32_t)dp_buf[k].doc_id;
                sr_bmw_advance_to(&cur, target);
                if (cur.cur_doc == 0xFFFFFFFFU) break;
                if (cur.cur_doc == target) {
                    uint32_t dl = (uint32_t)sr_k_load_u16(dl_u16 + (size_t)target * sizeof(uint16_t));
                    double norm_k = 1.2 * (0.25 + 0.75 * (double)dl * inv_avgdl);
                    double tf = (double)cur.cur_tf;
                    double add = cur.idf_w * (tf / (tf + norm_k));
                    out_scores[dp_buf[k].orig_pos] = (float)((double)out_scores[dp_buf[k].orig_pos] + add);
                    while (k + 1U < n_valid && dp_buf[k + 1U].doc_id == dp_buf[k].doc_id) {
                        ++k;
                        out_scores[dp_buf[k].orig_pos] = (float)((double)out_scores[dp_buf[k].orig_pos] + add);
                    }
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 6. Fused Single-Wakeup C99 Dual-Plane Search Engine
 *    Phase 1: Concurrent (Q @ q_raw + centroids_raw @ q_raw) || KeyedBM25-BMW
 *    Phase 2: Spin-hot FastScan IVF Residual top-k_vec_cand
 *    Phase 3: Spin-hot Concurrent ExRaBitQ (1b/4b) || KeyedBM25 exact gallop
 * ------------------------------------------------------------------------- */

typedef struct {
    int isa;
    const uint8_t *q_raw_bytes;
    const uint8_t *Q_bytes;
    const uint8_t *centroids_raw_bytes;
    size_t dim;
    size_t nlist;
    uint8_t *zq_bytes;
    uint8_t *q_dot_c_bytes;
    /* Concurrent BM25-BMW on tid == 0 */
    int run_bm25;
    const uint8_t *term_hashes;
    const uint8_t *term_offsets;
    const uint8_t *term_df;
    size_t n_terms;
    const uint8_t *postings;
    size_t postings_len;
    const uint8_t *dl_u16;
    size_t n_docs;
    size_t n_live;
    double avgdl;
    double build_avgdl;
    const uint64_t *q_hashes;
    const float *q_weights;
    size_t n_q;
    size_t lex_cap;
    const uint8_t *active_mask;
    size_t active_mask_len;
    sr_bmw_cursor_t *bmw_curs;
    sr_bmw_cursor_t **bmw_ptrs;
    size_t bmw_max_curs;
    float *q_idfs_out;
    sr_score_item_t *lex_heap;
    size_t lex_len;
} sr_dp_phase1_ctx_t;

static void sr_dp_run_matvec_rows(const sr_dp_phase1_ctx_t *c, size_t r0, size_t r1) {
    if (r0 >= r1) return;
    if (r0 < c->dim) {
        size_t q_end = (r1 < c->dim) ? r1 : c->dim;
        sr_k_dispatch_matvec(c->isa, c->Q_bytes, c->q_raw_bytes, r0, q_end, c->dim, c->zq_bytes);
    }
    if (r1 > c->dim && c->nlist > 0 && c->centroids_raw_bytes != NULL) {
        size_t c0 = (r0 > c->dim) ? (r0 - c->dim) : 0U;
        size_t c1 = r1 - c->dim;
        if (c1 > c->nlist) c1 = c->nlist;
        sr_k_dispatch_matvec(c->isa, c->centroids_raw_bytes, c->q_raw_bytes, c0, c1, c->dim, c->q_dot_c_bytes);
    }
}

static void sr_task_dp_phase1(void *raw, int tid, int n_threads) {
    sr_dp_phase1_ctx_t *c = (sr_dp_phase1_ctx_t *)raw;
    size_t total_rows = c->dim + c->nlist;
    if (c->run_bm25 && n_threads >= 2) {
        if (tid == 0) {
            c->lex_len = sr_kbm25_bmw_core(
                c->term_hashes, c->term_offsets, c->term_df, c->n_terms,
                c->postings, c->postings_len, c->dl_u16, c->n_docs, c->n_live,
                c->avgdl, c->build_avgdl, c->q_hashes, c->q_weights, c->n_q,
                c->lex_cap, c->active_mask, c->active_mask_len,
                c->bmw_curs, c->bmw_ptrs, c->bmw_max_curs, c->q_idfs_out, c->lex_heap
            );
        } else {
            size_t r0 = 0, r1 = 0;
            sr_partition_range(total_rows, tid - 1, n_threads - 1, &r0, &r1);
            sr_dp_run_matvec_rows(c, r0, r1);
        }
        return;
    }
    size_t r0 = 0, r1 = 0;
    sr_partition_range(total_rows, tid, n_threads, &r0, &r1);
    sr_dp_run_matvec_rows(c, r0, r1);
    if (tid == 0 && c->run_bm25) {
        c->lex_len = sr_kbm25_bmw_core(
            c->term_hashes, c->term_offsets, c->term_df, c->n_terms,
            c->postings, c->postings_len, c->dl_u16, c->n_docs, c->n_live,
            c->avgdl, c->build_avgdl, c->q_hashes, c->q_weights, c->n_q,
            c->lex_cap, c->active_mask, c->active_mask_len,
            c->bmw_curs, c->bmw_ptrs, c->bmw_max_curs, c->q_idfs_out, c->lex_heap
        );
    }
}

typedef struct {
    sr_exrq_cand_ctx_t exrq;
    int run_bm25;
    const uint8_t *term_hashes;
    const uint8_t *term_offsets;
    const uint8_t *term_df;
    size_t n_terms;
    const uint8_t *postings;
    size_t postings_len;
    const uint8_t *dl_u16;
    size_t n_docs;
    size_t n_live;
    double avgdl;
    const uint64_t *q_hashes;
    const float *q_weights;
    size_t n_q;
    float *out_bm25;
} sr_dp_phase3_ctx_t;

static void sr_task_dp_phase3(void *raw, int tid, int n_threads) {
    sr_dp_phase3_ctx_t *c = (sr_dp_phase3_ctx_t *)raw;
    if (c->run_bm25 && n_threads >= 2) {
        if (tid == 0) {
            sr_kbm25_score_cands_core(
                c->term_hashes, c->term_offsets, c->term_df, c->n_terms,
                c->postings, c->postings_len, c->dl_u16, c->n_docs, c->n_live,
                c->avgdl, c->q_hashes, c->q_weights, c->n_q,
                c->exrq.cands, c->exrq.n_cand, 1, NULL, c->out_bm25
            );
        } else {
            size_t s0 = 0, s1 = 0;
            sr_partition_range(c->exrq.n_cand, tid - 1, n_threads - 1, &s0, &s1);
            sr_exrq_score_slice(&c->exrq, s0, s1);
        }
        return;
    }
    size_t s0 = 0, s1 = 0;
    sr_partition_range(c->exrq.n_cand, tid, n_threads, &s0, &s1);
    sr_exrq_score_slice(&c->exrq, s0, s1);
    if (tid == 0 && c->run_bm25) {
        sr_kbm25_score_cands_core(
            c->term_hashes, c->term_offsets, c->term_df, c->n_terms,
            c->postings, c->postings_len, c->dl_u16, c->n_docs, c->n_live,
            c->avgdl, c->q_hashes, c->q_weights, c->n_q,
            c->exrq.cands, c->exrq.n_cand, 1, NULL, c->out_bm25
        );
    }
}

/* -------------------------------------------------------------------------
 * Python C-API entry points for hybrid & residual kernels
 * ------------------------------------------------------------------------- */

/* (10) exrabitq4_quantize_batch(r_f32, n_rows, dim, key_bits) -> (sign_u8, ex3_u8, f1b_f16, f4b_f16) */
static PyObject *py_exrabitq4_quantize_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *r_obj = NULL;
    Py_ssize_t n_rows = 0, dim = 0;
    int key_bits = 4;
    if (!PyArg_ParseTuple(args, "Onni:exrabitq4_quantize_batch", &r_obj, &n_rows, &dim, &key_bits)) {
        return NULL;
    }
    if (n_rows < 0 || dim < 0 || (dim % 8) != 0 || (key_bits != 1 && key_bits != 4)) {
        PyErr_SetString(PyExc_ValueError, "n_rows>=0, dim>=0 divisible by 8, key_bits in {1,4}");
        return NULL;
    }
    Py_buffer r_buf;
    if (sr_get_buffer(r_obj, &r_buf) < 0) return NULL;
    if ((size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)dim * sizeof(float)))) {
        PyBuffer_Release(&r_buf);
        PyErr_SetString(PyExc_OverflowError, "exrabitq4_quantize_batch overflow");
        return NULL;
    }
    if ((size_t)r_buf.len < (size_t)n_rows * (size_t)dim * sizeof(float)) {
        PyBuffer_Release(&r_buf);
        PyErr_SetString(PyExc_ValueError, "r_f32 buffer too small");
        return NULL;
    }
    size_t rb = (size_t)dim / 8U;
    size_t ex_rb = (key_bits == 4) ? (rb * 3U) : 0U;
    size_t max_row_out = (rb > ex_rb) ? rb : ex_rb;
    if (max_row_out < 2U) max_row_out = 2U;
    if ((size_t)n_rows > (size_t)PY_SSIZE_T_MAX / max_row_out) {
        PyBuffer_Release(&r_buf);
        PyErr_SetString(PyExc_OverflowError, "output size overflow");
        return NULL;
    }

    PyObject *sign_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * rb));
    PyObject *ex3_obj  = (sign_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * ex_rb)) : NULL;
    PyObject *f1b_obj  = (ex3_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * 2U)) : NULL;
    PyObject *f4b_obj  = (f1b_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(key_bits == 4 ? (size_t)n_rows * 2U : 0U)) : NULL;
    PyObject *tup      = (f4b_obj != NULL) ? PyTuple_New(4) : NULL;
    if (tup == NULL) {
        Py_XDECREF(sign_obj); Py_XDECREF(ex3_obj); Py_XDECREF(f1b_obj); Py_XDECREF(f4b_obj);
        PyBuffer_Release(&r_buf);
        return NULL;
    }

    if (n_rows > 0 && dim > 0) {
        sr_exrq_quant_ctx_t ctx;
        ctx.r_bytes  = sr_buf_ptr(&r_buf);
        ctx.n_rows   = (size_t)n_rows;
        ctx.dim      = (size_t)dim;
        ctx.key_bits = key_bits;
        ctx.sign_out = (uint8_t *)PyBytes_AS_STRING(sign_obj);
        ctx.ex3_out  = (key_bits == 4) ? (uint8_t *)PyBytes_AS_STRING(ex3_obj) : NULL;
        ctx.f1b_out  = (uint8_t *)PyBytes_AS_STRING(f1b_obj);
        ctx.f4b_out  = (key_bits == 4) ? (uint8_t *)PyBytes_AS_STRING(f4b_obj) : NULL;

        Py_BEGIN_ALLOW_THREADS
        int max_t = ((size_t)n_rows >= 256U) ? SR_MAX_THREADS : 1;
        int nt = sr_pool_try_begin(max_t);
        if (nt == 1) {
            sr_task_exrq_quant(&ctx, 0, 1);
        } else {
            sr_pool_run_locked(sr_task_exrq_quant, &ctx, nt);
            sr_pool_end();
        }
        Py_END_ALLOW_THREADS
    } else if (n_rows > 0) {
        memset(PyBytes_AS_STRING(f1b_obj), 0, (size_t)n_rows * 2U);
        if (key_bits == 4) memset(PyBytes_AS_STRING(f4b_obj), 0, (size_t)n_rows * 2U);
    }

    PyTuple_SET_ITEM(tup, 0, sign_obj);
    PyTuple_SET_ITEM(tup, 1, ex3_obj);
    PyTuple_SET_ITEM(tup, 2, f1b_obj);
    PyTuple_SET_ITEM(tup, 3, f4b_obj);
    PyBuffer_Release(&r_buf);
    return tup;
}

/* (11) fastscan_pack_blocks(packed_sign_u8, n_rows, row_bytes) -> fs_blocks_u8 */
static PyObject *py_fastscan_pack_blocks(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *ps_obj = NULL;
    Py_ssize_t n_rows = 0, row_bytes = 0;
    if (!PyArg_ParseTuple(args, "Onn:fastscan_pack_blocks", &ps_obj, &n_rows, &row_bytes)) {
        return NULL;
    }
    if (n_rows < 0 || row_bytes < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows and row_bytes must be non-negative");
        return NULL;
    }
    Py_buffer ps_buf;
    if (sr_get_buffer(ps_obj, &ps_buf) < 0) return NULL;
    if (row_bytes > 0 && (size_t)n_rows > SIZE_MAX / (size_t)row_bytes) {
        PyBuffer_Release(&ps_buf);
        PyErr_SetString(PyExc_OverflowError, "fastscan_pack_blocks overflow");
        return NULL;
    }
    if ((size_t)ps_buf.len < (size_t)n_rows * (size_t)row_bytes) {
        PyBuffer_Release(&ps_buf);
        PyErr_SetString(PyExc_ValueError, "packed_sign buffer too small");
        return NULL;
    }
    if ((size_t)n_rows > SIZE_MAX - 31U || (size_t)row_bytes > (size_t)PY_SSIZE_T_MAX / 32U) {
        PyBuffer_Release(&ps_buf);
        PyErr_SetString(PyExc_OverflowError, "output buffer overflow");
        return NULL;
    }
    size_t n_blocks = ((size_t)n_rows + 31U) / 32U;
    size_t blk_bytes = (size_t)row_bytes * 32U;
    if (blk_bytes > 0 && n_blocks > (size_t)PY_SSIZE_T_MAX / blk_bytes) {
        PyBuffer_Release(&ps_buf);
        PyErr_SetString(PyExc_OverflowError, "output buffer overflow");
        return NULL;
    }
    PyObject *out_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_blocks * blk_bytes));
    if (out_obj == NULL) {
        PyBuffer_Release(&ps_buf);
        return NULL;
    }
    if (n_rows > 0 && row_bytes > 0) {
        const uint8_t *ps = sr_buf_ptr(&ps_buf);
        uint8_t *dst = (uint8_t *)PyBytes_AS_STRING(out_obj);
        Py_BEGIN_ALLOW_THREADS
        sr_fastscan_pack_range(ps, (size_t)n_rows, (size_t)row_bytes, dst);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&ps_buf);
    return out_obj;
}

/* (12) fastscan_ivf_residual_topk(...) -> (scores_f32, doc_ids_i64) */
static PyObject *py_fastscan_ivf_residual_topk(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *fs_obj = NULL, *bstarts_obj = NULL, *dstarts_obj = NULL, *dends_obj = NULL;
    PyObject *cids_obj = NULL, *cdots_obj = NULL;
    Py_ssize_t n_probe = 0;
    PyObject *ivf_ids_obj = NULL, *ivf_beta_obj = NULL, *ivf_f1b_obj = NULL;
    PyObject *cents_obj = NULL;
    Py_ssize_t nlist = 0;
    PyObject *zq_obj = NULL;
    Py_ssize_t dim = 0, k_cand = 0;
    PyObject *dsign_obj = Py_None, *dbeta_obj = Py_None, *df1b_obj = Py_None, *dids_obj = Py_None;
    Py_ssize_t n_delta = 0;
    PyObject *mask_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOOOOOnOOOOnOnn|OOOOnO:fastscan_ivf_residual_topk",
            &fs_obj, &bstarts_obj, &dstarts_obj, &dends_obj,
            &cids_obj, &cdots_obj, &n_probe,
            &ivf_ids_obj, &ivf_beta_obj, &ivf_f1b_obj,
            &cents_obj, &nlist, &zq_obj, &dim, &k_cand,
            &dsign_obj, &dbeta_obj, &df1b_obj, &dids_obj, &n_delta, &mask_obj)) {
        return NULL;
    }
    if (n_probe < 0 || nlist < 0 || dim < 0 || (dim % 8) != 0 || k_cand < 0 || n_delta < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions in fastscan_ivf_residual_topk");
        return NULL;
    }

    Py_buffer fs_buf, bs_buf, ds_buf, de_buf, ci_buf, cd_buf;
    Py_buffer ids_buf, beta_buf, f1b_buf, cents_buf, zq_buf;
    Py_buffer dsign_buf, dbeta_buf, df1b_buf, dids_buf, mask_buf;
    int has_dsign = 0, has_dbeta = 0, has_df1b = 0, has_dids = 0, has_mask = 0;
    int got_cnt = 0;

    if (sr_get_buffer(fs_obj, &fs_buf) < 0) return NULL;
    got_cnt = 1;
    if (sr_get_buffer(bstarts_obj, &bs_buf) < 0) goto err;
    got_cnt = 2;
    if (sr_get_buffer(dstarts_obj, &ds_buf) < 0) goto err;
    got_cnt = 3;
    if (sr_get_buffer(dends_obj, &de_buf) < 0) goto err;
    got_cnt = 4;
    if (sr_get_buffer(cids_obj, &ci_buf) < 0) goto err;
    got_cnt = 5;
    if (sr_get_buffer(cdots_obj, &cd_buf) < 0) goto err;
    got_cnt = 6;
    if (sr_get_buffer(ivf_ids_obj, &ids_buf) < 0) goto err;
    got_cnt = 7;
    if (sr_get_buffer(ivf_beta_obj, &beta_buf) < 0) goto err;
    got_cnt = 8;
    if (sr_get_buffer(ivf_f1b_obj, &f1b_buf) < 0) goto err;
    got_cnt = 9;
    if (sr_get_buffer(cents_obj, &cents_buf) < 0) goto err;
    got_cnt = 10;
    if (sr_get_buffer(zq_obj, &zq_buf) < 0) goto err;
    got_cnt = 11;
    if (sr_get_opt_buffer(dsign_obj, &dsign_buf, &has_dsign) < 0 ||
        sr_get_opt_buffer(dbeta_obj, &dbeta_buf, &has_dbeta) < 0 ||
        sr_get_opt_buffer(df1b_obj, &df1b_buf, &has_df1b) < 0 ||
        sr_get_opt_buffer(dids_obj, &dids_buf, &has_dids) < 0 ||
        sr_get_opt_buffer(mask_obj, &mask_buf, &has_mask) < 0) {
        goto err;
    }

    size_t rb_fs = (size_t)dim / 8U;
    size_t max_delta_stride = (rb_fs > sizeof(int32_t)) ? rb_fs : sizeof(int32_t);
    if ((size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)nlist > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (size_t)n_probe > SIZE_MAX / sizeof(int64_t) ||
        (size_t)n_delta > SIZE_MAX / max_delta_stride) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow");
        goto err;
    }
    if ((size_t)zq_buf.len < (size_t)dim * sizeof(float) ||
        (size_t)bs_buf.len < (size_t)n_probe * sizeof(int64_t) ||
        (size_t)ds_buf.len < (size_t)n_probe * sizeof(int64_t) ||
        (size_t)de_buf.len < (size_t)n_probe * sizeof(int64_t) ||
        (size_t)ci_buf.len < (size_t)n_probe * sizeof(int32_t) ||
        (size_t)cd_buf.len < (size_t)n_probe * sizeof(float) ||
        (size_t)cents_buf.len < (size_t)nlist * (size_t)dim * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "buffer too small in fastscan_ivf_residual_topk");
        goto err;
    }
    if (n_delta > 0 && (!has_dsign || !has_df1b || !has_dids ||
        (size_t)dsign_buf.len < (size_t)n_delta * ((size_t)dim / 8U) ||
        (size_t)df1b_buf.len < (size_t)n_delta * 2U ||
        (size_t)dids_buf.len < (size_t)n_delta * sizeof(int32_t))) {
        PyErr_SetString(PyExc_ValueError, "delta buffers too small");
        goto err;
    }

    if (k_cand == 0 || (n_probe == 0 && n_delta == 0) || dim == 0) {
        PyObject *so = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *io = (so != NULL) ? PyBytes_FromStringAndSize(NULL, 0) : NULL;
        PyObject *tp = (io != NULL) ? PyTuple_New(2) : NULL;
        if (tp == NULL) { Py_XDECREF(so); Py_XDECREF(io); goto err; }
        PyTuple_SET_ITEM(tp, 0, so); PyTuple_SET_ITEM(tp, 1, io);
        if (has_mask) PyBuffer_Release(&mask_buf);
        if (has_dids) PyBuffer_Release(&dids_buf);
        if (has_df1b) PyBuffer_Release(&df1b_buf);
        if (has_dbeta) PyBuffer_Release(&dbeta_buf);
        if (has_dsign) PyBuffer_Release(&dsign_buf);
        PyBuffer_Release(&zq_buf); PyBuffer_Release(&cents_buf);
        PyBuffer_Release(&f1b_buf); PyBuffer_Release(&beta_buf); PyBuffer_Release(&ids_buf);
        PyBuffer_Release(&cd_buf); PyBuffer_Release(&ci_buf); PyBuffer_Release(&de_buf);
        PyBuffer_Release(&ds_buf); PyBuffer_Release(&bs_buf); PyBuffer_Release(&fs_buf);
        return tp;
    }

    size_t max_rows = (size_t)ids_buf.len / sizeof(int32_t);
    size_t max_beta = (size_t)beta_buf.len / 2U;
    size_t max_f1b  = (size_t)f1b_buf.len / 2U;
    if (max_beta < max_rows) max_rows = max_beta;
    if (max_f1b  < max_rows) max_rows = max_f1b;
    size_t block_stride = ((size_t)dim / 4U) * 16U;
    size_t max_blks = (block_stride > 0) ? ((size_t)fs_buf.len / block_stride) : 0U;

    size_t np_alloc = (size_t)(n_probe > 0 ? n_probe : 1);
    int64_t *bstarts_cp = (int64_t *)malloc(np_alloc * sizeof(int64_t));
    int64_t *dstarts_cp = (int64_t *)malloc(np_alloc * sizeof(int64_t));
    int64_t *dends_cp   = (int64_t *)malloc(np_alloc * sizeof(int64_t));
    int32_t *cids_cp    = (int32_t *)malloc(np_alloc * sizeof(int32_t));
    float   *cdots_cp   = (float *)malloc(np_alloc * sizeof(float));
    float   *zq_cp      = (float *)malloc((size_t)dim * sizeof(float));
    if (!bstarts_cp || !dstarts_cp || !dends_cp || !cids_cp || !cdots_cp || !zq_cp) {
        free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
        PyErr_NoMemory();
        goto err;
    }

    size_t total_rows = (size_t)n_delta;
    for (Py_ssize_t p = 0; p < n_probe; ++p) {
        int64_t bs = sr_load_i64(sr_buf_ptr(&bs_buf) + (size_t)p * 8U);
        int64_t r0 = sr_load_i64(sr_buf_ptr(&ds_buf) + (size_t)p * 8U);
        int64_t r1 = sr_load_i64(sr_buf_ptr(&de_buf) + (size_t)p * 8U);
        int32_t ci = sr_load_i32(sr_buf_ptr(&ci_buf) + (size_t)p * 4U);
        float   cd = sr_load_f32(sr_buf_ptr(&cd_buf) + (size_t)p * 4U);
        if (r0 < 0 || r1 < r0 || (uint64_t)r1 > (uint64_t)max_rows) {
            free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
            PyErr_SetString(PyExc_ValueError, "cluster row range out of bounds");
            goto err;
        }
        size_t rc = (size_t)(r1 - r0);
        size_t nb = (rc + 31U) / 32U;
        if (rc > 0 && (bs < 0 || (uint64_t)bs + (uint64_t)nb > (uint64_t)max_blks)) {
            free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
            PyErr_SetString(PyExc_ValueError, "cluster block range out of bounds");
            goto err;
        }
        bstarts_cp[p] = bs;
        dstarts_cp[p] = r0;
        dends_cp[p]   = r1;
        cids_cp[p]    = ci;
        cdots_cp[p]   = isfinite(cd) ? cd : 0.0f;
        if (rc > SIZE_MAX - total_rows) {
            free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
            PyErr_SetString(PyExc_OverflowError, "total_rows overflow in fastscan_ivf_residual_topk");
            goto err;
        }
        total_rows += rc;
    }
    for (size_t j = 0; j < (size_t)dim; ++j) {
        float v = sr_load_f32(sr_buf_ptr(&zq_buf) + j * 4U);
        zq_cp[j] = isfinite(v) ? v : 0.0f;
    }

    size_t cap = ((size_t)k_cand < total_rows) ? (size_t)k_cand : total_rows;
    if (cap == 0) cap = 1;
    if (cap > (size_t)PY_SSIZE_T_MAX / sizeof(sr_score_item_t) ||
        cap > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
        PyErr_SetString(PyExc_OverflowError, "k_cand exceeds representable buffer size");
        goto err;
    }
    int max_t = (total_rows >= 4096U && cap <= 4096U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    if (n_probe > 1 && (size_t)plan_t > (size_t)n_probe) plan_t = (int)n_probe;
    if (plan_t > 1 &&
        ((size_t)plan_t > SIZE_MAX / (cap * sizeof(sr_score_item_t)) ||
         (size_t)plan_t > SIZE_MAX / ((size_t)dim * sizeof(float)))) {
        plan_t = 1;
    }
    if (plan_t < 1) plan_t = 1;

    sr_score_item_t *heaps = (sr_score_item_t *)malloc((size_t)plan_t * cap * sizeof(sr_score_item_t));
    float *sc_zq = (float *)malloc((size_t)plan_t * (size_t)dim * sizeof(float));
    uint8_t *sc_lut = (uint8_t *)malloc((size_t)plan_t * ((size_t)dim / 4U) * 16U);
    if (!heaps || !sc_zq || !sc_lut) {
        free(heaps); free(sc_zq); free(sc_lut);
        free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
        PyErr_NoMemory();
        goto err;
    }

    sr_fastscan_ivf_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.isa             = sr_detect_isa();
    ctx.fs_blocks       = sr_buf_ptr(&fs_buf);
    ctx.blk_starts      = bstarts_cp;
    ctx.doc_starts      = dstarts_cp;
    ctx.doc_ends        = dends_cp;
    ctx.cluster_ids     = cids_cp;
    ctx.cluster_dots    = cdots_cp;
    ctx.n_probe         = (size_t)n_probe;
    ctx.ivf_ids         = sr_buf_ptr(&ids_buf);
    ctx.ivf_beta_f16    = sr_buf_ptr(&beta_buf);
    ctx.ivf_f1b_f16     = sr_buf_ptr(&f1b_buf);
    ctx.centroids_f32   = sr_buf_ptr(&cents_buf);
    ctx.nlist           = (size_t)nlist;
    ctx.zq              = zq_cp;
    ctx.dim             = (size_t)dim;
    ctx.delta_sign      = has_dsign ? sr_buf_ptr(&dsign_buf) : NULL;
    ctx.delta_beta_f16  = has_dbeta ? sr_buf_ptr(&dbeta_buf) : NULL;
    ctx.delta_f1b_f16   = has_df1b ? sr_buf_ptr(&df1b_buf) : NULL;
    ctx.delta_ids       = has_dids ? sr_buf_ptr(&dids_buf) : NULL;
    ctx.n_delta         = (size_t)n_delta;
    ctx.active_mask     = has_mask ? sr_buf_ptr(&mask_buf) : NULL;
    ctx.active_mask_len = has_mask ? (size_t)mask_buf.len : 0U;
    ctx.cap             = cap;
    ctx.heaps           = heaps;
    ctx.scratch_zq_perp = sc_zq;
    ctx.scratch_lut     = sc_lut;

    size_t final_len = 0;
    Py_BEGIN_ALLOW_THREADS
    int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (nt == 1) {
        sr_task_fastscan_ivf(&ctx, 0, 1);
        final_len = ctx.heap_lens[0];
        sr_score_sort_desc(heaps, final_len);
    } else {
        sr_pool_run_locked(sr_task_fastscan_ivf, &ctx, nt);
        sr_pool_end();
        sr_merge_score_heaps(heaps, ctx.heap_lens, nt, cap, &final_len);
    }
    Py_END_ALLOW_THREADS

    PyObject *s_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(final_len * sizeof(float)));
    PyObject *i_obj = (s_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(final_len * sizeof(int64_t))) : NULL;
    PyObject *tup   = (i_obj != NULL) ? PyTuple_New(2) : NULL;
    if (tup != NULL) {
        if (final_len > 0) {
            uint8_t *sd = (uint8_t *)PyBytes_AS_STRING(s_obj);
            uint8_t *id = (uint8_t *)PyBytes_AS_STRING(i_obj);
            for (size_t k = 0; k < final_len; ++k) {
                memcpy(sd + k * sizeof(float), &heaps[k].score, sizeof(float));
                memcpy(id + k * sizeof(int64_t), &heaps[k].idx, sizeof(int64_t));
            }
        }
        PyTuple_SET_ITEM(tup, 0, s_obj);
        PyTuple_SET_ITEM(tup, 1, i_obj);
    } else {
        Py_XDECREF(s_obj); Py_XDECREF(i_obj);
    }

    free(heaps); free(sc_zq); free(sc_lut);
    free(bstarts_cp); free(dstarts_cp); free(dends_cp); free(cids_cp); free(cdots_cp); free(zq_cp);
    if (has_mask) PyBuffer_Release(&mask_buf);
    if (has_dids) PyBuffer_Release(&dids_buf);
    if (has_df1b) PyBuffer_Release(&df1b_buf);
    if (has_dbeta) PyBuffer_Release(&dbeta_buf);
    if (has_dsign) PyBuffer_Release(&dsign_buf);
    PyBuffer_Release(&zq_buf); PyBuffer_Release(&cents_buf);
    PyBuffer_Release(&f1b_buf); PyBuffer_Release(&beta_buf); PyBuffer_Release(&ids_buf);
    PyBuffer_Release(&cd_buf); PyBuffer_Release(&ci_buf); PyBuffer_Release(&de_buf);
    PyBuffer_Release(&ds_buf); PyBuffer_Release(&bs_buf); PyBuffer_Release(&fs_buf);
    return tup;

err:
    if (has_mask) PyBuffer_Release(&mask_buf);
    if (has_dids) PyBuffer_Release(&dids_buf);
    if (has_df1b) PyBuffer_Release(&df1b_buf);
    if (has_dbeta) PyBuffer_Release(&dbeta_buf);
    if (has_dsign) PyBuffer_Release(&dsign_buf);
    if (got_cnt >= 11) PyBuffer_Release(&zq_buf);
    if (got_cnt >= 10) PyBuffer_Release(&cents_buf);
    if (got_cnt >= 9)  PyBuffer_Release(&f1b_buf);
    if (got_cnt >= 8)  PyBuffer_Release(&beta_buf);
    if (got_cnt >= 7)  PyBuffer_Release(&ids_buf);
    if (got_cnt >= 6)  PyBuffer_Release(&cd_buf);
    if (got_cnt >= 5)  PyBuffer_Release(&ci_buf);
    if (got_cnt >= 4)  PyBuffer_Release(&de_buf);
    if (got_cnt >= 3)  PyBuffer_Release(&ds_buf);
    if (got_cnt >= 2)  PyBuffer_Release(&bs_buf);
    if (got_cnt >= 1)  PyBuffer_Release(&fs_buf);
    return NULL;
}

/* (13) exrabitq_score_candidates(...) -> scores_f32 */
static PyObject *py_exrabitq_score_candidates(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *ps_obj = NULL, *ex3_obj = Py_None, *beta_obj = NULL, *fres_obj = NULL;
    PyObject *dc_obj = NULL, *cents_obj = NULL, *zq_obj = NULL, *cand_obj = NULL, *erased_obj = Py_None;
    Py_ssize_t nlist = 0, n_rows = 0, dim = 0, n_cand = 0;

    if (!PyArg_ParseTuple(
            args, "OOOOOOnnnOOn|O:exrabitq_score_candidates",
            &ps_obj, &ex3_obj, &beta_obj, &fres_obj, &dc_obj, &cents_obj,
            &nlist, &n_rows, &dim, &zq_obj, &cand_obj, &n_cand, &erased_obj)) {
        return NULL;
    }
    if (nlist < 0 || n_rows < 0 || dim < 0 || (dim % 8) != 0 || n_cand < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions in exrabitq_score_candidates");
        return NULL;
    }
    Py_buffer ps_buf, ex3_buf, beta_buf, fres_buf, dc_buf, cents_buf, zq_buf, cand_buf, erased_buf;
    int has_ex3 = 0, has_erased = 0, got = 0;
    if (sr_get_buffer(ps_obj, &ps_buf) < 0) return NULL;
    got = 1;
    if (sr_get_opt_buffer(ex3_obj, &ex3_buf, &has_ex3) < 0) goto err;
    if (sr_get_buffer(beta_obj, &beta_buf) < 0) goto err;
    got = 2;
    if (sr_get_buffer(fres_obj, &fres_buf) < 0) goto err;
    got = 3;
    if (sr_get_buffer(dc_obj, &dc_buf) < 0) goto err;
    got = 4;
    if (sr_get_buffer(cents_obj, &cents_buf) < 0) goto err;
    got = 5;
    if (sr_get_buffer(zq_obj, &zq_buf) < 0) goto err;
    got = 6;
    if (sr_get_buffer(cand_obj, &cand_buf) < 0) goto err;
    got = 7;
    if (sr_get_opt_buffer(erased_obj, &erased_buf, &has_erased) < 0) goto err;

    size_t rb = (size_t)dim / 8U;
    if (rb > SIZE_MAX / 3U) {
        PyErr_SetString(PyExc_OverflowError, "dim overflow");
        goto err;
    }
    size_t max_row_in = has_ex3 ? (rb * 3U) : rb;
    if (max_row_in < 2U) max_row_in = 2U;
    if ((size_t)n_cand > (size_t)PY_SSIZE_T_MAX / sizeof(float) ||
        (size_t)n_cand > SIZE_MAX / sizeof(int64_t) ||
        (size_t)dim > SIZE_MAX / sizeof(float) ||
        (size_t)nlist > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)nlist > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (size_t)n_rows > SIZE_MAX / max_row_in) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow");
        goto err;
    }
    if ((size_t)ps_buf.len < (size_t)n_rows * rb ||
        (has_ex3 && (size_t)ex3_buf.len < (size_t)n_rows * rb * 3U) ||
        (size_t)beta_buf.len < (size_t)n_rows * 2U ||
        (size_t)fres_buf.len < (size_t)n_rows * 2U ||
        (size_t)dc_buf.len < (size_t)n_rows * 2U ||
        (size_t)cents_buf.len < (size_t)nlist * (size_t)dim * sizeof(float) ||
        (size_t)zq_buf.len < (size_t)dim * sizeof(float) ||
        (size_t)cand_buf.len < (size_t)n_cand * sizeof(int64_t) ||
        (has_erased && (size_t)erased_buf.len < (size_t)n_rows)) {
        PyErr_SetString(PyExc_ValueError, "buffer too small in exrabitq_score_candidates");
        goto err;
    }

    PyObject *out_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_cand * sizeof(float)));
    if (out_obj == NULL) goto err;
    if (n_cand == 0 || dim == 0 || n_rows == 0) {
        if (n_cand > 0) {
            uint8_t *ob = (uint8_t *)PyBytes_AS_STRING(out_obj);
            float neg_big = -1e9f;
            for (Py_ssize_t i = 0; i < n_cand; ++i) {
                memcpy(ob + (size_t)i * sizeof(float), &neg_big, sizeof(float));
            }
        }
        if (has_erased) PyBuffer_Release(&erased_buf);
        if (has_ex3) PyBuffer_Release(&ex3_buf);
        PyBuffer_Release(&cand_buf); PyBuffer_Release(&zq_buf); PyBuffer_Release(&cents_buf);
        PyBuffer_Release(&dc_buf); PyBuffer_Release(&fres_buf); PyBuffer_Release(&beta_buf);
        PyBuffer_Release(&ps_buf);
        return out_obj;
    }

    float *zq_cp = (float *)malloc((size_t)(dim > 0 ? dim : 1) * sizeof(float));
    int64_t *cand_cp = (int64_t *)malloc((size_t)n_cand * sizeof(int64_t));
    float *q_dot_c = (float *)calloc((size_t)(nlist > 0 ? nlist : 1), sizeof(float));
    float *out_f   = (float *)malloc((size_t)n_cand * sizeof(float));
    if (!zq_cp || !cand_cp || !q_dot_c || !out_f) {
        free(zq_cp); free(cand_cp); free(q_dot_c); free(out_f);
        Py_DECREF(out_obj);
        PyErr_NoMemory();
        goto err;
    }
    for (size_t j = 0; j < (size_t)dim; ++j) {
        float v = sr_load_f32(sr_buf_ptr(&zq_buf) + j * 4U);
        zq_cp[j] = isfinite(v) ? v : 0.0f;
    }
    memcpy(cand_cp, sr_buf_ptr(&cand_buf), (size_t)n_cand * sizeof(int64_t));

    int isa = sr_detect_isa();
    const uint8_t *cents_p = sr_buf_ptr(&cents_buf);
    sr_exrq_cand_ctx_t ctx;
    ctx.isa           = isa;
    ctx.key_bits      = has_ex3 ? 4 : 1;
    ctx.packed_sign   = sr_buf_ptr(&ps_buf);
    ctx.packed_ex3    = has_ex3 ? sr_buf_ptr(&ex3_buf) : NULL;
    ctx.beta_f16      = sr_buf_ptr(&beta_buf);
    ctx.f_rescale_f16 = sr_buf_ptr(&fres_buf);
    ctx.doc_clusters  = sr_buf_ptr(&dc_buf);
    ctx.centroids_f32 = cents_p;
    ctx.q_dot_c       = q_dot_c;
    ctx.nlist         = (size_t)nlist;
    ctx.n_rows        = (size_t)n_rows;
    ctx.dim           = (size_t)dim;
    ctx.zq            = zq_cp;
    ctx.cands         = cand_cp;
    ctx.n_cand        = (size_t)n_cand;
    ctx.erased_mask   = has_erased ? sr_buf_ptr(&erased_buf) : NULL;
    ctx.out_scores    = out_f;

    Py_BEGIN_ALLOW_THREADS
    if (nlist > 0 && dim > 0) {
        sr_k_dispatch_matvec(isa, cents_p, (const uint8_t *)zq_cp, 0, (size_t)nlist, (size_t)dim, (uint8_t *)q_dot_c);
        for (size_t c = 0; c < (size_t)nlist; ++c) {
            if (!isfinite(q_dot_c[c])) q_dot_c[c] = 0.0f;
        }
    }
    int max_t = ((size_t)n_cand >= 768U) ? SR_MAX_THREADS : 1;
    int nt = sr_pool_try_begin(max_t);
    if (nt == 1) {
        sr_task_exrq_cands(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_exrq_cands, &ctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    memcpy(PyBytes_AS_STRING(out_obj), out_f, (size_t)n_cand * sizeof(float));
    free(zq_cp); free(cand_cp); free(q_dot_c); free(out_f);
    if (has_erased) PyBuffer_Release(&erased_buf);
    if (has_ex3) PyBuffer_Release(&ex3_buf);
    PyBuffer_Release(&cand_buf); PyBuffer_Release(&zq_buf); PyBuffer_Release(&cents_buf);
    PyBuffer_Release(&dc_buf); PyBuffer_Release(&fres_buf); PyBuffer_Release(&beta_buf);
    PyBuffer_Release(&ps_buf);
    return out_obj;

err:
    if (has_erased) PyBuffer_Release(&erased_buf);
    if (has_ex3) PyBuffer_Release(&ex3_buf);
    if (got >= 7) PyBuffer_Release(&cand_buf);
    if (got >= 6) PyBuffer_Release(&zq_buf);
    if (got >= 5) PyBuffer_Release(&cents_buf);
    if (got >= 4) PyBuffer_Release(&dc_buf);
    if (got >= 3) PyBuffer_Release(&fres_buf);
    if (got >= 2) PyBuffer_Release(&beta_buf);
    if (got >= 1) PyBuffer_Release(&ps_buf);
    return NULL;
}

/* (14) kbm25_bmw_search(..., mask=None, build_avgdl=0.0) -> (scores_f32, doc_ids_i64, q_idfs_f32) */
static PyObject *py_kbm25_bmw_search(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *th_obj = NULL, *to_obj = NULL, *tdf_obj = NULL, *post_obj = NULL, *dl_obj = NULL;
    PyObject *qh_obj = NULL, *qw_obj = NULL, *mask_obj = Py_None;
    Py_ssize_t n_terms = 0, n_docs = 0, n_live = 0, n_q = 0, topk = 64;
    double avgdl = 1.0, build_avgdl = 0.0;

    if (!PyArg_ParseTuple(
            args, "OOOnOOnndOOnn|Od:kbm25_bmw_search",
            &th_obj, &to_obj, &tdf_obj, &n_terms,
            &post_obj, &dl_obj, &n_docs, &n_live, &avgdl,
            &qh_obj, &qw_obj, &n_q, &topk, &mask_obj, &build_avgdl)) {
        return NULL;
    }
    if (n_terms < 0 || n_docs < 0 || n_live < 0 || n_q < 0 || topk < 0) {
        PyErr_SetString(PyExc_ValueError, "negative size in kbm25_bmw_search");
        return NULL;
    }

    Py_buffer th_buf, to_buf, tdf_buf, post_buf, dl_buf, qh_buf, qw_buf, mask_buf;
    int has_mask = 0, got = 0;
    if (sr_get_buffer(th_obj, &th_buf) < 0) return NULL;
    got = 1;
    if (sr_get_buffer(to_obj, &to_buf) < 0) goto err;
    got = 2;
    if (sr_get_buffer(tdf_obj, &tdf_buf) < 0) goto err;
    got = 3;
    if (sr_get_buffer(post_obj, &post_buf) < 0) goto err;
    got = 4;
    if (sr_get_buffer(dl_obj, &dl_buf) < 0) goto err;
    got = 5;
    if (sr_get_buffer(qh_obj, &qh_buf) < 0) goto err;
    got = 6;
    if (sr_get_buffer(qw_obj, &qw_buf) < 0) goto err;
    got = 7;
    if (sr_get_opt_buffer(mask_obj, &mask_buf, &has_mask) < 0) goto err;

    if ((size_t)n_terms > (SIZE_MAX / sizeof(uint64_t)) - 1U ||
        (size_t)n_docs > SIZE_MAX / sizeof(uint16_t) ||
        (size_t)n_q > (size_t)PY_SSIZE_T_MAX / sizeof(sr_bmw_cursor_t)) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow in kbm25_bmw_search");
        goto err;
    }
    if ((size_t)th_buf.len < (size_t)n_terms * 8U ||
        (size_t)to_buf.len < ((size_t)n_terms + 1U) * 8U ||
        (size_t)tdf_buf.len < (size_t)n_terms * 4U ||
        (size_t)dl_buf.len < (size_t)n_docs * 2U ||
        (size_t)qh_buf.len < (size_t)n_q * 8U ||
        (size_t)qw_buf.len < (size_t)n_q * 4U) {
        PyErr_SetString(PyExc_ValueError, "buffer too small in kbm25_bmw_search");
        goto err;
    }

    size_t k_use = ((size_t)topk < (size_t)n_docs) ? (size_t)topk : (size_t)n_docs;
    if (k_use > (size_t)PY_SSIZE_T_MAX / sizeof(sr_score_item_t) ||
        k_use > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        PyErr_SetString(PyExc_OverflowError, "topk overflow in kbm25_bmw_search");
        goto err;
    }
    PyObject *idf_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_q * sizeof(float)));
    if (idf_obj == NULL) goto err;
    if (n_q == 0 || n_terms == 0 || n_docs == 0 || k_use == 0) {
        if (n_q > 0) {
            memset(PyBytes_AS_STRING(idf_obj), 0, (size_t)n_q * sizeof(float));
            if (n_live > 0 && n_docs > 0) {
                uint8_t *ib = (uint8_t *)PyBytes_AS_STRING(idf_obj);
                const uint8_t *th_p  = sr_buf_ptr(&th_buf);
                const uint8_t *tdf_p = sr_buf_ptr(&tdf_buf);
                const uint8_t *qh_p  = sr_buf_ptr(&qh_buf);
                const uint8_t *qw_p  = sr_buf_ptr(&qw_buf);
                for (Py_ssize_t qi = 0; qi < n_q; ++qi) {
                    float w = sr_load_f32(qw_p + (size_t)qi * sizeof(float));
                    if (w > 0.0f && isfinite(w)) {
                        size_t tidx = 0;
                        uint32_t df = 0U;
                        if (n_terms > 0 && sr_u64_bsearch(th_p, (size_t)n_terms, sr_load_u64(qh_p + (size_t)qi * 8U), &tidx)) {
                            df = sr_load_u32_once(tdf_p + tidx * sizeof(uint32_t));
                        }
                        float idf_f = (float)sr_bm25_idf_exact(df, (size_t)n_live);
                        memcpy(ib + (size_t)qi * sizeof(float), &idf_f, sizeof(float));
                    }
                }
            }
        }
        PyObject *so = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *io = (so != NULL) ? PyBytes_FromStringAndSize(NULL, 0) : NULL;
        PyObject *tp = (io != NULL) ? PyTuple_New(3) : NULL;
        if (tp == NULL) { Py_XDECREF(so); Py_XDECREF(io); Py_DECREF(idf_obj); goto err; }
        PyTuple_SET_ITEM(tp, 0, so); PyTuple_SET_ITEM(tp, 1, io); PyTuple_SET_ITEM(tp, 2, idf_obj);
        if (has_mask) PyBuffer_Release(&mask_buf);
        PyBuffer_Release(&qw_buf); PyBuffer_Release(&qh_buf); PyBuffer_Release(&dl_buf);
        PyBuffer_Release(&post_buf); PyBuffer_Release(&tdf_buf); PyBuffer_Release(&to_buf);
        PyBuffer_Release(&th_buf);
        return tp;
    }

    uint64_t *qh_cp = (uint64_t *)malloc((size_t)n_q * sizeof(uint64_t));
    float *qw_cp = (float *)malloc((size_t)n_q * sizeof(float));
    float *idf_out = (float *)malloc((size_t)n_q * sizeof(float));
    sr_score_item_t *heap = (sr_score_item_t *)malloc(k_use * sizeof(sr_score_item_t));
    sr_bmw_cursor_t *curs = (sr_bmw_cursor_t *)malloc((size_t)n_q * sizeof(sr_bmw_cursor_t));
    sr_bmw_cursor_t **ptrs = (sr_bmw_cursor_t **)malloc((size_t)n_q * sizeof(sr_bmw_cursor_t *));
    if (!qh_cp || !qw_cp || !idf_out || !heap || !curs || !ptrs) {
        free(qh_cp); free(qw_cp); free(idf_out); free(heap); free(curs); free(ptrs);
        Py_DECREF(idf_obj);
        PyErr_NoMemory();
        goto err;
    }
    memcpy(qh_cp, sr_buf_ptr(&qh_buf), (size_t)n_q * sizeof(uint64_t));
    memcpy(qw_cp, sr_buf_ptr(&qw_buf), (size_t)n_q * sizeof(float));

    const uint8_t *th_p   = sr_buf_ptr(&th_buf);
    const uint8_t *to_p   = sr_buf_ptr(&to_buf);
    const uint8_t *tdf_p  = sr_buf_ptr(&tdf_buf);
    const uint8_t *post_p = sr_buf_ptr(&post_buf);
    size_t post_len       = (size_t)post_buf.len;
    const uint8_t *dl_p   = sr_buf_ptr(&dl_buf);
    const uint8_t *m_p    = has_mask ? sr_buf_ptr(&mask_buf) : NULL;
    size_t m_len          = has_mask ? (size_t)mask_buf.len : 0U;
    double b_avgdl        = (build_avgdl > 1e-6) ? build_avgdl : avgdl;
    size_t out_len = 0;

    Py_BEGIN_ALLOW_THREADS
    out_len = sr_kbm25_bmw_core(
        th_p, to_p, tdf_p, (size_t)n_terms,
        post_p, post_len, dl_p, (size_t)n_docs, (size_t)n_live, avgdl, b_avgdl,
        qh_cp, qw_cp, (size_t)n_q, k_use, m_p, m_len,
        curs, ptrs, (size_t)n_q, idf_out, heap
    );
    Py_END_ALLOW_THREADS

    memcpy(PyBytes_AS_STRING(idf_obj), idf_out, (size_t)n_q * sizeof(float));

    PyObject *s_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(out_len * sizeof(float)));
    PyObject *i_obj = (s_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(out_len * sizeof(int64_t))) : NULL;
    PyObject *tup   = (i_obj != NULL) ? PyTuple_New(3) : NULL;
    if (tup != NULL) {
        if (out_len > 0) {
            uint8_t *sd = (uint8_t *)PyBytes_AS_STRING(s_obj);
            uint8_t *id = (uint8_t *)PyBytes_AS_STRING(i_obj);
            for (size_t k = 0; k < out_len; ++k) {
                memcpy(sd + k * sizeof(float), &heap[k].score, sizeof(float));
                memcpy(id + k * sizeof(int64_t), &heap[k].idx, sizeof(int64_t));
            }
        }
        PyTuple_SET_ITEM(tup, 0, s_obj);
        PyTuple_SET_ITEM(tup, 1, i_obj);
        PyTuple_SET_ITEM(tup, 2, idf_obj);
    } else {
        Py_XDECREF(s_obj); Py_XDECREF(i_obj); Py_DECREF(idf_obj);
    }

    free(qh_cp); free(qw_cp); free(idf_out); free(heap); free(curs); free(ptrs);
    if (has_mask) PyBuffer_Release(&mask_buf);
    PyBuffer_Release(&qw_buf); PyBuffer_Release(&qh_buf); PyBuffer_Release(&dl_buf);
    PyBuffer_Release(&post_buf); PyBuffer_Release(&tdf_buf); PyBuffer_Release(&to_buf);
    PyBuffer_Release(&th_buf);
    return tup;

err:
    if (has_mask) PyBuffer_Release(&mask_buf);
    if (got >= 7) PyBuffer_Release(&qw_buf);
    if (got >= 6) PyBuffer_Release(&qh_buf);
    if (got >= 5) PyBuffer_Release(&dl_buf);
    if (got >= 4) PyBuffer_Release(&post_buf);
    if (got >= 3) PyBuffer_Release(&tdf_buf);
    if (got >= 2) PyBuffer_Release(&to_buf);
    if (got >= 1) PyBuffer_Release(&th_buf);
    return NULL;
}

/* (15) kbm25_score_candidates(...) -> scores_f32 */
static PyObject *py_kbm25_score_candidates(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *th_obj = NULL, *to_obj = NULL, *tdf_obj = NULL, *post_obj = NULL, *dl_obj = NULL;
    PyObject *qh_obj = NULL, *qw_obj = NULL, *cand_obj = NULL;
    Py_ssize_t n_terms = 0, n_docs = 0, n_live = 0, n_q = 0, n_cand = 0;
    double avgdl = 1.0;

    if (!PyArg_ParseTuple(
            args, "OOOnOOnndOOnOn:kbm25_score_candidates",
            &th_obj, &to_obj, &tdf_obj, &n_terms,
            &post_obj, &dl_obj, &n_docs, &n_live, &avgdl,
            &qh_obj, &qw_obj, &n_q, &cand_obj, &n_cand)) {
        return NULL;
    }
    if (n_terms < 0 || n_docs < 0 || n_live < 0 || n_q < 0 || n_cand < 0) {
        PyErr_SetString(PyExc_ValueError, "negative size in kbm25_score_candidates");
        return NULL;
    }
    Py_buffer th_buf, to_buf, tdf_buf, post_buf, dl_buf, qh_buf, qw_buf, cand_buf;
    int got = 0;
    if (sr_get_buffer(th_obj, &th_buf) < 0) return NULL;
    got = 1;
    if (sr_get_buffer(to_obj, &to_buf) < 0) goto err;
    got = 2;
    if (sr_get_buffer(tdf_obj, &tdf_buf) < 0) goto err;
    got = 3;
    if (sr_get_buffer(post_obj, &post_buf) < 0) goto err;
    got = 4;
    if (sr_get_buffer(dl_obj, &dl_buf) < 0) goto err;
    got = 5;
    if (sr_get_buffer(qh_obj, &qh_buf) < 0) goto err;
    got = 6;
    if (sr_get_buffer(qw_obj, &qw_buf) < 0) goto err;
    got = 7;
    if (sr_get_buffer(cand_obj, &cand_buf) < 0) goto err;
    got = 8;

    if ((size_t)n_terms > (SIZE_MAX / sizeof(uint64_t)) - 1U ||
        (size_t)n_docs > SIZE_MAX / sizeof(uint16_t) ||
        (size_t)n_q > SIZE_MAX / sizeof(uint64_t) ||
        (size_t)n_cand > (size_t)PY_SSIZE_T_MAX / sizeof(sr_doc_pos_t)) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow in kbm25_score_candidates");
        goto err;
    }
    if ((size_t)th_buf.len < (size_t)n_terms * 8U ||
        (size_t)to_buf.len < ((size_t)n_terms + 1U) * 8U ||
        (size_t)tdf_buf.len < (size_t)n_terms * 4U ||
        (size_t)dl_buf.len < (size_t)n_docs * 2U ||
        (size_t)qh_buf.len < (size_t)n_q * 8U ||
        (size_t)qw_buf.len < (size_t)n_q * 4U ||
        (size_t)cand_buf.len < (size_t)n_cand * 8U) {
        PyErr_SetString(PyExc_ValueError, "buffer too small in kbm25_score_candidates");
        goto err;
    }

    PyObject *out_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_cand * sizeof(float)));
    if (out_obj == NULL) goto err;
    if (n_cand == 0 || n_q == 0 || n_terms == 0 || n_docs == 0) {
        if (n_cand > 0) memset(PyBytes_AS_STRING(out_obj), 0, (size_t)n_cand * sizeof(float));
        PyBuffer_Release(&cand_buf); PyBuffer_Release(&qw_buf); PyBuffer_Release(&qh_buf);
        PyBuffer_Release(&dl_buf); PyBuffer_Release(&post_buf); PyBuffer_Release(&tdf_buf);
        PyBuffer_Release(&to_buf); PyBuffer_Release(&th_buf);
        return out_obj;
    }

    uint64_t *qh_cp = (uint64_t *)malloc((size_t)n_q * sizeof(uint64_t));
    float *qw_cp = (float *)malloc((size_t)n_q * sizeof(float));
    int64_t *cand_cp = (int64_t *)malloc((size_t)n_cand * sizeof(int64_t));
    sr_doc_pos_t *dp_buf = (sr_doc_pos_t *)malloc((size_t)n_cand * sizeof(sr_doc_pos_t));
    float *out_f = (float *)malloc((size_t)n_cand * sizeof(float));
    if (!qh_cp || !qw_cp || !cand_cp || !dp_buf || !out_f) {
        free(qh_cp); free(qw_cp); free(cand_cp); free(dp_buf); free(out_f); Py_DECREF(out_obj);
        PyErr_NoMemory();
        goto err;
    }
    memcpy(qh_cp, sr_buf_ptr(&qh_buf), (size_t)n_q * sizeof(uint64_t));
    memcpy(qw_cp, sr_buf_ptr(&qw_buf), (size_t)n_q * sizeof(float));
    memcpy(cand_cp, sr_buf_ptr(&cand_buf), (size_t)n_cand * sizeof(int64_t));

    const uint8_t *th_p   = sr_buf_ptr(&th_buf);
    const uint8_t *to_p   = sr_buf_ptr(&to_buf);
    const uint8_t *tdf_p  = sr_buf_ptr(&tdf_buf);
    const uint8_t *post_p = sr_buf_ptr(&post_buf);
    size_t post_len       = (size_t)post_buf.len;
    const uint8_t *dl_p   = sr_buf_ptr(&dl_buf);

    Py_BEGIN_ALLOW_THREADS
    sr_kbm25_score_cands_core(
        th_p, to_p, tdf_p, (size_t)n_terms,
        post_p, post_len, dl_p, (size_t)n_docs, (size_t)n_live, avgdl,
        qh_cp, qw_cp, (size_t)n_q, cand_cp, (size_t)n_cand, 0, dp_buf, out_f
    );
    Py_END_ALLOW_THREADS

    memcpy(PyBytes_AS_STRING(out_obj), out_f, (size_t)n_cand * sizeof(float));
    free(qh_cp); free(qw_cp); free(cand_cp); free(dp_buf); free(out_f);
    PyBuffer_Release(&cand_buf); PyBuffer_Release(&qw_buf); PyBuffer_Release(&qh_buf);
    PyBuffer_Release(&dl_buf); PyBuffer_Release(&post_buf); PyBuffer_Release(&tdf_buf);
    PyBuffer_Release(&to_buf); PyBuffer_Release(&th_buf);
    return out_obj;

err:
    if (got >= 8) PyBuffer_Release(&cand_buf);
    if (got >= 7) PyBuffer_Release(&qw_buf);
    if (got >= 6) PyBuffer_Release(&qh_buf);
    if (got >= 5) PyBuffer_Release(&dl_buf);
    if (got >= 4) PyBuffer_Release(&post_buf);
    if (got >= 3) PyBuffer_Release(&tdf_buf);
    if (got >= 2) PyBuffer_Release(&to_buf);
    if (got >= 1) PyBuffer_Release(&th_buf);
    return NULL;
}

/* Zero-allocation in-place ascending int64 heapsort (safe to call while holding g_owner_mu). */
static void sr_i64_sift_down(int64_t *a, size_t n, size_t i) {
    int64_t v = a[i];
    for (;;) {
        size_t l = (i << 1) + 1U;
        if (l >= n) break;
        size_t r = l + 1U;
        size_t best = (r < n && a[r] > a[l]) ? r : l;
        if (a[best] <= v) break;
        a[i] = a[best];
        i = best;
    }
    a[i] = v;
}

static void sr_sort_i64_asc(int64_t *a, size_t n) {
    if (n <= 1U) return;
    for (size_t i = n >> 1; i > 0U; ) {
        --i;
        sr_i64_sift_down(a, n, i);
    }
    for (size_t end = n; end > 1U; ) {
        --end;
        int64_t tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sr_i64_sift_down(a, end, 0U);
    }
}

/* (16) dual_plane_search_cpu(...) -> (union_ids_i64, sem_scores_f32, bm25_scores_f32, q_idfs_f32)
 *      Fused 1-wakeup C99 engine: Phase 1 (Q@q + C@q || BMW) -> Phase 2 (FastScan) -> Phase 3 (ExRaBitQ || BM25)
 */
static PyObject *py_dual_plane_search_cpu(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *qraw_obj = NULL, *Q_obj = NULL, *craw_obj = NULL, *crot_obj = NULL;
    Py_ssize_t nlist = 0, nprobe = 0, dim = 0;
    PyObject *fs_obj = NULL, *c_bstarts_obj = NULL, *c_dstarts_obj = NULL, *c_dends_obj = NULL;
    PyObject *ivf_ids_obj = NULL, *ivf_beta_obj = NULL, *ivf_f1b_obj = NULL;
    PyObject *psign_obj = NULL, *pex3_obj = Py_None, *dbeta_obj = NULL, *dfres_obj = NULL, *dclus_obj = NULL;
    Py_ssize_t n_docs = 0;
    PyObject *dlsign_obj = Py_None, *dlf1b_obj = Py_None, *dlids_obj = Py_None;
    Py_ssize_t n_delta = 0;
    PyObject *th_obj = Py_None, *to_obj = Py_None, *tdf_obj = Py_None;
    Py_ssize_t n_terms = 0;
    PyObject *post_obj = Py_None, *dlu16_obj = Py_None;
    Py_ssize_t n_live = 0;
    double avgdl = 1.0, build_avgdl = 1.0;
    PyObject *qh_obj = Py_None, *qw_obj = Py_None;
    Py_ssize_t n_q = 0, k_vec = 0, k_lex = 0;
    PyObject *amask_obj = Py_None, *emask_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOOOnnnOOOOOOOOOOOOnOOOnOOOnOOnddOOnnn|OO:dual_plane_search_cpu",
            &qraw_obj, &Q_obj, &craw_obj, &crot_obj, &nlist, &nprobe, &dim,
            &fs_obj, &c_bstarts_obj, &c_dstarts_obj, &c_dends_obj,
            &ivf_ids_obj, &ivf_beta_obj, &ivf_f1b_obj,
            &psign_obj, &pex3_obj, &dbeta_obj, &dfres_obj, &dclus_obj, &n_docs,
            &dlsign_obj, &dlf1b_obj, &dlids_obj, &n_delta,
            &th_obj, &to_obj, &tdf_obj, &n_terms, &post_obj, &dlu16_obj,
            &n_live, &avgdl, &build_avgdl, &qh_obj, &qw_obj, &n_q,
            &k_vec, &k_lex, &amask_obj, &emask_obj)) {
        return NULL;
    }
    if (nlist < 0 || nprobe < 0 || dim < 0 || (dim % 8) != 0 ||
        n_docs < 0 || n_delta < 0 || n_terms < 0 || n_live < 0 ||
        n_q < 0 || k_vec < 0 || k_lex < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions in dual_plane_search_cpu");
        return NULL;
    }

    Py_buffer qraw_b, Q_b, craw_b, crot_b, fs_b, cbs_b, cds_b, cde_b;
    Py_buffer iids_b, ibeta_b, if1b_b, psign_b, pex3_b, dbeta_b, dfres_b, dclus_b;
    Py_buffer dlsign_b, dlf1b_b, dlids_b;
    Py_buffer th_b, to_b, tdf_b, post_b, dlu16_b, qh_b, qw_b, amask_b, emask_b;
    int h_pex3 = 0, h_dls = 0, h_dlf = 0, h_dli = 0;
    int h_th = 0, h_to = 0, h_tdf = 0, h_post = 0, h_dl = 0, h_qh = 0, h_qw = 0;
    int h_am = 0, h_em = 0;
    int got = 0;

    if (sr_get_buffer(qraw_obj, &qraw_b) < 0) return NULL;
    got = 1;
    if (sr_get_buffer(Q_obj, &Q_b) < 0) goto err;
    got = 2;
    if (sr_get_buffer(craw_obj, &craw_b) < 0) goto err;
    got = 3;
    if (sr_get_buffer(crot_obj, &crot_b) < 0) goto err;
    got = 4;
    if (sr_get_buffer(fs_obj, &fs_b) < 0) goto err;
    got = 5;
    if (sr_get_buffer(c_bstarts_obj, &cbs_b) < 0) goto err;
    got = 6;
    if (sr_get_buffer(c_dstarts_obj, &cds_b) < 0) goto err;
    got = 7;
    if (sr_get_buffer(c_dends_obj, &cde_b) < 0) goto err;
    got = 8;
    if (sr_get_buffer(ivf_ids_obj, &iids_b) < 0) goto err;
    got = 9;
    if (sr_get_buffer(ivf_beta_obj, &ibeta_b) < 0) goto err;
    got = 10;
    if (sr_get_buffer(ivf_f1b_obj, &if1b_b) < 0) goto err;
    got = 11;
    if (sr_get_buffer(psign_obj, &psign_b) < 0) goto err;
    got = 12;
    if (sr_get_buffer(dbeta_obj, &dbeta_b) < 0) goto err;
    got = 13;
    if (sr_get_buffer(dfres_obj, &dfres_b) < 0) goto err;
    got = 14;
    if (sr_get_buffer(dclus_obj, &dclus_b) < 0) goto err;
    got = 15;

    if (sr_get_opt_buffer(pex3_obj, &pex3_b, &h_pex3) < 0 ||
        sr_get_opt_buffer(dlsign_obj, &dlsign_b, &h_dls) < 0 ||
        sr_get_opt_buffer(dlf1b_obj, &dlf1b_b, &h_dlf) < 0 ||
        sr_get_opt_buffer(dlids_obj, &dlids_b, &h_dli) < 0 ||
        sr_get_opt_buffer(th_obj, &th_b, &h_th) < 0 ||
        sr_get_opt_buffer(to_obj, &to_b, &h_to) < 0 ||
        sr_get_opt_buffer(tdf_obj, &tdf_b, &h_tdf) < 0 ||
        sr_get_opt_buffer(post_obj, &post_b, &h_post) < 0 ||
        sr_get_opt_buffer(dlu16_obj, &dlu16_b, &h_dl) < 0 ||
        sr_get_opt_buffer(qh_obj, &qh_b, &h_qh) < 0 ||
        sr_get_opt_buffer(qw_obj, &qw_b, &h_qw) < 0 ||
        sr_get_opt_buffer(amask_obj, &amask_b, &h_am) < 0 ||
        sr_get_opt_buffer(emask_obj, &emask_b, &h_em) < 0) {
        goto err;
    }

    size_t rb = (size_t)dim / 8U;
    if (rb > SIZE_MAX / 3U) {
        PyErr_SetString(PyExc_OverflowError, "dim overflow in dual_plane_search_cpu");
        goto err;
    }
    size_t max_doc_stride = h_pex3 ? (rb * 3U) : rb;
    if (max_doc_stride < 2U) max_doc_stride = 2U;
    size_t max_delta_stride = (rb > 4U) ? rb : 4U;
    if ((size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)dim > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (uint64_t)nlist > (uint64_t)INT32_MAX ||
        (size_t)nlist > SIZE_MAX / sizeof(int64_t) ||
        (dim > 0 && (size_t)nlist > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (size_t)n_docs > SIZE_MAX / max_doc_stride ||
        (size_t)n_delta > SIZE_MAX / max_delta_stride ||
        (size_t)n_terms > (SIZE_MAX / sizeof(uint64_t)) - 1U ||
        (size_t)n_q > (size_t)PY_SSIZE_T_MAX / sizeof(sr_bmw_cursor_t)) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow in dual_plane_search_cpu");
        goto err;
    }
    if ((size_t)qraw_b.len < (size_t)dim * 4U ||
        (size_t)Q_b.len < (size_t)dim * (size_t)dim * 4U ||
        (size_t)craw_b.len < (size_t)nlist * (size_t)dim * 4U ||
        (size_t)crot_b.len < (size_t)nlist * (size_t)dim * 4U ||
        (size_t)cbs_b.len < (size_t)nlist * 8U ||
        (size_t)cds_b.len < (size_t)nlist * 8U ||
        (size_t)cde_b.len < (size_t)nlist * 8U ||
        (size_t)psign_b.len < (size_t)n_docs * rb ||
        (h_pex3 && (size_t)pex3_b.len < (size_t)n_docs * rb * 3U) ||
        (size_t)dbeta_b.len < (size_t)n_docs * 2U ||
        (size_t)dfres_b.len < (size_t)n_docs * 2U ||
        (size_t)dclus_b.len < (size_t)n_docs * 2U ||
        (h_em && (size_t)emask_b.len < (size_t)n_docs)) {
        PyErr_SetString(PyExc_ValueError, "dense buffer too small in dual_plane_search_cpu");
        goto err;
    }
    if (n_delta > 0 && (!h_dls || !h_dlf || !h_dli ||
        (size_t)dlsign_b.len < (size_t)n_delta * rb ||
        (size_t)dlf1b_b.len < (size_t)n_delta * 2U ||
        (size_t)dlids_b.len < (size_t)n_delta * 4U)) {
        PyErr_SetString(PyExc_ValueError, "delta buffers too small in dual_plane_search_cpu");
        goto err;
    }

    int has_bm25_q = (n_q > 0 && n_docs > 0 && h_th && h_to && h_tdf && h_post && h_dl && h_qh && h_qw);
    int use_bm25   = (has_bm25_q && n_terms > 0);
    if (has_bm25_q) {
        if ((size_t)th_b.len < (size_t)n_terms * 8U ||
            (size_t)to_b.len < ((size_t)n_terms + 1U) * 8U ||
            (size_t)tdf_b.len < (size_t)n_terms * 4U ||
            (size_t)dlu16_b.len < (size_t)n_docs * 2U ||
            (size_t)qh_b.len < (size_t)n_q * 8U ||
            (size_t)qw_b.len < (size_t)n_q * 4U) {
            PyErr_SetString(PyExc_ValueError, "BM25 buffers too small in dual_plane_search_cpu");
            goto err;
        }
    }

    PyObject *tp = NULL;
    PyObject *idf_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_q * sizeof(float)));
    if (idf_obj == NULL) goto err;
    if (n_q > 0) memset(PyBytes_AS_STRING(idf_obj), 0, (size_t)n_q * sizeof(float));

    if (has_bm25_q && n_live > 0 && (!use_bm25 || dim == 0 || (k_vec == 0 && k_lex == 0))) {
        uint8_t *ib = (uint8_t *)PyBytes_AS_STRING(idf_obj);
        const uint8_t *th_p  = sr_buf_ptr(&th_b);
        const uint8_t *tdf_p = sr_buf_ptr(&tdf_b);
        const uint8_t *qh_p  = sr_buf_ptr(&qh_b);
        const uint8_t *qw_p  = sr_buf_ptr(&qw_b);
        for (Py_ssize_t qi = 0; qi < n_q; ++qi) {
            float w = sr_load_f32(qw_p + (size_t)qi * sizeof(float));
            if (w > 0.0f && isfinite(w)) {
                size_t tidx = 0;
                uint32_t df = 0U;
                if (n_terms > 0 && sr_u64_bsearch(th_p, (size_t)n_terms, sr_load_u64(qh_p + (size_t)qi * 8U), &tidx)) {
                    df = sr_load_u32_once(tdf_p + tidx * sizeof(uint32_t));
                }
                float idf_f = (float)sr_bm25_idf_exact(df, (size_t)n_live);
                memcpy(ib + (size_t)qi * sizeof(float), &idf_f, sizeof(float));
            }
        }
    }

    if (n_docs == 0 || dim == 0 || (k_vec == 0 && k_lex == 0)) {
        PyObject *o0 = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *o1 = (o0 != NULL) ? PyBytes_FromStringAndSize(NULL, 0) : NULL;
        PyObject *o2 = (o1 != NULL) ? PyBytes_FromStringAndSize(NULL, 0) : NULL;
        tp = (o2 != NULL) ? PyTuple_New(4) : NULL;
        if (tp == NULL) { Py_XDECREF(o0); Py_XDECREF(o1); Py_XDECREF(o2); Py_DECREF(idf_obj); goto err; }
        PyTuple_SET_ITEM(tp, 0, o0); PyTuple_SET_ITEM(tp, 1, o1);
        PyTuple_SET_ITEM(tp, 2, o2); PyTuple_SET_ITEM(tp, 3, idf_obj);
        goto cleanup_ok;
    }

    /* Validate & snapshot CSR cluster tables under GIL (zero TOCTOU) */
    size_t max_ivf_rows = (size_t)iids_b.len / 4U;
    if ((size_t)ibeta_b.len / 2U < max_ivf_rows) max_ivf_rows = (size_t)ibeta_b.len / 2U;
    if ((size_t)if1b_b.len / 2U  < max_ivf_rows) max_ivf_rows = (size_t)if1b_b.len / 2U;
    size_t blk_stride = ((size_t)dim / 4U) * 16U;
    size_t max_blks = (blk_stride > 0) ? ((size_t)fs_b.len / blk_stride) : 0U;

    size_t nl_alloc = (size_t)(nlist > 0 ? nlist : 1);
    size_t np_use   = ((size_t)nprobe < (size_t)nlist) ? (size_t)nprobe : (size_t)nlist;
    size_t np_alloc = (np_use > 0) ? np_use : 1U;
    size_t vec_cap  = ((size_t)k_vec < (size_t)n_docs) ? (size_t)k_vec : (size_t)n_docs;
    size_t lex_cap  = (use_bm25 && k_lex > 0) ? (((size_t)k_lex < (size_t)n_docs) ? (size_t)k_lex : (size_t)n_docs) : 0U;
    if (vec_cap > (size_t)PY_SSIZE_T_MAX / sizeof(sr_score_item_t) ||
        lex_cap > (size_t)PY_SSIZE_T_MAX / sizeof(sr_score_item_t) ||
        lex_cap > SIZE_MAX - vec_cap) {
        Py_DECREF(idf_obj);
        PyErr_SetString(PyExc_OverflowError, "candidate cap overflow in dual_plane_search_cpu");
        goto err;
    }
    size_t max_u    = vec_cap + lex_cap;
    if (max_u == 0) max_u = 1U;
    if (max_u > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        Py_DECREF(idf_obj);
        PyErr_SetString(PyExc_OverflowError, "union size overflow in dual_plane_search_cpu");
        goto err;
    }

    int plan_t = sr_pool_plan_threads(SR_MAX_THREADS);
    size_t vc_alloc = (vec_cap > 0) ? vec_cap : 1U;
    if (plan_t > 1 &&
        ((size_t)plan_t > SIZE_MAX / (vc_alloc * sizeof(sr_score_item_t)) ||
         (size_t)plan_t > SIZE_MAX / ((size_t)dim * sizeof(float)))) {
        plan_t = 1;
    }
    if (plan_t < 1) plan_t = 1;

    float   *qraw_cp    = (float *)malloc((size_t)dim * sizeof(float));
    float   *zq_buf     = (float *)malloc((size_t)dim * sizeof(float));
    float   *q_dot_c    = (float *)malloc(nl_alloc * sizeof(float));
    int64_t *all_bs     = (int64_t *)malloc(nl_alloc * sizeof(int64_t));
    int64_t *all_ds     = (int64_t *)malloc(nl_alloc * sizeof(int64_t));
    int64_t *all_de     = (int64_t *)malloc(nl_alloc * sizeof(int64_t));
    uint8_t *dead_c     = (uint8_t *)calloc(nl_alloc, sizeof(uint8_t));
    sr_score_item_t *probe_heap = (sr_score_item_t *)malloc(np_alloc * sizeof(sr_score_item_t));
    int64_t *p_bs       = (int64_t *)malloc(np_alloc * sizeof(int64_t));
    int64_t *p_ds       = (int64_t *)malloc(np_alloc * sizeof(int64_t));
    int64_t *p_de       = (int64_t *)malloc(np_alloc * sizeof(int64_t));
    int32_t *p_cids     = (int32_t *)malloc(np_alloc * sizeof(int32_t));
    float   *p_cdots    = (float *)malloc(np_alloc * sizeof(float));
    sr_score_item_t *fs_heaps = (sr_score_item_t *)malloc((size_t)plan_t * vc_alloc * sizeof(sr_score_item_t));
    float   *sc_zq      = (float *)malloc((size_t)plan_t * (size_t)dim * sizeof(float));
    uint8_t *sc_lut     = (uint8_t *)malloc((size_t)plan_t * ((size_t)dim / 4U) * 16U);
    uint64_t *qh_cp     = (use_bm25) ? (uint64_t *)malloc((size_t)n_q * sizeof(uint64_t)) : NULL;
    float    *qw_cp     = (use_bm25) ? (float *)malloc((size_t)n_q * sizeof(float)) : NULL;
    float    *idf_out   = (use_bm25) ? (float *)malloc((size_t)n_q * sizeof(float)) : NULL;
    sr_bmw_cursor_t  *bmw_curs = (use_bm25) ? (sr_bmw_cursor_t *)malloc((size_t)n_q * sizeof(sr_bmw_cursor_t)) : NULL;
    sr_bmw_cursor_t **bmw_ptrs = (use_bm25) ? (sr_bmw_cursor_t **)malloc((size_t)n_q * sizeof(sr_bmw_cursor_t *)) : NULL;
    sr_score_item_t  *lex_heap = (lex_cap > 0) ? (sr_score_item_t *)malloc(lex_cap * sizeof(sr_score_item_t)) : NULL;
    int64_t *union_ids  = (int64_t *)malloc(max_u * sizeof(int64_t));
    float   *union_sem  = (float *)malloc(max_u * sizeof(float));
    float   *union_bm25 = (float *)malloc(max_u * sizeof(float));

    int alloc_bad = (!qraw_cp || !zq_buf || !q_dot_c || !all_bs || !all_ds || !all_de || !dead_c ||
                     !probe_heap || !p_bs || !p_ds || !p_de || !p_cids || !p_cdots ||
                     !fs_heaps || !sc_zq || !sc_lut || !union_ids || !union_sem || !union_bm25 ||
                     (use_bm25 && (!qh_cp || !qw_cp || !idf_out || !bmw_curs || !bmw_ptrs)) ||
                     (lex_cap > 0 && !lex_heap));
    if (alloc_bad) {
        free(qraw_cp); free(zq_buf); free(q_dot_c); free(all_bs); free(all_ds); free(all_de); free(dead_c);
        free(probe_heap); free(p_bs); free(p_ds); free(p_de); free(p_cids); free(p_cdots);
        free(fs_heaps); free(sc_zq); free(sc_lut); free(qh_cp); free(qw_cp); free(idf_out);
        free(bmw_curs); free(bmw_ptrs); free(lex_heap);
        free(union_ids); free(union_sem); free(union_bm25);
        Py_DECREF(idf_obj);
        PyErr_NoMemory();
        goto err;
    }

    for (size_t j = 0; j < (size_t)dim; ++j) {
        float v = sr_load_f32(sr_buf_ptr(&qraw_b) + j * 4U);
        qraw_cp[j] = isfinite(v) ? v : 0.0f;
    }
    for (Py_ssize_t c = 0; c < nlist; ++c) {
        int64_t bs = sr_load_i64(sr_buf_ptr(&cbs_b) + (size_t)c * 8U);
        int64_t r0 = sr_load_i64(sr_buf_ptr(&cds_b) + (size_t)c * 8U);
        int64_t r1 = sr_load_i64(sr_buf_ptr(&cde_b) + (size_t)c * 8U);
        if (r0 < 0 || r1 < r0 || (uint64_t)r1 > (uint64_t)max_ivf_rows) {
            free(qraw_cp); free(zq_buf); free(q_dot_c); free(all_bs); free(all_ds); free(all_de); free(dead_c);
            free(probe_heap); free(p_bs); free(p_ds); free(p_de); free(p_cids); free(p_cdots);
            free(fs_heaps); free(sc_zq); free(sc_lut); free(qh_cp); free(qw_cp); free(idf_out);
            free(bmw_curs); free(bmw_ptrs); free(lex_heap);
            free(union_ids); free(union_sem); free(union_bm25);
            Py_DECREF(idf_obj);
            PyErr_SetString(PyExc_ValueError, "cluster row range out of bounds");
            goto err;
        }
        size_t rc = (size_t)(r1 - r0);
        size_t nb = (rc + 31U) / 32U;
        if (rc > 0 && (bs < 0 || (uint64_t)bs + (uint64_t)nb > (uint64_t)max_blks)) {
            free(qraw_cp); free(zq_buf); free(q_dot_c); free(all_bs); free(all_ds); free(all_de); free(dead_c);
            free(probe_heap); free(p_bs); free(p_ds); free(p_de); free(p_cids); free(p_cdots);
            free(fs_heaps); free(sc_zq); free(sc_lut); free(qh_cp); free(qw_cp); free(idf_out);
            free(bmw_curs); free(bmw_ptrs); free(lex_heap);
            free(union_ids); free(union_sem); free(union_bm25);
            Py_DECREF(idf_obj);
            PyErr_SetString(PyExc_ValueError, "cluster block range out of bounds");
            goto err;
        }
        all_bs[c] = bs;
        all_ds[c] = r0;
        all_de[c] = r1;
        /* Detect zeroed or non-finite centroids (raw OR rotated) so dead/poisoned clusters never steal nprobe slots */
        const uint8_t *cp_raw = sr_buf_ptr(&craw_b) + (size_t)c * (size_t)dim * sizeof(float);
        const uint8_t *cp_rot = sr_buf_ptr(&crot_b) + (size_t)c * (size_t)dim * sizeof(float);
        double cn2 = 0.0;
        int c_bad = 0;
        for (size_t j = 0; j < (size_t)dim; ++j) {
            float cv = sr_load_f32(cp_raw + j * sizeof(float));
            float rv = sr_load_f32(cp_rot + j * sizeof(float));
            if (!isfinite(cv) || !isfinite(rv)) {
                c_bad = 1;
                break;
            }
            cn2 += (double)cv * (double)cv;
        }
        if (c_bad || !(cn2 > 1e-12)) dead_c[c] = 1U;
    }
    if (use_bm25) {
        memcpy(qh_cp, sr_buf_ptr(&qh_b), (size_t)n_q * sizeof(uint64_t));
        memcpy(qw_cp, sr_buf_ptr(&qw_b), (size_t)n_q * sizeof(float));
        memset(idf_out, 0, (size_t)n_q * sizeof(float));
    }

    int isa = sr_detect_isa();
    double b_avgdl = (build_avgdl > 1e-6) ? build_avgdl : avgdl;
    size_t n_union = 0;

    Py_BEGIN_ALLOW_THREADS
    /* Acquire thread pool ONCE across Phases 1, 2, 3 (spin-hot reuse, ZERO malloc under lock!) */
    int want_t = (plan_t > 1 && ((size_t)n_docs >= 4096U || (use_bm25 && (size_t)n_docs >= 1024U))) ? plan_t : 1;
    int nt = (want_t > 1) ? sr_pool_try_begin(want_t) : 1;

    /* ---- PHASE 1: Concurrent (Q @ q_raw + centroids_raw @ q_raw) || KeyedBM25-BMW ---- */
    sr_dp_phase1_ctx_t p1;
    memset(&p1, 0, sizeof(p1));
    p1.isa                 = isa;
    p1.q_raw_bytes         = (const uint8_t *)qraw_cp;
    p1.Q_bytes             = sr_buf_ptr(&Q_b);
    p1.centroids_raw_bytes = sr_buf_ptr(&craw_b);
    p1.dim                 = (size_t)dim;
    p1.nlist               = (size_t)nlist;
    p1.zq_bytes            = (uint8_t *)zq_buf;
    p1.q_dot_c_bytes       = (uint8_t *)q_dot_c;
    p1.run_bm25            = (use_bm25 && lex_cap > 0) ? 1 : 0;
    p1.term_hashes         = use_bm25 ? sr_buf_ptr(&th_b) : NULL;
    p1.term_offsets        = use_bm25 ? sr_buf_ptr(&to_b) : NULL;
    p1.term_df             = use_bm25 ? sr_buf_ptr(&tdf_b) : NULL;
    p1.n_terms             = (size_t)n_terms;
    p1.postings            = use_bm25 ? sr_buf_ptr(&post_b) : NULL;
    p1.postings_len        = use_bm25 ? (size_t)post_b.len : 0U;
    p1.dl_u16              = use_bm25 ? sr_buf_ptr(&dlu16_b) : NULL;
    p1.n_docs              = (size_t)n_docs;
    p1.n_live              = (size_t)n_live;
    p1.avgdl               = avgdl;
    p1.build_avgdl         = b_avgdl;
    p1.q_hashes            = qh_cp;
    p1.q_weights           = qw_cp;
    p1.n_q                 = (size_t)n_q;
    p1.lex_cap             = lex_cap;
    p1.active_mask         = h_am ? sr_buf_ptr(&amask_b) : NULL;
    p1.active_mask_len     = h_am ? (size_t)amask_b.len : 0U;
    p1.bmw_curs            = bmw_curs;
    p1.bmw_ptrs            = bmw_ptrs;
    p1.bmw_max_curs        = (size_t)n_q;
    p1.q_idfs_out          = idf_out;
    p1.lex_heap            = lex_heap;

    if (nt == 1) {
        sr_task_dp_phase1(&p1, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_dp_phase1, &p1, nt);
    }
    if (use_bm25 && lex_cap == 0U) {
        sr_kbm25_compute_q_idfs(
            sr_buf_ptr(&th_b), sr_buf_ptr(&tdf_b), (size_t)n_terms, (size_t)n_live,
            qh_cp, qw_cp, (size_t)n_q, idf_out
        );
    }

    for (size_t j = 0; j < (size_t)dim; ++j) {
        if (!isfinite(zq_buf[j])) zq_buf[j] = 0.0f;
    }
    for (size_t c = 0; c < (size_t)nlist; ++c) {
        if (!isfinite(q_dot_c[c])) q_dot_c[c] = 0.0f;
    }

    /* ---- PHASE 2: Select top-nprobe clusters + Spin-hot FastScan IVF Residual ---- */
    size_t vec_len = 0;
    if (vec_cap > 0 && (np_use > 0 || n_delta > 0)) {
        size_t ph_len = 0;
        if (np_use > 0) {
            for (size_t c = 0; c < (size_t)nlist; ++c) {
                if (all_de[c] <= all_ds[c] || dead_c[c] != 0U) continue;
                sr_score_push(probe_heap, &ph_len, np_use, q_dot_c[c], (int64_t)c);
            }
            sr_score_sort_desc(probe_heap, ph_len);
        }
        size_t total_probe_rows = (size_t)n_delta;
        for (size_t p = 0; p < ph_len; ++p) {
            size_t cidx = (size_t)probe_heap[p].idx;
            p_cids[p]   = (int32_t)cidx;
            p_cdots[p]  = probe_heap[p].score;
            p_bs[p]     = all_bs[cidx];
            p_ds[p]     = all_ds[cidx];
            p_de[p]     = all_de[cidx];
            size_t rc = (size_t)(all_de[cidx] - all_ds[cidx]);
            total_probe_rows = (rc > SIZE_MAX - total_probe_rows) ? SIZE_MAX : (total_probe_rows + rc);
        }

        sr_fastscan_ivf_ctx_t fs_ctx;
        memset(&fs_ctx, 0, sizeof(fs_ctx));
        fs_ctx.isa             = isa;
        fs_ctx.fs_blocks       = sr_buf_ptr(&fs_b);
        fs_ctx.blk_starts      = p_bs;
        fs_ctx.doc_starts      = p_ds;
        fs_ctx.doc_ends        = p_de;
        fs_ctx.cluster_ids     = p_cids;
        fs_ctx.cluster_dots    = p_cdots;
        fs_ctx.n_probe         = ph_len;
        fs_ctx.ivf_ids         = sr_buf_ptr(&iids_b);
        fs_ctx.ivf_beta_f16    = sr_buf_ptr(&ibeta_b);
        fs_ctx.ivf_f1b_f16     = sr_buf_ptr(&if1b_b);
        fs_ctx.centroids_f32   = sr_buf_ptr(&crot_b);
        fs_ctx.nlist           = (size_t)nlist;
        fs_ctx.zq              = zq_buf;
        fs_ctx.dim             = (size_t)dim;
        fs_ctx.delta_sign      = h_dls ? sr_buf_ptr(&dlsign_b) : NULL;
        fs_ctx.delta_f1b_f16   = h_dlf ? sr_buf_ptr(&dlf1b_b) : NULL;
        fs_ctx.delta_ids       = h_dli ? sr_buf_ptr(&dlids_b) : NULL;
        fs_ctx.n_delta         = (size_t)n_delta;
        fs_ctx.active_mask     = h_am ? sr_buf_ptr(&amask_b) : NULL;
        fs_ctx.active_mask_len = h_am ? (size_t)amask_b.len : 0U;
        fs_ctx.cap             = vec_cap;
        fs_ctx.heaps           = fs_heaps;
        fs_ctx.scratch_zq_perp = sc_zq;
        fs_ctx.scratch_lut     = sc_lut;

        if (nt > 1 && total_probe_rows >= 4096U) {
            int fs_nt = nt;
            if (ph_len > 1U && (size_t)fs_nt > ph_len) fs_nt = (int)ph_len;
            if (fs_nt < 1) fs_nt = 1;
            sr_pool_run_locked(sr_task_fastscan_ivf, &fs_ctx, fs_nt);
            sr_merge_score_heaps(fs_heaps, fs_ctx.heap_lens, fs_nt, vec_cap, &vec_len);
        } else {
            sr_task_fastscan_ivf(&fs_ctx, 0, 1);
            vec_len = fs_ctx.heap_lens[0];
            sr_score_sort_desc(fs_heaps, vec_len);
        }
    }

    /* ---- Build sorted deduplicated union(vec_cands, lex_cands) (zero malloc under g_owner_mu!) ---- */
    size_t raw_u = 0;
    for (size_t i = 0; i < vec_len; ++i) union_ids[raw_u++] = fs_heaps[i].idx;
    for (size_t i = 0; i < p1.lex_len; ++i) union_ids[raw_u++] = lex_heap[i].idx;
    if (raw_u > 1U) {
        sr_sort_i64_asc(union_ids, raw_u);
        n_union = 1U;
        for (size_t i = 1U; i < raw_u; ++i) {
            if (union_ids[i] != union_ids[n_union - 1U]) {
                union_ids[n_union++] = union_ids[i];
            }
        }
    } else {
        n_union = raw_u;
    }

    /* ---- PHASE 3: Spin-hot Concurrent ExRaBitQ (1b/4b) || KeyedBM25 Exact Gallop ---- */
    if (n_union > 0) {
        memset(union_bm25, 0, n_union * sizeof(float));
        sr_dp_phase3_ctx_t p3;
        memset(&p3, 0, sizeof(p3));
        p3.exrq.isa           = isa;
        p3.exrq.key_bits      = h_pex3 ? 4 : 1;
        p3.exrq.packed_sign   = sr_buf_ptr(&psign_b);
        p3.exrq.packed_ex3    = h_pex3 ? sr_buf_ptr(&pex3_b) : NULL;
        p3.exrq.beta_f16      = sr_buf_ptr(&dbeta_b);
        p3.exrq.f_rescale_f16 = sr_buf_ptr(&dfres_b);
        p3.exrq.doc_clusters  = sr_buf_ptr(&dclus_b);
        p3.exrq.centroids_f32 = sr_buf_ptr(&crot_b);
        p3.exrq.q_dot_c       = q_dot_c;
        p3.exrq.nlist         = (size_t)nlist;
        p3.exrq.n_rows        = (size_t)n_docs;
        p3.exrq.dim           = (size_t)dim;
        p3.exrq.zq            = zq_buf;
        p3.exrq.cands         = union_ids;
        p3.exrq.n_cand        = n_union;
        p3.exrq.erased_mask   = h_em ? sr_buf_ptr(&emask_b) : NULL;
        p3.exrq.out_scores    = union_sem;
        p3.run_bm25           = use_bm25 ? 1 : 0;
        p3.term_hashes        = use_bm25 ? sr_buf_ptr(&th_b) : NULL;
        p3.term_offsets       = use_bm25 ? sr_buf_ptr(&to_b) : NULL;
        p3.term_df            = use_bm25 ? sr_buf_ptr(&tdf_b) : NULL;
        p3.n_terms            = (size_t)n_terms;
        p3.postings           = use_bm25 ? sr_buf_ptr(&post_b) : NULL;
        p3.postings_len       = use_bm25 ? (size_t)post_b.len : 0U;
        p3.dl_u16             = use_bm25 ? sr_buf_ptr(&dlu16_b) : NULL;
        p3.n_docs             = (size_t)n_docs;
        p3.n_live             = (size_t)n_live;
        p3.avgdl              = avgdl;
        p3.q_hashes           = qh_cp;
        p3.q_weights          = qw_cp;
        p3.n_q                = (size_t)n_q;
        p3.out_bm25           = union_bm25;

        if (nt > 1 && n_union >= 96U) {
            sr_pool_run_locked(sr_task_dp_phase3, &p3, nt);
        } else {
            sr_task_dp_phase3(&p3, 0, 1);
        }
    }

    if (nt > 1) sr_pool_end();
    Py_END_ALLOW_THREADS

    if (use_bm25) {
        memcpy(PyBytes_AS_STRING(idf_obj), idf_out, (size_t)n_q * sizeof(float));
    }

    PyObject *u_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_union * sizeof(int64_t)));
    PyObject *s_obj = (u_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_union * sizeof(float))) : NULL;
    PyObject *b_obj = (s_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n_union * sizeof(float))) : NULL;
    tp = (b_obj != NULL) ? PyTuple_New(4) : NULL;
    if (tp != NULL) {
        if (n_union > 0) {
            memcpy(PyBytes_AS_STRING(u_obj), union_ids,  n_union * sizeof(int64_t));
            memcpy(PyBytes_AS_STRING(s_obj), union_sem,  n_union * sizeof(float));
            memcpy(PyBytes_AS_STRING(b_obj), union_bm25, n_union * sizeof(float));
        }
        PyTuple_SET_ITEM(tp, 0, u_obj);
        PyTuple_SET_ITEM(tp, 1, s_obj);
        PyTuple_SET_ITEM(tp, 2, b_obj);
        PyTuple_SET_ITEM(tp, 3, idf_obj);
    } else {
        Py_XDECREF(u_obj); Py_XDECREF(s_obj); Py_XDECREF(b_obj); Py_DECREF(idf_obj);
    }

    free(qraw_cp); free(zq_buf); free(q_dot_c); free(all_bs); free(all_ds); free(all_de); free(dead_c);
    free(probe_heap); free(p_bs); free(p_ds); free(p_de); free(p_cids); free(p_cdots);
    free(fs_heaps); free(sc_zq); free(sc_lut); free(qh_cp); free(qw_cp); free(idf_out);
    free(bmw_curs); free(bmw_ptrs); free(lex_heap);
    free(union_ids); free(union_sem); free(union_bm25);

cleanup_ok:
    if (h_em) PyBuffer_Release(&emask_b);
    if (h_am) PyBuffer_Release(&amask_b);
    if (h_qw) PyBuffer_Release(&qw_b);
    if (h_qh) PyBuffer_Release(&qh_b);
    if (h_dl) PyBuffer_Release(&dlu16_b);
    if (h_post) PyBuffer_Release(&post_b);
    if (h_tdf) PyBuffer_Release(&tdf_b);
    if (h_to) PyBuffer_Release(&to_b);
    if (h_th) PyBuffer_Release(&th_b);
    if (h_dli) PyBuffer_Release(&dlids_b);
    if (h_dlf) PyBuffer_Release(&dlf1b_b);
    if (h_dls) PyBuffer_Release(&dlsign_b);
    if (h_pex3) PyBuffer_Release(&pex3_b);
    PyBuffer_Release(&dclus_b); PyBuffer_Release(&dfres_b); PyBuffer_Release(&dbeta_b);
    PyBuffer_Release(&psign_b); PyBuffer_Release(&if1b_b); PyBuffer_Release(&ibeta_b);
    PyBuffer_Release(&iids_b); PyBuffer_Release(&cde_b); PyBuffer_Release(&cds_b);
    PyBuffer_Release(&cbs_b); PyBuffer_Release(&fs_b); PyBuffer_Release(&crot_b);
    PyBuffer_Release(&craw_b); PyBuffer_Release(&Q_b); PyBuffer_Release(&qraw_b);
    return tp;

err:
    if (h_em) PyBuffer_Release(&emask_b);
    if (h_am) PyBuffer_Release(&amask_b);
    if (h_qw) PyBuffer_Release(&qw_b);
    if (h_qh) PyBuffer_Release(&qh_b);
    if (h_dl) PyBuffer_Release(&dlu16_b);
    if (h_post) PyBuffer_Release(&post_b);
    if (h_tdf) PyBuffer_Release(&tdf_b);
    if (h_to) PyBuffer_Release(&to_b);
    if (h_th) PyBuffer_Release(&th_b);
    if (h_dli) PyBuffer_Release(&dlids_b);
    if (h_dlf) PyBuffer_Release(&dlf1b_b);
    if (h_dls) PyBuffer_Release(&dlsign_b);
    if (h_pex3) PyBuffer_Release(&pex3_b);
    if (got >= 15) PyBuffer_Release(&dclus_b);
    if (got >= 14) PyBuffer_Release(&dfres_b);
    if (got >= 13) PyBuffer_Release(&dbeta_b);
    if (got >= 12) PyBuffer_Release(&psign_b);
    if (got >= 11) PyBuffer_Release(&if1b_b);
    if (got >= 10) PyBuffer_Release(&ibeta_b);
    if (got >= 9)  PyBuffer_Release(&iids_b);
    if (got >= 8)  PyBuffer_Release(&cde_b);
    if (got >= 7)  PyBuffer_Release(&cds_b);
    if (got >= 6)  PyBuffer_Release(&cbs_b);
    if (got >= 5)  PyBuffer_Release(&fs_b);
    if (got >= 4)  PyBuffer_Release(&crot_b);
    if (got >= 3)  PyBuffer_Release(&craw_b);
    if (got >= 2)  PyBuffer_Release(&Q_b);
    if (got >= 1)  PyBuffer_Release(&qraw_b);
    return NULL;
}

#endif /* SIMERON_FAST_CPU_KERNELS_H */
