/*
 * simeron_recall/_fast_cpu_build.h
 *
 * Portable, zero-external-dependency, multi-threaded C99 SIMD build-speedup kernels
 * included by simeron_recall/_fast_cpu.c (right before fast_cpu_methods[]):
 *   1. py_exrabitq_residual_quantize_batch  (fused L1 residual + sign pack + 4-way SIMD t* ExRaBitQ)
 *   2. py_kmeans_argmax_scatter             (MT SIMD argmax + O(N) counting sort + deterministic cluster scatter-add)
 *   3. py_argmax_rows_f32                   (MT SIMD row-argmax with optional inline dead_mask)
 *   4. py_normalize_rows_f32                (single-pass MT SIMD L2 norm + NaN/Inf check + optional float64 sum)
 *   5. py_fastscan_build_ivf_csr            (O(N) stable counting sort + balanced MT 32-vec FastScan CSR packer)
 *
 * Safety & portability invariants (matching _fast_cpu.c & _fast_cpu_kernels.h):
 *   - Strict C99, zero warnings under -Wall -Wextra -Werror -Wcast-align -Wundef -Wshadow -Wframe-larger-than=8192
 *   - Zero VLAs, zero `long` (uses size_t / int64_t / uint64_t / Py_ssize_t), stack frames strictly <= 8 KiB
 *   - Zero heap allocations while holding g_owner_mu (all scratch allocated before sr_pool_try_begin)
 *   - Alignment-safe memcpy loads/stores on all raw Py_buffer / PyBytes pointers
 *   - Full AVX-512 (AVX512F+BW), AVX2+FMA, ARM64 NEON, and portable C99 scalar backends
 */

#ifndef SIMERON_FAST_CPU_BUILD_H
#define SIMERON_FAST_CPU_BUILD_H

/* -------------------------------------------------------------------------
 * Shared build-kernel byte-wise helpers & bit-reversal table
 * ------------------------------------------------------------------------- */

static int sr_b_get_rw_buffer(PyObject *obj, Py_buffer *buf) {
    if (PyObject_GetBuffer(obj, buf, PyBUF_WRITABLE) < 0) {
        return -1;
    }
    if (buf->len < 0 || (buf->len > 0 && buf->buf == NULL)) {
        PyBuffer_Release(buf);
        PyErr_SetString(PyExc_BufferError, "invalid writable buffer: NULL data pointer with non-zero length");
        return -1;
    }
    return 0;
}

static SR_INLINE void sr_b_store_i32(uint8_t *dst, int32_t v) {
    memcpy(dst, &v, sizeof(int32_t));
}

static SR_INLINE void sr_b_store_i64(uint8_t *dst, int64_t v) {
    memcpy(dst, &v, sizeof(int64_t));
}

static SR_INLINE void sr_b_store_f64(uint8_t *dst, double v) {
    memcpy(dst, &v, sizeof(double));
}

#if SR_ARCH_NEON
static SR_INLINE void sr_b_storeu_f32x4_neon(uint8_t *dst, float32x4_t v) {
    vst1q_u8(dst, vreinterpretq_u8_f32(v));
}
#endif

#if SR_ARCH_X86
#define SR_B_STOREU_PS256(dst_u8, vec_ps) do { float _sr_st[8]; _mm256_storeu_ps(_sr_st, (vec_ps)); memcpy((dst_u8), _sr_st, 32U); } while (0)
#if SR_HAVE_AVX512
#define SR_B_STOREU_PS512(dst_u8, vec_ps) do { _mm512_storeu_ps((void *)(dst_u8), (vec_ps)); } while (0)
#define SR_B_AVX512_HSUM_PS(v16_expr, out_f32)                                    \
    do {                                                                          \
        __m512 _v16 = (v16_expr);                                                 \
        __m256 _hi8 = _mm256_castpd_ps(                                           \
            _mm512_extractf64x4_pd(_mm512_castps_pd(_v16), 1));                   \
        __m256 _s8  = _mm256_add_ps(_mm512_castps512_ps256(_v16), _hi8);          \
        SR_AVX2_HSUM_PS(_s8, (out_f32));                                          \
    } while (0)
#endif

/* Big-endian bit-order reversal LUT for x86 movemask -> packbits(bitorder='big') */
static const uint8_t k_sr_b_bitrev8[256] = {
    0x00, 0x80, 0x40, 0xC0, 0x20, 0xA0, 0x60, 0xE0, 0x10, 0x90, 0x50, 0xD0, 0x30, 0xB0, 0x70, 0xF0,
    0x08, 0x88, 0x48, 0xC8, 0x28, 0xA8, 0x68, 0xE8, 0x18, 0x98, 0x58, 0xD8, 0x38, 0xB8, 0x78, 0xF8,
    0x04, 0x84, 0x44, 0xC4, 0x24, 0xA4, 0x64, 0xE4, 0x14, 0x94, 0x54, 0xD4, 0x34, 0xB4, 0x74, 0xF4,
    0x0C, 0x8C, 0x4C, 0xCC, 0x2C, 0xAC, 0x6C, 0xEC, 0x1C, 0x9C, 0x5C, 0xDC, 0x3C, 0xBC, 0x7C, 0xFC,
    0x02, 0x82, 0x42, 0xC2, 0x22, 0xA2, 0x62, 0xE2, 0x12, 0x92, 0x52, 0xD2, 0x32, 0xB2, 0x72, 0xF2,
    0x0A, 0x8A, 0x4A, 0xCA, 0x2A, 0xAA, 0x6A, 0xEA, 0x1A, 0x9A, 0x5A, 0xDA, 0x3A, 0xBA, 0x7A, 0xFA,
    0x06, 0x86, 0x46, 0xC6, 0x26, 0xA6, 0x66, 0xE6, 0x16, 0x96, 0x56, 0xD6, 0x36, 0xB6, 0x76, 0xF6,
    0x0E, 0x8E, 0x4E, 0xCE, 0x2E, 0xAE, 0x6E, 0xEE, 0x1E, 0x9E, 0x5E, 0xDE, 0x3E, 0xBE, 0x7E, 0xFE,
    0x01, 0x81, 0x41, 0xC1, 0x21, 0xA1, 0x61, 0xE1, 0x11, 0x91, 0x51, 0xD1, 0x31, 0xB1, 0x71, 0xF1,
    0x09, 0x89, 0x49, 0xC9, 0x29, 0xA9, 0x69, 0xE9, 0x19, 0x99, 0x59, 0xD9, 0x39, 0xB9, 0x79, 0xF9,
    0x05, 0x85, 0x45, 0xC5, 0x25, 0xA5, 0x65, 0xE5, 0x15, 0x95, 0x55, 0xD5, 0x35, 0xB5, 0x75, 0xF5,
    0x0D, 0x8D, 0x4D, 0xCD, 0x2D, 0xAD, 0x6D, 0xED, 0x1D, 0x9D, 0x5D, 0xDD, 0x3D, 0xBD, 0x7D, 0xFD,
    0x03, 0x83, 0x43, 0xC3, 0x23, 0xA3, 0x63, 0xE3, 0x13, 0x93, 0x53, 0xD3, 0x33, 0xB3, 0x73, 0xF3,
    0x0B, 0x8B, 0x4B, 0xCB, 0x2B, 0xAB, 0x6B, 0xEB, 0x1B, 0x9B, 0x5B, 0xDB, 0x3B, 0xBB, 0x7B, 0xFB,
    0x07, 0x87, 0x47, 0xC7, 0x27, 0xA7, 0x67, 0xE7, 0x17, 0x97, 0x57, 0xD7, 0x37, 0xB7, 0x77, 0xF7,
    0x0F, 0x8F, 0x4F, 0xCF, 0x2F, 0xAF, 0x6F, 0xEF, 0x1F, 0x9F, 0x5F, 0xDF, 0x3F, 0xBF, 0x7F, 0xFF
};
#endif

/* =========================================================================
 * KERNEL B1: Single-Pass MT SIMD L2 Row Normalize + NaN/Inf + Optional Sum
 *   want_sum: 0 -> write u + is_zero (empty sum)
 *             1 -> write u + is_zero + float64[dim] sum
 *             2 -> write is_zero + float64[dim] sum (u is empty; read-only!)
 * ========================================================================= */

typedef struct {
    int            isa;
    const uint8_t *x_bytes;      /* float32[n_rows, dim] */
    uint8_t       *u_bytes;      /* float32[n_rows, dim] or NULL when want_sum == 2 */
    uint8_t       *is_zero;      /* uint8[n_rows] */
    double        *partial_sums; /* [plan_t, dim] or NULL */
    size_t         n_rows;
    size_t         dim;
} sr_b_norm_ctx_t;

#if !SR_ARCH_NEON
static void sr_b_norm_range_scalar(
    const uint8_t *x_bytes, uint8_t *u_bytes, uint8_t *is_zero,
    double *ps, size_t r0, size_t r1, size_t dim
) {
    size_t row_b = dim * sizeof(float);
    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *xr = x_bytes + ri * row_b;
        uint8_t *ur = (u_bytes != NULL) ? (u_bytes + ri * row_b) : NULL;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        size_t j = 0;
        for (; j + 4U <= dim; j += 4U) {
            float v0 = sr_load_f32(xr + (j + 0U) * 4U);
            float v1 = sr_load_f32(xr + (j + 1U) * 4U);
            float v2 = sr_load_f32(xr + (j + 2U) * 4U);
            float v3 = sr_load_f32(xr + (j + 3U) * 4U);
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
        }
        float sq = (s0 + s1) + (s2 + s3);
        for (; j < dim; ++j) {
            float vj = sr_load_f32(xr + j * 4U);
            sq += vj * vj;
        }
        if (!isfinite(sq) || sq < 1e-12f) {
            if (ur != NULL && row_b > 0U) {
                memset(ur, 0, row_b);
            }
            is_zero[ri] = 1U;
            continue;
        }
        is_zero[ri] = 0U;
        float inv = 1.0f / sqrtf(sq);
        if (ur != NULL && ps != NULL) {
            for (size_t j2 = 0; j2 < dim; ++j2) {
                float uval = sr_load_f32(xr + j2 * 4U) * inv;
                sr_store_f32(ur + j2 * 4U, uval);
                ps[j2] += (double)uval;
            }
        } else if (ur != NULL) {
            for (size_t j2 = 0; j2 < dim; ++j2) {
                sr_store_f32(ur + j2 * 4U, sr_load_f32(xr + j2 * 4U) * inv);
            }
        } else if (ps != NULL) {
            for (size_t j2 = 0; j2 < dim; ++j2) {
                ps[j2] += (double)(sr_load_f32(xr + j2 * 4U) * inv);
            }
        }
    }
}
#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON
static void sr_b_norm_range_neon(
    const uint8_t *x_bytes, uint8_t *u_bytes, uint8_t *is_zero,
    double *ps, size_t r0, size_t r1, size_t dim
) {
    size_t row_b = dim * sizeof(float);
    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *xr = x_bytes + ri * row_b;
        uint8_t *ur = (u_bytes != NULL) ? (u_bytes + ri * row_b) : NULL;
        if (ri + 2U < r1) {
            SR_PREFETCH_R(x_bytes + (ri + 2U) * row_b);
        }
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t j = 0;
        for (; j + 8U <= dim; j += 8U) {
            float32x4_t va = sr_loadu_f32x4_neon(xr + j * 4U);
            float32x4_t vb = sr_loadu_f32x4_neon(xr + (j + 4U) * 4U);
            acc0 = vfmaq_f32(acc0, va, va);
            acc1 = vfmaq_f32(acc1, vb, vb);
        }
        for (; j + 4U <= dim; j += 4U) {
            float32x4_t va = sr_loadu_f32x4_neon(xr + j * 4U);
            acc0 = vfmaq_f32(acc0, va, va);
        }
        float sq = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; j < dim; ++j) {
            float vj = sr_load_f32(xr + j * 4U);
            sq += vj * vj;
        }
        if (!isfinite(sq) || sq < 1e-12f) {
            if (ur != NULL && row_b > 0U) {
                memset(ur, 0, row_b);
            }
            is_zero[ri] = 1U;
            continue;
        }
        is_zero[ri] = 0U;
        float inv = 1.0f / sqrtf(sq);
        float32x4_t vinv = vdupq_n_f32(inv);
        size_t j2 = 0;
        if (ur != NULL && ps == NULL) {
            for (; j2 + 8U <= dim; j2 += 8U) {
                float32x4_t ua = vmulq_f32(sr_loadu_f32x4_neon(xr + j2 * 4U), vinv);
                float32x4_t ub = vmulq_f32(sr_loadu_f32x4_neon(xr + (j2 + 4U) * 4U), vinv);
                sr_b_storeu_f32x4_neon(ur + j2 * 4U, ua);
                sr_b_storeu_f32x4_neon(ur + (j2 + 4U) * 4U, ub);
            }
            for (; j2 + 4U <= dim; j2 += 4U) {
                sr_b_storeu_f32x4_neon(ur + j2 * 4U, vmulq_f32(sr_loadu_f32x4_neon(xr + j2 * 4U), vinv));
            }
            for (; j2 < dim; ++j2) {
                sr_store_f32(ur + j2 * 4U, sr_load_f32(xr + j2 * 4U) * inv);
            }
        } else if (ps != NULL) {
            for (; j2 + 4U <= dim; j2 += 4U) {
                float32x4_t ua = vmulq_f32(sr_loadu_f32x4_neon(xr + j2 * 4U), vinv);
                if (ur != NULL) {
                    sr_b_storeu_f32x4_neon(ur + j2 * 4U, ua);
                }
                float64x2_t dlo = vcvt_f64_f32(vget_low_f32(ua));
                float64x2_t dhi = vcvt_f64_f32(vget_high_f32(ua));
                vst1q_f64(ps + j2,      vaddq_f64(vld1q_f64(ps + j2),      dlo));
                vst1q_f64(ps + j2 + 2U, vaddq_f64(vld1q_f64(ps + j2 + 2U), dhi));
            }
            for (; j2 < dim; ++j2) {
                float uval = sr_load_f32(xr + j2 * 4U) * inv;
                if (ur != NULL) {
                    sr_store_f32(ur + j2 * 4U, uval);
                }
                ps[j2] += (double)uval;
            }
        }
    }
}
#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86
SR_TARGET_AVX2
static void sr_b_norm_range_avx2(
    const uint8_t *x_bytes, uint8_t *u_bytes, uint8_t *is_zero,
    double *ps, size_t r0, size_t r1, size_t dim
) {
    size_t row_b = dim * sizeof(float);
    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *xr = x_bytes + ri * row_b;
        uint8_t *ur = (u_bytes != NULL) ? (u_bytes + ri * row_b) : NULL;
        if (ri + 2U < r1) {
            SR_PREFETCH_R(x_bytes + (ri + 2U) * row_b);
        }
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 16U <= dim; j += 16U) {
            __m256 va, vb;
            SR_LOADU_PS256(va, xr + j * 4U);
            SR_LOADU_PS256(vb, xr + (j + 8U) * 4U);
            acc0 = _mm256_fmadd_ps(va, va, acc0);
            acc1 = _mm256_fmadd_ps(vb, vb, acc1);
        }
        for (; j + 8U <= dim; j += 8U) {
            __m256 va;
            SR_LOADU_PS256(va, xr + j * 4U);
            acc0 = _mm256_fmadd_ps(va, va, acc0);
        }
        float sq = 0.0f;
        SR_AVX2_HSUM_PS(_mm256_add_ps(acc0, acc1), sq);
        for (; j < dim; ++j) {
            float vj = sr_load_f32(xr + j * 4U);
            sq += vj * vj;
        }
        if (!isfinite(sq) || sq < 1e-12f) {
            if (ur != NULL && row_b > 0U) {
                memset(ur, 0, row_b);
            }
            is_zero[ri] = 1U;
            continue;
        }
        is_zero[ri] = 0U;
        float inv = 1.0f / sqrtf(sq);
        __m256 vinv = _mm256_set1_ps(inv);
        size_t j2 = 0;
        if (ur != NULL && ps == NULL) {
            for (; j2 + 16U <= dim; j2 += 16U) {
                __m256 va, vb;
                SR_LOADU_PS256(va, xr + j2 * 4U);
                SR_LOADU_PS256(vb, xr + (j2 + 8U) * 4U);
                SR_B_STOREU_PS256(ur + j2 * 4U,        _mm256_mul_ps(va, vinv));
                SR_B_STOREU_PS256(ur + (j2 + 8U) * 4U, _mm256_mul_ps(vb, vinv));
            }
            for (; j2 + 8U <= dim; j2 += 8U) {
                __m256 va;
                SR_LOADU_PS256(va, xr + j2 * 4U);
                SR_B_STOREU_PS256(ur + j2 * 4U, _mm256_mul_ps(va, vinv));
            }
            for (; j2 < dim; ++j2) {
                sr_store_f32(ur + j2 * 4U, sr_load_f32(xr + j2 * 4U) * inv);
            }
        } else if (ps != NULL) {
            for (; j2 + 8U <= dim; j2 += 8U) {
                __m256 va;
                SR_LOADU_PS256(va, xr + j2 * 4U);
                __m256 ua = _mm256_mul_ps(va, vinv);
                if (ur != NULL) {
                    SR_B_STOREU_PS256(ur + j2 * 4U, ua);
                }
                __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(ua));
                __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(ua, 1));
                _mm256_storeu_pd(ps + j2,      _mm256_add_pd(_mm256_loadu_pd(ps + j2),      dlo));
                _mm256_storeu_pd(ps + j2 + 4U, _mm256_add_pd(_mm256_loadu_pd(ps + j2 + 4U), dhi));
            }
            for (; j2 < dim; ++j2) {
                float uval = sr_load_f32(xr + j2 * 4U) * inv;
                if (ur != NULL) {
                    sr_store_f32(ur + j2 * 4U, uval);
                }
                ps[j2] += (double)uval;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512
SR_TARGET_AVX512
static void sr_b_norm_range_avx512(
    const uint8_t *x_bytes, uint8_t *u_bytes, uint8_t *is_zero,
    double *ps, size_t r0, size_t r1, size_t dim
) {
    size_t row_b = dim * sizeof(float);
    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *xr = x_bytes + ri * row_b;
        uint8_t *ur = (u_bytes != NULL) ? (u_bytes + ri * row_b) : NULL;
        if (ri + 2U < r1) {
            SR_PREFETCH_R(x_bytes + (ri + 2U) * row_b);
        }
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        size_t j = 0;
        for (; j + 32U <= dim; j += 32U) {
            __m512 va, vb;
            SR_LOADU_PS512(va, xr + j * 4U);
            SR_LOADU_PS512(vb, xr + (j + 16U) * 4U);
            acc0 = _mm512_fmadd_ps(va, va, acc0);
            acc1 = _mm512_fmadd_ps(vb, vb, acc1);
        }
        for (; j + 16U <= dim; j += 16U) {
            __m512 va;
            SR_LOADU_PS512(va, xr + j * 4U);
            acc0 = _mm512_fmadd_ps(va, va, acc0);
        }
        float sq = 0.0f;
        SR_B_AVX512_HSUM_PS(_mm512_add_ps(acc0, acc1), sq);
        for (; j < dim; ++j) {
            float vj = sr_load_f32(xr + j * 4U);
            sq += vj * vj;
        }
        if (!isfinite(sq) || sq < 1e-12f) {
            if (ur != NULL && row_b > 0U) {
                memset(ur, 0, row_b);
            }
            is_zero[ri] = 1U;
            continue;
        }
        is_zero[ri] = 0U;
        float inv = 1.0f / sqrtf(sq);
        __m512 vinv = _mm512_set1_ps(inv);
        size_t j2 = 0;
        if (ur != NULL && ps == NULL) {
            for (; j2 + 32U <= dim; j2 += 32U) {
                __m512 va, vb;
                SR_LOADU_PS512(va, xr + j2 * 4U);
                SR_LOADU_PS512(vb, xr + (j2 + 16U) * 4U);
                SR_B_STOREU_PS512(ur + j2 * 4U,         _mm512_mul_ps(va, vinv));
                SR_B_STOREU_PS512(ur + (j2 + 16U) * 4U, _mm512_mul_ps(vb, vinv));
            }
            for (; j2 + 16U <= dim; j2 += 16U) {
                __m512 va;
                SR_LOADU_PS512(va, xr + j2 * 4U);
                SR_B_STOREU_PS512(ur + j2 * 4U, _mm512_mul_ps(va, vinv));
            }
            for (; j2 < dim; ++j2) {
                sr_store_f32(ur + j2 * 4U, sr_load_f32(xr + j2 * 4U) * inv);
            }
        } else if (ps != NULL) {
            for (; j2 + 16U <= dim; j2 += 16U) {
                __m512 va;
                SR_LOADU_PS512(va, xr + j2 * 4U);
                __m512 ua = _mm512_mul_ps(va, vinv);
                if (ur != NULL) {
                    SR_B_STOREU_PS512(ur + j2 * 4U, ua);
                }
                __m256 lo8 = _mm512_castps512_ps256(ua);
                __m256 hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(ua), 1));
                __m512d dlo = _mm512_cvtps_pd(lo8);
                __m512d dhi = _mm512_cvtps_pd(hi8);
                _mm512_storeu_pd(ps + j2,      _mm512_add_pd(_mm512_loadu_pd(ps + j2),      dlo));
                _mm512_storeu_pd(ps + j2 + 8U, _mm512_add_pd(_mm512_loadu_pd(ps + j2 + 8U), dhi));
            }
            for (; j2 < dim; ++j2) {
                float uval = sr_load_f32(xr + j2 * 4U) * inv;
                if (ur != NULL) {
                    sr_store_f32(ur + j2 * 4U, uval);
                }
                ps[j2] += (double)uval;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}
#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

static void sr_task_b_norm_rows(void *raw, int tid, int n_threads) {
    sr_b_norm_ctx_t *ctx = (sr_b_norm_ctx_t *)raw;
    size_t r0 = 0, r1 = 0;
    sr_partition_range(ctx->n_rows, tid, n_threads, &r0, &r1);
    double *ps = (ctx->partial_sums != NULL) ? (ctx->partial_sums + (size_t)tid * ctx->dim) : NULL;
    if (ps != NULL && ctx->dim > 0U) {
        memset(ps, 0, ctx->dim * sizeof(double));
    }
    if (r0 >= r1) {
        return;
    }
#if SR_ARCH_NEON
    sr_b_norm_range_neon(ctx->x_bytes, ctx->u_bytes, ctx->is_zero, ps, r0, r1, ctx->dim);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (ctx->isa == SR_ISA_AVX512) {
        sr_b_norm_range_avx512(ctx->x_bytes, ctx->u_bytes, ctx->is_zero, ps, r0, r1, ctx->dim);
    } else
#endif
    if (ctx->isa == SR_ISA_AVX2) {
        sr_b_norm_range_avx2(ctx->x_bytes, ctx->u_bytes, ctx->is_zero, ps, r0, r1, ctx->dim);
    } else {
        sr_b_norm_range_scalar(ctx->x_bytes, ctx->u_bytes, ctx->is_zero, ps, r0, r1, ctx->dim);
    }
#else
    sr_b_norm_range_scalar(ctx->x_bytes, ctx->u_bytes, ctx->is_zero, ps, r0, r1, ctx->dim);
#endif
}

/* normalize_rows_f32(x_f32, n_rows, dim, want_sum=0) -> (u_f32_bytes, is_zero_u8_bytes, sum_f64_bytes) */
static PyObject *py_normalize_rows_f32(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *x_obj = NULL;
    Py_ssize_t n_rows = 0, dim = 0;
    int want_sum = 0;
    if (!PyArg_ParseTuple(args, "Onn|i:normalize_rows_f32", &x_obj, &n_rows, &dim, &want_sum)) {
        return NULL;
    }
    if (n_rows < 0 || dim < 0 || want_sum < 0 || want_sum > 2) {
        PyErr_SetString(PyExc_ValueError, "n_rows and dim must be non-negative and want_sum in {0, 1, 2}");
        return NULL;
    }

    Py_buffer x_buf;
    if (sr_get_buffer(x_obj, &x_buf) < 0) {
        return NULL;
    }

    if ((size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)dim * sizeof(float)))) {
        PyBuffer_Release(&x_buf);
        PyErr_SetString(PyExc_OverflowError, "normalize_rows_f32 size overflow");
        return NULL;
    }
    size_t x_bytes_req = (size_t)n_rows * (size_t)dim * sizeof(float);
    if ((size_t)x_buf.len < x_bytes_req) {
        PyBuffer_Release(&x_buf);
        PyErr_SetString(PyExc_ValueError, "normalize_rows_f32 input buffer too small");
        return NULL;
    }

    if (want_sum != 0 && (size_t)dim > (size_t)PY_SSIZE_T_MAX / sizeof(double)) {
        PyBuffer_Release(&x_buf);
        PyErr_SetString(PyExc_OverflowError, "normalize_rows_f32 output size overflow");
        return NULL;
    }
    size_t u_len = (want_sum == 2) ? 0U : x_bytes_req;
    size_t sum_len = (want_sum != 0) ? ((size_t)dim * sizeof(double)) : 0U;
    if (u_len > (size_t)PY_SSIZE_T_MAX || sum_len > (size_t)PY_SSIZE_T_MAX) {
        PyBuffer_Release(&x_buf);
        PyErr_SetString(PyExc_OverflowError, "normalize_rows_f32 output size overflow");
        return NULL;
    }

    PyObject *u_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)u_len);
    PyObject *z_obj = (u_obj != NULL) ? PyBytes_FromStringAndSize(NULL, n_rows) : NULL;
    PyObject *s_obj = (z_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)sum_len) : NULL;
    PyObject *tup   = (s_obj != NULL) ? PyTuple_New(3) : NULL;
    if (tup == NULL) {
        Py_XDECREF(u_obj);
        Py_XDECREF(z_obj);
        Py_XDECREF(s_obj);
        PyBuffer_Release(&x_buf);
        return NULL;
    }

    if (n_rows == 0) {
        if (sum_len > 0U) {
            memset(PyBytes_AS_STRING(s_obj), 0, sum_len);
        }
        PyTuple_SET_ITEM(tup, 0, u_obj);
        PyTuple_SET_ITEM(tup, 1, z_obj);
        PyTuple_SET_ITEM(tup, 2, s_obj);
        PyBuffer_Release(&x_buf);
        return tup;
    }

    int max_t = ((size_t)n_rows >= 512U && (size_t)dim > 0U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    double *partial_sums = NULL;
    if (want_sum != 0 && dim > 0) {
        if ((size_t)plan_t > SIZE_MAX / ((size_t)dim * sizeof(double))) {
            plan_t = 1;
        }
        partial_sums = (double *)malloc((size_t)plan_t * (size_t)dim * sizeof(double));
        if (partial_sums == NULL) {
            Py_DECREF(u_obj);
            Py_DECREF(z_obj);
            Py_DECREF(s_obj);
            Py_DECREF(tup);
            PyBuffer_Release(&x_buf);
            PyErr_NoMemory();
            return NULL;
        }
    }

    sr_b_norm_ctx_t ctx;
    ctx.isa          = sr_detect_isa();
    ctx.x_bytes      = sr_buf_ptr(&x_buf);
    ctx.u_bytes      = (want_sum == 2) ? NULL : (uint8_t *)PyBytes_AS_STRING(u_obj);
    ctx.is_zero      = (uint8_t *)PyBytes_AS_STRING(z_obj);
    ctx.partial_sums = partial_sums;
    ctx.n_rows       = (size_t)n_rows;
    ctx.dim          = (size_t)dim;
    uint8_t *s_dst = (want_sum != 0 && dim > 0) ? (uint8_t *)PyBytes_AS_STRING(s_obj) : NULL;
    int used_nt    = 1;

    Py_BEGIN_ALLOW_THREADS
    used_nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (used_nt == 1) {
        sr_task_b_norm_rows(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_b_norm_rows, &ctx, used_nt);
        sr_pool_end();
    }
    if (want_sum != 0 && dim > 0 && partial_sums != NULL && s_dst != NULL) {
        for (size_t j = 0; j < (size_t)dim; ++j) {
            double acc = 0.0;
            for (int t = 0; t < used_nt; ++t) {
                acc += partial_sums[(size_t)t * (size_t)dim + j];
            }
            sr_b_store_f64(s_dst + j * sizeof(double), acc);
        }
    }
    Py_END_ALLOW_THREADS

    free(partial_sums);
    PyBuffer_Release(&x_buf);
    PyTuple_SET_ITEM(tup, 0, u_obj);
    PyTuple_SET_ITEM(tup, 1, z_obj);
    PyTuple_SET_ITEM(tup, 2, s_obj);
    return tup;
}

/* =========================================================================
 * KERNEL B2: Fused Residual Subtraction + Sign Pack + 4-way SIMD ExRaBitQ
 *   search_mode == 1 (default): 8 coarse (2x4-way) + 2x4-way refine (4 L1 passes)
 *   search_mode == 0:           16 coarse (4x4-way) + 4x2-way refine (8 L1 passes)
 * ========================================================================= */

typedef struct {
    int            isa;
    const uint8_t *z_bytes;      /* float32[n_rows, dim] */
    const uint8_t *c_bytes;      /* float32[nlist, dim] or NULL */
    const uint8_t *dc_bytes;     /* uint16[n_rows] or NULL */
    size_t         n_rows;
    size_t         dim;
    size_t         nlist;
    int            key_bits;     /* 1 or 4 */
    int            search_mode;  /* 0 or 1 */
    float         *u_scratch;    /* [plan_t, dim] or NULL if key_bits == 1 */
    uint8_t       *sign_out;     /* [n_rows, dim/8] */
    uint8_t       *ex3_out;      /* [n_rows, 3*dim/8] or NULL */
    uint8_t       *beta_out;     /* fp16[n_rows] */
    uint8_t       *f1b_out;      /* fp16[n_rows] */
    uint8_t       *f4b_out;      /* fp16[n_rows] or NULL */
} sr_b_res_quant_ctx_t;

#if !SR_ARCH_NEON
static void sr_b_eval_4t_scalar(
    const float *u, size_t dim,
    float t0, float t1, float t2, float t3,
    float *cs0, float *cs1, float *cs2, float *cs3
) {
    float n0 = 0.0f, d0 = 0.0f;
    float n1 = 0.0f, d1 = 0.0f;
    float n2 = 0.0f, d2 = 0.0f;
    float n3 = 0.0f, d3 = 0.0f;
    for (size_t j = 0; j < dim; ++j) {
        float vu = u[j];
        float s0 = vu * t0; float c0 = ((s0 >= 7.0f) ? 7.0f : (float)(int)s0) + 0.5f;
        float s1 = vu * t1; float c1 = ((s1 >= 7.0f) ? 7.0f : (float)(int)s1) + 0.5f;
        float s2 = vu * t2; float c2 = ((s2 >= 7.0f) ? 7.0f : (float)(int)s2) + 0.5f;
        float s3 = vu * t3; float c3 = ((s3 >= 7.0f) ? 7.0f : (float)(int)s3) + 0.5f;
        n0 += vu * c0; d0 += c0 * c0;
        n1 += vu * c1; d1 += c1 * c1;
        n2 += vu * c2; d2 += c2 * c2;
        n3 += vu * c3; d3 += c3 * c3;
    }
    *cs0 = (d0 > 0.0f) ? (n0 / sqrtf(d0)) : 0.0f;
    *cs1 = (d1 > 0.0f) ? (n1 / sqrtf(d1)) : 0.0f;
    *cs2 = (d2 > 0.0f) ? (n2 / sqrtf(d2)) : 0.0f;
    *cs3 = (d3 > 0.0f) ? (n3 / sqrtf(d3)) : 0.0f;
}

static void sr_b_eval_2t_scalar(
    const float *u, size_t dim,
    float t0, float t1,
    float *cs0, float *cs1
) {
    float n0 = 0.0f, d0 = 0.0f;
    float n1 = 0.0f, d1 = 0.0f;
    for (size_t j = 0; j < dim; ++j) {
        float vu = u[j];
        float s0 = vu * t0; float c0 = ((s0 >= 7.0f) ? 7.0f : (float)(int)s0) + 0.5f;
        float s1 = vu * t1; float c1 = ((s1 >= 7.0f) ? 7.0f : (float)(int)s1) + 0.5f;
        n0 += vu * c0; d0 += c0 * c0;
        n1 += vu * c1; d1 += c1 * c1;
    }
    *cs0 = (d0 > 0.0f) ? (n0 / sqrtf(d0)) : 0.0f;
    *cs1 = (d1 > 0.0f) ? (n1 / sqrtf(d1)) : 0.0f;
}

static void sr_b_res_quant_range_scalar(
    const sr_b_res_quant_ctx_t *ctx, size_t r0, size_t r1, float *u_buf
) {
    size_t dim = ctx->dim;
    size_t rb = dim / 8U;
    size_t ex_rb = rb * 3U;
    size_t row_f32_b = dim * sizeof(float);
    double sqrt_d_f64 = sqrt((double)dim);
    float sqrt_d = (float)sqrt_d_f64;

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *zr = ctx->z_bytes + ri * row_f32_b;
        uint8_t *sign_dst = ctx->sign_out + ri * rb;
        uint8_t *ex3_dst  = (ctx->ex3_out != NULL) ? (ctx->ex3_out + ri * ex_rb) : NULL;
        uint8_t *beta_dst = ctx->beta_out + ri * 2U;
        uint8_t *f1b_dst  = ctx->f1b_out + ri * 2U;
        uint8_t *f4b_dst  = (ctx->f4b_out != NULL) ? (ctx->f4b_out + ri * 2U) : NULL;

        uint16_t cid = (ctx->dc_bytes != NULL) ? sr_load_u16_once(ctx->dc_bytes + ri * 2U) : 0xFFFFU;
        const uint8_t *cr = (ctx->c_bytes != NULL && (size_t)cid < ctx->nlist)
                          ? (ctx->c_bytes + (size_t)cid * row_f32_b) : NULL;

        float z_sq = 0.0f;
        float beta = 0.0f;
        if (cr != NULL) {
            for (size_t j = 0; j < dim; ++j) {
                float zv = sr_load_f32(zr + j * 4U);
                float cv = sr_load_f32(cr + j * 4U);
                z_sq += zv * zv;
                beta += zv * cv;
            }
        } else {
            for (size_t j = 0; j < dim; ++j) {
                float zv = sr_load_f32(zr + j * 4U);
                z_sq += zv * zv;
            }
        }

        if (!isfinite(z_sq) || z_sq < 1e-12f) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(beta_dst, 0U);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        if (!isfinite(beta)) {
            beta = 0.0f;
        }
        sr_k_store_u16(beta_dst, sr_f32_to_fp16(beta));

        float r_sq = 0.0f;
        float r_abs = 0.0f;
        for (size_t jb = 0; jb < rb; ++jb) {
            uint8_t sbyte = 0U;
            for (size_t bit = 0; bit < 8U; ++bit) {
                size_t j = jb * 8U + bit;
                float zv = sr_load_f32(zr + j * 4U);
                float rv = (cr != NULL) ? (zv - beta * sr_load_f32(cr + j * 4U)) : zv;
                if (rv >= 0.0f) {
                    sbyte |= (uint8_t)(1U << (7U - bit));
                }
                float av = fabsf(rv);
                r_sq += av * av;
                r_abs += av;
                if (ctx->key_bits == 4 && u_buf != NULL) {
                    u_buf[j] = av;
                }
            }
            sign_dst[jb] = sbyte;
        }

        double r_norm = sqrt((double)r_sq);
        if (!(r_norm > 1e-7) || !isfinite(r_norm)) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }

        double inv_norm = 1.0 / r_norm;
        double dot_1b = ((double)r_abs * inv_norm) / sqrt_d_f64;
        float f1b = (dot_1b > 1e-7 && isfinite(dot_1b)) ? (float)(r_norm / dot_1b) : 0.0f;
        if (!isfinite(f1b)) f1b = 0.0f;
        sr_k_store_u16(f1b_dst, sr_f32_to_fp16(f1b));

        if (ctx->key_bits != 4 || ex3_dst == NULL || f4b_dst == NULL || u_buf == NULL) {
            continue;
        }

        float inv_nf = (float)inv_norm;
        for (size_t j = 0; j < dim; ++j) {
            u_buf[j] *= inv_nf;
        }

        float best_cos = -1.0f;
        float best_t = 2.6f * sqrt_d;
        if (ctx->search_mode == 0) {
            for (int m0 = 0; m0 < 16; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.8f + 0.16f * (float)(m0 + lane)) * sqrt_d;
                }
                sr_b_eval_4t_scalar(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            float step = 0.08f * sqrt_d;
            for (int it = 0; it < 4; ++it) {
                float tm = best_t - step;
                float tp = best_t + step;
                float cm = 0.0f, cp = 0.0f;
                sr_b_eval_2t_scalar(u_buf, dim, (tm > 0.5f * sqrt_d) ? tm : best_t, tp, &cm, &cp);
                if (tm > 0.5f * sqrt_d && cm > best_cos) { best_cos = cm; best_t = tm; }
                if (cp > best_cos) { best_cos = cp; best_t = tp; }
                step *= 0.5f;
            }
        } else {
            for (int m0 = 0; m0 < 8; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.88f + 0.32f * (float)(m0 + lane)) * sqrt_d;
                }
                sr_b_eval_4t_scalar(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d1 = 0.08f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d1, best_t - d1, best_t + d1, best_t + 2.0f * d1};
                float cs[4];
                sr_b_eval_4t_scalar(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d2 = 0.02f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d2, best_t - d2, best_t + d2, best_t + 2.0f * d2};
                float cs[4];
                sr_b_eval_4t_scalar(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
        }

        float t_opt = best_t;
        double dot_4b_raw = 0.0;
        for (size_t jb = 0; jb < rb; ++jb) {
            uint32_t qv[8];
            for (size_t bit = 0; bit < 8U; ++bit) {
                float vu = u_buf[jb * 8U + bit];
                float sc = vu * t_opt;
                uint32_t q = (sc >= 7.0f) ? 7U : ((sc <= 0.0f) ? 0U : (uint32_t)(int)sc);
                qv[bit] = q;
                dot_4b_raw += (double)vu * ((double)q + 0.5);
            }
            uint8_t *dst3 = ex3_dst + jb * 3U;
            dst3[0] = (uint8_t)(qv[0] | (qv[1] << 3) | ((qv[2] & 3U) << 6));
            dst3[1] = (uint8_t)((qv[2] >> 2) | (qv[3] << 1) | (qv[4] << 4) | ((qv[5] & 1U) << 7));
            dst3[2] = (uint8_t)((qv[5] >> 1) | (qv[6] << 2) | (qv[7] << 5));
        }
        double dot_4b_scaled = dot_4b_raw / sqrt_d_f64;
        float f4b = (dot_4b_scaled > 1e-7 && isfinite(dot_4b_scaled)) ? (float)(r_norm / dot_4b_scaled) : 0.0f;
        if (!isfinite(f4b)) f4b = 0.0f;
        sr_k_store_u16(f4b_dst, sr_f32_to_fp16(f4b));
    }
}
#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON
static SR_INLINE void sr_b_eval_4t_neon(
    const float *u, size_t dim,
    float t0, float t1, float t2, float t3,
    float *cs0, float *cs1, float *cs2, float *cs3
) {
    float32x4_t v7  = vdupq_n_f32(7.0f);
    float32x4_t vh  = vdupq_n_f32(0.5f);
    float32x4_t vt0 = vdupq_n_f32(t0), vt1 = vdupq_n_f32(t1);
    float32x4_t vt2 = vdupq_n_f32(t2), vt3 = vdupq_n_f32(t3);
    float32x4_t n0 = vdupq_n_f32(0.0f), d0 = vdupq_n_f32(0.0f);
    float32x4_t n1 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    float32x4_t n2 = vdupq_n_f32(0.0f), d2 = vdupq_n_f32(0.0f);
    float32x4_t n3 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
    for (size_t j = 0; j < dim; j += 4U) {
        float32x4_t vu = vld1q_f32(u + j);
        float32x4_t c0 = vaddq_f32(vrndmq_f32(vminq_f32(vmulq_f32(vu, vt0), v7)), vh);
        float32x4_t c1 = vaddq_f32(vrndmq_f32(vminq_f32(vmulq_f32(vu, vt1), v7)), vh);
        float32x4_t c2 = vaddq_f32(vrndmq_f32(vminq_f32(vmulq_f32(vu, vt2), v7)), vh);
        float32x4_t c3 = vaddq_f32(vrndmq_f32(vminq_f32(vmulq_f32(vu, vt3), v7)), vh);
        n0 = vfmaq_f32(n0, vu, c0); d0 = vfmaq_f32(d0, c0, c0);
        n1 = vfmaq_f32(n1, vu, c1); d1 = vfmaq_f32(d1, c1, c1);
        n2 = vfmaq_f32(n2, vu, c2); d2 = vfmaq_f32(d2, c2, c2);
        n3 = vfmaq_f32(n3, vu, c3); d3 = vfmaq_f32(d3, c3, c3);
    }
    float fn0 = vaddvq_f32(n0), fd0 = vaddvq_f32(d0);
    float fn1 = vaddvq_f32(n1), fd1 = vaddvq_f32(d1);
    float fn2 = vaddvq_f32(n2), fd2 = vaddvq_f32(d2);
    float fn3 = vaddvq_f32(n3), fd3 = vaddvq_f32(d3);
    *cs0 = (fd0 > 0.0f) ? (fn0 / sqrtf(fd0)) : 0.0f;
    *cs1 = (fd1 > 0.0f) ? (fn1 / sqrtf(fd1)) : 0.0f;
    *cs2 = (fd2 > 0.0f) ? (fn2 / sqrtf(fd2)) : 0.0f;
    *cs3 = (fd3 > 0.0f) ? (fn3 / sqrtf(fd3)) : 0.0f;
}

static SR_INLINE void sr_b_eval_2t_neon(
    const float *u, size_t dim,
    float t0, float t1,
    float *cs0, float *cs1
) {
    float32x4_t v7  = vdupq_n_f32(7.0f);
    float32x4_t vh  = vdupq_n_f32(0.5f);
    float32x4_t vt0 = vdupq_n_f32(t0), vt1 = vdupq_n_f32(t1);
    float32x4_t n0 = vdupq_n_f32(0.0f), d0 = vdupq_n_f32(0.0f);
    float32x4_t n1 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    for (size_t j = 0; j < dim; j += 4U) {
        float32x4_t vu = vld1q_f32(u + j);
        float32x4_t c0 = vaddq_f32(vrndmq_f32(vminq_f32(vmulq_f32(vu, vt0), v7)), vh);
        float32x4_t c1 = vaddq_f32(vrndmq_f32(vminq_f32(vmulq_f32(vu, vt1), v7)), vh);
        n0 = vfmaq_f32(n0, vu, c0); d0 = vfmaq_f32(d0, c0, c0);
        n1 = vfmaq_f32(n1, vu, c1); d1 = vfmaq_f32(d1, c1, c1);
    }
    float fn0 = vaddvq_f32(n0), fd0 = vaddvq_f32(d0);
    float fn1 = vaddvq_f32(n1), fd1 = vaddvq_f32(d1);
    *cs0 = (fd0 > 0.0f) ? (fn0 / sqrtf(fd0)) : 0.0f;
    *cs1 = (fd1 > 0.0f) ? (fn1 / sqrtf(fd1)) : 0.0f;
}

static void sr_b_res_quant_range_neon(
    const sr_b_res_quant_ctx_t *ctx, size_t r0, size_t r1, float *u_buf
) {
    size_t dim = ctx->dim;
    size_t rb = dim / 8U;
    size_t ex_rb = rb * 3U;
    size_t row_f32_b = dim * sizeof(float);
    double sqrt_d_f64 = sqrt((double)dim);
    float sqrt_d = (float)sqrt_d_f64;

    const uint32_t bit_w_hi[4] = {128U, 64U, 32U, 16U};
    const uint32_t bit_w_lo[4] = {8U, 4U, 2U, 1U};
    uint32x4_t vw_hi = vld1q_u32(bit_w_hi);
    uint32x4_t vw_lo = vld1q_u32(bit_w_lo);
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t v7 = vdupq_n_f32(7.0f);
    float32x4_t vh = vdupq_n_f32(0.5f);

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *zr = ctx->z_bytes + ri * row_f32_b;
        uint8_t *sign_dst = ctx->sign_out + ri * rb;
        uint8_t *ex3_dst  = (ctx->ex3_out != NULL) ? (ctx->ex3_out + ri * ex_rb) : NULL;
        uint8_t *beta_dst = ctx->beta_out + ri * 2U;
        uint8_t *f1b_dst  = ctx->f1b_out + ri * 2U;
        uint8_t *f4b_dst  = (ctx->f4b_out != NULL) ? (ctx->f4b_out + ri * 2U) : NULL;

        uint16_t cid = (ctx->dc_bytes != NULL) ? sr_load_u16_once(ctx->dc_bytes + ri * 2U) : 0xFFFFU;
        const uint8_t *cr = (ctx->c_bytes != NULL && (size_t)cid < ctx->nlist)
                          ? (ctx->c_bytes + (size_t)cid * row_f32_b) : NULL;

        float32x4_t vzs0 = vdupq_n_f32(0.0f), vzs1 = vdupq_n_f32(0.0f);
        float z_sq = 0.0f;
        float beta = 0.0f;
        if (cr != NULL) {
            float32x4_t vb0 = vdupq_n_f32(0.0f), vb1 = vdupq_n_f32(0.0f);
            for (size_t j = 0; j < dim; j += 8U) {
                float32x4_t za = sr_loadu_f32x4_neon(zr + j * 4U);
                float32x4_t zb = sr_loadu_f32x4_neon(zr + (j + 4U) * 4U);
                float32x4_t ca = sr_loadu_f32x4_neon(cr + j * 4U);
                float32x4_t cb = sr_loadu_f32x4_neon(cr + (j + 4U) * 4U);
                vzs0 = vfmaq_f32(vzs0, za, za);
                vzs1 = vfmaq_f32(vzs1, zb, zb);
                vb0  = vfmaq_f32(vb0,  za, ca);
                vb1  = vfmaq_f32(vb1,  zb, cb);
            }
            z_sq = vaddvq_f32(vaddq_f32(vzs0, vzs1));
            beta = vaddvq_f32(vaddq_f32(vb0, vb1));
        } else {
            for (size_t j = 0; j < dim; j += 8U) {
                float32x4_t za = sr_loadu_f32x4_neon(zr + j * 4U);
                float32x4_t zb = sr_loadu_f32x4_neon(zr + (j + 4U) * 4U);
                vzs0 = vfmaq_f32(vzs0, za, za);
                vzs1 = vfmaq_f32(vzs1, zb, zb);
            }
            z_sq = vaddvq_f32(vaddq_f32(vzs0, vzs1));
        }

        if (!isfinite(z_sq) || z_sq < 1e-12f) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(beta_dst, 0U);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        if (!isfinite(beta)) {
            beta = 0.0f;
        }
        sr_k_store_u16(beta_dst, sr_f32_to_fp16(beta));

        float32x4_t vrsq0 = vdupq_n_f32(0.0f), vrsq1 = vdupq_n_f32(0.0f);
        float32x4_t vrab0 = vdupq_n_f32(0.0f), vrab1 = vdupq_n_f32(0.0f);
        float32x4_t vneg_b = vdupq_n_f32(-beta);
        for (size_t jb = 0; jb < rb; ++jb) {
            size_t j = jb * 8U;
            float32x4_t ra  = sr_loadu_f32x4_neon(zr + j * 4U);
            float32x4_t rb4 = sr_loadu_f32x4_neon(zr + (j + 4U) * 4U);
            if (cr != NULL) {
                ra  = vfmaq_f32(ra,  vneg_b, sr_loadu_f32x4_neon(cr + j * 4U));
                rb4 = vfmaq_f32(rb4, vneg_b, sr_loadu_f32x4_neon(cr + (j + 4U) * 4U));
            }
            uint32x4_t ma = vcgeq_f32(ra, vzero);
            uint32x4_t mb = vcgeq_f32(rb4, vzero);
            uint32_t bval = vaddvq_u32(vandq_u32(ma, vw_hi)) | vaddvq_u32(vandq_u32(mb, vw_lo));
            sign_dst[jb] = (uint8_t)bval;
            float32x4_t aa = vabsq_f32(ra);
            float32x4_t ab = vabsq_f32(rb4);
            vrsq0 = vfmaq_f32(vrsq0, aa, aa);
            vrsq1 = vfmaq_f32(vrsq1, ab, ab);
            vrab0 = vaddq_f32(vrab0, aa);
            vrab1 = vaddq_f32(vrab1, ab);
            if (ctx->key_bits == 4 && u_buf != NULL) {
                vst1q_f32(u_buf + j,      aa);
                vst1q_f32(u_buf + j + 4U, ab);
            }
        }
        float r_sq  = vaddvq_f32(vaddq_f32(vrsq0, vrsq1));
        float r_abs = vaddvq_f32(vaddq_f32(vrab0, vrab1));

        double r_norm = sqrt((double)r_sq);
        if (!(r_norm > 1e-7) || !isfinite(r_norm)) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        double inv_norm = 1.0 / r_norm;
        double dot_1b = ((double)r_abs * inv_norm) / sqrt_d_f64;
        float f1b = (dot_1b > 1e-7 && isfinite(dot_1b)) ? (float)(r_norm / dot_1b) : 0.0f;
        if (!isfinite(f1b)) f1b = 0.0f;
        sr_k_store_u16(f1b_dst, sr_f32_to_fp16(f1b));

        if (ctx->key_bits != 4 || ex3_dst == NULL || f4b_dst == NULL || u_buf == NULL) {
            continue;
        }

        float32x4_t vinv = vdupq_n_f32((float)inv_norm);
        for (size_t j = 0; j < dim; j += 8U) {
            vst1q_f32(u_buf + j,      vmulq_f32(vld1q_f32(u_buf + j),      vinv));
            vst1q_f32(u_buf + j + 4U, vmulq_f32(vld1q_f32(u_buf + j + 4U), vinv));
        }

        float best_cos = -1.0f;
        float best_t = 2.6f * sqrt_d;
        if (ctx->search_mode == 0) {
            for (int m0 = 0; m0 < 16; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.8f + 0.16f * (float)(m0 + lane)) * sqrt_d;
                }
                sr_b_eval_4t_neon(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            float step = 0.08f * sqrt_d;
            for (int it = 0; it < 4; ++it) {
                float tm = best_t - step;
                float tp = best_t + step;
                float cm = 0.0f, cp = 0.0f;
                sr_b_eval_2t_neon(u_buf, dim, (tm > 0.5f * sqrt_d) ? tm : best_t, tp, &cm, &cp);
                if (tm > 0.5f * sqrt_d && cm > best_cos) { best_cos = cm; best_t = tm; }
                if (cp > best_cos) { best_cos = cp; best_t = tp; }
                step *= 0.5f;
            }
        } else {
            for (int m0 = 0; m0 < 8; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.88f + 0.32f * (float)(m0 + lane)) * sqrt_d;
                }
                sr_b_eval_4t_neon(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d1 = 0.08f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d1, best_t - d1, best_t + d1, best_t + 2.0f * d1};
                float cs[4];
                sr_b_eval_4t_neon(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d2 = 0.02f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d2, best_t - d2, best_t + d2, best_t + 2.0f * d2};
                float cs[4];
                sr_b_eval_4t_neon(u_buf, dim, ts[0], ts[1], ts[2], ts[3], &cs[0], &cs[1], &cs[2], &cs[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
        }

        float32x4_t vto = vdupq_n_f32(best_t);
        float32x4_t vdot0 = vdupq_n_f32(0.0f), vdot1 = vdupq_n_f32(0.0f);
        for (size_t jb = 0; jb < rb; ++jb) {
            size_t j = jb * 8U;
            float32x4_t ua = vld1q_f32(u_buf + j);
            float32x4_t ub = vld1q_f32(u_buf + j + 4U);
            float32x4_t qa_f = vrndmq_f32(vmaxq_f32(vzero, vminq_f32(vmulq_f32(ua, vto), v7)));
            float32x4_t qb_f = vrndmq_f32(vmaxq_f32(vzero, vminq_f32(vmulq_f32(ub, vto), v7)));
            vdot0 = vfmaq_f32(vdot0, ua, vaddq_f32(qa_f, vh));
            vdot1 = vfmaq_f32(vdot1, ub, vaddq_f32(qb_f, vh));
            uint32x4_t qa = vcvtq_u32_f32(qa_f);
            uint32x4_t qb = vcvtq_u32_f32(qb_f);
            uint32_t q0 = vgetq_lane_u32(qa, 0), q1 = vgetq_lane_u32(qa, 1);
            uint32_t q2 = vgetq_lane_u32(qa, 2), q3 = vgetq_lane_u32(qa, 3);
            uint32_t q4 = vgetq_lane_u32(qb, 0), q5 = vgetq_lane_u32(qb, 1);
            uint32_t q6 = vgetq_lane_u32(qb, 2), q7 = vgetq_lane_u32(qb, 3);
            uint8_t *dst3 = ex3_dst + jb * 3U;
            dst3[0] = (uint8_t)(q0 | (q1 << 3) | ((q2 & 3U) << 6));
            dst3[1] = (uint8_t)((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1U) << 7));
            dst3[2] = (uint8_t)((q5 >> 1) | (q6 << 2) | (q7 << 5));
        }
        double dot_4b_raw = (double)vaddvq_f32(vaddq_f32(vdot0, vdot1));
        double dot_4b_scaled = dot_4b_raw / sqrt_d_f64;
        float f4b = (dot_4b_scaled > 1e-7 && isfinite(dot_4b_scaled)) ? (float)(r_norm / dot_4b_scaled) : 0.0f;
        if (!isfinite(f4b)) f4b = 0.0f;
        sr_k_store_u16(f4b_dst, sr_f32_to_fp16(f4b));
    }
}
#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86

#define SR_B_AVX2_EVAL_4T(u_ptr, dim_n, t0v, t1v, t2v, t3v, cs_arr)              \
    do {                                                                          \
        __m256 _v7  = _mm256_set1_ps(7.0f);                                       \
        __m256 _vh  = _mm256_set1_ps(0.5f);                                       \
        __m256 _vt0 = _mm256_set1_ps((t0v)), _vt1 = _mm256_set1_ps((t1v));        \
        __m256 _vt2 = _mm256_set1_ps((t2v)), _vt3 = _mm256_set1_ps((t3v));        \
        __m256 _n0 = _mm256_setzero_ps(), _d0 = _mm256_setzero_ps();              \
        __m256 _n1 = _mm256_setzero_ps(), _d1 = _mm256_setzero_ps();              \
        __m256 _n2 = _mm256_setzero_ps(), _d2 = _mm256_setzero_ps();              \
        __m256 _n3 = _mm256_setzero_ps(), _d3 = _mm256_setzero_ps();              \
        for (size_t _ej = 0; _ej < (dim_n); _ej += 8U) {                          \
            __m256 _vu = _mm256_loadu_ps((u_ptr) + _ej);                          \
            __m256 _c0 = _mm256_add_ps(_mm256_floor_ps(_mm256_min_ps(_mm256_mul_ps(_vu, _vt0), _v7)), _vh); \
            __m256 _c1 = _mm256_add_ps(_mm256_floor_ps(_mm256_min_ps(_mm256_mul_ps(_vu, _vt1), _v7)), _vh); \
            __m256 _c2 = _mm256_add_ps(_mm256_floor_ps(_mm256_min_ps(_mm256_mul_ps(_vu, _vt2), _v7)), _vh); \
            __m256 _c3 = _mm256_add_ps(_mm256_floor_ps(_mm256_min_ps(_mm256_mul_ps(_vu, _vt3), _v7)), _vh); \
            _n0 = _mm256_fmadd_ps(_vu, _c0, _n0); _d0 = _mm256_fmadd_ps(_c0, _c0, _d0); \
            _n1 = _mm256_fmadd_ps(_vu, _c1, _n1); _d1 = _mm256_fmadd_ps(_c1, _c1, _d1); \
            _n2 = _mm256_fmadd_ps(_vu, _c2, _n2); _d2 = _mm256_fmadd_ps(_c2, _c2, _d2); \
            _n3 = _mm256_fmadd_ps(_vu, _c3, _n3); _d3 = _mm256_fmadd_ps(_c3, _c3, _d3); \
        }                                                                         \
        float _fn0, _fd0, _fn1, _fd1, _fn2, _fd2, _fn3, _fd3;                     \
        SR_AVX2_HSUM_PS(_n0, _fn0); SR_AVX2_HSUM_PS(_d0, _fd0);                   \
        SR_AVX2_HSUM_PS(_n1, _fn1); SR_AVX2_HSUM_PS(_d1, _fd1);                   \
        SR_AVX2_HSUM_PS(_n2, _fn2); SR_AVX2_HSUM_PS(_d2, _fd2);                   \
        SR_AVX2_HSUM_PS(_n3, _fn3); SR_AVX2_HSUM_PS(_d3, _fd3);                   \
        (cs_arr)[0] = (_fd0 > 0.0f) ? (_fn0 / sqrtf(_fd0)) : 0.0f;                \
        (cs_arr)[1] = (_fd1 > 0.0f) ? (_fn1 / sqrtf(_fd1)) : 0.0f;                \
        (cs_arr)[2] = (_fd2 > 0.0f) ? (_fn2 / sqrtf(_fd2)) : 0.0f;                \
        (cs_arr)[3] = (_fd3 > 0.0f) ? (_fn3 / sqrtf(_fd3)) : 0.0f;                \
    } while (0)

#define SR_B_AVX2_EVAL_2T(u_ptr, dim_n, t0v, t1v, cs0_out, cs1_out)               \
    do {                                                                          \
        __m256 _v7  = _mm256_set1_ps(7.0f);                                       \
        __m256 _vh  = _mm256_set1_ps(0.5f);                                       \
        __m256 _vt0 = _mm256_set1_ps((t0v)), _vt1 = _mm256_set1_ps((t1v));        \
        __m256 _n0 = _mm256_setzero_ps(), _d0 = _mm256_setzero_ps();              \
        __m256 _n1 = _mm256_setzero_ps(), _d1 = _mm256_setzero_ps();              \
        for (size_t _ej = 0; _ej < (dim_n); _ej += 8U) {                          \
            __m256 _vu = _mm256_loadu_ps((u_ptr) + _ej);                          \
            __m256 _c0 = _mm256_add_ps(_mm256_floor_ps(_mm256_min_ps(_mm256_mul_ps(_vu, _vt0), _v7)), _vh); \
            __m256 _c1 = _mm256_add_ps(_mm256_floor_ps(_mm256_min_ps(_mm256_mul_ps(_vu, _vt1), _v7)), _vh); \
            _n0 = _mm256_fmadd_ps(_vu, _c0, _n0); _d0 = _mm256_fmadd_ps(_c0, _c0, _d0); \
            _n1 = _mm256_fmadd_ps(_vu, _c1, _n1); _d1 = _mm256_fmadd_ps(_c1, _c1, _d1); \
        }                                                                         \
        float _fn0, _fd0, _fn1, _fd1;                                             \
        SR_AVX2_HSUM_PS(_n0, _fn0); SR_AVX2_HSUM_PS(_d0, _fd0);                   \
        SR_AVX2_HSUM_PS(_n1, _fn1); SR_AVX2_HSUM_PS(_d1, _fd1);                   \
        (cs0_out) = (_fd0 > 0.0f) ? (_fn0 / sqrtf(_fd0)) : 0.0f;                  \
        (cs1_out) = (_fd1 > 0.0f) ? (_fn1 / sqrtf(_fd1)) : 0.0f;                  \
    } while (0)

SR_TARGET_AVX2
static void sr_b_res_quant_range_avx2(
    const sr_b_res_quant_ctx_t *ctx, size_t r0, size_t r1, float *u_buf
) {
    size_t dim = ctx->dim;
    size_t rb = dim / 8U;
    size_t ex_rb = rb * 3U;
    size_t row_f32_b = dim * sizeof(float);
    double sqrt_d_f64 = sqrt((double)dim);
    float sqrt_d = (float)sqrt_d_f64;

    __m256 vzero = _mm256_setzero_ps();
    __m256 vabs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 v7 = _mm256_set1_ps(7.0f);
    __m256 vh = _mm256_set1_ps(0.5f);

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *zr = ctx->z_bytes + ri * row_f32_b;
        uint8_t *sign_dst = ctx->sign_out + ri * rb;
        uint8_t *ex3_dst  = (ctx->ex3_out != NULL) ? (ctx->ex3_out + ri * ex_rb) : NULL;
        uint8_t *beta_dst = ctx->beta_out + ri * 2U;
        uint8_t *f1b_dst  = ctx->f1b_out + ri * 2U;
        uint8_t *f4b_dst  = (ctx->f4b_out != NULL) ? (ctx->f4b_out + ri * 2U) : NULL;

        uint16_t cid = (ctx->dc_bytes != NULL) ? sr_load_u16_once(ctx->dc_bytes + ri * 2U) : 0xFFFFU;
        const uint8_t *cr = (ctx->c_bytes != NULL && (size_t)cid < ctx->nlist)
                          ? (ctx->c_bytes + (size_t)cid * row_f32_b) : NULL;

        __m256 vzs0 = _mm256_setzero_ps(), vzs1 = _mm256_setzero_ps();
        float z_sq = 0.0f;
        float beta = 0.0f;
        if (cr != NULL) {
            __m256 vb0 = _mm256_setzero_ps(), vb1 = _mm256_setzero_ps();
            size_t j = 0;
            for (; j + 16U <= dim; j += 16U) {
                __m256 za, zb, ca, cb;
                SR_LOADU_PS256(za, zr + j * 4U);        SR_LOADU_PS256(zb, zr + (j + 8U) * 4U);
                SR_LOADU_PS256(ca, cr + j * 4U);        SR_LOADU_PS256(cb, cr + (j + 8U) * 4U);
                vzs0 = _mm256_fmadd_ps(za, za, vzs0);   vzs1 = _mm256_fmadd_ps(zb, zb, vzs1);
                vb0  = _mm256_fmadd_ps(za, ca, vb0);    vb1  = _mm256_fmadd_ps(zb, cb, vb1);
            }
            for (; j < dim; j += 8U) {
                __m256 za, ca;
                SR_LOADU_PS256(za, zr + j * 4U);
                SR_LOADU_PS256(ca, cr + j * 4U);
                vzs0 = _mm256_fmadd_ps(za, za, vzs0);
                vb0  = _mm256_fmadd_ps(za, ca, vb0);
            }
            SR_AVX2_HSUM_PS(_mm256_add_ps(vzs0, vzs1), z_sq);
            SR_AVX2_HSUM_PS(_mm256_add_ps(vb0, vb1), beta);
        } else {
            size_t j = 0;
            for (; j + 16U <= dim; j += 16U) {
                __m256 za, zb;
                SR_LOADU_PS256(za, zr + j * 4U);
                SR_LOADU_PS256(zb, zr + (j + 8U) * 4U);
                vzs0 = _mm256_fmadd_ps(za, za, vzs0);
                vzs1 = _mm256_fmadd_ps(zb, zb, vzs1);
            }
            for (; j < dim; j += 8U) {
                __m256 za;
                SR_LOADU_PS256(za, zr + j * 4U);
                vzs0 = _mm256_fmadd_ps(za, za, vzs0);
            }
            SR_AVX2_HSUM_PS(_mm256_add_ps(vzs0, vzs1), z_sq);
        }

        if (!isfinite(z_sq) || z_sq < 1e-12f) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(beta_dst, 0U);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        if (!isfinite(beta)) {
            beta = 0.0f;
        }
        sr_k_store_u16(beta_dst, sr_f32_to_fp16(beta));

        __m256 vrsq = _mm256_setzero_ps();
        __m256 vrab = _mm256_setzero_ps();
        __m256 vneg_b = _mm256_set1_ps(-beta);
        for (size_t jb = 0; jb < rb; ++jb) {
            size_t j = jb * 8U;
            __m256 rv;
            SR_LOADU_PS256(rv, zr + j * 4U);
            if (cr != NULL) {
                __m256 cv;
                SR_LOADU_PS256(cv, cr + j * 4U);
                rv = _mm256_fmadd_ps(vneg_b, cv, rv);
            }
            uint32_t m8 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(rv, vzero, _CMP_GE_OQ));
            sign_dst[jb] = k_sr_b_bitrev8[m8 & 0xFFU];
            __m256 av = _mm256_and_ps(rv, vabs_m);
            vrsq = _mm256_fmadd_ps(av, av, vrsq);
            vrab = _mm256_add_ps(vrab, av);
            if (ctx->key_bits == 4 && u_buf != NULL) {
                _mm256_storeu_ps(u_buf + j, av);
            }
        }
        float r_sq = 0.0f, r_abs = 0.0f;
        SR_AVX2_HSUM_PS(vrsq, r_sq);
        SR_AVX2_HSUM_PS(vrab, r_abs);

        double r_norm = sqrt((double)r_sq);
        if (!(r_norm > 1e-7) || !isfinite(r_norm)) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        double inv_norm = 1.0 / r_norm;
        double dot_1b = ((double)r_abs * inv_norm) / sqrt_d_f64;
        float f1b = (dot_1b > 1e-7 && isfinite(dot_1b)) ? (float)(r_norm / dot_1b) : 0.0f;
        if (!isfinite(f1b)) f1b = 0.0f;
        sr_k_store_u16(f1b_dst, sr_f32_to_fp16(f1b));

        if (ctx->key_bits != 4 || ex3_dst == NULL || f4b_dst == NULL || u_buf == NULL) {
            continue;
        }

        __m256 vinv = _mm256_set1_ps((float)inv_norm);
        for (size_t j = 0; j < dim; j += 8U) {
            _mm256_storeu_ps(u_buf + j, _mm256_mul_ps(_mm256_loadu_ps(u_buf + j), vinv));
        }

        float best_cos = -1.0f;
        float best_t = 2.6f * sqrt_d;
        if (ctx->search_mode == 0) {
            for (int m0 = 0; m0 < 16; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.8f + 0.16f * (float)(m0 + lane)) * sqrt_d;
                }
                SR_B_AVX2_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            float step = 0.08f * sqrt_d;
            for (int it = 0; it < 4; ++it) {
                float tm = best_t - step;
                float tp = best_t + step;
                float cm = 0.0f, cp = 0.0f;
                SR_B_AVX2_EVAL_2T(u_buf, dim, (tm > 0.5f * sqrt_d) ? tm : best_t, tp, cm, cp);
                if (tm > 0.5f * sqrt_d && cm > best_cos) { best_cos = cm; best_t = tm; }
                if (cp > best_cos) { best_cos = cp; best_t = tp; }
                step *= 0.5f;
            }
        } else {
            for (int m0 = 0; m0 < 8; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.88f + 0.32f * (float)(m0 + lane)) * sqrt_d;
                }
                SR_B_AVX2_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d1 = 0.08f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d1, best_t - d1, best_t + d1, best_t + 2.0f * d1};
                float cs[4];
                SR_B_AVX2_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d2 = 0.02f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d2, best_t - d2, best_t + d2, best_t + 2.0f * d2};
                float cs[4];
                SR_B_AVX2_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
        }

        __m256 vto = _mm256_set1_ps(best_t);
        __m256 vdot = _mm256_setzero_ps();
        for (size_t jb = 0; jb < rb; ++jb) {
            size_t j = jb * 8U;
            __m256 vu = _mm256_loadu_ps(u_buf + j);
            __m256 qf = _mm256_floor_ps(_mm256_max_ps(vzero, _mm256_min_ps(_mm256_mul_ps(vu, vto), v7)));
            vdot = _mm256_fmadd_ps(vu, _mm256_add_ps(qf, vh), vdot);
            __m256i qi = _mm256_cvttps_epi32(qf);
            __m128i qlo = _mm256_castsi256_si128(qi);
            __m128i qhi = _mm256_extracti128_si256(qi, 1);
            uint32_t q0 = (uint32_t)_mm_cvtsi128_si32(qlo);
            uint32_t q1 = (uint32_t)_mm_extract_epi32(qlo, 1);
            uint32_t q2 = (uint32_t)_mm_extract_epi32(qlo, 2);
            uint32_t q3 = (uint32_t)_mm_extract_epi32(qlo, 3);
            uint32_t q4 = (uint32_t)_mm_cvtsi128_si32(qhi);
            uint32_t q5 = (uint32_t)_mm_extract_epi32(qhi, 1);
            uint32_t q6 = (uint32_t)_mm_extract_epi32(qhi, 2);
            uint32_t q7 = (uint32_t)_mm_extract_epi32(qhi, 3);
            uint8_t *dst3 = ex3_dst + jb * 3U;
            dst3[0] = (uint8_t)(q0 | (q1 << 3) | ((q2 & 3U) << 6));
            dst3[1] = (uint8_t)((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1U) << 7));
            dst3[2] = (uint8_t)((q5 >> 1) | (q6 << 2) | (q7 << 5));
        }
        float dot_4b_f = 0.0f;
        SR_AVX2_HSUM_PS(vdot, dot_4b_f);
        double dot_4b_scaled = (double)dot_4b_f / sqrt_d_f64;
        float f4b = (dot_4b_scaled > 1e-7 && isfinite(dot_4b_scaled)) ? (float)(r_norm / dot_4b_scaled) : 0.0f;
        if (!isfinite(f4b)) f4b = 0.0f;
        sr_k_store_u16(f4b_dst, sr_f32_to_fp16(f4b));
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512
#define SR_B_AVX512_EVAL_4T(u_ptr, dim_n, t0v, t1v, t2v, t3v, cs_arr)             \
    do {                                                                          \
        __m512 _v7  = _mm512_set1_ps(7.0f);                                       \
        __m512 _vh  = _mm512_set1_ps(0.5f);                                       \
        __m512 _vt0 = _mm512_set1_ps((t0v)), _vt1 = _mm512_set1_ps((t1v));        \
        __m512 _vt2 = _mm512_set1_ps((t2v)), _vt3 = _mm512_set1_ps((t3v));        \
        __m512 _n0 = _mm512_setzero_ps(), _d0 = _mm512_setzero_ps();              \
        __m512 _n1 = _mm512_setzero_ps(), _d1 = _mm512_setzero_ps();              \
        __m512 _n2 = _mm512_setzero_ps(), _d2 = _mm512_setzero_ps();              \
        __m512 _n3 = _mm512_setzero_ps(), _d3 = _mm512_setzero_ps();              \
        size_t _ej = 0;                                                           \
        for (; _ej + 16U <= (dim_n); _ej += 16U) {                                \
            __m512 _vu = _mm512_loadu_ps((u_ptr) + _ej);                          \
            __m512 _c0 = _mm512_add_ps(_mm512_roundscale_ps(_mm512_min_ps(_mm512_mul_ps(_vu, _vt0), _v7), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), _vh); \
            __m512 _c1 = _mm512_add_ps(_mm512_roundscale_ps(_mm512_min_ps(_mm512_mul_ps(_vu, _vt1), _v7), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), _vh); \
            __m512 _c2 = _mm512_add_ps(_mm512_roundscale_ps(_mm512_min_ps(_mm512_mul_ps(_vu, _vt2), _v7), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), _vh); \
            __m512 _c3 = _mm512_add_ps(_mm512_roundscale_ps(_mm512_min_ps(_mm512_mul_ps(_vu, _vt3), _v7), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), _vh); \
            _n0 = _mm512_fmadd_ps(_vu, _c0, _n0); _d0 = _mm512_fmadd_ps(_c0, _c0, _d0); \
            _n1 = _mm512_fmadd_ps(_vu, _c1, _n1); _d1 = _mm512_fmadd_ps(_c1, _c1, _d1); \
            _n2 = _mm512_fmadd_ps(_vu, _c2, _n2); _d2 = _mm512_fmadd_ps(_c2, _c2, _d2); \
            _n3 = _mm512_fmadd_ps(_vu, _c3, _n3); _d3 = _mm512_fmadd_ps(_c3, _c3, _d3); \
        }                                                                         \
        float _fn0, _fd0, _fn1, _fd1, _fn2, _fd2, _fn3, _fd3;                     \
        SR_B_AVX512_HSUM_PS(_n0, _fn0); SR_B_AVX512_HSUM_PS(_d0, _fd0);           \
        SR_B_AVX512_HSUM_PS(_n1, _fn1); SR_B_AVX512_HSUM_PS(_d1, _fd1);           \
        SR_B_AVX512_HSUM_PS(_n2, _fn2); SR_B_AVX512_HSUM_PS(_d2, _fd2);           \
        SR_B_AVX512_HSUM_PS(_n3, _fn3); SR_B_AVX512_HSUM_PS(_d3, _fd3);           \
        for (; _ej < (dim_n); ++_ej) {                                            \
            float _vu = (u_ptr)[_ej];                                             \
            float _s0 = _vu * (t0v); float _c0 = ((_s0 >= 7.0f) ? 7.0f : (float)(int)_s0) + 0.5f; \
            float _s1 = _vu * (t1v); float _c1 = ((_s1 >= 7.0f) ? 7.0f : (float)(int)_s1) + 0.5f; \
            float _s2 = _vu * (t2v); float _c2 = ((_s2 >= 7.0f) ? 7.0f : (float)(int)_s2) + 0.5f; \
            float _s3 = _vu * (t3v); float _c3 = ((_s3 >= 7.0f) ? 7.0f : (float)(int)_s3) + 0.5f; \
            _fn0 += _vu * _c0; _fd0 += _c0 * _c0;                                 \
            _fn1 += _vu * _c1; _fd1 += _c1 * _c1;                                 \
            _fn2 += _vu * _c2; _fd2 += _c2 * _c2;                                 \
            _fn3 += _vu * _c3; _fd3 += _c3 * _c3;                                 \
        }                                                                         \
        (cs_arr)[0] = (_fd0 > 0.0f) ? (_fn0 / sqrtf(_fd0)) : 0.0f;                \
        (cs_arr)[1] = (_fd1 > 0.0f) ? (_fn1 / sqrtf(_fd1)) : 0.0f;                \
        (cs_arr)[2] = (_fd2 > 0.0f) ? (_fn2 / sqrtf(_fd2)) : 0.0f;                \
        (cs_arr)[3] = (_fd3 > 0.0f) ? (_fn3 / sqrtf(_fd3)) : 0.0f;                \
    } while (0)

#define SR_B_AVX512_EVAL_2T(u_ptr, dim_n, t0v, t1v, cs0_out, cs1_out)             \
    do {                                                                          \
        __m512 _v7  = _mm512_set1_ps(7.0f);                                       \
        __m512 _vh  = _mm512_set1_ps(0.5f);                                       \
        __m512 _vt0 = _mm512_set1_ps((t0v)), _vt1 = _mm512_set1_ps((t1v));        \
        __m512 _n0 = _mm512_setzero_ps(), _d0 = _mm512_setzero_ps();              \
        __m512 _n1 = _mm512_setzero_ps(), _d1 = _mm512_setzero_ps();              \
        size_t _ej = 0;                                                           \
        for (; _ej + 16U <= (dim_n); _ej += 16U) {                                \
            __m512 _vu = _mm512_loadu_ps((u_ptr) + _ej);                          \
            __m512 _c0 = _mm512_add_ps(_mm512_roundscale_ps(_mm512_min_ps(_mm512_mul_ps(_vu, _vt0), _v7), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), _vh); \
            __m512 _c1 = _mm512_add_ps(_mm512_roundscale_ps(_mm512_min_ps(_mm512_mul_ps(_vu, _vt1), _v7), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), _vh); \
            _n0 = _mm512_fmadd_ps(_vu, _c0, _n0); _d0 = _mm512_fmadd_ps(_c0, _c0, _d0); \
            _n1 = _mm512_fmadd_ps(_vu, _c1, _n1); _d1 = _mm512_fmadd_ps(_c1, _c1, _d1); \
        }                                                                         \
        float _fn0, _fd0, _fn1, _fd1;                                             \
        SR_B_AVX512_HSUM_PS(_n0, _fn0); SR_B_AVX512_HSUM_PS(_d0, _fd0);           \
        SR_B_AVX512_HSUM_PS(_n1, _fn1); SR_B_AVX512_HSUM_PS(_d1, _fd1);           \
        for (; _ej < (dim_n); ++_ej) {                                            \
            float _vu = (u_ptr)[_ej];                                             \
            float _s0 = _vu * (t0v); float _c0 = ((_s0 >= 7.0f) ? 7.0f : (float)(int)_s0) + 0.5f; \
            float _s1 = _vu * (t1v); float _c1 = ((_s1 >= 7.0f) ? 7.0f : (float)(int)_s1) + 0.5f; \
            _fn0 += _vu * _c0; _fd0 += _c0 * _c0;                                 \
            _fn1 += _vu * _c1; _fd1 += _c1 * _c1;                                 \
        }                                                                         \
        (cs0_out) = (_fd0 > 0.0f) ? (_fn0 / sqrtf(_fd0)) : 0.0f;                  \
        (cs1_out) = (_fd1 > 0.0f) ? (_fn1 / sqrtf(_fd1)) : 0.0f;                  \
    } while (0)

SR_TARGET_AVX512
static void sr_b_res_quant_range_avx512(
    const sr_b_res_quant_ctx_t *ctx, size_t r0, size_t r1, float *u_buf
) {
    size_t dim = ctx->dim;
    size_t rb = dim / 8U;
    size_t ex_rb = rb * 3U;
    size_t row_f32_b = dim * sizeof(float);
    double sqrt_d_f64 = sqrt((double)dim);
    float sqrt_d = (float)sqrt_d_f64;

    __m512 vzero = _mm512_setzero_ps();
    __m512i vabs_i = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 v7 = _mm512_set1_ps(7.0f);
    __m512 vh = _mm512_set1_ps(0.5f);

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *zr = ctx->z_bytes + ri * row_f32_b;
        uint8_t *sign_dst = ctx->sign_out + ri * rb;
        uint8_t *ex3_dst  = (ctx->ex3_out != NULL) ? (ctx->ex3_out + ri * ex_rb) : NULL;
        uint8_t *beta_dst = ctx->beta_out + ri * 2U;
        uint8_t *f1b_dst  = ctx->f1b_out + ri * 2U;
        uint8_t *f4b_dst  = (ctx->f4b_out != NULL) ? (ctx->f4b_out + ri * 2U) : NULL;

        uint16_t cid = (ctx->dc_bytes != NULL) ? sr_load_u16_once(ctx->dc_bytes + ri * 2U) : 0xFFFFU;
        const uint8_t *cr = (ctx->c_bytes != NULL && (size_t)cid < ctx->nlist)
                          ? (ctx->c_bytes + (size_t)cid * row_f32_b) : NULL;

        __m512 vzs0 = _mm512_setzero_ps(), vzs1 = _mm512_setzero_ps();
        float z_sq = 0.0f;
        float beta = 0.0f;
        if (cr != NULL) {
            __m512 vb0 = _mm512_setzero_ps(), vb1 = _mm512_setzero_ps();
            size_t j = 0;
            for (; j + 32U <= dim; j += 32U) {
                __m512 za, zb, ca, cb;
                SR_LOADU_PS512(za, zr + j * 4U);        SR_LOADU_PS512(zb, zr + (j + 16U) * 4U);
                SR_LOADU_PS512(ca, cr + j * 4U);        SR_LOADU_PS512(cb, cr + (j + 16U) * 4U);
                vzs0 = _mm512_fmadd_ps(za, za, vzs0);   vzs1 = _mm512_fmadd_ps(zb, zb, vzs1);
                vb0  = _mm512_fmadd_ps(za, ca, vb0);    vb1  = _mm512_fmadd_ps(zb, cb, vb1);
            }
            for (; j + 16U <= dim; j += 16U) {
                __m512 za, ca;
                SR_LOADU_PS512(za, zr + j * 4U);
                SR_LOADU_PS512(ca, cr + j * 4U);
                vzs0 = _mm512_fmadd_ps(za, za, vzs0);
                vb0  = _mm512_fmadd_ps(za, ca, vb0);
            }
            SR_B_AVX512_HSUM_PS(_mm512_add_ps(vzs0, vzs1), z_sq);
            SR_B_AVX512_HSUM_PS(_mm512_add_ps(vb0, vb1), beta);
            for (; j < dim; ++j) {
                float zv = sr_load_f32(zr + j * 4U);
                float cv = sr_load_f32(cr + j * 4U);
                z_sq += zv * zv;
                beta += zv * cv;
            }
        } else {
            size_t j = 0;
            for (; j + 32U <= dim; j += 32U) {
                __m512 za, zb;
                SR_LOADU_PS512(za, zr + j * 4U);
                SR_LOADU_PS512(zb, zr + (j + 16U) * 4U);
                vzs0 = _mm512_fmadd_ps(za, za, vzs0);
                vzs1 = _mm512_fmadd_ps(zb, zb, vzs1);
            }
            for (; j + 16U <= dim; j += 16U) {
                __m512 za;
                SR_LOADU_PS512(za, zr + j * 4U);
                vzs0 = _mm512_fmadd_ps(za, za, vzs0);
            }
            SR_B_AVX512_HSUM_PS(_mm512_add_ps(vzs0, vzs1), z_sq);
            for (; j < dim; ++j) {
                float zv = sr_load_f32(zr + j * 4U);
                z_sq += zv * zv;
            }
        }

        if (!isfinite(z_sq) || z_sq < 1e-12f) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(beta_dst, 0U);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        if (!isfinite(beta)) {
            beta = 0.0f;
        }
        sr_k_store_u16(beta_dst, sr_f32_to_fp16(beta));

        __m512 vrsq = _mm512_setzero_ps();
        __m512 vrab = _mm512_setzero_ps();
        __m512 vneg_b = _mm512_set1_ps(-beta);
        size_t jb = 0;
        for (; jb + 2U <= rb; jb += 2U) {
            size_t j = jb * 8U;
            __m512 rv;
            SR_LOADU_PS512(rv, zr + j * 4U);
            if (cr != NULL) {
                __m512 cv;
                SR_LOADU_PS512(cv, cr + j * 4U);
                rv = _mm512_fmadd_ps(vneg_b, cv, rv);
            }
            __mmask16 m16 = _mm512_cmp_ps_mask(rv, vzero, _CMP_GE_OQ);
            sign_dst[jb]      = k_sr_b_bitrev8[(uint32_t)m16 & 0xFFU];
            sign_dst[jb + 1U] = k_sr_b_bitrev8[((uint32_t)m16 >> 8) & 0xFFU];
            __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(rv), vabs_i));
            vrsq = _mm512_fmadd_ps(av, av, vrsq);
            vrab = _mm512_add_ps(vrab, av);
            if (ctx->key_bits == 4 && u_buf != NULL) {
                _mm512_storeu_ps(u_buf + j, av);
            }
        }
        float r_sq = 0.0f, r_abs = 0.0f;
        SR_B_AVX512_HSUM_PS(vrsq, r_sq);
        SR_B_AVX512_HSUM_PS(vrab, r_abs);
        for (; jb < rb; ++jb) {
            uint8_t sbyte = 0U;
            for (size_t bit = 0; bit < 8U; ++bit) {
                size_t j = jb * 8U + bit;
                float zv = sr_load_f32(zr + j * 4U);
                float rv = (cr != NULL) ? (zv - beta * sr_load_f32(cr + j * 4U)) : zv;
                if (rv >= 0.0f) sbyte |= (uint8_t)(1U << (7U - bit));
                float av = fabsf(rv);
                r_sq += av * av;
                r_abs += av;
                if (ctx->key_bits == 4 && u_buf != NULL) u_buf[j] = av;
            }
            sign_dst[jb] = sbyte;
        }

        double r_norm = sqrt((double)r_sq);
        if (!(r_norm > 1e-7) || !isfinite(r_norm)) {
            memset(sign_dst, 0, rb);
            sr_k_store_u16(f1b_dst, 0U);
            if (ctx->key_bits == 4 && ex3_dst != NULL && f4b_dst != NULL) {
                memset(ex3_dst, 0, ex_rb);
                sr_k_store_u16(f4b_dst, 0U);
            }
            continue;
        }
        double inv_norm = 1.0 / r_norm;
        double dot_1b = ((double)r_abs * inv_norm) / sqrt_d_f64;
        float f1b = (dot_1b > 1e-7 && isfinite(dot_1b)) ? (float)(r_norm / dot_1b) : 0.0f;
        if (!isfinite(f1b)) f1b = 0.0f;
        sr_k_store_u16(f1b_dst, sr_f32_to_fp16(f1b));

        if (ctx->key_bits != 4 || ex3_dst == NULL || f4b_dst == NULL || u_buf == NULL) {
            continue;
        }

        float inv_nf = (float)inv_norm;
        __m512 vinv = _mm512_set1_ps(inv_nf);
        size_t jn = 0;
        for (; jn + 16U <= dim; jn += 16U) {
            _mm512_storeu_ps(u_buf + jn, _mm512_mul_ps(_mm512_loadu_ps(u_buf + jn), vinv));
        }
        for (; jn < dim; ++jn) {
            u_buf[jn] *= inv_nf;
        }

        float best_cos = -1.0f;
        float best_t = 2.6f * sqrt_d;
        if (ctx->search_mode == 0) {
            for (int m0 = 0; m0 < 16; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.8f + 0.16f * (float)(m0 + lane)) * sqrt_d;
                }
                SR_B_AVX512_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            float step = 0.08f * sqrt_d;
            for (int it = 0; it < 4; ++it) {
                float tm = best_t - step;
                float tp = best_t + step;
                float cm = 0.0f, cp = 0.0f;
                SR_B_AVX512_EVAL_2T(u_buf, dim, (tm > 0.5f * sqrt_d) ? tm : best_t, tp, cm, cp);
                if (tm > 0.5f * sqrt_d && cm > best_cos) { best_cos = cm; best_t = tm; }
                if (cp > best_cos) { best_cos = cp; best_t = tp; }
                step *= 0.5f;
            }
        } else {
            for (int m0 = 0; m0 < 8; m0 += 4) {
                float ts[4], cs[4];
                for (int lane = 0; lane < 4; ++lane) {
                    ts[lane] = (1.88f + 0.32f * (float)(m0 + lane)) * sqrt_d;
                }
                SR_B_AVX512_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d1 = 0.08f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d1, best_t - d1, best_t + d1, best_t + 2.0f * d1};
                float cs[4];
                SR_B_AVX512_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
            {
                float d2 = 0.02f * sqrt_d;
                float ts[4] = {best_t - 2.0f * d2, best_t - d2, best_t + d2, best_t + 2.0f * d2};
                float cs[4];
                SR_B_AVX512_EVAL_4T(u_buf, dim, ts[0], ts[1], ts[2], ts[3], cs);
                for (int lane = 0; lane < 4; ++lane) {
                    if (ts[lane] > 0.5f * sqrt_d && cs[lane] > best_cos) { best_cos = cs[lane]; best_t = ts[lane]; }
                }
            }
        }

        __m512 vto = _mm512_set1_ps(best_t);
        __m512 vdot = _mm512_setzero_ps();
        size_t jbf = 0;
        for (; jbf + 2U <= rb; jbf += 2U) {
            size_t j = jbf * 8U;
            __m512 vu = _mm512_loadu_ps(u_buf + j);
            __m512 qf = _mm512_roundscale_ps(
                _mm512_max_ps(vzero, _mm512_min_ps(_mm512_mul_ps(vu, vto), v7)),
                _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC
            );
            vdot = _mm512_fmadd_ps(vu, _mm512_add_ps(qf, vh), vdot);
            __m512i qi = _mm512_cvttps_epi32(qf);
            __m256i q256_0 = _mm512_castsi512_si256(qi);
            __m256i q256_1 = _mm512_extracti64x4_epi64(qi, 1);
            for (size_t half = 0; half < 2U; ++half) {
                __m256i qh = (half == 0U) ? q256_0 : q256_1;
                __m128i qlo = _mm256_castsi256_si128(qh);
                __m128i qhi = _mm256_extracti128_si256(qh, 1);
                uint32_t q0 = (uint32_t)_mm_cvtsi128_si32(qlo);
                uint32_t q1 = (uint32_t)_mm_extract_epi32(qlo, 1);
                uint32_t q2 = (uint32_t)_mm_extract_epi32(qlo, 2);
                uint32_t q3 = (uint32_t)_mm_extract_epi32(qlo, 3);
                uint32_t q4 = (uint32_t)_mm_cvtsi128_si32(qhi);
                uint32_t q5 = (uint32_t)_mm_extract_epi32(qhi, 1);
                uint32_t q6 = (uint32_t)_mm_extract_epi32(qhi, 2);
                uint32_t q7 = (uint32_t)_mm_extract_epi32(qhi, 3);
                uint8_t *dst3 = ex3_dst + (jbf + half) * 3U;
                dst3[0] = (uint8_t)(q0 | (q1 << 3) | ((q2 & 3U) << 6));
                dst3[1] = (uint8_t)((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1U) << 7));
                dst3[2] = (uint8_t)((q5 >> 1) | (q6 << 2) | (q7 << 5));
            }
        }
        float dot_4b_f = 0.0f;
        SR_B_AVX512_HSUM_PS(vdot, dot_4b_f);
        double dot_4b_raw = (double)dot_4b_f;
        for (; jbf < rb; ++jbf) {
            uint32_t qv[8];
            for (size_t bit = 0; bit < 8U; ++bit) {
                float vu = u_buf[jbf * 8U + bit];
                float sc = vu * best_t;
                uint32_t q = (sc >= 7.0f) ? 7U : ((sc <= 0.0f) ? 0U : (uint32_t)(int)sc);
                qv[bit] = q;
                dot_4b_raw += (double)vu * ((double)q + 0.5);
            }
            uint8_t *dst3 = ex3_dst + jbf * 3U;
            dst3[0] = (uint8_t)(qv[0] | (qv[1] << 3) | ((qv[2] & 3U) << 6));
            dst3[1] = (uint8_t)((qv[2] >> 2) | (qv[3] << 1) | (qv[4] << 4) | ((qv[5] & 1U) << 7));
            dst3[2] = (uint8_t)((qv[5] >> 1) | (qv[6] << 2) | (qv[7] << 5));
        }
        double dot_4b_scaled = dot_4b_raw / sqrt_d_f64;
        float f4b = (dot_4b_scaled > 1e-7 && isfinite(dot_4b_scaled)) ? (float)(r_norm / dot_4b_scaled) : 0.0f;
        if (!isfinite(f4b)) f4b = 0.0f;
        sr_k_store_u16(f4b_dst, sr_f32_to_fp16(f4b));
    }
    SR_MSVC_VZEROUPPER();
}
#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

static void sr_task_b_res_quant(void *raw, int tid, int n_threads) {
    sr_b_res_quant_ctx_t *ctx = (sr_b_res_quant_ctx_t *)raw;
    size_t r0 = 0, r1 = 0;
    sr_partition_range(ctx->n_rows, tid, n_threads, &r0, &r1);
    if (r0 >= r1) {
        return;
    }
    float *u_buf = (ctx->u_scratch != NULL) ? (ctx->u_scratch + (size_t)tid * ctx->dim) : NULL;
#if SR_ARCH_NEON
    sr_b_res_quant_range_neon(ctx, r0, r1, u_buf);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (ctx->isa == SR_ISA_AVX512) {
        sr_b_res_quant_range_avx512(ctx, r0, r1, u_buf);
    } else
#endif
    if (ctx->isa == SR_ISA_AVX2) {
        sr_b_res_quant_range_avx2(ctx, r0, r1, u_buf);
    } else {
        sr_b_res_quant_range_scalar(ctx, r0, r1, u_buf);
    }
#else
    sr_b_res_quant_range_scalar(ctx, r0, r1, u_buf);
#endif
}

/* exrabitq_residual_quantize_batch(z, cents_or_None, dc_or_None, n_rows, dim, nlist, key_bits, [search_mode=1]) */
static PyObject *py_exrabitq_residual_quantize_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *z_obj = NULL, *c_obj = Py_None, *dc_obj = Py_None;
    Py_ssize_t n_rows = 0, dim = 0, nlist = 0;
    int key_bits = 4;
    int search_mode = 1;
    if (!PyArg_ParseTuple(
            args, "OOOnnni|i:exrabitq_residual_quantize_batch",
            &z_obj, &c_obj, &dc_obj, &n_rows, &dim, &nlist, &key_bits, &search_mode)) {
        return NULL;
    }
    if (n_rows < 0 || dim < 0 || nlist < 0 || (dim % 8) != 0 || (key_bits != 1 && key_bits != 4)) {
        PyErr_SetString(
            PyExc_ValueError,
            "exrabitq_residual_quantize_batch requires n_rows>=0, dim>=0 (multiple of 8), nlist>=0, key_bits in {1,4}"
        );
        return NULL;
    }
    if (nlist > 65534) {
        PyErr_SetString(PyExc_ValueError, "nlist must be <= 65534");
        return NULL;
    }
    if (search_mode != 0 && search_mode != 1) {
        PyErr_SetString(PyExc_ValueError, "search_mode must be 0 or 1");
        return NULL;
    }

    Py_buffer z_buf, c_buf, dc_buf;
    int has_c = 0, has_dc = 0;
    if (sr_get_buffer(z_obj, &z_buf) < 0) return NULL;
    if (sr_get_opt_buffer(c_obj, &c_buf, &has_c) < 0) {
        PyBuffer_Release(&z_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(dc_obj, &dc_buf, &has_dc) < 0) {
        if (has_c) PyBuffer_Release(&c_buf);
        PyBuffer_Release(&z_buf);
        return NULL;
    }

    if ((size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (dim > 0 && (size_t)nlist > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (size_t)n_rows > SIZE_MAX / 2U) {
        PyErr_SetString(PyExc_OverflowError, "exrabitq_residual_quantize_batch size overflow");
        goto err_rel;
    }
    if ((size_t)z_buf.len < (size_t)n_rows * (size_t)dim * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "z buffer too small");
        goto err_rel;
    }
    int use_c = (has_c && has_dc && nlist > 0);
    if (use_c) {
        if ((size_t)c_buf.len < (size_t)nlist * (size_t)dim * sizeof(float) ||
            (size_t)dc_buf.len < (size_t)n_rows * sizeof(uint16_t)) {
            PyErr_SetString(PyExc_ValueError, "centroids or doc_clusters buffer too small");
            goto err_rel;
        }
    }

    size_t rb = (size_t)dim / 8U;
    size_t ex_rb = (key_bits == 4) ? (rb * 3U) : 0U;
    size_t sign_len = (size_t)n_rows * rb;
    size_t ex3_len  = (size_t)n_rows * ex_rb;
    size_t f16_len  = (size_t)n_rows * sizeof(uint16_t);
    size_t f4_len   = (key_bits == 4) ? f16_len : 0U;
    if (sign_len > (size_t)PY_SSIZE_T_MAX || ex3_len > (size_t)PY_SSIZE_T_MAX || f16_len > (size_t)PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "output buffer size overflow");
        goto err_rel;
    }

    PyObject *s_obj  = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)sign_len);
    PyObject *e_obj  = (s_obj  != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)ex3_len) : NULL;
    PyObject *b_obj  = (e_obj  != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)f16_len) : NULL;
    PyObject *f1_obj = (b_obj  != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)f16_len) : NULL;
    PyObject *f4_obj = (f1_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)f4_len)  : NULL;
    PyObject *tup    = (f4_obj != NULL) ? PyTuple_New(5) : NULL;
    if (tup == NULL) {
        Py_XDECREF(s_obj); Py_XDECREF(e_obj); Py_XDECREF(b_obj); Py_XDECREF(f1_obj); Py_XDECREF(f4_obj);
        goto err_rel;
    }

    if (n_rows == 0 || dim == 0) {
        if (f16_len > 0U) {
            memset(PyBytes_AS_STRING(b_obj), 0, f16_len);
            memset(PyBytes_AS_STRING(f1_obj), 0, f16_len);
        }
        if (f4_len > 0U) {
            memset(PyBytes_AS_STRING(f4_obj), 0, f4_len);
        }
        PyTuple_SET_ITEM(tup, 0, s_obj);
        PyTuple_SET_ITEM(tup, 1, e_obj);
        PyTuple_SET_ITEM(tup, 2, b_obj);
        PyTuple_SET_ITEM(tup, 3, f1_obj);
        PyTuple_SET_ITEM(tup, 4, f4_obj);
        if (has_dc) PyBuffer_Release(&dc_buf);
        if (has_c)  PyBuffer_Release(&c_buf);
        PyBuffer_Release(&z_buf);
        return tup;
    }

    int max_t = ((size_t)n_rows >= 256U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    float *u_scratch = NULL;
    if (key_bits == 4) {
        if ((size_t)plan_t > SIZE_MAX / ((size_t)dim * sizeof(float))) {
            plan_t = 1;
        }
        u_scratch = (float *)malloc((size_t)plan_t * (size_t)dim * sizeof(float));
        if (u_scratch == NULL) {
            Py_DECREF(s_obj); Py_DECREF(e_obj); Py_DECREF(b_obj); Py_DECREF(f1_obj); Py_DECREF(f4_obj);
            Py_DECREF(tup);
            PyErr_NoMemory();
            goto err_rel;
        }
    }

    sr_b_res_quant_ctx_t ctx;
    ctx.isa         = sr_detect_isa();
    ctx.z_bytes     = sr_buf_ptr(&z_buf);
    ctx.c_bytes     = use_c ? sr_buf_ptr(&c_buf) : NULL;
    ctx.dc_bytes    = use_c ? sr_buf_ptr(&dc_buf) : NULL;
    ctx.n_rows      = (size_t)n_rows;
    ctx.dim         = (size_t)dim;
    ctx.nlist       = use_c ? (size_t)nlist : 0U;
    ctx.key_bits    = key_bits;
    ctx.search_mode = search_mode;
    ctx.u_scratch   = u_scratch;
    ctx.sign_out    = (uint8_t *)PyBytes_AS_STRING(s_obj);
    ctx.ex3_out     = (key_bits == 4) ? (uint8_t *)PyBytes_AS_STRING(e_obj) : NULL;
    ctx.beta_out    = (uint8_t *)PyBytes_AS_STRING(b_obj);
    ctx.f1b_out     = (uint8_t *)PyBytes_AS_STRING(f1_obj);
    ctx.f4b_out     = (key_bits == 4) ? (uint8_t *)PyBytes_AS_STRING(f4_obj) : NULL;

    Py_BEGIN_ALLOW_THREADS
    int nt = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    if (nt == 1) {
        sr_task_b_res_quant(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_b_res_quant, &ctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    free(u_scratch);
    if (has_dc) PyBuffer_Release(&dc_buf);
    if (has_c)  PyBuffer_Release(&c_buf);
    PyBuffer_Release(&z_buf);
    PyTuple_SET_ITEM(tup, 0, s_obj);
    PyTuple_SET_ITEM(tup, 1, e_obj);
    PyTuple_SET_ITEM(tup, 2, b_obj);
    PyTuple_SET_ITEM(tup, 3, f1_obj);
    PyTuple_SET_ITEM(tup, 4, f4_obj);
    return tup;

err_rel:
    if (has_dc) PyBuffer_Release(&dc_buf);
    if (has_c)  PyBuffer_Release(&c_buf);
    PyBuffer_Release(&z_buf);
    return NULL;
}

/* =========================================================================
 * KERNEL B3 & B4: MT SIMD Row-Argmax (+ inline dead_mask) & Deterministic
 *                 Cluster-Partitioned SIMD Scatter-Add (1T == 8T bit-exact!)
 * ========================================================================= */

typedef struct {
    int            isa;
    const uint8_t *sims_bytes;   /* float32[n_rows, n_cols] */
    const uint8_t *dead_mask;    /* uint8[n_cols] or NULL */
    size_t         n_rows;
    size_t         n_cols;
    uint32_t       default_col;  /* 0 if no dead_mask, else first live col or 0xFFFF */
    uint8_t       *assign_out;   /* uint16[n_rows] */
    uint8_t       *best_sim_out; /* float32[n_rows] */
} sr_b_argmax_ctx_t;

#if !SR_ARCH_NEON
static void sr_b_argmax_range_scalar(
    const sr_b_argmax_ctx_t *ctx, size_t r0, size_t r1
) {
    size_t k = ctx->n_cols;
    size_t row_b = k * sizeof(float);
    float neg_inf = sr_neg_inf();
    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *row = ctx->sims_bytes + ri * row_b;
        float best_v = neg_inf;
        uint32_t best_j = ctx->default_col;
        if (ctx->dead_mask == NULL) {
            for (size_t j = 0; j < k; ++j) {
                float vj = sr_load_f32(row + j * 4U);
                if (vj > best_v) {
                    best_v = vj;
                    best_j = (uint32_t)j;
                }
            }
        } else {
            for (size_t j = 0; j < k; ++j) {
                if (ctx->dead_mask[j] == 0U) {
                    float vj = sr_load_f32(row + j * 4U);
                    if (vj > best_v) {
                        best_v = vj;
                        best_j = (uint32_t)j;
                    }
                }
            }
        }
        sr_k_store_u16(ctx->assign_out + ri * 2U, (uint16_t)best_j);
        sr_store_f32(ctx->best_sim_out + ri * 4U, best_v);
    }
}
#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON
static void sr_b_argmax_range_neon(
    const sr_b_argmax_ctx_t *ctx, size_t r0, size_t r1
) {
    size_t k = ctx->n_cols;
    size_t row_b = k * sizeof(float);
    float neg_inf = sr_neg_inf();
    const uint32_t init_j[4] = {0U, 1U, 2U, 3U};
    uint32x4_t vinit = vld1q_u32(init_j);
    uint32x4_t vstep = vdupq_n_u32(4U);

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *row = ctx->sims_bytes + ri * row_b;
        if (ri + 2U < r1) {
            SR_PREFETCH_R(ctx->sims_bytes + (ri + 2U) * row_b);
        }
        float32x4_t vmax = vdupq_n_f32(neg_inf);
        uint32x4_t vidx = vdupq_n_u32(ctx->default_col);
        uint32x4_t vcur = vinit;
        size_t j = 0;
        if (ctx->dead_mask == NULL) {
            for (; j + 4U <= k; j += 4U) {
                float32x4_t v = sr_loadu_f32x4_neon(row + j * 4U);
                uint32x4_t gt = vcgtq_f32(v, vmax);
                vmax = vbslq_f32(gt, v, vmax);
                vidx = vbslq_u32(gt, vcur, vidx);
                vcur = vaddq_u32(vcur, vstep);
            }
        } else {
            const uint8_t *dm = ctx->dead_mask;
            for (; j + 4U <= k; j += 4U) {
                uint32_t d4 = 0U;
                memcpy(&d4, dm + j, 4U);
                float32x4_t v = sr_loadu_f32x4_neon(row + j * 4U);
                uint32x4_t gt = vcgtq_f32(v, vmax);
                if (d4 != 0U) {
                    uint32_t live4[4] = {
                        dm[j + 0U] == 0U ? 0xFFFFFFFFU : 0U,
                        dm[j + 1U] == 0U ? 0xFFFFFFFFU : 0U,
                        dm[j + 2U] == 0U ? 0xFFFFFFFFU : 0U,
                        dm[j + 3U] == 0U ? 0xFFFFFFFFU : 0U
                    };
                    gt = vandq_u32(gt, vld1q_u32(live4));
                }
                vmax = vbslq_f32(gt, v, vmax);
                vidx = vbslq_u32(gt, vcur, vidx);
                vcur = vaddq_u32(vcur, vstep);
            }
        }
        float vals[4];
        uint32_t idxs[4];
        vst1q_f32(vals, vmax);
        vst1q_u32(idxs, vidx);
        float best_v = neg_inf;
        uint32_t best_j = ctx->default_col;
        for (int lane = 0; lane < 4; ++lane) {
            if (vals[lane] > best_v || (vals[lane] == best_v && vals[lane] > neg_inf && idxs[lane] < best_j)) {
                best_v = vals[lane];
                best_j = idxs[lane];
            }
        }
        for (; j < k; ++j) {
            if (ctx->dead_mask == NULL || ctx->dead_mask[j] == 0U) {
                float vj = sr_load_f32(row + j * 4U);
                if (vj > best_v) {
                    best_v = vj;
                    best_j = (uint32_t)j;
                }
            }
        }
        sr_k_store_u16(ctx->assign_out + ri * 2U, (uint16_t)best_j);
        sr_store_f32(ctx->best_sim_out + ri * 4U, best_v);
    }
}
#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86
SR_TARGET_AVX2
static void sr_b_argmax_range_avx2(
    const sr_b_argmax_ctx_t *ctx, size_t r0, size_t r1
) {
    size_t k = ctx->n_cols;
    size_t row_b = k * sizeof(float);
    float neg_inf = sr_neg_inf();
    __m256i vinit = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i vstep = _mm256_set1_epi32(8);

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *row = ctx->sims_bytes + ri * row_b;
        if (ri + 2U < r1) {
            SR_PREFETCH_R(ctx->sims_bytes + (ri + 2U) * row_b);
        }
        __m256 vmax = _mm256_set1_ps(neg_inf);
        __m256i vidx = _mm256_set1_epi32((int32_t)ctx->default_col);
        __m256i vcur = vinit;
        size_t j = 0;
        if (ctx->dead_mask == NULL) {
            for (; j + 8U <= k; j += 8U) {
                __m256 v;
                SR_LOADU_PS256(v, row + j * 4U);
                __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
                vmax = _mm256_blendv_ps(vmax, v, gt);
                vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(gt));
                vcur = _mm256_add_epi32(vcur, vstep);
            }
        } else {
            const uint8_t *dm = ctx->dead_mask;
            for (; j + 8U <= k; j += 8U) {
                uint64_t d8 = 0ULL;
                memcpy(&d8, dm + j, 8U);
                __m256 v;
                SR_LOADU_PS256(v, row + j * 4U);
                __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
                if (d8 != 0ULL) {
                    int32_t live8[8];
                    for (int lane = 0; lane < 8; ++lane) {
                        live8[lane] = (dm[j + (size_t)lane] == 0U) ? -1 : 0;
                    }
                    __m256i lmask;
                    SR_LOADU_SI256(lmask, live8);
                    gt = _mm256_and_ps(gt, _mm256_castsi256_ps(lmask));
                }
                vmax = _mm256_blendv_ps(vmax, v, gt);
                vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(gt));
                vcur = _mm256_add_epi32(vcur, vstep);
            }
        }
        /* Pure in-register 8->4->2->1 tie-breaking argmax reduction (zero stack arrays/spills) */
        __m128 vneg128 = _mm_set1_ps(neg_inf);
        __m128 vlo4 = _mm256_castps256_ps128(vmax);
        __m128 vhi4 = _mm256_extractf128_ps(vmax, 1);
        __m128i ilo4 = _mm256_castsi256_si128(vidx);
        __m128i ihi4 = _mm256_extracti128_si256(vidx, 1);
        __m128 gt4 = _mm_or_ps(
            _mm_cmpgt_ps(vhi4, vlo4),
            _mm_and_ps(
                _mm_and_ps(_mm_cmpeq_ps(vhi4, vlo4), _mm_cmpgt_ps(vhi4, vneg128)),
                _mm_castsi128_ps(_mm_cmpgt_epi32(ilo4, ihi4))
            )
        );
        vlo4 = _mm_blendv_ps(vlo4, vhi4, gt4);
        ilo4 = _mm_blendv_epi8(ilo4, ihi4, _mm_castps_si128(gt4));

        __m128 vhi2 = _mm_movehl_ps(vlo4, vlo4);
        __m128i ihi2 = _mm_shuffle_epi32(ilo4, _MM_SHUFFLE(1, 0, 3, 2));
        __m128 gt2 = _mm_or_ps(
            _mm_cmpgt_ps(vhi2, vlo4),
            _mm_and_ps(
                _mm_and_ps(_mm_cmpeq_ps(vhi2, vlo4), _mm_cmpgt_ps(vhi2, vneg128)),
                _mm_castsi128_ps(_mm_cmpgt_epi32(ilo4, ihi2))
            )
        );
        vlo4 = _mm_blendv_ps(vlo4, vhi2, gt2);
        ilo4 = _mm_blendv_epi8(ilo4, ihi2, _mm_castps_si128(gt2));

        __m128 vhi1 = _mm_shuffle_ps(vlo4, vlo4, _MM_SHUFFLE(1, 1, 1, 1));
        __m128i ihi1 = _mm_shuffle_epi32(ilo4, _MM_SHUFFLE(1, 1, 1, 1));
        __m128 gt1 = _mm_or_ps(
            _mm_cmpgt_ps(vhi1, vlo4),
            _mm_and_ps(
                _mm_and_ps(_mm_cmpeq_ps(vhi1, vlo4), _mm_cmpgt_ps(vhi1, vneg128)),
                _mm_castsi128_ps(_mm_cmpgt_epi32(ilo4, ihi1))
            )
        );
        vlo4 = _mm_blendv_ps(vlo4, vhi1, gt1);
        ilo4 = _mm_blendv_epi8(ilo4, ihi1, _mm_castps_si128(gt1));
        float best_v = _mm_cvtss_f32(vlo4);
        uint32_t best_j = (uint32_t)_mm_cvtsi128_si32(ilo4);
        for (; j < k; ++j) {
            if (ctx->dead_mask == NULL || ctx->dead_mask[j] == 0U) {
                float vj = sr_load_f32(row + j * 4U);
                if (vj > best_v) {
                    best_v = vj;
                    best_j = (uint32_t)j;
                }
            }
        }
        sr_k_store_u16(ctx->assign_out + ri * 2U, (uint16_t)best_j);
        sr_store_f32(ctx->best_sim_out + ri * 4U, best_v);
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512
SR_TARGET_AVX512
static void sr_b_argmax_range_avx512(
    const sr_b_argmax_ctx_t *ctx, size_t r0, size_t r1
) {
    size_t k = ctx->n_cols;
    size_t row_b = k * sizeof(float);
    float neg_inf = sr_neg_inf();
    __m512i vinit = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i vstep = _mm512_set1_epi32(16);

    for (size_t ri = r0; ri < r1; ++ri) {
        const uint8_t *row = ctx->sims_bytes + ri * row_b;
        if (ri + 2U < r1) {
            SR_PREFETCH_R(ctx->sims_bytes + (ri + 2U) * row_b);
        }
        __m512 vmax = _mm512_set1_ps(neg_inf);
        __m512i vidx = _mm512_set1_epi32((int32_t)ctx->default_col);
        __m512i vcur = vinit;
        size_t j = 0;
        if (ctx->dead_mask == NULL) {
            for (; j + 16U <= k; j += 16U) {
                __m512 v;
                SR_LOADU_PS512(v, row + j * 4U);
                __mmask16 gt = _mm512_cmp_ps_mask(v, vmax, _CMP_GT_OQ);
                vmax = _mm512_mask_mov_ps(vmax, gt, v);
                vidx = _mm512_mask_mov_epi32(vidx, gt, vcur);
                vcur = _mm512_add_epi32(vcur, vstep);
            }
        } else {
            const uint8_t *dm = ctx->dead_mask;
            for (; j + 16U <= k; j += 16U) {
                uint64_t dlo = 0ULL, dhi = 0ULL;
                memcpy(&dlo, dm + j, 8U);
                memcpy(&dhi, dm + j + 8U, 8U);
                __m512 v;
                SR_LOADU_PS512(v, row + j * 4U);
                __mmask16 gt;
                if ((dlo | dhi) == 0ULL) {
                    gt = _mm512_cmp_ps_mask(v, vmax, _CMP_GT_OQ);
                } else {
                    uint32_t lm = 0U;
                    for (uint32_t lane = 0U; lane < 16U; ++lane) {
                        if (dm[j + (size_t)lane] == 0U) {
                            lm |= (1U << lane);
                        }
                    }
                    gt = _mm512_mask_cmp_ps_mask((__mmask16)lm, v, vmax, _CMP_GT_OQ);
                }
                vmax = _mm512_mask_mov_ps(vmax, gt, v);
                vidx = _mm512_mask_mov_epi32(vidx, gt, vcur);
                vcur = _mm512_add_epi32(vcur, vstep);
            }
        }
        /* Pure in-register 16->8->4->2->1 tie-breaking argmax reduction (zero stack arrays/spills) */
        __m256 vneg256 = _mm256_set1_ps(neg_inf);
        __m256 vlo8 = _mm512_castps512_ps256(vmax);
        __m256 vhi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vmax), 1));
        __m256i ilo8 = _mm512_castsi512_si256(vidx);
        __m256i ihi8 = _mm512_extracti64x4_epi64(vidx, 1);
        __m256 gt8 = _mm256_or_ps(
            _mm256_cmp_ps(vhi8, vlo8, _CMP_GT_OQ),
            _mm256_and_ps(
                _mm256_and_ps(_mm256_cmp_ps(vhi8, vlo8, _CMP_EQ_OQ), _mm256_cmp_ps(vhi8, vneg256, _CMP_GT_OQ)),
                _mm256_castsi256_ps(_mm256_cmpgt_epi32(ilo8, ihi8))
            )
        );
        vlo8 = _mm256_blendv_ps(vlo8, vhi8, gt8);
        ilo8 = _mm256_blendv_epi8(ilo8, ihi8, _mm256_castps_si256(gt8));

        __m128 vneg128 = _mm_set1_ps(neg_inf);
        __m128 vlo4 = _mm256_castps256_ps128(vlo8);
        __m128 vhi4 = _mm256_extractf128_ps(vlo8, 1);
        __m128i ilo4 = _mm256_castsi256_si128(ilo8);
        __m128i ihi4 = _mm256_extracti128_si256(ilo8, 1);
        __m128 gt4 = _mm_or_ps(
            _mm_cmpgt_ps(vhi4, vlo4),
            _mm_and_ps(
                _mm_and_ps(_mm_cmpeq_ps(vhi4, vlo4), _mm_cmpgt_ps(vhi4, vneg128)),
                _mm_castsi128_ps(_mm_cmpgt_epi32(ilo4, ihi4))
            )
        );
        vlo4 = _mm_blendv_ps(vlo4, vhi4, gt4);
        ilo4 = _mm_blendv_epi8(ilo4, ihi4, _mm_castps_si128(gt4));

        __m128 vhi2 = _mm_movehl_ps(vlo4, vlo4);
        __m128i ihi2 = _mm_shuffle_epi32(ilo4, _MM_SHUFFLE(1, 0, 3, 2));
        __m128 gt2 = _mm_or_ps(
            _mm_cmpgt_ps(vhi2, vlo4),
            _mm_and_ps(
                _mm_and_ps(_mm_cmpeq_ps(vhi2, vlo4), _mm_cmpgt_ps(vhi2, vneg128)),
                _mm_castsi128_ps(_mm_cmpgt_epi32(ilo4, ihi2))
            )
        );
        vlo4 = _mm_blendv_ps(vlo4, vhi2, gt2);
        ilo4 = _mm_blendv_epi8(ilo4, ihi2, _mm_castps_si128(gt2));

        __m128 vhi1 = _mm_shuffle_ps(vlo4, vlo4, _MM_SHUFFLE(1, 1, 1, 1));
        __m128i ihi1 = _mm_shuffle_epi32(ilo4, _MM_SHUFFLE(1, 1, 1, 1));
        __m128 gt1 = _mm_or_ps(
            _mm_cmpgt_ps(vhi1, vlo4),
            _mm_and_ps(
                _mm_and_ps(_mm_cmpeq_ps(vhi1, vlo4), _mm_cmpgt_ps(vhi1, vneg128)),
                _mm_castsi128_ps(_mm_cmpgt_epi32(ilo4, ihi1))
            )
        );
        vlo4 = _mm_blendv_ps(vlo4, vhi1, gt1);
        ilo4 = _mm_blendv_epi8(ilo4, ihi1, _mm_castps_si128(gt1));
        float best_v = _mm_cvtss_f32(vlo4);
        uint32_t best_j = (uint32_t)_mm_cvtsi128_si32(ilo4);
        for (; j < k; ++j) {
            if (ctx->dead_mask == NULL || ctx->dead_mask[j] == 0U) {
                float vj = sr_load_f32(row + j * 4U);
                if (vj > best_v) {
                    best_v = vj;
                    best_j = (uint32_t)j;
                }
            }
        }
        sr_k_store_u16(ctx->assign_out + ri * 2U, (uint16_t)best_j);
        sr_store_f32(ctx->best_sim_out + ri * 4U, best_v);
    }
    SR_MSVC_VZEROUPPER();
}
#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

static void sr_task_b_argmax_rows(void *raw, int tid, int n_threads) {
    sr_b_argmax_ctx_t *ctx = (sr_b_argmax_ctx_t *)raw;
    size_t r0 = 0, r1 = 0;
    sr_partition_range(ctx->n_rows, tid, n_threads, &r0, &r1);
    if (r0 >= r1) {
        return;
    }
#if SR_ARCH_NEON
    sr_b_argmax_range_neon(ctx, r0, r1);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (ctx->isa == SR_ISA_AVX512) {
        sr_b_argmax_range_avx512(ctx, r0, r1);
    } else
#endif
    if (ctx->isa == SR_ISA_AVX2) {
        sr_b_argmax_range_avx2(ctx, r0, r1);
    } else {
        sr_b_argmax_range_scalar(ctx, r0, r1);
    }
#else
    sr_b_argmax_range_scalar(ctx, r0, r1);
#endif
}

/* argmax_rows_f32(sims_f32, n_rows, n_cols, dead_mask=None) -> (assign_u16_bytes, best_sim_f32_bytes) */
static PyObject *py_argmax_rows_f32(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *sims_obj = NULL, *dead_obj = Py_None;
    Py_ssize_t n_rows = 0, n_cols = 0;
    if (!PyArg_ParseTuple(args, "Onn|O:argmax_rows_f32", &sims_obj, &n_rows, &n_cols, &dead_obj)) {
        return NULL;
    }
    if (n_rows < 0 || n_cols < 0 || n_cols > 65534) {
        PyErr_SetString(PyExc_ValueError, "n_rows must be >= 0 and n_cols in [0, 65534]");
        return NULL;
    }
    if (n_rows > 0 && n_cols == 0) {
        PyErr_SetString(PyExc_ValueError, "n_cols must be positive when n_rows > 0");
        return NULL;
    }

    Py_buffer s_buf, d_buf;
    int has_dead = 0;
    if (sr_get_buffer(sims_obj, &s_buf) < 0) return NULL;
    if (sr_get_opt_buffer(dead_obj, &d_buf, &has_dead) < 0) {
        PyBuffer_Release(&s_buf);
        return NULL;
    }

    if ((size_t)n_cols > SIZE_MAX / sizeof(float) ||
        (n_cols > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)n_cols * sizeof(float)))) {
        PyErr_SetString(PyExc_OverflowError, "argmax_rows_f32 size overflow");
        goto err_rel;
    }
    if ((size_t)s_buf.len < (size_t)n_rows * (size_t)n_cols * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "sims buffer too small");
        goto err_rel;
    }
    if (has_dead && (size_t)d_buf.len < (size_t)n_cols) {
        PyErr_SetString(PyExc_ValueError, "dead_mask buffer smaller than n_cols");
        goto err_rel;
    }
    if ((size_t)n_rows > (size_t)PY_SSIZE_T_MAX / sizeof(float)) {
        PyErr_SetString(PyExc_OverflowError, "n_rows output overflow");
        goto err_rel;
    }

    PyObject *a_obj  = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * sizeof(uint16_t)));
    PyObject *bs_obj = (a_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * sizeof(float))) : NULL;
    PyObject *tup    = (bs_obj != NULL) ? PyTuple_New(2) : NULL;
    if (tup == NULL) {
        Py_XDECREF(a_obj);
        Py_XDECREF(bs_obj);
        goto err_rel;
    }

    if (n_rows == 0) {
        PyTuple_SET_ITEM(tup, 0, a_obj);
        PyTuple_SET_ITEM(tup, 1, bs_obj);
        if (has_dead) PyBuffer_Release(&d_buf);
        PyBuffer_Release(&s_buf);
        return tup;
    }

    /* Snapshot dead_mask if provided to avoid TOCTOU & find first live column */
    uint8_t *dead_cp = NULL;
    uint32_t default_col = 0U;
    if (has_dead) {
        dead_cp = (uint8_t *)malloc((size_t)n_cols);
        if (dead_cp == NULL) {
            Py_DECREF(a_obj);
            Py_DECREF(bs_obj);
            Py_DECREF(tup);
            PyErr_NoMemory();
            goto err_rel;
        }
        memcpy(dead_cp, sr_buf_ptr(&d_buf), (size_t)n_cols);
        default_col = 0xFFFFU;
        for (size_t c = 0; c < (size_t)n_cols; ++c) {
            if (dead_cp[c] == 0U) {
                default_col = (uint32_t)c;
                break;
            }
        }
    }

    sr_b_argmax_ctx_t ctx;
    ctx.isa          = sr_detect_isa();
    ctx.sims_bytes   = sr_buf_ptr(&s_buf);
    ctx.dead_mask    = dead_cp;
    ctx.n_rows       = (size_t)n_rows;
    ctx.n_cols       = (size_t)n_cols;
    ctx.default_col  = default_col;
    ctx.assign_out   = (uint8_t *)PyBytes_AS_STRING(a_obj);
    ctx.best_sim_out = (uint8_t *)PyBytes_AS_STRING(bs_obj);

    int max_t = ((size_t)n_rows >= 256U && (size_t)n_rows * (size_t)n_cols >= 65536U) ? SR_MAX_THREADS : 1;

    Py_BEGIN_ALLOW_THREADS
    if (default_col == 0xFFFFU) {
        /* All clusters dead -> fill unassigned sentinel + -inf cleanly */
        float ninf = sr_neg_inf();
        for (size_t ri = 0; ri < (size_t)n_rows; ++ri) {
            sr_k_store_u16(ctx.assign_out + ri * 2U, 0xFFFFU);
            sr_store_f32(ctx.best_sim_out + ri * 4U, ninf);
        }
    } else {
        int nt = sr_pool_try_begin(max_t);
        if (nt == 1) {
            sr_task_b_argmax_rows(&ctx, 0, 1);
        } else {
            sr_pool_run_locked(sr_task_b_argmax_rows, &ctx, nt);
            sr_pool_end();
        }
    }
    Py_END_ALLOW_THREADS

    free(dead_cp);
    if (has_dead) PyBuffer_Release(&d_buf);
    PyBuffer_Release(&s_buf);
    PyTuple_SET_ITEM(tup, 0, a_obj);
    PyTuple_SET_ITEM(tup, 1, bs_obj);
    return tup;

err_rel:
    if (has_dead) PyBuffer_Release(&d_buf);
    PyBuffer_Release(&s_buf);
    return NULL;
}

typedef struct {
    int             isa;
    const uint8_t  *x_bytes;     /* float32[n_rows, dim] */
    const uint32_t *row_order;   /* [n_rows] */
    const uint32_t *c_offsets;   /* [n_cols + 1] */
    size_t          dim;
    size_t          n_cols;
    uint8_t        *sums_bytes;  /* writable float32[n_cols, dim] */
    uint8_t        *cnts_bytes;  /* writable int64[n_cols] */
} sr_b_scatter_ctx_t;

#if !SR_ARCH_NEON
static void sr_b_scatter_range_scalar(
    const sr_b_scatter_ctx_t *ctx, size_t c0, size_t c1
) {
    size_t dim = ctx->dim;
    size_t row_b = dim * sizeof(float);
    for (size_t cid = c0; cid < c1; ++cid) {
        uint32_t p0 = ctx->c_offsets[cid];
        uint32_t p1 = ctx->c_offsets[cid + 1U];
        if (p0 >= p1) {
            continue;
        }
        int64_t prev_cnt = sr_load_i64(ctx->cnts_bytes + cid * sizeof(int64_t));
        sr_b_store_i64(ctx->cnts_bytes + cid * sizeof(int64_t), prev_cnt + (int64_t)(p1 - p0));
        if (dim > 0U) {
            uint8_t *dst = ctx->sums_bytes + cid * row_b;
            for (uint32_t pos = p0; pos < p1; ++pos) {
                const uint8_t *src = ctx->x_bytes + (size_t)ctx->row_order[pos] * row_b;
                for (size_t j = 0; j < dim; ++j) {
                    sr_store_f32(dst + j * 4U, sr_load_f32(dst + j * 4U) + sr_load_f32(src + j * 4U));
                }
            }
        }
    }
}
#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON
static void sr_b_scatter_range_neon(
    const sr_b_scatter_ctx_t *ctx, size_t c0, size_t c1
) {
    size_t dim = ctx->dim;
    size_t row_b = dim * sizeof(float);
    for (size_t cid = c0; cid < c1; ++cid) {
        uint32_t p0 = ctx->c_offsets[cid];
        uint32_t p1 = ctx->c_offsets[cid + 1U];
        if (p0 >= p1) {
            continue;
        }
        int64_t prev_cnt = sr_load_i64(ctx->cnts_bytes + cid * sizeof(int64_t));
        sr_b_store_i64(ctx->cnts_bytes + cid * sizeof(int64_t), prev_cnt + (int64_t)(p1 - p0));
        if (dim > 0U) {
            uint8_t *dst = ctx->sums_bytes + cid * row_b;
            for (uint32_t pos = p0; pos < p1; ++pos) {
                const uint8_t *src = ctx->x_bytes + (size_t)ctx->row_order[pos] * row_b;
                if (pos + 2U < p1) {
                    SR_PREFETCH_R(ctx->x_bytes + (size_t)ctx->row_order[pos + 2U] * row_b);
                }
                size_t j = 0;
                for (; j + 8U <= dim; j += 8U) {
                    float32x4_t da = vaddq_f32(sr_loadu_f32x4_neon(dst + j * 4U),        sr_loadu_f32x4_neon(src + j * 4U));
                    float32x4_t db = vaddq_f32(sr_loadu_f32x4_neon(dst + (j + 4U) * 4U), sr_loadu_f32x4_neon(src + (j + 4U) * 4U));
                    sr_b_storeu_f32x4_neon(dst + j * 4U,        da);
                    sr_b_storeu_f32x4_neon(dst + (j + 4U) * 4U, db);
                }
                for (; j + 4U <= dim; j += 4U) {
                    sr_b_storeu_f32x4_neon(dst + j * 4U, vaddq_f32(sr_loadu_f32x4_neon(dst + j * 4U), sr_loadu_f32x4_neon(src + j * 4U)));
                }
                for (; j < dim; ++j) {
                    sr_store_f32(dst + j * 4U, sr_load_f32(dst + j * 4U) + sr_load_f32(src + j * 4U));
                }
            }
        }
    }
}
#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86
SR_TARGET_AVX2
static void sr_b_scatter_range_avx2(
    const sr_b_scatter_ctx_t *ctx, size_t c0, size_t c1
) {
    size_t dim = ctx->dim;
    size_t row_b = dim * sizeof(float);
    for (size_t cid = c0; cid < c1; ++cid) {
        uint32_t p0 = ctx->c_offsets[cid];
        uint32_t p1 = ctx->c_offsets[cid + 1U];
        if (p0 >= p1) {
            continue;
        }
        int64_t prev_cnt = sr_load_i64(ctx->cnts_bytes + cid * sizeof(int64_t));
        sr_b_store_i64(ctx->cnts_bytes + cid * sizeof(int64_t), prev_cnt + (int64_t)(p1 - p0));
        if (dim > 0U) {
            uint8_t *dst = ctx->sums_bytes + cid * row_b;
            for (uint32_t pos = p0; pos < p1; ++pos) {
                const uint8_t *src = ctx->x_bytes + (size_t)ctx->row_order[pos] * row_b;
                if (pos + 2U < p1) {
                    SR_PREFETCH_R(ctx->x_bytes + (size_t)ctx->row_order[pos + 2U] * row_b);
                }
                size_t j = 0;
                for (; j + 16U <= dim; j += 16U) {
                    __m256 da, db, sa, sb;
                    SR_LOADU_PS256(da, dst + j * 4U);        SR_LOADU_PS256(sa, src + j * 4U);
                    SR_LOADU_PS256(db, dst + (j + 8U) * 4U); SR_LOADU_PS256(sb, src + (j + 8U) * 4U);
                    SR_B_STOREU_PS256(dst + j * 4U,        _mm256_add_ps(da, sa));
                    SR_B_STOREU_PS256(dst + (j + 8U) * 4U, _mm256_add_ps(db, sb));
                }
                for (; j + 8U <= dim; j += 8U) {
                    __m256 da, sa;
                    SR_LOADU_PS256(da, dst + j * 4U);
                    SR_LOADU_PS256(sa, src + j * 4U);
                    SR_B_STOREU_PS256(dst + j * 4U, _mm256_add_ps(da, sa));
                }
                for (; j < dim; ++j) {
                    sr_store_f32(dst + j * 4U, sr_load_f32(dst + j * 4U) + sr_load_f32(src + j * 4U));
                }
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512
SR_TARGET_AVX512
static void sr_b_scatter_range_avx512(
    const sr_b_scatter_ctx_t *ctx, size_t c0, size_t c1
) {
    size_t dim = ctx->dim;
    size_t row_b = dim * sizeof(float);
    for (size_t cid = c0; cid < c1; ++cid) {
        uint32_t p0 = ctx->c_offsets[cid];
        uint32_t p1 = ctx->c_offsets[cid + 1U];
        if (p0 >= p1) {
            continue;
        }
        int64_t prev_cnt = sr_load_i64(ctx->cnts_bytes + cid * sizeof(int64_t));
        sr_b_store_i64(ctx->cnts_bytes + cid * sizeof(int64_t), prev_cnt + (int64_t)(p1 - p0));
        if (dim > 0U) {
            uint8_t *dst = ctx->sums_bytes + cid * row_b;
            for (uint32_t pos = p0; pos < p1; ++pos) {
                const uint8_t *src = ctx->x_bytes + (size_t)ctx->row_order[pos] * row_b;
                if (pos + 2U < p1) {
                    SR_PREFETCH_R(ctx->x_bytes + (size_t)ctx->row_order[pos + 2U] * row_b);
                }
                size_t j = 0;
                for (; j + 32U <= dim; j += 32U) {
                    __m512 da, db, sa, sb;
                    SR_LOADU_PS512(da, dst + j * 4U);         SR_LOADU_PS512(sa, src + j * 4U);
                    SR_LOADU_PS512(db, dst + (j + 16U) * 4U); SR_LOADU_PS512(sb, src + (j + 16U) * 4U);
                    SR_B_STOREU_PS512(dst + j * 4U,         _mm512_add_ps(da, sa));
                    SR_B_STOREU_PS512(dst + (j + 16U) * 4U, _mm512_add_ps(db, sb));
                }
                for (; j + 16U <= dim; j += 16U) {
                    __m512 da, sa;
                    SR_LOADU_PS512(da, dst + j * 4U);
                    SR_LOADU_PS512(sa, src + j * 4U);
                    SR_B_STOREU_PS512(dst + j * 4U, _mm512_add_ps(da, sa));
                }
                for (; j < dim; ++j) {
                    sr_store_f32(dst + j * 4U, sr_load_f32(dst + j * 4U) + sr_load_f32(src + j * 4U));
                }
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}
#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

static void sr_task_b_scatter_clusters(void *raw, int tid, int n_threads) {
    sr_b_scatter_ctx_t *ctx = (sr_b_scatter_ctx_t *)raw;
    size_t c0 = 0, c1 = 0;
    sr_partition_range(ctx->n_cols, tid, n_threads, &c0, &c1);
    if (c0 >= c1) {
        return;
    }
#if SR_ARCH_NEON
    sr_b_scatter_range_neon(ctx, c0, c1);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (ctx->isa == SR_ISA_AVX512) {
        sr_b_scatter_range_avx512(ctx, c0, c1);
    } else
#endif
    if (ctx->isa == SR_ISA_AVX2) {
        sr_b_scatter_range_avx2(ctx, c0, c1);
    } else {
        sr_b_scatter_range_scalar(ctx, c0, c1);
    }
#else
    sr_b_scatter_range_scalar(ctx, c0, c1);
#endif
}

/* kmeans_argmax_scatter(sims_f32, x_f32, sums_f32_rw, counts_i64_rw, n_rows, n_cols, dim) -> (assign_u16, best_sim_f32) */
static PyObject *py_kmeans_argmax_scatter(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *sims_obj = NULL, *x_obj = NULL, *sums_obj = NULL, *cnts_obj = NULL;
    Py_ssize_t n_rows = 0, n_cols = 0, dim = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOnnn:kmeans_argmax_scatter",
            &sims_obj, &x_obj, &sums_obj, &cnts_obj, &n_rows, &n_cols, &dim)) {
        return NULL;
    }
    if (n_rows < 0 || n_cols < 0 || dim < 0 || n_cols > 65534) {
        PyErr_SetString(PyExc_ValueError, "n_rows>=0, dim>=0, and n_cols in [0, 65534] required");
        return NULL;
    }
    if (n_rows > 0 && n_cols == 0) {
        PyErr_SetString(PyExc_ValueError, "n_cols must be positive when n_rows > 0");
        return NULL;
    }
    if ((uint64_t)n_rows > (uint64_t)UINT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "n_rows exceeds uint32 range");
        return NULL;
    }

    Py_buffer s_buf, x_buf, sum_buf, cnt_buf;
    int got = 0;
    if (sr_get_buffer(sims_obj, &s_buf) < 0) return NULL;
    got = 1;
    if (sr_get_buffer(x_obj, &x_buf) < 0) goto err_rel;
    got = 2;
    if (sr_b_get_rw_buffer(sums_obj, &sum_buf) < 0) goto err_rel;
    got = 3;
    if (sr_b_get_rw_buffer(cnts_obj, &cnt_buf) < 0) goto err_rel;
    got = 4;

    if ((size_t)n_cols > SIZE_MAX / sizeof(int64_t) ||
        (size_t)dim > SIZE_MAX / sizeof(float) ||
        (n_cols > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)n_cols * sizeof(float))) ||
        (dim > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (dim > 0 && (size_t)n_cols > SIZE_MAX / ((size_t)dim * sizeof(float))) ||
        (size_t)n_rows > (size_t)PY_SSIZE_T_MAX / sizeof(float)) {
        PyErr_SetString(PyExc_OverflowError, "kmeans_argmax_scatter size overflow");
        goto err_rel;
    }
    if ((size_t)s_buf.len < (size_t)n_rows * (size_t)n_cols * sizeof(float) ||
        (size_t)x_buf.len < (size_t)n_rows * (size_t)dim * sizeof(float) ||
        (size_t)sum_buf.len < (size_t)n_cols * (size_t)dim * sizeof(float) ||
        (size_t)cnt_buf.len < (size_t)n_cols * sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "kmeans_argmax_scatter buffer too small");
        goto err_rel;
    }

    PyObject *a_obj  = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * sizeof(uint16_t)));
    PyObject *bs_obj = (a_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * sizeof(float))) : NULL;
    PyObject *tup    = (bs_obj != NULL) ? PyTuple_New(2) : NULL;
    if (tup == NULL) {
        Py_XDECREF(a_obj);
        Py_XDECREF(bs_obj);
        goto err_rel;
    }

    if (n_rows == 0) {
        PyTuple_SET_ITEM(tup, 0, a_obj);
        PyTuple_SET_ITEM(tup, 1, bs_obj);
        PyBuffer_Release(&cnt_buf);
        PyBuffer_Release(&sum_buf);
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&s_buf);
        return tup;
    }

    /* Pre-allocate all counting-sort scratch BEFORE taking g_owner_mu! */
    uint32_t *c_off = (uint32_t *)calloc((size_t)n_cols + 1U, sizeof(uint32_t));
    uint32_t *c_cur = (uint32_t *)malloc((size_t)n_cols * sizeof(uint32_t));
    uint32_t *r_ord = (uint32_t *)malloc((size_t)n_rows * sizeof(uint32_t));
    if (c_off == NULL || c_cur == NULL || r_ord == NULL) {
        free(c_off); free(c_cur); free(r_ord);
        Py_DECREF(a_obj); Py_DECREF(bs_obj); Py_DECREF(tup);
        PyErr_NoMemory();
        goto err_rel;
    }

    int isa = sr_detect_isa();
    uint8_t *a_bytes = (uint8_t *)PyBytes_AS_STRING(a_obj);

    sr_b_argmax_ctx_t actx;
    actx.isa          = isa;
    actx.sims_bytes   = sr_buf_ptr(&s_buf);
    actx.dead_mask    = NULL;
    actx.n_rows       = (size_t)n_rows;
    actx.n_cols       = (size_t)n_cols;
    actx.default_col  = 0U;
    actx.assign_out   = a_bytes;
    actx.best_sim_out = (uint8_t *)PyBytes_AS_STRING(bs_obj);

    sr_b_scatter_ctx_t sctx;
    sctx.isa        = isa;
    sctx.x_bytes    = sr_buf_ptr(&x_buf);
    sctx.row_order  = r_ord;
    sctx.c_offsets  = c_off;
    sctx.dim        = (size_t)dim;
    sctx.n_cols     = (size_t)n_cols;
    sctx.sums_bytes = (uint8_t *)sum_buf.buf;
    sctx.cnts_bytes = (uint8_t *)cnt_buf.buf;

    int max_t = ((size_t)n_rows >= 256U) ? SR_MAX_THREADS : 1;

    Py_BEGIN_ALLOW_THREADS
    int nt = sr_pool_try_begin(max_t);
    if (nt == 1) {
        sr_task_b_argmax_rows(&actx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_b_argmax_rows, &actx, nt);
    }

    /* Stable O(n_rows + n_cols) counting sort -> strictly ascending row order per cluster */
    for (size_t ri = 0; ri < (size_t)n_rows; ++ri) {
        uint16_t cid = sr_k_load_u16(a_bytes + ri * 2U);
        if ((size_t)cid < (size_t)n_cols) {
            c_off[(size_t)cid + 1U]++;
        }
    }
    for (size_t c = 0; c < (size_t)n_cols; ++c) {
        c_off[c + 1U] += c_off[c];
        c_cur[c] = c_off[c];
    }
    for (size_t ri = 0; ri < (size_t)n_rows; ++ri) {
        uint16_t cid = sr_k_load_u16(a_bytes + ri * 2U);
        if ((size_t)cid < (size_t)n_cols) {
            r_ord[c_cur[cid]++] = (uint32_t)ri;
        }
    }

    if (nt == 1) {
        sr_task_b_scatter_clusters(&sctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_b_scatter_clusters, &sctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    free(c_off);
    free(c_cur);
    free(r_ord);
    PyBuffer_Release(&cnt_buf);
    PyBuffer_Release(&sum_buf);
    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&s_buf);
    PyTuple_SET_ITEM(tup, 0, a_obj);
    PyTuple_SET_ITEM(tup, 1, bs_obj);
    return tup;

err_rel:
    if (got >= 4) PyBuffer_Release(&cnt_buf);
    if (got >= 3) PyBuffer_Release(&sum_buf);
    if (got >= 2) PyBuffer_Release(&x_buf);
    if (got >= 1) PyBuffer_Release(&s_buf);
    return NULL;
}

/* =========================================================================
 * KERNEL B5: O(N) Stable Counting Sort + Block-Balanced MT FastScan CSR Pack
 *   Directly packs packed_sign[doc_ids] into 32-vector FastScan blocks
 *   (supports nlist=1 AND skewed multi-cluster parallelization evenly!).
 * ========================================================================= */

typedef struct {
    const uint8_t  *sp_bytes;      /* uint8[n_docs, row_bytes] */
    const uint8_t  *beta_bytes;    /* fp16[n_docs] */
    const uint8_t  *f1b_bytes;     /* fp16[n_docs] */
    const int32_t  *doc_ids;       /* [m_assigned] */
    const int64_t  *offsets;       /* [nlist + 1] */
    const int64_t  *blk_prefix;    /* [nlist + 1], blk_prefix[nlist] == total_blks */
    size_t          nlist;
    size_t          row_bytes;
    size_t          total_blks;
    uint8_t        *fs_out;        /* [total_blks * row_bytes * 32] */
    uint8_t        *ivf_beta_out;  /* fp16[m_assigned] */
    uint8_t        *ivf_f1b_out;   /* fp16[m_assigned] */
    uint8_t        *d2p_out;       /* int32[n_docs] */
} sr_b_fs_csr_ctx_t;

static void sr_task_b_fastscan_ivf(void *raw, int tid, int n_threads) {
    sr_b_fs_csr_ctx_t *ctx = (sr_b_fs_csr_ctx_t *)raw;
    size_t gb0 = 0, gb1 = 0;
    sr_partition_range(ctx->total_blks, tid, n_threads, &gb0, &gb1);
    if (gb0 >= gb1) {
        return;
    }

    size_t rb = ctx->row_bytes;
    size_t blk_stride = rb * 32U;
    size_t nlist = ctx->nlist;

    /* Binary search starting cluster cid where blk_prefix[cid] <= gb0 < blk_prefix[cid + 1] */
    size_t lo = 0U, hi = nlist;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if ((size_t)ctx->blk_prefix[mid + 1U] <= gb0) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    size_t cid = lo;

    for (size_t gb = gb0; gb < gb1; ++gb) {
        while (cid < nlist && gb >= (size_t)ctx->blk_prefix[cid + 1U]) {
            ++cid;
        }
        if (cid >= nlist) {
            break;
        }
        int64_t r0 = ctx->offsets[cid];
        int64_t r1 = ctx->offsets[cid + 1U];
        size_t n_c = (size_t)(r1 - r0);
        size_t local_blk = gb - (size_t)ctx->blk_prefix[cid];
        size_t base = local_blk * 32U;
        size_t end_k = (base + 32U < n_c) ? (base + 32U) : n_c;

        /* Copy per-doc ivf_beta, ivf_f1b, and write doc_to_pos for the <=32 rows in this block */
        for (size_t k = base; k < end_k; ++k) {
            size_t pos = (size_t)r0 + k;
            int32_t did = ctx->doc_ids[pos];
            size_t udid = (size_t)did;
            sr_k_store_u16(ctx->ivf_beta_out + pos * 2U, sr_k_load_u16(ctx->beta_bytes + udid * 2U));
            sr_k_store_u16(ctx->ivf_f1b_out  + pos * 2U, sr_k_load_u16(ctx->f1b_bytes  + udid * 2U));
            sr_b_store_i32(ctx->d2p_out + udid * sizeof(int32_t), (int32_t)pos);
        }

        if (rb == 0U) {
            continue;
        }

        uint8_t *blk = ctx->fs_out + gb * blk_stride;
        const uint8_t *ptrs0[16];
        const uint8_t *ptrs1[16];
        for (size_t j = 0; j < 16U; ++j) {
            ptrs0[j] = (base + j < n_c)
                     ? (ctx->sp_bytes + (size_t)ctx->doc_ids[(size_t)r0 + base + j] * rb) : NULL;
            ptrs1[j] = (base + 16U + j < n_c)
                     ? (ctx->sp_bytes + (size_t)ctx->doc_ids[(size_t)r0 + base + 16U + j] * rb) : NULL;
        }
        for (size_t jb = 0; jb < rb; ++jb) {
            uint8_t *g_hi = blk + (2U * jb) * 16U;
            uint8_t *g_lo = blk + (2U * jb + 1U) * 16U;
            for (size_t j = 0; j < 16U; ++j) {
                uint8_t b0 = (ptrs0[j] != NULL) ? ptrs0[j][jb] : 0U;
                uint8_t b1 = (ptrs1[j] != NULL) ? ptrs1[j][jb] : 0U;
                g_hi[j] = (uint8_t)(((b0 >> 4) & 0x0FU) | (b1 & 0xF0U));
                g_lo[j] = (uint8_t)((b0 & 0x0FU) | ((b1 & 0x0FU) << 4));
            }
        }
    }
}

/* fastscan_build_ivf_csr(sp_u8, beta_f16, f1b_f16, dc_u16, n_docs, row_bytes, nlist)
 *   -> (offsets_i64, blk_starts_i64, doc_ids_i32, ivf_beta_f16, ivf_f1b_f16, doc_to_pos_i32, fastscan_blocks_u8) */
static PyObject *py_fastscan_build_ivf_csr(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *sp_obj = NULL, *beta_obj = NULL, *f1b_obj = NULL, *dc_obj = NULL;
    Py_ssize_t n_docs = 0, row_bytes = 0, nlist = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOnnn:fastscan_build_ivf_csr",
            &sp_obj, &beta_obj, &f1b_obj, &dc_obj, &n_docs, &row_bytes, &nlist)) {
        return NULL;
    }
    if (n_docs < 0 || row_bytes < 0 || nlist < 0 || nlist > 65534) {
        PyErr_SetString(PyExc_ValueError, "n_docs>=0, row_bytes>=0, and nlist in [0, 65534] required");
        return NULL;
    }
    if ((int64_t)n_docs > (int64_t)INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "n_docs exceeds int32 range");
        return NULL;
    }

    Py_buffer sp_buf, beta_buf, f1b_buf, dc_buf;
    int got = 0;
    if (sr_get_buffer(sp_obj, &sp_buf) < 0) return NULL;
    got = 1;
    if (sr_get_buffer(beta_obj, &beta_buf) < 0) goto err_rel;
    got = 2;
    if (sr_get_buffer(f1b_obj, &f1b_buf) < 0) goto err_rel;
    got = 3;
    if (sr_get_buffer(dc_obj, &dc_buf) < 0) goto err_rel;
    got = 4;

    if ((row_bytes > 0 && (size_t)n_docs > SIZE_MAX / (size_t)row_bytes) ||
        (size_t)n_docs > SIZE_MAX / sizeof(int32_t) ||
        (size_t)nlist > (SIZE_MAX / sizeof(int64_t)) - 1U) {
        PyErr_SetString(PyExc_OverflowError, "fastscan_build_ivf_csr size overflow");
        goto err_rel;
    }
    if ((size_t)sp_buf.len < (size_t)n_docs * (size_t)row_bytes ||
        (size_t)beta_buf.len < (size_t)n_docs * sizeof(uint16_t) ||
        (size_t)f1b_buf.len < (size_t)n_docs * sizeof(uint16_t) ||
        (size_t)dc_buf.len < (size_t)n_docs * sizeof(uint16_t)) {
        PyErr_SetString(PyExc_ValueError, "fastscan_build_ivf_csr input buffer too small");
        goto err_rel;
    }

    /* Snapshot doc_clusters & compute offsets/block counts before releasing GIL (zero TOCTOU) */
    uint16_t *dc_cp = (n_docs > 0) ? (uint16_t *)malloc((size_t)n_docs * sizeof(uint16_t)) : NULL;
    int64_t *offs_cp = (int64_t *)calloc((size_t)nlist + 1U, sizeof(int64_t));
    int64_t *blk_pref = (int64_t *)calloc((size_t)nlist + 1U, sizeof(int64_t));
    int64_t *cur_pos = (nlist > 0) ? (int64_t *)malloc((size_t)nlist * sizeof(int64_t)) : NULL;
    if ((n_docs > 0 && dc_cp == NULL) || offs_cp == NULL || blk_pref == NULL || (nlist > 0 && cur_pos == NULL)) {
        free(dc_cp); free(offs_cp); free(blk_pref); free(cur_pos);
        PyErr_NoMemory();
        goto err_rel;
    }
    if (n_docs > 0) {
        memcpy(dc_cp, sr_buf_ptr(&dc_buf), (size_t)n_docs * sizeof(uint16_t));
        for (size_t i = 0; i < (size_t)n_docs; ++i) {
            uint16_t cid = dc_cp[i];
            if ((size_t)cid < (size_t)nlist) {
                offs_cp[(size_t)cid + 1U]++;
            }
        }
    }

    int64_t total_blks = 0;
    for (size_t c = 0; c < (size_t)nlist; ++c) {
        int64_t cnt = offs_cp[c + 1U];
        blk_pref[c] = total_blks;
        total_blks += (cnt + 31) / 32;
        offs_cp[c + 1U] += offs_cp[c];
        cur_pos[c] = offs_cp[c];
    }
    blk_pref[nlist] = total_blks;
    int64_t m_ass = offs_cp[nlist];

    size_t fs_bytes = 0U;
    if (total_blks > 0 && row_bytes > 0) {
        if ((size_t)row_bytes > SIZE_MAX / 32U ||
            (size_t)total_blks > SIZE_MAX / ((size_t)row_bytes * 32U)) {
            free(dc_cp); free(offs_cp); free(blk_pref); free(cur_pos);
            PyErr_SetString(PyExc_OverflowError, "fastscan_blocks size overflow");
            goto err_rel;
        }
        fs_bytes = (size_t)total_blks * (size_t)row_bytes * 32U;
    }
    if (fs_bytes > (size_t)PY_SSIZE_T_MAX ||
        ((size_t)nlist + 1U) * sizeof(int64_t) > (size_t)PY_SSIZE_T_MAX ||
        (size_t)n_docs * sizeof(int32_t) > (size_t)PY_SSIZE_T_MAX ||
        (size_t)m_ass * sizeof(int32_t) > (size_t)PY_SSIZE_T_MAX) {
        free(dc_cp); free(offs_cp); free(blk_pref); free(cur_pos);
        PyErr_SetString(PyExc_OverflowError, "fastscan_build_ivf_csr output size overflow");
        goto err_rel;
    }

    int32_t *dids_cp = (m_ass > 0) ? (int32_t *)malloc((size_t)m_ass * sizeof(int32_t)) : NULL;
    if (m_ass > 0 && dids_cp == NULL) {
        free(dc_cp); free(offs_cp); free(blk_pref); free(cur_pos);
        PyErr_NoMemory();
        goto err_rel;
    }

    PyObject *off_o  = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(((size_t)nlist + 1U) * sizeof(int64_t)));
    PyObject *bs_o   = (off_o  != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)nlist * sizeof(int64_t))) : NULL;
    PyObject *dids_o = (bs_o   != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)m_ass * sizeof(int32_t))) : NULL;
    PyObject *ib_o   = (dids_o != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)m_ass * sizeof(uint16_t))) : NULL;
    PyObject *if1_o  = (ib_o   != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)m_ass * sizeof(uint16_t))) : NULL;
    PyObject *d2p_o  = (if1_o  != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_docs * sizeof(int32_t))) : NULL;
    PyObject *fs_o   = (d2p_o  != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)fs_bytes) : NULL;
    PyObject *tup    = (fs_o   != NULL) ? PyTuple_New(7) : NULL;
    if (tup == NULL) {
        Py_XDECREF(off_o); Py_XDECREF(bs_o); Py_XDECREF(dids_o);
        Py_XDECREF(ib_o); Py_XDECREF(if1_o); Py_XDECREF(d2p_o); Py_XDECREF(fs_o);
        free(dids_cp); free(dc_cp); free(offs_cp); free(blk_pref); free(cur_pos);
        goto err_rel;
    }

    memcpy(PyBytes_AS_STRING(off_o), offs_cp, ((size_t)nlist + 1U) * sizeof(int64_t));
    if (nlist > 0) {
        memcpy(PyBytes_AS_STRING(bs_o), blk_pref, (size_t)nlist * sizeof(int64_t));
    }

    sr_b_fs_csr_ctx_t ctx;
    ctx.sp_bytes     = sr_buf_ptr(&sp_buf);
    ctx.beta_bytes   = sr_buf_ptr(&beta_buf);
    ctx.f1b_bytes    = sr_buf_ptr(&f1b_buf);
    ctx.doc_ids      = dids_cp;
    ctx.offsets      = offs_cp;
    ctx.blk_prefix   = blk_pref;
    ctx.nlist        = (size_t)nlist;
    ctx.row_bytes    = (size_t)row_bytes;
    ctx.total_blks   = (size_t)total_blks;
    ctx.fs_out       = (uint8_t *)PyBytes_AS_STRING(fs_o);
    ctx.ivf_beta_out = (uint8_t *)PyBytes_AS_STRING(ib_o);
    ctx.ivf_f1b_out  = (uint8_t *)PyBytes_AS_STRING(if1_o);
    ctx.d2p_out      = (uint8_t *)PyBytes_AS_STRING(d2p_o);

    uint8_t *dids_dst = (uint8_t *)PyBytes_AS_STRING(dids_o);
    int max_t = (total_blks >= 32 && m_ass >= 1024) ? SR_MAX_THREADS : 1;

    Py_BEGIN_ALLOW_THREADS
    /* Initialize doc_to_pos to -1 for all docs (unassigned remain -1) */
    if (n_docs > 0) {
        memset(ctx.d2p_out, 0xFF, (size_t)n_docs * sizeof(int32_t));
    }
    /* Stable O(N) counting-sort scatter of assigned doc IDs */
    if (m_ass > 0 && dc_cp != NULL && dids_cp != NULL) {
        for (size_t i = 0; i < (size_t)n_docs; ++i) {
            uint16_t cid = dc_cp[i];
            if ((size_t)cid < (size_t)nlist) {
                dids_cp[cur_pos[cid]++] = (int32_t)i;
            }
        }
        memcpy(dids_dst, dids_cp, (size_t)m_ass * sizeof(int32_t));

        int nt = sr_pool_try_begin(max_t);
        if (nt == 1) {
            sr_task_b_fastscan_ivf(&ctx, 0, 1);
        } else {
            sr_pool_run_locked(sr_task_b_fastscan_ivf, &ctx, nt);
            sr_pool_end();
        }
    }
    Py_END_ALLOW_THREADS

    free(dids_cp);
    free(dc_cp);
    free(offs_cp);
    free(blk_pref);
    free(cur_pos);
    PyBuffer_Release(&dc_buf);
    PyBuffer_Release(&f1b_buf);
    PyBuffer_Release(&beta_buf);
    PyBuffer_Release(&sp_buf);

    PyTuple_SET_ITEM(tup, 0, off_o);
    PyTuple_SET_ITEM(tup, 1, bs_o);
    PyTuple_SET_ITEM(tup, 2, dids_o);
    PyTuple_SET_ITEM(tup, 3, ib_o);
    PyTuple_SET_ITEM(tup, 4, if1_o);
    PyTuple_SET_ITEM(tup, 5, d2p_o);
    PyTuple_SET_ITEM(tup, 6, fs_o);
    return tup;

err_rel:
    if (got >= 4) PyBuffer_Release(&dc_buf);
    if (got >= 3) PyBuffer_Release(&f1b_buf);
    if (got >= 2) PyBuffer_Release(&beta_buf);
    if (got >= 1) PyBuffer_Release(&sp_buf);
    return NULL;
}

#endif /* SIMERON_FAST_CPU_BUILD_H */
