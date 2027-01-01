/*
 * simeron_recall/_fast_cpu.c
 *
 * Portable, zero-external-dependency, hardened multi-threaded C99 Python C-API
 * SIMD kernels for simeron-recall v1.0.0:
 *   1. hamming_scan_topk               (parallel exact Hamming scan + inline max-heap top-k)
 *   2. hamming_scan_slices_topk        (parallel work-balanced IVF slice + delta Hamming scan)
 *   3. rabitq4_score_candidates        (parallel prefetched 4-bit asymmetric RaBitQ scorer)
 *   4. rabitq1_score_candidates        (parallel L1 nibble-LUT 1-bit asymmetric RaBitQ scorer)
 *   5. lexbloom_bitsliced_scan         (zero-mmap L1-chunked parallel uint64 LexBloom + IDF + top-k)
 *   6. lexbloom_score_candidates_split (GIL-free exact C split word/code candidate scorer)
 *   7. matvec_f32                      (parallel SIMD FMA matrix-vector multiply)
 *   8. matvec_topk_f32                 (parallel SIMD FMA dot-product + inline top-k)
 *   9. simd_backend / get_num_threads / set_num_threads
 *
 * Compiles cleanly with zero warnings (-Wall -Wextra -Wcast-align) on:
 *   - Linux x86_64 GCC/Clang (portable <cpuid.h> + xgetbv: AVX-512 VPOPCNTDQ -> AVX2/FMA -> scalar)
 *   - macOS ARM64 Clang      (ARMv8 NEON vcntq_u8 / vfmaq_f32, pthreads)
 *   - Windows x86_64 MSVC    (__cpuidex + _xgetbv, SRWLOCK + CONDITION_VARIABLE)
 *   - Any generic C99 CPU    (portable SWAR popcount + De Bruijn ctz64 fallback)
 *
 * Safety & concurrency guarantees:
 *   - Static OS synchronization primitives (never destroyed during Py_AtExit).
 *   - Single atomic lifecycle state (UNINIT -> READY -> SHUTDOWN; never resurrected).
 *   - Non-blocking owner_mu trylock: concurrent Python callers fall back cleanly to inline
 *     execution with zero lock contention and zero core oversubscription.
 *   - Zero heap allocations while holding pool ownership (prevents fork/allocator ABBA).
 *   - Snapshot of all validated index buffers before GIL release (zero TOCTOU).
 *   - Byte-wise memcpy loads/stores on all raw Py_buffer pointers (zero alignment/aliasing UB).
 *   - Strict POSIX async-signal-safe pthread_atfork child reset.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#if !defined(_WIN32_WINNT) || (_WIN32_WINNT < 0x0601)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#if !defined(WINVER) || (WINVER < 0x0601)
#undef WINVER
#define WINVER 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#ifdef _MSC_VER
#include <intrin.h>
#endif

/* -------------------------------------------------------------------------
 * Compiler / ISA portability macros
 * ------------------------------------------------------------------------- */

#ifdef _MSC_VER
#define SR_INLINE __inline
#define SR_NOINLINE __declspec(noinline)
#define SR_ALIGN64 __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
#define SR_INLINE inline
#define SR_NOINLINE __attribute__((noinline))
#define SR_ALIGN64 __attribute__((aligned(64)))
#else
#define SR_INLINE inline
#define SR_NOINLINE
#define SR_ALIGN64
#endif

#if defined(__aarch64__) && !defined(_MSC_VER) && !defined(SR_FORCE_SCALAR)
#include <arm_neon.h>
#define SR_ARCH_NEON 1
#define SR_ARCH_X86 0
#define SR_X86_GCC_STYLE 0
#define SR_X86_MSVC_STYLE 0
#define SR_HAVE_AVX512 0
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(SR_FORCE_SCALAR)
#include <cpuid.h>
#include <immintrin.h>
#define SR_ARCH_NEON 0
#define SR_ARCH_X86 1
#define SR_X86_GCC_STYLE 1
#define SR_X86_MSVC_STYLE 0
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
    (defined(__clang__) && __clang_major__ >= 10)
#define SR_HAVE_AVX512 1
#else
#define SR_HAVE_AVX512 0
#endif
#define SR_TARGET_AVX2 __attribute__((target("avx2,fma,popcnt"), noinline))
#define SR_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vpopcntdq,avx2,fma,popcnt"), noinline))
#elif defined(_MSC_VER) && defined(_M_X64) && !defined(SR_FORCE_SCALAR)
#include <immintrin.h>
#define SR_ARCH_NEON 0
#define SR_ARCH_X86 1
#define SR_X86_GCC_STYLE 0
#define SR_X86_MSVC_STYLE 1
#if defined(__clang__)
#if __clang_major__ >= 10
#define SR_HAVE_AVX512 1
#else
#define SR_HAVE_AVX512 0
#endif
#define SR_TARGET_AVX2 __attribute__((target("avx2,fma,popcnt"), noinline))
#define SR_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vpopcntdq,avx2,fma,popcnt"), noinline))
#else
#if _MSC_VER >= 1924
#define SR_HAVE_AVX512 1
#else
#define SR_HAVE_AVX512 0
#endif
#define SR_TARGET_AVX2 __declspec(noinline)
#define SR_TARGET_AVX512 __declspec(noinline)
#endif
#else
#define SR_ARCH_NEON 0
#define SR_ARCH_X86 0
#define SR_X86_GCC_STYLE 0
#define SR_X86_MSVC_STYLE 0
#define SR_HAVE_AVX512 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SR_PREFETCH_R(addr) __builtin_prefetch((const void *)(addr), 0, 1)
#elif defined(_MSC_VER) && defined(_M_X64)
#define SR_PREFETCH_R(addr) _mm_prefetch((const char *)(addr), _MM_HINT_T0)
#else
#define SR_PREFETCH_R(addr) ((void)0)
#endif

#if SR_ARCH_X86 && SR_X86_MSVC_STYLE && !defined(__clang__)
#define SR_MSVC_VZEROUPPER() _mm256_zeroupper()
#else
#define SR_MSVC_VZEROUPPER() ((void)0)
#endif

/* Safe unaligned SIMD loads (zero alignment/strict-aliasing UB, zero -Wcast-align,
 * and zero &vec stack spills that trigger GCC AVX-512/AVX2 aligned vmovdqa faults under ASan) */
#define SR_LOADU_SI128(dst, ptr) do { memcpy(&(dst), (ptr), 16); } while (0)
#if SR_ARCH_X86
#define SR_LOADU_SI256(dst, ptr) do { float _sr_t[8]; memcpy(_sr_t, (ptr), 32); (dst) = _mm256_castps_si256(_mm256_loadu_ps(_sr_t)); } while (0)
#define SR_LOADU_PS256(dst, ptr) do { float _sr_t[8]; memcpy(_sr_t, (ptr), 32); (dst) = _mm256_loadu_ps(_sr_t); } while (0)
#else
#define SR_LOADU_SI256(dst, ptr) do { memcpy(&(dst), (ptr), 32); } while (0)
#define SR_LOADU_PS256(dst, ptr) do { memcpy(&(dst), (ptr), 32); } while (0)
#endif
#if SR_ARCH_X86 && SR_HAVE_AVX512
#define SR_LOADU_SI512(dst, ptr) do { (dst) = _mm512_loadu_si512((const void *)(ptr)); } while (0)
#define SR_LOADU_PS512(dst, ptr) do { (dst) = _mm512_loadu_ps((const void *)(ptr)); } while (0)
#else
#define SR_LOADU_SI512(dst, ptr) do { memcpy(&(dst), (ptr), 64); } while (0)
#define SR_LOADU_PS512(dst, ptr) do { memcpy(&(dst), (ptr), 64); } while (0)
#endif

enum {
    SR_ISA_SCALAR = 0,
    SR_ISA_NEON   = 1,
    SR_ISA_AVX2   = 2,
    SR_ISA_AVX512 = 3
};

/* -------------------------------------------------------------------------
 * Cross-platform OS primitives, atomics, and once-init (32-bit & 64-bit safe)
 * ------------------------------------------------------------------------- */

#define SR_MAX_THREADS 32
#define SR_DEFAULT_MAX_THREADS 8
#define SR_WORKER_SPIN_ITERS 2048
#define SR_CALLER_SPIN_ITERS 4096

static SR_INLINE void sr_cpu_pause(void) {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    (void)0;
#endif
}

#ifdef _WIN32

typedef SRWLOCK sr_mutex_t;
typedef CONDITION_VARIABLE sr_cond_t;
typedef HANDLE sr_thread_t;
typedef volatile LONG sr_atomic_i32_t;
typedef volatile LONG sr_atomic_u32_t;

#define SR_MUTEX_INIT_VAL SRWLOCK_INIT
#define SR_COND_INIT_VAL  CONDITION_VARIABLE_INIT

static SR_INLINE void sr_mutex_lock(sr_mutex_t *m) { AcquireSRWLockExclusive(m); }
static SR_INLINE int  sr_mutex_trylock(sr_mutex_t *m) { return TryAcquireSRWLockExclusive(m) != 0; }
static SR_INLINE void sr_mutex_unlock(sr_mutex_t *m) { ReleaseSRWLockExclusive(m); }
static SR_INLINE int  sr_cond_wait(sr_cond_t *c, sr_mutex_t *m) {
    return SleepConditionVariableSRW(c, m, INFINITE, 0) ? 0 : -1;
}
static SR_INLINE void sr_cond_signal(sr_cond_t *c) { WakeConditionVariable(c); }
static SR_INLINE void sr_cond_broadcast(sr_cond_t *c) { WakeAllConditionVariable(c); }

/* Read-only acquire loads for spin loops (no LOCK CMPXCHG cacheline bouncing;
 * hardware acquire barriers emitted on weakly ordered Windows ARM64/ARM). */
static SR_INLINE int32_t sr_atomic_load_i32_acq(const sr_atomic_i32_t *p) {
#if defined(_MSC_VER)
    int32_t v = (int32_t)__iso_volatile_load32((const volatile int *)p);
#if defined(_M_ARM64) || defined(_M_ARM64EC)
    __dmb(_ARM64_BARRIER_ISHLD);
#elif defined(_M_ARM)
    __dmb(_ARM_BARRIER_ISH);
#elif !defined(_M_X64) && !defined(_M_IX86)
    MemoryBarrier();
#elif !defined(__clang__)
#pragma warning(suppress: 4996)
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
    return v;
#else
    return (int32_t)__atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
static SR_INLINE uint32_t sr_atomic_load_u32_acq(const sr_atomic_u32_t *p) {
#if defined(_MSC_VER)
    uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int *)p);
#if defined(_M_ARM64) || defined(_M_ARM64EC)
    __dmb(_ARM64_BARRIER_ISHLD);
#elif defined(_M_ARM)
    __dmb(_ARM_BARRIER_ISH);
#elif !defined(_M_X64) && !defined(_M_IX86)
    MemoryBarrier();
#elif !defined(__clang__)
#pragma warning(suppress: 4996)
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
    return v;
#else
    return (uint32_t)__atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

/* Full SEQ_CST barriers for Dekker wakeup protocol (fenced before & after on weak archs) */
static SR_INLINE int32_t sr_atomic_load_i32_sc(const sr_atomic_i32_t *p) {
#if defined(_MSC_VER)
    MemoryBarrier();
#if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(_M_ARM)
    int32_t v = (int32_t)__iso_volatile_load32((const volatile int *)p);
    MemoryBarrier();
    return v;
#else
    return sr_atomic_load_i32_acq(p);
#endif
#else
    return (int32_t)__atomic_load_n(p, __ATOMIC_SEQ_CST);
#endif
}
static SR_INLINE uint32_t sr_atomic_load_u32_sc(const sr_atomic_u32_t *p) {
#if defined(_MSC_VER)
    MemoryBarrier();
#if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(_M_ARM)
    uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int *)p);
    MemoryBarrier();
    return v;
#else
    return sr_atomic_load_u32_acq(p);
#endif
#else
    return (uint32_t)__atomic_load_n(p, __ATOMIC_SEQ_CST);
#endif
}
static SR_INLINE void sr_atomic_store_i32_sc(sr_atomic_i32_t *p, int32_t v) {
    InterlockedExchange(p, (LONG)v);
}
static SR_INLINE void sr_atomic_store_u32_sc(sr_atomic_u32_t *p, uint32_t v) {
    InterlockedExchange(p, (LONG)v);
}
static SR_INLINE int32_t sr_atomic_fetch_add_i32_sc(sr_atomic_i32_t *p, int32_t d) {
    return (int32_t)InterlockedExchangeAdd(p, (LONG)d);
}

static int sr_detect_online_cpus(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    return n > 0 ? n : 1;
}

#else /* POSIX */

typedef pthread_mutex_t sr_mutex_t;
typedef pthread_cond_t sr_cond_t;
typedef pthread_t sr_thread_t;
typedef volatile int32_t sr_atomic_i32_t;
typedef volatile uint32_t sr_atomic_u32_t;

#define SR_MUTEX_INIT_VAL PTHREAD_MUTEX_INITIALIZER
#define SR_COND_INIT_VAL  PTHREAD_COND_INITIALIZER

static SR_INLINE void sr_mutex_lock(sr_mutex_t *m) { pthread_mutex_lock(m); }
static SR_INLINE int  sr_mutex_trylock(sr_mutex_t *m) { return pthread_mutex_trylock(m) == 0; }
static SR_INLINE void sr_mutex_unlock(sr_mutex_t *m) { pthread_mutex_unlock(m); }
static SR_INLINE int  sr_cond_wait(sr_cond_t *c, sr_mutex_t *m) { return pthread_cond_wait(c, m); }
static SR_INLINE void sr_cond_signal(sr_cond_t *c) { pthread_cond_signal(c); }
static SR_INLINE void sr_cond_broadcast(sr_cond_t *c) { pthread_cond_broadcast(c); }

static SR_INLINE int32_t sr_atomic_load_i32_acq(const sr_atomic_i32_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static SR_INLINE uint32_t sr_atomic_load_u32_acq(const sr_atomic_u32_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static SR_INLINE int32_t sr_atomic_load_i32_sc(const sr_atomic_i32_t *p) {
    return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static SR_INLINE uint32_t sr_atomic_load_u32_sc(const sr_atomic_u32_t *p) {
    return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static SR_INLINE void sr_atomic_store_i32_sc(sr_atomic_i32_t *p, int32_t v) {
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
static SR_INLINE void sr_atomic_store_u32_sc(sr_atomic_u32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
static SR_INLINE int32_t sr_atomic_fetch_add_i32_sc(sr_atomic_i32_t *p, int32_t d) {
    return __atomic_fetch_add(p, d, __ATOMIC_SEQ_CST);
}

static int sr_detect_online_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
}

#endif /* _WIN32 */

/* -------------------------------------------------------------------------
 * Portable runtime ISA detection (once-initialized, zero libgcc __cpu_model)
 * ------------------------------------------------------------------------- */

static int g_detected_isa = SR_ISA_SCALAR;

static void sr_detect_isa_impl(void) {
#if SR_ARCH_NEON
    g_detected_isa = SR_ISA_NEON;
#elif SR_ARCH_X86 && SR_X86_GCC_STYLE
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    int det = SR_ISA_SCALAR;
    if (max_leaf >= 7U) {
        __cpuid_count(1U, 0U, eax, ebx, ecx, edx);
        int has_osxsave = (ecx & (1U << 27)) != 0U;
        int has_avx     = (ecx & (1U << 28)) != 0U;
        int has_fma     = (ecx & (1U << 12)) != 0U;
        int has_popcnt  = (ecx & (1U << 23)) != 0U;
        __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
        int has_avx2       = (ebx & (1U << 5))  != 0U;
        int has_avx512f    = (ebx & (1U << 16)) != 0U;
        int has_avx512bw   = (ebx & (1U << 30)) != 0U;
        int has_avx512vpop = (ecx & (1U << 14)) != 0U;
        if (has_osxsave && has_avx) {
            uint32_t xlo = 0, xhi = 0;
            /* Raw XGETBV encoding works even without -mxsave on GCC/Clang/MinGW */
            __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xlo), "=d"(xhi) : "c"(0U));
            uint64_t xcr0 = ((uint64_t)xhi << 32) | (uint64_t)xlo;
            int ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            int zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
#if SR_HAVE_AVX512
            if (zmm_ok && has_fma && has_popcnt && has_avx2 &&
                has_avx512f && has_avx512bw && has_avx512vpop) {
                det = SR_ISA_AVX512;
            } else
#endif
            if (ymm_ok && has_fma && has_popcnt && has_avx2) {
                det = SR_ISA_AVX2;
            }
        }
    }
    g_detected_isa = det;
#elif SR_ARCH_X86 && SR_X86_MSVC_STYLE
    int det = SR_ISA_SCALAR;
    int info0[4] = {0, 0, 0, 0};
    __cpuid(info0, 0);
    if (info0[0] >= 7) {
        int info1[4] = {0, 0, 0, 0};
        int info7[4] = {0, 0, 0, 0};
        __cpuid(info1, 1);
        __cpuidex(info7, 7, 0);
        int has_osxsave = ((unsigned int)info1[2] & (1U << 27)) != 0U;
        int has_avx     = ((unsigned int)info1[2] & (1U << 28)) != 0U;
        int has_fma     = ((unsigned int)info1[2] & (1U << 12)) != 0U;
        int has_popcnt  = ((unsigned int)info1[2] & (1U << 23)) != 0U;
        if (has_osxsave && has_avx) {
            unsigned long long xcr0 = _xgetbv(0);
            int ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
            int zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
#if SR_HAVE_AVX512
            if (zmm_ok && has_fma && has_popcnt &&
                ((unsigned int)info7[1] & (1U << 5)) != 0U &&
                ((unsigned int)info7[1] & (1U << 16)) != 0U &&
                ((unsigned int)info7[1] & (1U << 30)) != 0U &&
                ((unsigned int)info7[2] & (1U << 14)) != 0U) {
                det = SR_ISA_AVX512;
            } else
#endif
            if (ymm_ok && has_fma && has_popcnt && ((unsigned int)info7[1] & (1U << 5)) != 0U) {
                det = SR_ISA_AVX2;
            }
        }
    }
    g_detected_isa = det;
#else
    g_detected_isa = SR_ISA_SCALAR;
#endif
}

#ifdef _WIN32
static INIT_ONCE g_isa_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK sr_isa_once_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    sr_detect_isa_impl();
    return TRUE;
}
static int sr_detect_isa(void) {
    InitOnceExecuteOnce(&g_isa_once, sr_isa_once_cb, NULL, NULL);
    return g_detected_isa;
}
#else
static pthread_once_t g_isa_once = PTHREAD_ONCE_INIT;
static int sr_detect_isa(void) {
    pthread_once(&g_isa_once, sr_detect_isa_impl);
    return g_detected_isa;
}
#endif

/* -------------------------------------------------------------------------
 * Hardened persistent spin-then-sleep BSP thread pool
 *   Cache-line separated, static OS primitives, atomic lifecycle state,
 *   zero malloc under lock, strict async-signal-safe pthread_atfork.
 * ------------------------------------------------------------------------- */

enum {
    SR_POOL_UNINIT   = 0,
    SR_POOL_READY    = 1,
    SR_POOL_SHUTDOWN = 2
};

typedef void (*sr_task_fn)(void *ctx, int tid, int n_threads);

typedef struct {
    int      tid;
    uint32_t init_gen;
} sr_worker_arg_t;

/* Line 0: ownership lock, lifecycle state, thread config (low-churn) */
static SR_ALIGN64 sr_mutex_t      g_owner_mu = SR_MUTEX_INIT_VAL;
static SR_ALIGN64 sr_atomic_i32_t g_pool_state = SR_POOL_UNINIT;
static sr_atomic_i32_t            g_target_threads = 1;
static int                        g_n_workers = 0;
static sr_thread_t                g_threads[SR_MAX_THREADS];
static sr_worker_arg_t            g_worker_args[SR_MAX_THREADS];

/* Line 1: job publication (written by caller, read-only by workers) */
static SR_ALIGN64 sr_atomic_u32_t g_job_gen = 0U;
static int                        g_active_run_threads = 0;
static sr_task_fn                 g_job_fn = NULL;
static void                      *g_job_ctx = NULL;

/* Line 2: worker completion & sleep counters (written by workers) */
static SR_ALIGN64 sr_atomic_i32_t g_remaining = 0;
static SR_ALIGN64 sr_atomic_i32_t g_workers_sleeping = 0;

/* Line 3: sleep/wakeup mutex & condvars (static, never destroyed at exit) */
static SR_ALIGN64 sr_mutex_t      g_mu = SR_MUTEX_INIT_VAL;
static sr_cond_t                  g_cv_work = SR_COND_INIT_VAL;
static sr_cond_t                  g_cv_done = SR_COND_INIT_VAL;

static int sr_clamp_threads_long(long n) {
    if (n < 1L) return 1;
    if (n > (long)SR_MAX_THREADS) return SR_MAX_THREADS;
    return (int)n;
}

static int sr_default_num_threads(void) {
    const char *env = getenv("SIMERON_NUM_THREADS");
    if (env != NULL && env[0] != '\0') {
        char *end = NULL;
        long val = strtol(env, &end, 10);
        if (end != env && val >= 1L) {
            return sr_clamp_threads_long(val);
        }
    }
    int cpus = sr_detect_online_cpus();
    if (cpus > SR_DEFAULT_MAX_THREADS) {
        cpus = SR_DEFAULT_MAX_THREADS;
    }
    return sr_clamp_threads_long((long)cpus);
}

#ifdef _WIN32
static unsigned __stdcall sr_worker_main(void *raw_arg)
#else
static void *sr_worker_main(void *raw_arg)
#endif
{
    sr_worker_arg_t *arg = (sr_worker_arg_t *)raw_arg;
    int my_tid = arg->tid;
    uint32_t seen_gen = arg->init_gen;

    for (;;) {
        uint32_t cur_gen = sr_atomic_load_u32_acq(&g_job_gen);
        if (cur_gen == seen_gen && sr_atomic_load_i32_acq(&g_pool_state) == SR_POOL_READY) {
            for (int spin = 0; spin < SR_WORKER_SPIN_ITERS; ++spin) {
                sr_cpu_pause();
                cur_gen = sr_atomic_load_u32_acq(&g_job_gen);
                if (cur_gen != seen_gen || sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_READY) {
                    break;
                }
            }
        }
        if (cur_gen == seen_gen && sr_atomic_load_i32_acq(&g_pool_state) == SR_POOL_READY) {
            sr_mutex_lock(&g_mu);
            sr_atomic_fetch_add_i32_sc(&g_workers_sleeping, 1);
            while ((cur_gen = sr_atomic_load_u32_sc(&g_job_gen)) == seen_gen &&
                   sr_atomic_load_i32_sc(&g_pool_state) == SR_POOL_READY) {
                if (sr_cond_wait(&g_cv_work, &g_mu) != 0) {
                    break;
                }
            }
            sr_atomic_fetch_add_i32_sc(&g_workers_sleeping, -1);
            sr_mutex_unlock(&g_mu);
        }
        if (sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_READY) {
            break;
        }
        if (cur_gen == seen_gen) {
            continue;
        }
        seen_gen = cur_gen;
        int n_run = g_active_run_threads;
        sr_task_fn fn = g_job_fn;
        void *ctx = g_job_ctx;
        if (my_tid < n_run && fn != NULL) {
            fn(ctx, my_tid, n_run);
        }
        if (sr_atomic_fetch_add_i32_sc(&g_remaining, -1) == 1) {
            sr_mutex_lock(&g_mu);
            sr_cond_signal(&g_cv_done);
            sr_mutex_unlock(&g_mu);
        }
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

#ifndef _WIN32
/* 0 = clean, 1 = freshly forked child pending POSIX mutex/cond re-init, 2 = re-init in progress */
static sr_atomic_i32_t g_child_needs_reinit = 0;

/* Runs outside the async-signal-safe post-fork window: re-inits pthread primitives
 * via POSIX pthread_*_init (100% POSIX-compliant & TSan-clean; zero __thread TLS). */
static void sr_pool_reinit_if_forked(void) {
    if (sr_atomic_load_i32_acq(&g_child_needs_reinit) == 0) {
        return;
    }
    for (;;) {
        int32_t expected = 1;
        if (__atomic_compare_exchange_n(
                &g_child_needs_reinit, &expected, 2, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            (void)pthread_mutex_init(&g_owner_mu, NULL);
            (void)pthread_mutex_init(&g_mu, NULL);
            (void)pthread_cond_init(&g_cv_work, NULL);
            (void)pthread_cond_init(&g_cv_done, NULL);
            sr_atomic_store_i32_sc(&g_child_needs_reinit, 0);
            return;
        }
        if (expected == 0) {
            return;
        }
        sr_cpu_pause();
    }
}

static void sr_atfork_prepare(void) {
    sr_pool_reinit_if_forked();
    sr_mutex_lock(&g_owner_mu);
    sr_mutex_lock(&g_mu);
}

static void sr_atfork_parent(void) {
    sr_mutex_unlock(&g_mu);
    sr_mutex_unlock(&g_owner_mu);
}

static void sr_atfork_child(void) {
    /* 100% async-signal-safe: only static scalar/atomic stores (zero pthread/TLS/malloc/memcpy) */
    g_n_workers = 0;
    g_active_run_threads = 0;
    g_job_fn = NULL;
    g_job_ctx = NULL;
    sr_atomic_store_u32_sc(&g_job_gen, 0U);
    sr_atomic_store_i32_sc(&g_remaining, 0);
    sr_atomic_store_i32_sc(&g_workers_sleeping, 0);
    sr_atomic_store_i32_sc(&g_child_needs_reinit, 1);
}

static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;

static void sr_pool_once_init_impl(void) {
    sr_detect_isa();
    sr_atomic_store_i32_sc(&g_target_threads, sr_default_num_threads());
    sr_atomic_store_i32_sc(&g_pool_state, SR_POOL_READY);
    (void)pthread_atfork(sr_atfork_prepare, sr_atfork_parent, sr_atfork_child);
}

static void sr_pool_ensure_init(void) {
    if (sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_UNINIT) {
        return;
    }
    pthread_once(&g_pool_once, sr_pool_once_init_impl);
}

#else /* _WIN32 */

static SR_INLINE void sr_pool_reinit_if_forked(void) { (void)0; }

static INIT_ONCE g_pool_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK sr_pool_once_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    sr_detect_isa();
    sr_atomic_store_i32_sc(&g_target_threads, sr_default_num_threads());
    sr_atomic_store_i32_sc(&g_pool_state, SR_POOL_READY);
    return TRUE;
}

static void sr_pool_ensure_init(void) {
    if (sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_UNINIT) {
        return;
    }
    InitOnceExecuteOnce(&g_pool_once, sr_pool_once_init_cb, NULL, NULL);
}

#endif

/* Caller MUST already hold g_owner_mu. Spawns workers lazily up to want_total - 1. */
static int sr_pool_ensure_workers_locked(int want_total) {
    int need_workers = want_total - 1;
    if (need_workers <= g_n_workers) {
        return want_total;
    }
    uint32_t cur_gen = sr_atomic_load_u32_acq(&g_job_gen);
#ifndef _WIN32
    pthread_attr_t attr;
    int has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) {
        size_t req_stack = 512U * 1024U;
#ifdef PTHREAD_STACK_MIN
        long min_stack = (long)PTHREAD_STACK_MIN;
        if (min_stack > 0 && req_stack < (size_t)min_stack) {
            req_stack = (size_t)min_stack;
        }
#endif
        (void)pthread_attr_setstacksize(&attr, req_stack);
    }
#endif
    for (int t = g_n_workers + 1; t <= need_workers; ++t) {
        g_worker_args[t].tid = t;
        g_worker_args[t].init_gen = cur_gen;
#ifdef _WIN32
        uintptr_t h = _beginthreadex(NULL, 512U * 1024U, sr_worker_main, &g_worker_args[t], 0, NULL);
        if (h == 0) {
            break;
        }
        g_threads[t] = (HANDLE)h;
#else
        if (pthread_create(&g_threads[t], has_attr ? &attr : NULL, sr_worker_main, &g_worker_args[t]) != 0) {
            break;
        }
#endif
        g_n_workers = t;
    }
#ifndef _WIN32
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
#endif
    return g_n_workers + 1;
}

static void sr_pool_shutdown(void) {
    sr_pool_reinit_if_forked();
    /* Blocking OS mutex acquisition — zero spin starvation; never destroys static primitives! */
    sr_mutex_lock(&g_owner_mu);
    sr_atomic_store_i32_sc(&g_pool_state, SR_POOL_SHUTDOWN);
    int nw = g_n_workers;
    if (nw > 0) {
        sr_mutex_lock(&g_mu);
        sr_atomic_store_u32_sc(&g_job_gen, sr_atomic_load_u32_acq(&g_job_gen) + 1U);
        sr_cond_broadcast(&g_cv_work);
        sr_mutex_unlock(&g_mu);
        for (int t = 1; t <= nw; ++t) {
#ifdef _WIN32
            WaitForSingleObject(g_threads[t], INFINITE);
            CloseHandle(g_threads[t]);
#else
            pthread_join(g_threads[t], NULL);
#endif
        }
        g_n_workers = 0;
    }
    sr_mutex_unlock(&g_owner_mu);
}

/* Lock-free pre-planning of thread count so caller allocates buffers BEFORE taking g_owner_mu. */
static int sr_pool_plan_threads(int max_threads) {
    if (max_threads <= 1) {
        return 1;
    }
    if (sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_READY) {
        return 1;
    }
    int target = sr_atomic_load_i32_acq(&g_target_threads);
    if (target <= 1) {
        return 1;
    }
    return (max_threads < target) ? max_threads : target;
}

/*
 * Acquire g_owner_mu non-blockingly for up to `max_threads` total threads.
 * Returns actual total threads to use (1 => run inline without pool ownership).
 * If return value > 1, caller MUST call sr_pool_run_locked(...) + sr_pool_end().
 */
static int sr_pool_try_begin(int max_threads) {
    if (max_threads <= 1) {
        return 1;
    }
    if (sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_READY) {
        return 1;
    }
    int target = sr_atomic_load_i32_acq(&g_target_threads);
    if (target <= 1) {
        return 1;
    }
    int want = (max_threads < target) ? max_threads : target;
    if (want <= 1) {
        return 1;
    }
    sr_pool_reinit_if_forked();
    if (!sr_mutex_trylock(&g_owner_mu)) {
        /* Pool busy serving another Python thread -> inline fallback with 0 contention */
        return 1;
    }
    if (sr_atomic_load_i32_acq(&g_pool_state) != SR_POOL_READY) {
        sr_mutex_unlock(&g_owner_mu);
        return 1;
    }
    int actual = sr_pool_ensure_workers_locked(want);
    if (actual <= 1) {
        sr_mutex_unlock(&g_owner_mu);
        return 1;
    }
    return actual;
}

static void sr_pool_run_locked(sr_task_fn fn, void *ctx, int n_threads) {
    int nw = g_n_workers;
    g_job_fn = fn;
    g_job_ctx = ctx;
    g_active_run_threads = n_threads;
    sr_atomic_store_i32_sc(&g_remaining, nw);
    uint32_t next_gen = sr_atomic_load_u32_acq(&g_job_gen) + 1U;
    sr_atomic_store_u32_sc(&g_job_gen, next_gen);

    if (sr_atomic_load_i32_sc(&g_workers_sleeping) > 0) {
        sr_mutex_lock(&g_mu);
        sr_cond_broadcast(&g_cv_work);
        sr_mutex_unlock(&g_mu);
    }

    fn(ctx, 0, n_threads);

    int spin = 0;
    while (sr_atomic_load_i32_acq(&g_remaining) > 0) {
        if (spin < SR_CALLER_SPIN_ITERS) {
            sr_cpu_pause();
            ++spin;
        } else {
            sr_mutex_lock(&g_mu);
            while (sr_atomic_load_i32_sc(&g_remaining) > 0) {
                if (sr_cond_wait(&g_cv_done, &g_mu) != 0) {
                    break;
                }
            }
            sr_mutex_unlock(&g_mu);
        }
    }
    g_job_fn = NULL;
    g_job_ctx = NULL;
}

static void sr_pool_end(void) {
    sr_mutex_unlock(&g_owner_mu);
}

/* -------------------------------------------------------------------------
 * Safe unaligned loads/stores, overflow-free partitioning, & bit utilities
 * ------------------------------------------------------------------------- */

static const uint8_t k_sr_empty_byte = 0;

static SR_INLINE const uint8_t *sr_buf_ptr(const Py_buffer *b) {
    return (b->buf != NULL) ? (const uint8_t *)b->buf : &k_sr_empty_byte;
}

static SR_INLINE void sr_partition_range(
    size_t n, int tid, int n_threads, size_t *out_start, size_t *out_end
) {
    size_t nt = (size_t)n_threads;
    size_t t  = (size_t)tid;
    size_t q  = n / nt;
    size_t r  = n % nt;
    size_t s  = t * q + ((t < r) ? t : r);
    *out_start = s;
    *out_end   = s + q + ((t < r) ? 1U : 0U);
}

static SR_INLINE float sr_neg_inf(void) {
    uint32_t bits = 0xFF800000U;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static SR_INLINE uint64_t sr_load_u64(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static SR_INLINE int64_t sr_load_i64(const void *p) {
    int64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static SR_INLINE int32_t sr_load_i32(const void *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Single-fetch loads that forbid compiler rematerialization after bounds checks (anti-TOCTOU). */
static SR_INLINE int32_t sr_load_i32_once(const void *p) {
    int32_t v;
#if defined(__GNUC__) || defined(__clang__)
    memcpy(&v, p, sizeof(v));
    __asm__ __volatile__("" : "+r"(v));
#else
    const volatile uint8_t *vp = (const volatile uint8_t *)p;
    uint8_t b[4] = {vp[0], vp[1], vp[2], vp[3]};
    memcpy(&v, b, sizeof(v));
#endif
    return v;
}

static SR_INLINE uint16_t sr_load_u16_once(const void *p) {
    uint16_t v;
#if defined(__GNUC__) || defined(__clang__)
    memcpy(&v, p, sizeof(v));
    __asm__ __volatile__("" : "+r"(v));
#else
    const volatile uint8_t *vp = (const volatile uint8_t *)p;
    uint8_t b[2] = {vp[0], vp[1]};
    memcpy(&v, b, sizeof(v));
#endif
    return v;
}

static SR_INLINE uint32_t sr_load_u32_once(const void *p) {
    uint32_t v;
#if defined(__GNUC__) || defined(__clang__)
    memcpy(&v, p, sizeof(v));
    __asm__ __volatile__("" : "+r"(v));
#else
    const volatile uint8_t *vp = (const volatile uint8_t *)p;
    uint8_t b[4] = {vp[0], vp[1], vp[2], vp[3]};
    memcpy(&v, b, sizeof(v));
#endif
    return v;
}

static SR_INLINE uint64_t sr_load_u64_once(const void *p) {
    uint64_t v;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__LP64__) || defined(_WIN64) || (defined(UINTPTR_MAX) && UINTPTR_MAX == UINT64_MAX))
    memcpy(&v, p, sizeof(v));
    __asm__ __volatile__("" : "+r"(v));
#else
    const volatile uint8_t *vp = (const volatile uint8_t *)p;
    uint8_t b[8] = {vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7]};
    memcpy(&v, b, sizeof(v));
#endif
    return v;
}

static SR_INLINE float sr_load_f32(const void *p) {
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static SR_INLINE void sr_store_f32(uint8_t *dst, float v) {
    memcpy(dst, &v, sizeof(v));
}

#if !SR_ARCH_NEON
static SR_INLINE uint32_t sr_popcnt64_swar(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (uint32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
}
#endif

static SR_INLINE uint32_t sr_popcnt8(uint8_t x) {
    static const uint8_t lut16[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
    return (uint32_t)lut16[x & 0x0FU] + (uint32_t)lut16[x >> 4];
}

static SR_INLINE uint32_t sr_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (uint32_t)idx;
#else
    static const uint8_t debruijn64[64] = {
         0,  1, 48,  2, 57, 49, 28,  3, 61, 58, 50, 42, 38, 29, 17,  4,
        62, 55, 59, 36, 53, 51, 43, 22, 45, 39, 33, 30, 24, 18, 12,  5,
        63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21, 44, 32, 23, 11,
        46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19,  9, 13,  8,  7,  6
    };
    return (uint32_t)debruijn64[((x & (0ULL - x)) * 0x03F79D71B4CB0A89ULL) >> 58];
#endif
}

static SR_INLINE uint16_t sr_clamp_u16(uint64_t d) {
    return d > 65535ULL ? (uint16_t)65535U : (uint16_t)d;
}

/* -------------------------------------------------------------------------
 * Inline max-heap for Hamming top-k (ascending by (dist, idx))
 * ------------------------------------------------------------------------- */

typedef struct {
    int64_t  idx;
    uint16_t dist;
} sr_ham_item_t;

static SR_INLINE int sr_ham_worse(sr_ham_item_t a, sr_ham_item_t b) {
    return (a.dist > b.dist) || (a.dist == b.dist && a.idx > b.idx);
}

static SR_INLINE void sr_ham_sift_down(sr_ham_item_t *h, size_t n, size_t i) {
    sr_ham_item_t v = h[i];
    for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= n) {
            break;
        }
        size_t r = l + 1;
        size_t best = l;
        if (r < n && sr_ham_worse(h[r], h[l])) {
            best = r;
        }
        if (!sr_ham_worse(h[best], v)) {
            break;
        }
        h[i] = h[best];
        i = best;
    }
    h[i] = v;
}

static SR_INLINE void sr_ham_push(
    sr_ham_item_t *h, size_t *len, size_t cap, uint16_t dist, int64_t idx
) {
    if (cap == 0) {
        return;
    }
    size_t n = *len;
    if (n < cap) {
        size_t i = n;
        sr_ham_item_t v;
        v.idx = idx;
        v.dist = dist;
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (!sr_ham_worse(v, h[p])) {
                break;
            }
            h[i] = h[p];
            i = p;
        }
        h[i] = v;
        *len = n + 1;
    } else if (dist < h[0].dist || (dist == h[0].dist && idx < h[0].idx)) {
        h[0].idx = idx;
        h[0].dist = dist;
        sr_ham_sift_down(h, cap, 0);
    }
}

static void sr_ham_sort_asc(sr_ham_item_t *h, size_t n) {
    for (size_t end = n; end > 1; ) {
        --end;
        sr_ham_item_t tmp = h[0];
        h[0] = h[end];
        h[end] = tmp;
        sr_ham_sift_down(h, end, 0);
    }
}

/* -------------------------------------------------------------------------
 * Inline min-heap for float top-k (descending by score, ascending by idx)
 * ------------------------------------------------------------------------- */

typedef struct {
    int64_t idx;
    float   score;
} sr_score_item_t;

static SR_INLINE int sr_score_worse(sr_score_item_t a, sr_score_item_t b) {
    return (a.score < b.score) || (a.score == b.score && a.idx > b.idx);
}

static SR_INLINE void sr_score_sift_down(sr_score_item_t *h, size_t n, size_t i) {
    sr_score_item_t v = h[i];
    for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= n) {
            break;
        }
        size_t r = l + 1;
        size_t best = l;
        if (r < n && sr_score_worse(h[r], h[l])) {
            best = r;
        }
        if (!sr_score_worse(h[best], v)) {
            break;
        }
        h[i] = h[best];
        i = best;
    }
    h[i] = v;
}

static SR_INLINE void sr_score_push(
    sr_score_item_t *h, size_t *len, size_t cap, float score, int64_t idx
) {
    if (cap == 0) {
        return;
    }
    if (!(score == score)) {
        score = sr_neg_inf();
    }
    size_t n = *len;
    if (n < cap) {
        size_t i = n;
        sr_score_item_t v;
        v.idx = idx;
        v.score = score;
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (!sr_score_worse(v, h[p])) {
                break;
            }
            h[i] = h[p];
            i = p;
        }
        h[i] = v;
        *len = n + 1;
    } else if (score > h[0].score || (score == h[0].score && idx < h[0].idx)) {
        h[0].idx = idx;
        h[0].score = score;
        sr_score_sift_down(h, cap, 0);
    }
}

static void sr_score_sort_desc(sr_score_item_t *h, size_t n) {
    for (size_t end = n; end > 1; ) {
        --end;
        sr_score_item_t tmp = h[0];
        h[0] = h[end];
        h[end] = tmp;
        sr_score_sift_down(h, end, 0);
    }
}

static int sr_cmp_i64_asc(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a;
    int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

/* -------------------------------------------------------------------------
 * Kernel 1 & 2 helpers: Hamming scan (range-based dense + indexed slice)
 * ------------------------------------------------------------------------- */

#if !SR_ARCH_NEON

static uint16_t sr_hamming_row_scalar(const uint8_t *row, const uint8_t *q, size_t row_bytes) {
    uint64_t acc = 0;
    size_t j = 0;
    for (; j + 8 <= row_bytes; j += 8) {
        uint64_t x = sr_load_u64(row + j) ^ sr_load_u64(q + j);
        acc += (uint64_t)sr_popcnt64_swar(x);
    }
    for (; j < row_bytes; ++j) {
        acc += (uint64_t)sr_popcnt8((uint8_t)(row[j] ^ q[j]));
    }
    return sr_clamp_u16(acc);
}

static void sr_hamming_scan_range_scalar(
    const uint8_t *db,
    size_t row_start,
    size_t row_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;
    for (size_t i = row_start; i < row_end; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            continue;
        }
        uint16_t dist = sr_hamming_row_scalar(db + i * row_bytes, q, row_bytes);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
}

static void sr_hamming_scan_indexed_scalar(
    const uint8_t *db,
    const uint8_t *doc_ids_bytes,
    size_t pos_start,
    size_t pos_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    size_t active_mask_len,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;
    for (size_t pos = pos_start; pos < pos_end; ++pos) {
        int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (doc_id < 0) {
            continue;
        }
        if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
            continue;
        }
        uint16_t dist = sr_hamming_row_scalar(db + pos * row_bytes, q, row_bytes);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, doc_id);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
}

#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON

static SR_INLINE float32x4_t sr_loadu_f32x4_neon(const uint8_t *p) {
    return vreinterpretq_f32_u8(vld1q_u8(p));
}

static SR_INLINE uint16_t sr_hamming_row_neon_gen(const uint8_t *row, const uint8_t *q, size_t row_bytes) {
    uint64_t total = 0;
    size_t j = 0;
    while (j + 16 <= row_bytes) {
        uint8x16_t acc8 = vdupq_n_u8(0);
        size_t chunk_end = j + 256;
        if (chunk_end > row_bytes) {
            chunk_end = row_bytes;
        }
        for (; j + 16 <= chunk_end; j += 16) {
            uint8x16_t x = veorq_u8(vld1q_u8(row + j), vld1q_u8(q + j));
            acc8 = vaddq_u8(acc8, vcntq_u8(x));
        }
        total += (uint64_t)vaddlvq_u8(acc8);
    }
    for (; j + 8 <= row_bytes; j += 8) {
        uint64_t x = sr_load_u64(row + j) ^ sr_load_u64(q + j);
        total += (uint64_t)__builtin_popcountll(x);
    }
    for (; j < row_bytes; ++j) {
        total += (uint64_t)sr_popcnt8((uint8_t)(row[j] ^ q[j]));
    }
    return sr_clamp_u16(total);
}

static void sr_hamming_scan_range_neon(
    const uint8_t *db,
    size_t row_start,
    size_t row_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;
    if (row_bytes == 128) {
        uint8x16_t q0 = vld1q_u8(q + 0);
        uint8x16_t q1 = vld1q_u8(q + 16);
        uint8x16_t q2 = vld1q_u8(q + 32);
        uint8x16_t q3 = vld1q_u8(q + 48);
        uint8x16_t q4 = vld1q_u8(q + 64);
        uint8x16_t q5 = vld1q_u8(q + 80);
        uint8x16_t q6 = vld1q_u8(q + 96);
        uint8x16_t q7 = vld1q_u8(q + 112);
        for (size_t i = row_start; i < row_end; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                continue;
            }
            const uint8_t *r = db + (i << 7);
            if (i + 4 < row_end) {
                SR_PREFETCH_R(db + ((i + 4) << 7));
            }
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
            uint16_t dist = vaddlvq_u8(s);
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        return;
    }
    if (row_bytes == 96) {
        uint8x16_t q0 = vld1q_u8(q + 0);
        uint8x16_t q1 = vld1q_u8(q + 16);
        uint8x16_t q2 = vld1q_u8(q + 32);
        uint8x16_t q3 = vld1q_u8(q + 48);
        uint8x16_t q4 = vld1q_u8(q + 64);
        uint8x16_t q5 = vld1q_u8(q + 80);
        for (size_t i = row_start; i < row_end; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                continue;
            }
            const uint8_t *r = db + i * 96;
            if (i + 4 < row_end) {
                SR_PREFETCH_R(db + (i + 4) * 96);
            }
            uint8x16_t a0 = vcntq_u8(veorq_u8(vld1q_u8(r + 0),  q0));
            uint8x16_t a1 = vcntq_u8(veorq_u8(vld1q_u8(r + 16), q1));
            uint8x16_t a2 = vcntq_u8(veorq_u8(vld1q_u8(r + 32), q2));
            uint8x16_t a3 = vcntq_u8(veorq_u8(vld1q_u8(r + 48), q3));
            uint8x16_t a4 = vcntq_u8(veorq_u8(vld1q_u8(r + 64), q4));
            uint8x16_t a5 = vcntq_u8(veorq_u8(vld1q_u8(r + 80), q5));
            uint8x16_t s = vaddq_u8(
                vaddq_u8(vaddq_u8(a0, a1), vaddq_u8(a2, a3)),
                vaddq_u8(a4, a5)
            );
            uint16_t dist = vaddlvq_u8(s);
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        return;
    }
    for (size_t i = row_start; i < row_end; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            continue;
        }
        uint16_t dist = sr_hamming_row_neon_gen(db + i * row_bytes, q, row_bytes);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
}

static void sr_hamming_scan_indexed_neon(
    const uint8_t *db,
    const uint8_t *doc_ids_bytes,
    size_t pos_start,
    size_t pos_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    size_t active_mask_len,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;
    if (row_bytes == 128) {
        uint8x16_t q0 = vld1q_u8(q + 0);
        uint8x16_t q1 = vld1q_u8(q + 16);
        uint8x16_t q2 = vld1q_u8(q + 32);
        uint8x16_t q3 = vld1q_u8(q + 48);
        uint8x16_t q4 = vld1q_u8(q + 64);
        uint8x16_t q5 = vld1q_u8(q + 80);
        uint8x16_t q6 = vld1q_u8(q + 96);
        uint8x16_t q7 = vld1q_u8(q + 112);
        for (size_t pos = pos_start; pos < pos_end; ++pos) {
            int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (doc_id < 0) {
                continue;
            }
            if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
                continue;
            }
            const uint8_t *r = db + (pos << 7);
            if (pos + 4 < pos_end) {
                SR_PREFETCH_R(db + ((pos + 4) << 7));
            }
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
            uint16_t dist = vaddlvq_u8(s);
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, doc_id);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        return;
    }
    if (row_bytes == 96) {
        uint8x16_t q0 = vld1q_u8(q + 0);
        uint8x16_t q1 = vld1q_u8(q + 16);
        uint8x16_t q2 = vld1q_u8(q + 32);
        uint8x16_t q3 = vld1q_u8(q + 48);
        uint8x16_t q4 = vld1q_u8(q + 64);
        uint8x16_t q5 = vld1q_u8(q + 80);
        for (size_t pos = pos_start; pos < pos_end; ++pos) {
            int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (doc_id < 0) {
                continue;
            }
            if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
                continue;
            }
            const uint8_t *r = db + pos * 96;
            if (pos + 4 < pos_end) {
                SR_PREFETCH_R(db + (pos + 4) * 96);
            }
            uint8x16_t a0 = vcntq_u8(veorq_u8(vld1q_u8(r + 0),  q0));
            uint8x16_t a1 = vcntq_u8(veorq_u8(vld1q_u8(r + 16), q1));
            uint8x16_t a2 = vcntq_u8(veorq_u8(vld1q_u8(r + 32), q2));
            uint8x16_t a3 = vcntq_u8(veorq_u8(vld1q_u8(r + 48), q3));
            uint8x16_t a4 = vcntq_u8(veorq_u8(vld1q_u8(r + 64), q4));
            uint8x16_t a5 = vcntq_u8(veorq_u8(vld1q_u8(r + 80), q5));
            uint8x16_t s = vaddq_u8(
                vaddq_u8(vaddq_u8(a0, a1), vaddq_u8(a2, a3)),
                vaddq_u8(a4, a5)
            );
            uint16_t dist = vaddlvq_u8(s);
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, doc_id);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        return;
    }
    for (size_t pos = pos_start; pos < pos_end; ++pos) {
        int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (doc_id < 0) {
            continue;
        }
        if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
            continue;
        }
        uint16_t dist = sr_hamming_row_neon_gen(db + pos * row_bytes, q, row_bytes);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, doc_id);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
}

#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86

#if SR_X86_GCC_STYLE
#define SR_X86_POPCNT64(x) ((uint32_t)__builtin_popcountll(x))
#else
#define SR_X86_POPCNT64(x) ((uint32_t)__popcnt64(x))
#endif

/* Single-evaluation macros (zero double evaluation, zero -Wcast-align) */
#define SR_AVX2_POPCNT32_ADD(acc8, x_expr, lut, low_mask)                         \
    do {                                                                          \
        __m256i _xv = (x_expr);                                                   \
        __m256i _lo = _mm256_and_si256(_xv, (low_mask));                          \
        __m256i _hi = _mm256_and_si256(_mm256_srli_epi16(_xv, 4), (low_mask));    \
        __m256i _p = _mm256_add_epi8(_mm256_shuffle_epi8((lut), _lo),             \
                                     _mm256_shuffle_epi8((lut), _hi));            \
        (acc8) = _mm256_add_epi8((acc8), _p);                                     \
    } while (0)

#define SR_AVX2_HSUM_SAD_U64(sad_expr, out_u64)                                   \
    do {                                                                          \
        __m256i _sv   = (sad_expr);                                               \
        __m128i _s128 = _mm_add_epi64(_mm256_castsi256_si128(_sv),                \
                                      _mm256_extracti128_si256(_sv, 1));          \
        __m128i _hi64 = _mm_unpackhi_epi64(_s128, _s128);                         \
        (out_u64) = (uint64_t)_mm_cvtsi128_si64(_mm_add_epi64(_s128, _hi64));     \
    } while (0)

#define SR_AVX2_HAMMING_ROW_GEN(row, q, row_bytes, lut, low_mask, zero, out_u16)  \
    do {                                                                          \
        uint64_t _tot = 0;                                                        \
        size_t _j = 0;                                                            \
        while (_j + 32 <= (row_bytes)) {                                          \
            __m256i _acc8 = (zero);                                               \
            size_t _end = _j + 512;                                               \
            if (_end > (row_bytes)) _end = (row_bytes);                           \
            for (; _j + 32 <= _end; _j += 32) {                                   \
                __m256i _rv, _qv;                                                 \
                SR_LOADU_SI256(_rv, (row) + _j);                                  \
                SR_LOADU_SI256(_qv, (q) + _j);                                    \
                SR_AVX2_POPCNT32_ADD(_acc8, _mm256_xor_si256(_rv, _qv), (lut), (low_mask)); \
            }                                                                     \
            __m256i _sad = _mm256_sad_epu8(_acc8, (zero));                        \
            uint64_t _part = 0;                                                   \
            SR_AVX2_HSUM_SAD_U64(_sad, _part);                                    \
            _tot += _part;                                                        \
        }                                                                         \
        for (; _j + 8 <= (row_bytes); _j += 8) {                                  \
            uint64_t _xv = sr_load_u64((row) + _j) ^ sr_load_u64((q) + _j);       \
            _tot += (uint64_t)SR_X86_POPCNT64(_xv);                               \
        }                                                                         \
        for (; _j < (row_bytes); ++_j) {                                          \
            _tot += (uint64_t)sr_popcnt8((uint8_t)((row)[_j] ^ (q)[_j]));         \
        }                                                                         \
        (out_u16) = sr_clamp_u16(_tot);                                           \
    } while (0)

SR_TARGET_AVX2
static void sr_hamming_scan_range_avx2(
    const uint8_t *db,
    size_t row_start,
    size_t row_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;

    if (row_bytes == 128) {
        __m256i q0, q1, q2, q3;
        SR_LOADU_SI256(q0, q + 0);
        SR_LOADU_SI256(q1, q + 32);
        SR_LOADU_SI256(q2, q + 64);
        SR_LOADU_SI256(q3, q + 96);
        for (size_t i = row_start; i < row_end; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                continue;
            }
            const uint8_t *r = db + (i << 7);
            if (i + 4 < row_end) {
                SR_PREFETCH_R(db + ((i + 4) << 7));
            }
            __m256i r0, r1, r2, r3;
            SR_LOADU_SI256(r0, r + 0);
            SR_LOADU_SI256(r1, r + 32);
            SR_LOADU_SI256(r2, r + 64);
            SR_LOADU_SI256(r3, r + 96);
            __m256i acc8 = zero;
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r0, q0), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r1, q1), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r2, q2), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r3, q3), lut, low_mask);
            __m256i sad = _mm256_sad_epu8(acc8, zero);
            uint64_t d64 = 0;
            SR_AVX2_HSUM_SAD_U64(sad, d64);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    if (row_bytes == 96) {
        __m256i q0, q1, q2;
        SR_LOADU_SI256(q0, q + 0);
        SR_LOADU_SI256(q1, q + 32);
        SR_LOADU_SI256(q2, q + 64);
        for (size_t i = row_start; i < row_end; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                continue;
            }
            const uint8_t *r = db + i * 96;
            if (i + 4 < row_end) {
                SR_PREFETCH_R(db + (i + 4) * 96);
            }
            __m256i r0, r1, r2;
            SR_LOADU_SI256(r0, r + 0);
            SR_LOADU_SI256(r1, r + 32);
            SR_LOADU_SI256(r2, r + 64);
            __m256i acc8 = zero;
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r0, q0), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r1, q1), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r2, q2), lut, low_mask);
            __m256i sad = _mm256_sad_epu8(acc8, zero);
            uint64_t d64 = 0;
            SR_AVX2_HSUM_SAD_U64(sad, d64);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t i = row_start; i < row_end; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            continue;
        }
        uint16_t dist = 0;
        SR_AVX2_HAMMING_ROW_GEN(db + i * row_bytes, q, row_bytes, lut, low_mask, zero, dist);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

SR_TARGET_AVX2
static void sr_hamming_scan_indexed_avx2(
    const uint8_t *db,
    const uint8_t *doc_ids_bytes,
    size_t pos_start,
    size_t pos_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    size_t active_mask_len,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;

    if (row_bytes == 128) {
        __m256i q0, q1, q2, q3;
        SR_LOADU_SI256(q0, q + 0);
        SR_LOADU_SI256(q1, q + 32);
        SR_LOADU_SI256(q2, q + 64);
        SR_LOADU_SI256(q3, q + 96);
        for (size_t pos = pos_start; pos < pos_end; ++pos) {
            int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (doc_id < 0) {
                continue;
            }
            if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
                continue;
            }
            const uint8_t *r = db + (pos << 7);
            if (pos + 4 < pos_end) {
                SR_PREFETCH_R(db + ((pos + 4) << 7));
            }
            __m256i r0, r1, r2, r3;
            SR_LOADU_SI256(r0, r + 0);
            SR_LOADU_SI256(r1, r + 32);
            SR_LOADU_SI256(r2, r + 64);
            SR_LOADU_SI256(r3, r + 96);
            __m256i acc8 = zero;
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r0, q0), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r1, q1), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r2, q2), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r3, q3), lut, low_mask);
            __m256i sad = _mm256_sad_epu8(acc8, zero);
            uint64_t d64 = 0;
            SR_AVX2_HSUM_SAD_U64(sad, d64);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, doc_id);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    if (row_bytes == 96) {
        __m256i q0, q1, q2;
        SR_LOADU_SI256(q0, q + 0);
        SR_LOADU_SI256(q1, q + 32);
        SR_LOADU_SI256(q2, q + 64);
        for (size_t pos = pos_start; pos < pos_end; ++pos) {
            int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (doc_id < 0) {
                continue;
            }
            if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
                continue;
            }
            const uint8_t *r = db + pos * 96;
            if (pos + 4 < pos_end) {
                SR_PREFETCH_R(db + (pos + 4) * 96);
            }
            __m256i r0, r1, r2;
            SR_LOADU_SI256(r0, r + 0);
            SR_LOADU_SI256(r1, r + 32);
            SR_LOADU_SI256(r2, r + 64);
            __m256i acc8 = zero;
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r0, q0), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r1, q1), lut, low_mask);
            SR_AVX2_POPCNT32_ADD(acc8, _mm256_xor_si256(r2, q2), lut, low_mask);
            __m256i sad = _mm256_sad_epu8(acc8, zero);
            uint64_t d64 = 0;
            SR_AVX2_HSUM_SAD_U64(sad, d64);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, doc_id);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t pos = pos_start; pos < pos_end; ++pos) {
        int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (doc_id < 0) {
            continue;
        }
        if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
            continue;
        }
        uint16_t dist = 0;
        SR_AVX2_HAMMING_ROW_GEN(db + pos * row_bytes, q, row_bytes, lut, low_mask, zero, dist);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, doc_id);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512

#define SR_AVX512_HSUM_EPI64(v_expr, out_u64)                                     \
    do {                                                                          \
        __m512i _vv   = (v_expr);                                                 \
        __m256i _lo   = _mm512_castsi512_si256(_vv);                              \
        __m256i _hi   = _mm512_extracti64x4_epi64(_vv, 1);                        \
        __m256i _s256 = _mm256_add_epi64(_lo, _hi);                               \
        SR_AVX2_HSUM_SAD_U64(_s256, (out_u64));                                   \
    } while (0)

SR_TARGET_AVX512
static void sr_hamming_scan_range_avx512(
    const uint8_t *db,
    size_t row_start,
    size_t row_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;
    if (row_bytes == 128) {
        __m512i q0, q1;
        SR_LOADU_SI512(q0, q + 0);
        SR_LOADU_SI512(q1, q + 64);
        for (size_t i = row_start; i < row_end; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                continue;
            }
            const uint8_t *r = db + (i << 7);
            if (i + 4 < row_end) {
                SR_PREFETCH_R(db + ((i + 4) << 7));
                SR_PREFETCH_R(db + ((i + 4) << 7) + 64);
            }
            __m512i r0, r1;
            SR_LOADU_SI512(r0, r + 0);
            SR_LOADU_SI512(r1, r + 64);
            __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(r0, q0));
            __m512i p1 = _mm512_popcnt_epi64(_mm512_xor_si512(r1, q1));
            __m512i sum = _mm512_add_epi64(p0, p1);
            uint64_t d64 = 0;
            SR_AVX512_HSUM_EPI64(sum, d64);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    if (row_bytes == 96) {
        __m512i q0;
        SR_LOADU_SI512(q0, q + 0);
        uint64_t q8  = sr_load_u64(q + 64);
        uint64_t q9  = sr_load_u64(q + 72);
        uint64_t q10 = sr_load_u64(q + 80);
        uint64_t q11 = sr_load_u64(q + 88);
        for (size_t i = row_start; i < row_end; ++i) {
            if (active_mask != NULL && active_mask[i] == 0) {
                continue;
            }
            const uint8_t *r = db + i * 96;
            if (i + 4 < row_end) {
                SR_PREFETCH_R(db + (i + 4) * 96);
            }
            __m512i r0;
            SR_LOADU_SI512(r0, r);
            __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(r0, q0));
            uint64_t d64 = 0;
            SR_AVX512_HSUM_EPI64(p0, d64);
            d64 += (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 64) ^ q8)
                 + (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 72) ^ q9)
                 + (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 80) ^ q10)
                 + (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 88) ^ q11);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t i = row_start; i < row_end; ++i) {
        if (active_mask != NULL && active_mask[i] == 0) {
            continue;
        }
        const uint8_t *r = db + i * row_bytes;
        __m512i acc = _mm512_setzero_si512();
        size_t j = 0;
        for (; j + 64 <= row_bytes; j += 64) {
            __m512i rv, qv;
            SR_LOADU_SI512(rv, r + j);
            SR_LOADU_SI512(qv, q + j);
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(rv, qv)));
        }
        uint64_t d64 = 0;
        SR_AVX512_HSUM_EPI64(acc, d64);
        for (; j + 8 <= row_bytes; j += 8) {
            d64 += (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + j) ^ sr_load_u64(q + j));
        }
        for (; j < row_bytes; ++j) {
            d64 += (uint64_t)sr_popcnt8((uint8_t)(r[j] ^ q[j]));
        }
        uint16_t dist = sr_clamp_u16(d64);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, (int64_t)i);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

SR_TARGET_AVX512
static void sr_hamming_scan_indexed_avx512(
    const uint8_t *db,
    const uint8_t *doc_ids_bytes,
    size_t pos_start,
    size_t pos_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    size_t active_mask_len,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
    uint16_t worst_dist = (*heap_len == cap) ? heap[0].dist : (uint16_t)65535U;
    if (row_bytes == 128) {
        __m512i q0, q1;
        SR_LOADU_SI512(q0, q + 0);
        SR_LOADU_SI512(q1, q + 64);
        for (size_t pos = pos_start; pos < pos_end; ++pos) {
            int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (doc_id < 0) {
                continue;
            }
            if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
                continue;
            }
            const uint8_t *r = db + (pos << 7);
            if (pos + 4 < pos_end) {
                SR_PREFETCH_R(db + ((pos + 4) << 7));
                SR_PREFETCH_R(db + ((pos + 4) << 7) + 64);
            }
            __m512i r0, r1;
            SR_LOADU_SI512(r0, r + 0);
            SR_LOADU_SI512(r1, r + 64);
            __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(r0, q0));
            __m512i p1 = _mm512_popcnt_epi64(_mm512_xor_si512(r1, q1));
            __m512i sum = _mm512_add_epi64(p0, p1);
            uint64_t d64 = 0;
            SR_AVX512_HSUM_EPI64(sum, d64);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, doc_id);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    if (row_bytes == 96) {
        __m512i q0;
        SR_LOADU_SI512(q0, q + 0);
        uint64_t q8  = sr_load_u64(q + 64);
        uint64_t q9  = sr_load_u64(q + 72);
        uint64_t q10 = sr_load_u64(q + 80);
        uint64_t q11 = sr_load_u64(q + 88);
        for (size_t pos = pos_start; pos < pos_end; ++pos) {
            int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
            if (doc_id < 0) {
                continue;
            }
            if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
                continue;
            }
            const uint8_t *r = db + pos * 96;
            if (pos + 4 < pos_end) {
                SR_PREFETCH_R(db + (pos + 4) * 96);
            }
            __m512i r0;
            SR_LOADU_SI512(r0, r);
            __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(r0, q0));
            uint64_t d64 = 0;
            SR_AVX512_HSUM_EPI64(p0, d64);
            d64 += (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 64) ^ q8)
                 + (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 72) ^ q9)
                 + (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 80) ^ q10)
                 + (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + 88) ^ q11);
            uint16_t dist = (uint16_t)d64;
            if (*heap_len < cap || dist <= worst_dist) {
                sr_ham_push(heap, heap_len, cap, dist, doc_id);
                if (*heap_len == cap) {
                    worst_dist = heap[0].dist;
                }
            }
        }
        SR_MSVC_VZEROUPPER();
        return;
    }
    for (size_t pos = pos_start; pos < pos_end; ++pos) {
        int64_t doc_id = (int64_t)sr_load_i32_once(doc_ids_bytes + pos * sizeof(int32_t));
        if (doc_id < 0) {
            continue;
        }
        if (active_mask != NULL && ((uint64_t)doc_id >= (uint64_t)active_mask_len || active_mask[(size_t)doc_id] == 0)) {
            continue;
        }
        const uint8_t *r = db + pos * row_bytes;
        __m512i acc = _mm512_setzero_si512();
        size_t j = 0;
        for (; j + 64 <= row_bytes; j += 64) {
            __m512i rv, qv;
            SR_LOADU_SI512(rv, r + j);
            SR_LOADU_SI512(qv, q + j);
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(rv, qv)));
        }
        uint64_t d64 = 0;
        SR_AVX512_HSUM_EPI64(acc, d64);
        for (; j + 8 <= row_bytes; j += 8) {
            d64 += (uint64_t)SR_X86_POPCNT64(sr_load_u64(r + j) ^ sr_load_u64(q + j));
        }
        for (; j < row_bytes; ++j) {
            d64 += (uint64_t)sr_popcnt8((uint8_t)(r[j] ^ q[j]));
        }
        uint16_t dist = sr_clamp_u16(d64);
        if (*heap_len < cap || dist <= worst_dist) {
            sr_ham_push(heap, heap_len, cap, dist, doc_id);
            if (*heap_len == cap) {
                worst_dist = heap[0].dist;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

static void sr_dispatch_hamming_range(
    int isa,
    const uint8_t *db,
    size_t row_start,
    size_t row_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
#if SR_ARCH_NEON
    (void)isa;
    sr_hamming_scan_range_neon(db, row_start, row_end, row_bytes, q, active_mask, heap, heap_len, cap);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        sr_hamming_scan_range_avx512(db, row_start, row_end, row_bytes, q, active_mask, heap, heap_len, cap);
    } else
#endif
    if (isa == SR_ISA_AVX2) {
        sr_hamming_scan_range_avx2(db, row_start, row_end, row_bytes, q, active_mask, heap, heap_len, cap);
    } else {
        sr_hamming_scan_range_scalar(db, row_start, row_end, row_bytes, q, active_mask, heap, heap_len, cap);
    }
#else
    (void)isa;
    sr_hamming_scan_range_scalar(db, row_start, row_end, row_bytes, q, active_mask, heap, heap_len, cap);
#endif
}

static void sr_dispatch_hamming_indexed(
    int isa,
    const uint8_t *db,
    const uint8_t *doc_ids_bytes,
    size_t pos_start,
    size_t pos_end,
    size_t row_bytes,
    const uint8_t *q,
    const uint8_t *active_mask,
    size_t active_mask_len,
    sr_ham_item_t *heap,
    size_t *heap_len,
    size_t cap
) {
#if SR_ARCH_NEON
    (void)isa;
    sr_hamming_scan_indexed_neon(db, doc_ids_bytes, pos_start, pos_end, row_bytes, q, active_mask, active_mask_len, heap, heap_len, cap);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        sr_hamming_scan_indexed_avx512(db, doc_ids_bytes, pos_start, pos_end, row_bytes, q, active_mask, active_mask_len, heap, heap_len, cap);
    } else
#endif
    if (isa == SR_ISA_AVX2) {
        sr_hamming_scan_indexed_avx2(db, doc_ids_bytes, pos_start, pos_end, row_bytes, q, active_mask, active_mask_len, heap, heap_len, cap);
    } else {
        sr_hamming_scan_indexed_scalar(db, doc_ids_bytes, pos_start, pos_end, row_bytes, q, active_mask, active_mask_len, heap, heap_len, cap);
    }
#else
    (void)isa;
    sr_hamming_scan_indexed_scalar(db, doc_ids_bytes, pos_start, pos_end, row_bytes, q, active_mask, active_mask_len, heap, heap_len, cap);
#endif
}

/* -------------------------------------------------------------------------
 * Kernel 3 helpers: 4-bit asymmetric RaBitQ candidate scorer (prefetched + MT)
 * ------------------------------------------------------------------------- */

static SR_INLINE void sr_prefetch_row(
    const uint8_t *packed, size_t n_rows, size_t stride,
    const uint8_t *cand_bytes, size_t next_c, size_t c_end
) {
    if (next_c < c_end && stride > 0) {
        int64_t next_rid = sr_load_i64(cand_bytes + next_c * sizeof(int64_t));
        if (next_rid >= 0 && (uint64_t)next_rid < (uint64_t)n_rows) {
            const uint8_t *nr = packed + (size_t)next_rid * stride;
            SR_PREFETCH_R(nr);
            if (stride > 64)  SR_PREFETCH_R(nr + 64);
            if (stride > 128) SR_PREFETCH_R(nr + 128);
            if (stride > 192) SR_PREFETCH_R(nr + 192);
            if (stride > 256) SR_PREFETCH_R(nr + 256);
            if (stride > 320) SR_PREFETCH_R(nr + 320);
            if (stride > 384) SR_PREFETCH_R(nr + 384);
            if (stride > 448) SR_PREFETCH_R(nr + 448);
        }
    }
}

#if !SR_ARCH_NEON

static void sr_rabitq4_score_range_scalar(
    const uint8_t *packed4,
    size_t n_rows,
    size_t d_half,
    const uint8_t *alpha_bytes,
    const float *zq_even,
    const float *zq_odd,
    const uint8_t *cand_bytes,
    size_t c_start,
    size_t c_end,
    float scale_q,
    float bias_term,
    const uint8_t *erased_mask,
    uint8_t *out_bytes
) {
    for (size_t c = c_start; c < c_end; ++c) {
        sr_prefetch_row(packed4, n_rows, d_half, cand_bytes, c + 2, c_end);
        int64_t rid = sr_load_i64(cand_bytes + c * sizeof(int64_t));
        if (rid < 0 || (uint64_t)rid >= (uint64_t)n_rows || (erased_mask != NULL && erased_mask[(size_t)rid] != 0)) {
            sr_store_f32(out_bytes + c * sizeof(float), -1e9f);
            continue;
        }
        const uint8_t *row = packed4 + (size_t)rid * d_half;
        float dot_q = 0.0f;
        for (size_t j = 0; j < d_half; ++j) {
            uint8_t p = row[j];
            dot_q += (float)(p & 0x0FU) * zq_even[j] + (float)(p >> 4) * zq_odd[j];
        }
        float alpha = sr_load_f32(alpha_bytes + (size_t)rid * sizeof(float));
        sr_store_f32(out_bytes + c * sizeof(float), (dot_q * scale_q - bias_term) * alpha);
    }
}

#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON

static void sr_rabitq4_score_range_neon(
    const uint8_t *packed4,
    size_t n_rows,
    size_t d_half,
    const uint8_t *alpha_bytes,
    const float *zq_even,
    const float *zq_odd,
    const uint8_t *cand_bytes,
    size_t c_start,
    size_t c_end,
    float scale_q,
    float bias_term,
    const uint8_t *erased_mask,
    uint8_t *out_bytes
) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0FU);
    for (size_t c = c_start; c < c_end; ++c) {
        sr_prefetch_row(packed4, n_rows, d_half, cand_bytes, c + 2, c_end);
        int64_t rid = sr_load_i64(cand_bytes + c * sizeof(int64_t));
        if (rid < 0 || (uint64_t)rid >= (uint64_t)n_rows || (erased_mask != NULL && erased_mask[(size_t)rid] != 0)) {
            sr_store_f32(out_bytes + c * sizeof(float), -1e9f);
            continue;
        }
        const uint8_t *row = packed4 + (size_t)rid * d_half;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        size_t j = 0;
        for (; j + 16 <= d_half; j += 16) {
            uint8x16_t bytes = vld1q_u8(row + j);
            uint8x16_t lo8 = vandq_u8(bytes, mask0f);
            uint8x16_t hi8 = vshrq_n_u8(bytes, 4);

            uint16x8_t lo16_0 = vmovl_u8(vget_low_u8(lo8));
            uint16x8_t lo16_1 = vmovl_u8(vget_high_u8(lo8));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16_0))),  vld1q_f32(zq_even + j + 0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16_0))), vld1q_f32(zq_even + j + 4));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16_1))),  vld1q_f32(zq_even + j + 8));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16_1))), vld1q_f32(zq_even + j + 12));

            uint16x8_t hi16_0 = vmovl_u8(vget_low_u8(hi8));
            uint16x8_t hi16_1 = vmovl_u8(vget_high_u8(hi8));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16_0))),  vld1q_f32(zq_odd + j + 0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16_0))), vld1q_f32(zq_odd + j + 4));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16_1))),  vld1q_f32(zq_odd + j + 8));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16_1))), vld1q_f32(zq_odd + j + 12));
        }
        float32x4_t sum4 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        float dot_q = vaddvq_f32(sum4);
        for (; j < d_half; ++j) {
            uint8_t p = row[j];
            dot_q += (float)(p & 0x0FU) * zq_even[j] + (float)(p >> 4) * zq_odd[j];
        }
        float alpha = sr_load_f32(alpha_bytes + (size_t)rid * sizeof(float));
        sr_store_f32(out_bytes + c * sizeof(float), (dot_q * scale_q - bias_term) * alpha);
    }
}

#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86

#define SR_AVX2_HSUM_PS(v_expr, out_f32)                                          \
    do {                                                                          \
        __m256 _vv = (v_expr);                                                    \
        __m128 _lo = _mm256_castps256_ps128(_vv);                                 \
        __m128 _hi = _mm256_extractf128_ps(_vv, 1);                               \
        __m128 _s  = _mm_add_ps(_lo, _hi);                                        \
        __m128 _sh = _mm_movehdup_ps(_s);                                         \
        _s = _mm_add_ps(_s, _sh);                                                 \
        _sh = _mm_movehl_ps(_sh, _s);                                             \
        _s = _mm_add_ss(_s, _sh);                                                 \
        (out_f32) = _mm_cvtss_f32(_s);                                            \
    } while (0)

SR_TARGET_AVX2
static void sr_rabitq4_score_range_avx2(
    const uint8_t *packed4,
    size_t n_rows,
    size_t d_half,
    const uint8_t *alpha_bytes,
    const float *zq_even,
    const float *zq_odd,
    const uint8_t *cand_bytes,
    size_t c_start,
    size_t c_end,
    float scale_q,
    float bias_term,
    const uint8_t *erased_mask,
    uint8_t *out_bytes
) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (size_t c = c_start; c < c_end; ++c) {
        sr_prefetch_row(packed4, n_rows, d_half, cand_bytes, c + 2, c_end);
        int64_t rid = sr_load_i64(cand_bytes + c * sizeof(int64_t));
        if (rid < 0 || (uint64_t)rid >= (uint64_t)n_rows || (erased_mask != NULL && erased_mask[(size_t)rid] != 0)) {
            sr_store_f32(out_bytes + c * sizeof(float), -1e9f);
            continue;
        }
        const uint8_t *row = packed4 + (size_t)rid * d_half;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 16 <= d_half; j += 16) {
            __m128i bytes;
            SR_LOADU_SI128(bytes, row + j);
            __m128i lo8 = _mm_and_si128(bytes, mask0f);
            __m128i hi8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

            __m256 flo0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
            __m256 flo1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo8, 8)));
            __m256 fhi0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));
            __m256 fhi1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi8, 8)));

            acc0 = _mm256_fmadd_ps(flo0, _mm256_loadu_ps(zq_even + j + 0), acc0);
            acc1 = _mm256_fmadd_ps(flo1, _mm256_loadu_ps(zq_even + j + 8), acc1);
            acc2 = _mm256_fmadd_ps(fhi0, _mm256_loadu_ps(zq_odd + j + 0),  acc2);
            acc3 = _mm256_fmadd_ps(fhi1, _mm256_loadu_ps(zq_odd + j + 8),  acc3);
        }
        for (; j + 8 <= d_half; j += 8) {
            uint64_t b64 = sr_load_u64(row + j);
            __m128i bytes = _mm_cvtsi64_si128((long long)b64);
            __m128i lo8 = _mm_and_si128(bytes, mask0f);
            __m128i hi8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
            __m256 flo0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
            __m256 fhi0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));
            acc0 = _mm256_fmadd_ps(flo0, _mm256_loadu_ps(zq_even + j), acc0);
            acc2 = _mm256_fmadd_ps(fhi0, _mm256_loadu_ps(zq_odd + j),  acc2);
        }
        __m256 sum8 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        float dot_q = 0.0f;
        SR_AVX2_HSUM_PS(sum8, dot_q);
        for (; j < d_half; ++j) {
            uint8_t p = row[j];
            dot_q += (float)(p & 0x0FU) * zq_even[j] + (float)(p >> 4) * zq_odd[j];
        }
        float alpha = sr_load_f32(alpha_bytes + (size_t)rid * sizeof(float));
        sr_store_f32(out_bytes + c * sizeof(float), (dot_q * scale_q - bias_term) * alpha);
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512

SR_TARGET_AVX512
static void sr_rabitq4_score_range_avx512(
    const uint8_t *packed4,
    size_t n_rows,
    size_t d_half,
    const uint8_t *alpha_bytes,
    const float *zq_even,
    const float *zq_odd,
    const uint8_t *cand_bytes,
    size_t c_start,
    size_t c_end,
    float scale_q,
    float bias_term,
    const uint8_t *erased_mask,
    uint8_t *out_bytes
) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (size_t c = c_start; c < c_end; ++c) {
        sr_prefetch_row(packed4, n_rows, d_half, cand_bytes, c + 2, c_end);
        int64_t rid = sr_load_i64(cand_bytes + c * sizeof(int64_t));
        if (rid < 0 || (uint64_t)rid >= (uint64_t)n_rows || (erased_mask != NULL && erased_mask[(size_t)rid] != 0)) {
            sr_store_f32(out_bytes + c * sizeof(float), -1e9f);
            continue;
        }
        const uint8_t *row = packed4 + (size_t)rid * d_half;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        size_t j = 0;
        for (; j + 32 <= d_half; j += 32) {
            __m128i b0, b1;
            SR_LOADU_SI128(b0, row + j);
            SR_LOADU_SI128(b1, row + j + 16);
            __m512 flo0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b0, mask0f)));
            __m512 fhi0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b0, 4), mask0f)));
            __m512 flo1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b1, mask0f)));
            __m512 fhi1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b1, 4), mask0f)));
            acc0 = _mm512_fmadd_ps(flo0, _mm512_loadu_ps(zq_even + j),      acc0);
            acc1 = _mm512_fmadd_ps(fhi0, _mm512_loadu_ps(zq_odd  + j),      acc1);
            acc2 = _mm512_fmadd_ps(flo1, _mm512_loadu_ps(zq_even + j + 16), acc2);
            acc3 = _mm512_fmadd_ps(fhi1, _mm512_loadu_ps(zq_odd  + j + 16), acc3);
        }
        for (; j + 16 <= d_half; j += 16) {
            __m128i bytes;
            SR_LOADU_SI128(bytes, row + j);
            __m512 flo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bytes, mask0f)));
            __m512 fhi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f)));
            acc0 = _mm512_fmadd_ps(flo, _mm512_loadu_ps(zq_even + j), acc0);
            acc1 = _mm512_fmadd_ps(fhi, _mm512_loadu_ps(zq_odd  + j), acc1);
        }
        __m512 sum16 = _mm512_add_ps(_mm512_add_ps(acc0, acc2), _mm512_add_ps(acc1, acc3));
        __m256 hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sum16), 1));
        __m256 sum8 = _mm256_add_ps(_mm512_castps512_ps256(sum16), hi8);
        float dot_q = 0.0f;
        SR_AVX2_HSUM_PS(sum8, dot_q);
        for (; j < d_half; ++j) {
            uint8_t p = row[j];
            dot_q += (float)(p & 0x0FU) * zq_even[j] + (float)(p >> 4) * zq_odd[j];
        }
        float alpha = sr_load_f32(alpha_bytes + (size_t)rid * sizeof(float));
        sr_store_f32(out_bytes + c * sizeof(float), (dot_q * scale_q - bias_term) * alpha);
    }
    SR_MSVC_VZEROUPPER();
}

#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

/* -------------------------------------------------------------------------
 * Kernel 4 helpers: 1-bit asymmetric RaBitQ nibble-LUT candidate scorer
 * ------------------------------------------------------------------------- */

static void sr_rabitq1_score_range(
    const uint8_t *packed_sign,
    size_t n_rows,
    size_t row_bytes,
    const uint8_t *alpha_bytes,
    const float *lut_hi,
    const float *lut_lo,
    const uint8_t *cand_bytes,
    size_t c_start,
    size_t c_end,
    const uint8_t *erased_mask,
    uint8_t *out_bytes
) {
    for (size_t c = c_start; c < c_end; ++c) {
        sr_prefetch_row(packed_sign, n_rows, row_bytes, cand_bytes, c + 2, c_end);
        int64_t rid = sr_load_i64(cand_bytes + c * sizeof(int64_t));
        if (rid < 0 || (uint64_t)rid >= (uint64_t)n_rows || (erased_mask != NULL && erased_mask[(size_t)rid] != 0)) {
            sr_store_f32(out_bytes + c * sizeof(float), -1e9f);
            continue;
        }
        float alpha = sr_load_f32(alpha_bytes + (size_t)rid * sizeof(float));
        if (alpha >= 60000.0f) {
            sr_store_f32(out_bytes + c * sizeof(float), 0.0f);
            continue;
        }
        const uint8_t *row = packed_sign + (size_t)rid * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        size_t j = 0;
        for (; j + 4 <= row_bytes; j += 4) {
            uint8_t p0 = row[j + 0];
            uint8_t p1 = row[j + 1];
            uint8_t p2 = row[j + 2];
            uint8_t p3 = row[j + 3];
            acc0 += lut_hi[((j + 0) << 4) + (p0 >> 4)] + lut_lo[((j + 0) << 4) + (p0 & 0x0FU)];
            acc1 += lut_hi[((j + 1) << 4) + (p1 >> 4)] + lut_lo[((j + 1) << 4) + (p1 & 0x0FU)];
            acc2 += lut_hi[((j + 2) << 4) + (p2 >> 4)] + lut_lo[((j + 2) << 4) + (p2 & 0x0FU)];
            acc3 += lut_hi[((j + 3) << 4) + (p3 >> 4)] + lut_lo[((j + 3) << 4) + (p3 & 0x0FU)];
        }
        float dot = (acc0 + acc1) + (acc2 + acc3);
        for (; j < row_bytes; ++j) {
            uint8_t p = row[j];
            dot += lut_hi[(j << 4) + (p >> 4)] + lut_lo[(j << 4) + (p & 0x0FU)];
        }
        float denom = (alpha < 1e-4f) ? 1e-4f : alpha;
        sr_store_f32(out_bytes + c * sizeof(float), dot / denom);
    }
}

/* -------------------------------------------------------------------------
 * Kernel 5 helpers: Bit-sliced LexBloom 4-way AND + popcount (range-based)
 * ------------------------------------------------------------------------- */

#if !SR_ARCH_NEON

static uint64_t sr_lex_and4_popcnt_range_scalar(
    const uint8_t *r0,
    const uint8_t *r1,
    const uint8_t *r2,
    const uint8_t *r3,
    size_t w_start,
    size_t w_end,
    size_t n_words_u,
    uint64_t last_word_mask
) {
    uint64_t df = 0;
    for (size_t w = w_start; w < w_end; ++w) {
        size_t off = w * sizeof(uint64_t);
        uint64_t v = sr_load_u64(r0 + off) & sr_load_u64(r1 + off)
                   & sr_load_u64(r2 + off) & sr_load_u64(r3 + off);
        if (w + 1 == n_words_u) {
            v &= last_word_mask;
        }
        df += (uint64_t)sr_popcnt64_swar(v);
    }
    return df;
}

#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON

static uint64_t sr_lex_and4_popcnt_range_neon(
    const uint8_t *r0,
    const uint8_t *r1,
    const uint8_t *r2,
    const uint8_t *r3,
    size_t w_start,
    size_t w_end,
    size_t n_words_u,
    uint64_t last_word_mask
) {
    if (w_start >= w_end) {
        return 0;
    }
    uint64_t df = 0;
    size_t full_end = (w_end == n_words_u) ? (w_end - 1) : w_end;
    size_t w = w_start;
    while (w + 2 <= full_end) {
        uint8x16_t acc8 = vdupq_n_u8(0);
        size_t end = w + 32;
        if (end > full_end) {
            end = full_end;
        }
        for (; w + 2 <= end; w += 2) {
            size_t off = w * sizeof(uint64_t);
            uint8x16_t hw = vandq_u8(
                vandq_u8(vld1q_u8(r0 + off), vld1q_u8(r1 + off)),
                vandq_u8(vld1q_u8(r2 + off), vld1q_u8(r3 + off))
            );
            acc8 = vaddq_u8(acc8, vcntq_u8(hw));
        }
        df += (uint64_t)vaddlvq_u8(acc8);
    }
    for (; w < w_end; ++w) {
        size_t off = w * sizeof(uint64_t);
        uint64_t v = sr_load_u64(r0 + off) & sr_load_u64(r1 + off)
                   & sr_load_u64(r2 + off) & sr_load_u64(r3 + off);
        if (w + 1 == n_words_u) {
            v &= last_word_mask;
        }
        df += (uint64_t)__builtin_popcountll(v);
    }
    return df;
}

#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86

SR_TARGET_AVX2
static uint64_t sr_lex_and4_popcnt_range_avx2(
    const uint8_t *r0,
    const uint8_t *r1,
    const uint8_t *r2,
    const uint8_t *r3,
    size_t w_start,
    size_t w_end,
    size_t n_words_u,
    uint64_t last_word_mask
) {
    if (w_start >= w_end) {
        return 0;
    }
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    uint64_t df = 0;
    size_t full_end = (w_end == n_words_u) ? (w_end - 1) : w_end;
    size_t w = w_start;
    while (w + 4 <= full_end) {
        __m256i acc8 = zero;
        size_t end = w + 64;
        if (end > full_end) {
            end = full_end;
        }
        for (; w + 4 <= end; w += 4) {
            size_t off = w * sizeof(uint64_t);
            __m256i v0, v1, v2, v3;
            SR_LOADU_SI256(v0, r0 + off);
            SR_LOADU_SI256(v1, r1 + off);
            SR_LOADU_SI256(v2, r2 + off);
            SR_LOADU_SI256(v3, r3 + off);
            __m256i hw = _mm256_and_si256(_mm256_and_si256(v0, v1), _mm256_and_si256(v2, v3));
            SR_AVX2_POPCNT32_ADD(acc8, hw, lut, low_mask);
        }
        __m256i sad = _mm256_sad_epu8(acc8, zero);
        uint64_t part = 0;
        SR_AVX2_HSUM_SAD_U64(sad, part);
        df += part;
    }
    for (; w < w_end; ++w) {
        size_t off = w * sizeof(uint64_t);
        uint64_t v = sr_load_u64(r0 + off) & sr_load_u64(r1 + off)
                   & sr_load_u64(r2 + off) & sr_load_u64(r3 + off);
        if (w + 1 == n_words_u) {
            v &= last_word_mask;
        }
        df += (uint64_t)SR_X86_POPCNT64(v);
    }
    SR_MSVC_VZEROUPPER();
    return df;
}

#if SR_HAVE_AVX512

SR_TARGET_AVX512
static uint64_t sr_lex_and4_popcnt_range_avx512(
    const uint8_t *r0,
    const uint8_t *r1,
    const uint8_t *r2,
    const uint8_t *r3,
    size_t w_start,
    size_t w_end,
    size_t n_words_u,
    uint64_t last_word_mask
) {
    if (w_start >= w_end) {
        return 0;
    }
    __m512i acc = _mm512_setzero_si512();
    size_t full_end = (w_end == n_words_u) ? (w_end - 1) : w_end;
    size_t w = w_start;
    for (; w + 8 <= full_end; w += 8) {
        size_t off = w * sizeof(uint64_t);
        __m512i v0, v1, v2, v3;
        SR_LOADU_SI512(v0, r0 + off);
        SR_LOADU_SI512(v1, r1 + off);
        SR_LOADU_SI512(v2, r2 + off);
        SR_LOADU_SI512(v3, r3 + off);
        __m512i hw = _mm512_and_si512(_mm512_and_si512(v0, v1), _mm512_and_si512(v2, v3));
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(hw));
    }
    uint64_t df = 0;
    SR_AVX512_HSUM_EPI64(acc, df);
    for (; w < w_end; ++w) {
        size_t off = w * sizeof(uint64_t);
        uint64_t v = sr_load_u64(r0 + off) & sr_load_u64(r1 + off)
                   & sr_load_u64(r2 + off) & sr_load_u64(r3 + off);
        if (w + 1 == n_words_u) {
            v &= last_word_mask;
        }
        df += (uint64_t)SR_X86_POPCNT64(v);
    }
    SR_MSVC_VZEROUPPER();
    return df;
}

#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

static uint64_t sr_dispatch_lex_df_range(
    int isa,
    const uint8_t *r0,
    const uint8_t *r1,
    const uint8_t *r2,
    const uint8_t *r3,
    size_t w_start,
    size_t w_end,
    size_t n_words_u,
    uint64_t last_word_mask
) {
#if SR_ARCH_NEON
    (void)isa;
    return sr_lex_and4_popcnt_range_neon(r0, r1, r2, r3, w_start, w_end, n_words_u, last_word_mask);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (isa == SR_ISA_AVX512) {
        return sr_lex_and4_popcnt_range_avx512(r0, r1, r2, r3, w_start, w_end, n_words_u, last_word_mask);
    }
#endif
    if (isa == SR_ISA_AVX2) {
        return sr_lex_and4_popcnt_range_avx2(r0, r1, r2, r3, w_start, w_end, n_words_u, last_word_mask);
    }
    return sr_lex_and4_popcnt_range_scalar(r0, r1, r2, r3, w_start, w_end, n_words_u, last_word_mask);
#else
    (void)isa;
    return sr_lex_and4_popcnt_range_scalar(r0, r1, r2, r3, w_start, w_end, n_words_u, last_word_mask);
#endif
}

/* -------------------------------------------------------------------------
 * Kernel 7 & 8 helpers: Alignment-safe SIMD FMA float32 dot-product
 *   Accepts raw `const uint8_t *` (zero alignment / strict-aliasing UB).
 * ------------------------------------------------------------------------- */

#if !SR_ARCH_NEON

static SR_INLINE float sr_dot_f32_scalar(const uint8_t *a_bytes, const uint8_t *b_bytes, size_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t j = 0;
    for (; j + 4 <= dim; j += 4) {
        s0 += sr_load_f32(a_bytes + (j + 0) * 4U) * sr_load_f32(b_bytes + (j + 0) * 4U);
        s1 += sr_load_f32(a_bytes + (j + 1) * 4U) * sr_load_f32(b_bytes + (j + 1) * 4U);
        s2 += sr_load_f32(a_bytes + (j + 2) * 4U) * sr_load_f32(b_bytes + (j + 2) * 4U);
        s3 += sr_load_f32(a_bytes + (j + 3) * 4U) * sr_load_f32(b_bytes + (j + 3) * 4U);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; j < dim; ++j) {
        s += sr_load_f32(a_bytes + j * 4U) * sr_load_f32(b_bytes + j * 4U);
    }
    return s;
}

static void sr_matvec_range_scalar(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim, uint8_t *out_bytes
) {
    size_t row_b = dim * sizeof(float);
    for (size_t i = r_start; i < r_end; ++i) {
        sr_store_f32(out_bytes + i * sizeof(float), sr_dot_f32_scalar(mat + i * row_b, vec, dim));
    }
}

static void sr_matvec_topk_range_scalar(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim,
    const uint8_t *dead_mask, sr_score_item_t *heap, size_t *heap_len, size_t cap
) {
    size_t row_b = dim * sizeof(float);
    float worst = (*heap_len == cap) ? heap[0].score : sr_neg_inf();
    for (size_t i = r_start; i < r_end; ++i) {
        if (dead_mask != NULL && dead_mask[i] != 0) {
            continue;
        }
        float sc = sr_dot_f32_scalar(mat + i * row_b, vec, dim);
        if (!(sc == sc)) {
            sc = sr_neg_inf();
        }
        if (*heap_len < cap || sc >= worst) {
            sr_score_push(heap, heap_len, cap, sc, (int64_t)i);
            if (*heap_len == cap) {
                worst = heap[0].score;
            }
        }
    }
}

#endif /* !SR_ARCH_NEON */

#if SR_ARCH_NEON

static SR_INLINE float sr_dot_f32_neon(const uint8_t *a_bytes, const uint8_t *b_bytes, size_t dim) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    size_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        s0 = vfmaq_f32(s0, sr_loadu_f32x4_neon(a_bytes + (j + 0)  * 4U), sr_loadu_f32x4_neon(b_bytes + (j + 0)  * 4U));
        s1 = vfmaq_f32(s1, sr_loadu_f32x4_neon(a_bytes + (j + 4)  * 4U), sr_loadu_f32x4_neon(b_bytes + (j + 4)  * 4U));
        s2 = vfmaq_f32(s2, sr_loadu_f32x4_neon(a_bytes + (j + 8)  * 4U), sr_loadu_f32x4_neon(b_bytes + (j + 8)  * 4U));
        s3 = vfmaq_f32(s3, sr_loadu_f32x4_neon(a_bytes + (j + 12) * 4U), sr_loadu_f32x4_neon(b_bytes + (j + 12) * 4U));
    }
    for (; j + 4 <= dim; j += 4) {
        s0 = vfmaq_f32(s0, sr_loadu_f32x4_neon(a_bytes + j * 4U), sr_loadu_f32x4_neon(b_bytes + j * 4U));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; j < dim; ++j) {
        s += sr_load_f32(a_bytes + j * 4U) * sr_load_f32(b_bytes + j * 4U);
    }
    return s;
}

static void sr_matvec_range_neon(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim, uint8_t *out_bytes
) {
    size_t row_b = dim * sizeof(float);
    for (size_t i = r_start; i < r_end; ++i) {
        if (i + 2 < r_end) {
            SR_PREFETCH_R(mat + (i + 2) * row_b);
        }
        sr_store_f32(out_bytes + i * sizeof(float), sr_dot_f32_neon(mat + i * row_b, vec, dim));
    }
}

static void sr_matvec_topk_range_neon(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim,
    const uint8_t *dead_mask, sr_score_item_t *heap, size_t *heap_len, size_t cap
) {
    size_t row_b = dim * sizeof(float);
    float worst = (*heap_len == cap) ? heap[0].score : sr_neg_inf();
    for (size_t i = r_start; i < r_end; ++i) {
        if (dead_mask != NULL && dead_mask[i] != 0) {
            continue;
        }
        if (i + 2 < r_end) {
            SR_PREFETCH_R(mat + (i + 2) * row_b);
        }
        float sc = sr_dot_f32_neon(mat + i * row_b, vec, dim);
        if (!(sc == sc)) {
            sc = sr_neg_inf();
        }
        if (*heap_len < cap || sc >= worst) {
            sr_score_push(heap, heap_len, cap, sc, (int64_t)i);
            if (*heap_len == cap) {
                worst = heap[0].score;
            }
        }
    }
}

#endif /* SR_ARCH_NEON */

#if SR_ARCH_X86

SR_TARGET_AVX2
static void sr_matvec_range_avx2(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim, uint8_t *out_bytes
) {
    size_t row_b = dim * sizeof(float);
    for (size_t i = r_start; i < r_end; ++i) {
        const uint8_t *a = mat + i * row_b;
        if (i + 2 < r_end) {
            SR_PREFETCH_R(mat + (i + 2) * row_b);
        }
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 32 <= dim; j += 32) {
            __m256 a0, b0, a1, b1, a2, b2, a3, b3;
            SR_LOADU_PS256(a0, a   + (j + 0)  * 4U); SR_LOADU_PS256(b0, vec + (j + 0)  * 4U);
            SR_LOADU_PS256(a1, a   + (j + 8)  * 4U); SR_LOADU_PS256(b1, vec + (j + 8)  * 4U);
            SR_LOADU_PS256(a2, a   + (j + 16) * 4U); SR_LOADU_PS256(b2, vec + (j + 16) * 4U);
            SR_LOADU_PS256(a3, a   + (j + 24) * 4U); SR_LOADU_PS256(b3, vec + (j + 24) * 4U);
            s0 = _mm256_fmadd_ps(a0, b0, s0);
            s1 = _mm256_fmadd_ps(a1, b1, s1);
            s2 = _mm256_fmadd_ps(a2, b2, s2);
            s3 = _mm256_fmadd_ps(a3, b3, s3);
        }
        for (; j + 8 <= dim; j += 8) {
            __m256 av, bv;
            SR_LOADU_PS256(av, a + j * 4U); SR_LOADU_PS256(bv, vec + j * 4U);
            s0 = _mm256_fmadd_ps(av, bv, s0);
        }
        __m256 sum8 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        float sc = 0.0f;
        SR_AVX2_HSUM_PS(sum8, sc);
        for (; j < dim; ++j) {
            sc += sr_load_f32(a + j * 4U) * sr_load_f32(vec + j * 4U);
        }
        sr_store_f32(out_bytes + i * sizeof(float), sc);
    }
    SR_MSVC_VZEROUPPER();
}

SR_TARGET_AVX2
static void sr_matvec_topk_range_avx2(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim,
    const uint8_t *dead_mask, sr_score_item_t *heap, size_t *heap_len, size_t cap
) {
    size_t row_b = dim * sizeof(float);
    float worst = (*heap_len == cap) ? heap[0].score : sr_neg_inf();
    for (size_t i = r_start; i < r_end; ++i) {
        if (dead_mask != NULL && dead_mask[i] != 0) {
            continue;
        }
        const uint8_t *a = mat + i * row_b;
        if (i + 2 < r_end) {
            SR_PREFETCH_R(mat + (i + 2) * row_b);
        }
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 32 <= dim; j += 32) {
            __m256 a0, b0, a1, b1, a2, b2, a3, b3;
            SR_LOADU_PS256(a0, a   + (j + 0)  * 4U); SR_LOADU_PS256(b0, vec + (j + 0)  * 4U);
            SR_LOADU_PS256(a1, a   + (j + 8)  * 4U); SR_LOADU_PS256(b1, vec + (j + 8)  * 4U);
            SR_LOADU_PS256(a2, a   + (j + 16) * 4U); SR_LOADU_PS256(b2, vec + (j + 16) * 4U);
            SR_LOADU_PS256(a3, a   + (j + 24) * 4U); SR_LOADU_PS256(b3, vec + (j + 24) * 4U);
            s0 = _mm256_fmadd_ps(a0, b0, s0);
            s1 = _mm256_fmadd_ps(a1, b1, s1);
            s2 = _mm256_fmadd_ps(a2, b2, s2);
            s3 = _mm256_fmadd_ps(a3, b3, s3);
        }
        for (; j + 8 <= dim; j += 8) {
            __m256 av, bv;
            SR_LOADU_PS256(av, a + j * 4U); SR_LOADU_PS256(bv, vec + j * 4U);
            s0 = _mm256_fmadd_ps(av, bv, s0);
        }
        __m256 sum8 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        float sc = 0.0f;
        SR_AVX2_HSUM_PS(sum8, sc);
        for (; j < dim; ++j) {
            sc += sr_load_f32(a + j * 4U) * sr_load_f32(vec + j * 4U);
        }
        if (!(sc == sc)) {
            sc = sr_neg_inf();
        }
        if (*heap_len < cap || sc >= worst) {
            sr_score_push(heap, heap_len, cap, sc, (int64_t)i);
            if (*heap_len == cap) {
                worst = heap[0].score;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

#if SR_HAVE_AVX512

SR_TARGET_AVX512
static void sr_matvec_range_avx512(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim, uint8_t *out_bytes
) {
    size_t row_b = dim * sizeof(float);
    for (size_t i = r_start; i < r_end; ++i) {
        const uint8_t *a = mat + i * row_b;
        if (i + 2 < r_end) {
            SR_PREFETCH_R(mat + (i + 2) * row_b);
        }
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps();
        __m512 s3 = _mm512_setzero_ps();
        size_t j = 0;
        for (; j + 64 <= dim; j += 64) {
            __m512 a0, b0, a1, b1, a2, b2, a3, b3;
            SR_LOADU_PS512(a0, a   + (j + 0)  * 4U); SR_LOADU_PS512(b0, vec + (j + 0)  * 4U);
            SR_LOADU_PS512(a1, a   + (j + 16) * 4U); SR_LOADU_PS512(b1, vec + (j + 16) * 4U);
            SR_LOADU_PS512(a2, a   + (j + 32) * 4U); SR_LOADU_PS512(b2, vec + (j + 32) * 4U);
            SR_LOADU_PS512(a3, a   + (j + 48) * 4U); SR_LOADU_PS512(b3, vec + (j + 48) * 4U);
            s0 = _mm512_fmadd_ps(a0, b0, s0);
            s1 = _mm512_fmadd_ps(a1, b1, s1);
            s2 = _mm512_fmadd_ps(a2, b2, s2);
            s3 = _mm512_fmadd_ps(a3, b3, s3);
        }
        for (; j + 16 <= dim; j += 16) {
            __m512 av, bv;
            SR_LOADU_PS512(av, a + j * 4U); SR_LOADU_PS512(bv, vec + j * 4U);
            s0 = _mm512_fmadd_ps(av, bv, s0);
        }
        __m512 sum16 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        __m256 hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sum16), 1));
        __m256 sum8 = _mm256_add_ps(_mm512_castps512_ps256(sum16), hi8);
        float sc = 0.0f;
        SR_AVX2_HSUM_PS(sum8, sc);
        for (; j < dim; ++j) {
            sc += sr_load_f32(a + j * 4U) * sr_load_f32(vec + j * 4U);
        }
        sr_store_f32(out_bytes + i * sizeof(float), sc);
    }
    SR_MSVC_VZEROUPPER();
}

SR_TARGET_AVX512
static void sr_matvec_topk_range_avx512(
    const uint8_t *mat, const uint8_t *vec, size_t r_start, size_t r_end, size_t dim,
    const uint8_t *dead_mask, sr_score_item_t *heap, size_t *heap_len, size_t cap
) {
    size_t row_b = dim * sizeof(float);
    float worst = (*heap_len == cap) ? heap[0].score : sr_neg_inf();
    for (size_t i = r_start; i < r_end; ++i) {
        if (dead_mask != NULL && dead_mask[i] != 0) {
            continue;
        }
        const uint8_t *a = mat + i * row_b;
        if (i + 2 < r_end) {
            SR_PREFETCH_R(mat + (i + 2) * row_b);
        }
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps();
        __m512 s3 = _mm512_setzero_ps();
        size_t j = 0;
        for (; j + 64 <= dim; j += 64) {
            __m512 a0, b0, a1, b1, a2, b2, a3, b3;
            SR_LOADU_PS512(a0, a   + (j + 0)  * 4U); SR_LOADU_PS512(b0, vec + (j + 0)  * 4U);
            SR_LOADU_PS512(a1, a   + (j + 16) * 4U); SR_LOADU_PS512(b1, vec + (j + 16) * 4U);
            SR_LOADU_PS512(a2, a   + (j + 32) * 4U); SR_LOADU_PS512(b2, vec + (j + 32) * 4U);
            SR_LOADU_PS512(a3, a   + (j + 48) * 4U); SR_LOADU_PS512(b3, vec + (j + 48) * 4U);
            s0 = _mm512_fmadd_ps(a0, b0, s0);
            s1 = _mm512_fmadd_ps(a1, b1, s1);
            s2 = _mm512_fmadd_ps(a2, b2, s2);
            s3 = _mm512_fmadd_ps(a3, b3, s3);
        }
        for (; j + 16 <= dim; j += 16) {
            __m512 av, bv;
            SR_LOADU_PS512(av, a + j * 4U); SR_LOADU_PS512(bv, vec + j * 4U);
            s0 = _mm512_fmadd_ps(av, bv, s0);
        }
        __m512 sum16 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        __m256 hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sum16), 1));
        __m256 sum8 = _mm256_add_ps(_mm512_castps512_ps256(sum16), hi8);
        float sc = 0.0f;
        SR_AVX2_HSUM_PS(sum8, sc);
        for (; j < dim; ++j) {
            sc += sr_load_f32(a + j * 4U) * sr_load_f32(vec + j * 4U);
        }
        if (!(sc == sc)) {
            sc = sr_neg_inf();
        }
        if (*heap_len < cap || sc >= worst) {
            sr_score_push(heap, heap_len, cap, sc, (int64_t)i);
            if (*heap_len == cap) {
                worst = heap[0].score;
            }
        }
    }
    SR_MSVC_VZEROUPPER();
}

#endif /* SR_HAVE_AVX512 */
#endif /* SR_ARCH_X86 */

/* -------------------------------------------------------------------------
 * Parallel task callbacks (all use overflow-free sr_partition_range)
 * ------------------------------------------------------------------------- */

typedef struct {
    int            isa;
    const uint8_t *db;
    size_t         n_rows;
    size_t         row_bytes;
    const uint8_t *q;
    const uint8_t *active_mask;
    size_t         cap;
    sr_ham_item_t *heaps;
    size_t         heap_lens[SR_MAX_THREADS];
} sr_ham_dense_ctx_t;

static void sr_task_ham_dense(void *raw, int tid, int n_threads) {
    sr_ham_dense_ctx_t *c = (sr_ham_dense_ctx_t *)raw;
    size_t r0 = 0, r1 = 0;
    sr_partition_range(c->n_rows, tid, n_threads, &r0, &r1);
    size_t hlen = 0;
    sr_ham_item_t *my_heap = c->heaps + (size_t)tid * c->cap;
    sr_dispatch_hamming_range(c->isa, c->db, r0, r1, c->row_bytes, c->q, c->active_mask, my_heap, &hlen, c->cap);
    c->heap_lens[tid] = hlen;
}

typedef struct {
    int            isa;
    const uint8_t *ivf_db;
    const uint8_t *ivf_ids;
    const size_t  *starts_copy; /* validated snapshot (zero TOCTOU!) */
    size_t         n_slices;
    const size_t  *prefix;      /* length n_slices + 2 */
    size_t         total_scan;
    size_t         row_bytes;
    const uint8_t *q;
    const uint8_t *delta_db;
    const uint8_t *delta_ids;
    size_t         n_delta;
    const uint8_t *active_mask;
    size_t         active_mask_len;
    size_t         cap;
    sr_ham_item_t *heaps;
    size_t         heap_lens[SR_MAX_THREADS];
} sr_ham_slices_ctx_t;

static void sr_task_ham_slices(void *raw, int tid, int n_threads) {
    sr_ham_slices_ctx_t *c = (sr_ham_slices_ctx_t *)raw;
    size_t g0 = 0, g1 = 0;
    sr_partition_range(c->total_scan, tid, n_threads, &g0, &g1);
    size_t hlen = 0;
    sr_ham_item_t *my_heap = c->heaps + (size_t)tid * c->cap;
    if (g0 >= g1) {
        c->heap_lens[tid] = 0;
        return;
    }

    size_t n_segs = c->n_slices + (c->n_delta > 0 ? 1U : 0U);
    size_t lo = 0, hi = n_segs;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (c->prefix[mid + 1] <= g0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    size_t cur = g0;
    for (size_t seg = lo; seg < n_segs && cur < g1; ++seg) {
        size_t seg_p0 = c->prefix[seg];
        size_t seg_p1 = c->prefix[seg + 1];
        if (seg_p1 <= cur) {
            continue;
        }
        size_t seg_end = (g1 < seg_p1) ? g1 : seg_p1;
        size_t off0 = cur - seg_p0;
        size_t off1 = seg_end - seg_p0;
        if (seg < c->n_slices) {
            size_t s0 = c->starts_copy[seg];
            sr_dispatch_hamming_indexed(
                c->isa, c->ivf_db, c->ivf_ids, s0 + off0, s0 + off1,
                c->row_bytes, c->q, c->active_mask, c->active_mask_len,
                my_heap, &hlen, c->cap
            );
        } else {
            sr_dispatch_hamming_indexed(
                c->isa, c->delta_db, c->delta_ids, off0, off1,
                c->row_bytes, c->q, c->active_mask, c->active_mask_len,
                my_heap, &hlen, c->cap
            );
        }
        cur = seg_end;
    }
    c->heap_lens[tid] = hlen;
}

typedef struct {
    int            isa;
    const uint8_t *packed4;
    size_t         n_rows;
    size_t         d_half;
    const uint8_t *alpha_bytes;
    const float   *zq_even;
    const float   *zq_odd;
    const uint8_t *cand_bytes;
    size_t         n_cand;
    float          scale_q;
    float          bias_term;
    const uint8_t *erased_mask;
    uint8_t       *out_bytes;
} sr_rq4_ctx_t;

static void sr_task_rq4(void *raw, int tid, int n_threads) {
    sr_rq4_ctx_t *c = (sr_rq4_ctx_t *)raw;
    size_t c0 = 0, c1 = 0;
    sr_partition_range(c->n_cand, tid, n_threads, &c0, &c1);
    if (c0 >= c1) {
        return;
    }
#if SR_ARCH_NEON
    sr_rabitq4_score_range_neon(
        c->packed4, c->n_rows, c->d_half, c->alpha_bytes,
        c->zq_even, c->zq_odd, c->cand_bytes, c0, c1,
        c->scale_q, c->bias_term, c->erased_mask, c->out_bytes
    );
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (c->isa == SR_ISA_AVX512) {
        sr_rabitq4_score_range_avx512(
            c->packed4, c->n_rows, c->d_half, c->alpha_bytes,
            c->zq_even, c->zq_odd, c->cand_bytes, c0, c1,
            c->scale_q, c->bias_term, c->erased_mask, c->out_bytes
        );
    } else
#endif
    if (c->isa == SR_ISA_AVX2) {
        sr_rabitq4_score_range_avx2(
            c->packed4, c->n_rows, c->d_half, c->alpha_bytes,
            c->zq_even, c->zq_odd, c->cand_bytes, c0, c1,
            c->scale_q, c->bias_term, c->erased_mask, c->out_bytes
        );
    } else {
        sr_rabitq4_score_range_scalar(
            c->packed4, c->n_rows, c->d_half, c->alpha_bytes,
            c->zq_even, c->zq_odd, c->cand_bytes, c0, c1,
            c->scale_q, c->bias_term, c->erased_mask, c->out_bytes
        );
    }
#else
    sr_rabitq4_score_range_scalar(
        c->packed4, c->n_rows, c->d_half, c->alpha_bytes,
        c->zq_even, c->zq_odd, c->cand_bytes, c0, c1,
        c->scale_q, c->bias_term, c->erased_mask, c->out_bytes
    );
#endif
}

typedef struct {
    const uint8_t *packed_sign;
    size_t         n_rows;
    size_t         row_bytes;
    const uint8_t *alpha_bytes;
    const float   *lut_hi;
    const float   *lut_lo;
    const uint8_t *cand_bytes;
    size_t         n_cand;
    const uint8_t *erased_mask;
    uint8_t       *out_bytes;
} sr_rq1_ctx_t;

static void sr_task_rq1(void *raw, int tid, int n_threads) {
    sr_rq1_ctx_t *c = (sr_rq1_ctx_t *)raw;
    size_t c0 = 0, c1 = 0;
    sr_partition_range(c->n_cand, tid, n_threads, &c0, &c1);
    if (c0 < c1) {
        sr_rabitq1_score_range(
            c->packed_sign, c->n_rows, c->row_bytes, c->alpha_bytes,
            c->lut_hi, c->lut_lo, c->cand_bytes, c0, c1, c->erased_mask, c->out_bytes
        );
    }
}

typedef struct {
    int             isa;
    const uint8_t  *bs_ptr;
    size_t          row_u64_bytes;
    size_t          n_words_u;
    uint64_t        last_word_mask;
    const uint32_t *tok_copy; /* validated snapshot (zero TOCTOU!) */
    size_t          n_tokens;
    uint64_t       *df_out;
    uint64_t        partial_df[SR_MAX_THREADS];
} sr_lex_p1_ctx_t;

static void sr_task_lex_p1_by_tok(void *raw, int tid, int n_threads) {
    sr_lex_p1_ctx_t *c = (sr_lex_p1_ctx_t *)raw;
    for (size_t t = (size_t)tid; t < c->n_tokens; t += (size_t)n_threads) {
        uint32_t b0 = c->tok_copy[t * 4U + 0U];
        uint32_t b1 = c->tok_copy[t * 4U + 1U];
        uint32_t b2 = c->tok_copy[t * 4U + 2U];
        uint32_t b3 = c->tok_copy[t * 4U + 3U];
        c->df_out[t] = sr_dispatch_lex_df_range(
            c->isa,
            c->bs_ptr + (size_t)b0 * c->row_u64_bytes,
            c->bs_ptr + (size_t)b1 * c->row_u64_bytes,
            c->bs_ptr + (size_t)b2 * c->row_u64_bytes,
            c->bs_ptr + (size_t)b3 * c->row_u64_bytes,
            0, c->n_words_u, c->n_words_u, c->last_word_mask
        );
    }
}

static void sr_task_lex_p1_single_tok(void *raw, int tid, int n_threads) {
    sr_lex_p1_ctx_t *c = (sr_lex_p1_ctx_t *)raw;
    size_t w0 = 0, w1 = 0;
    sr_partition_range(c->n_words_u, tid, n_threads, &w0, &w1);
    uint32_t b0 = c->tok_copy[0U];
    uint32_t b1 = c->tok_copy[1U];
    uint32_t b2 = c->tok_copy[2U];
    uint32_t b3 = c->tok_copy[3U];
    c->partial_df[tid] = sr_dispatch_lex_df_range(
        c->isa,
        c->bs_ptr + (size_t)b0 * c->row_u64_bytes,
        c->bs_ptr + (size_t)b1 * c->row_u64_bytes,
        c->bs_ptr + (size_t)b2 * c->row_u64_bytes,
        c->bs_ptr + (size_t)b3 * c->row_u64_bytes,
        w0, w1, c->n_words_u, c->last_word_mask
    );
}

/* 16 words = 1024 docs = 6 KiB stack frame (safe on 128 KiB Alpine musl stacks, ultra L1-hot!) */
#define SR_LEX_CHUNK_WORDS 16U
#define SR_LEX_CHUNK_DOCS  (SR_LEX_CHUNK_WORDS * 64U)

typedef struct {
    const uint8_t   *bs_ptr;
    size_t           row_u64_bytes;
    size_t           n_words_u;
    size_t           n_entries;
    uint64_t         last_word_mask;
    const uint32_t  *tok_copy;
    const float     *nw_arr;
    size_t           n_tokens;
    const uint8_t   *mask_u64_ptr;
    const uint8_t   *mask_u8_ptr;
    size_t           k_use;
    sr_score_item_t *heaps;
    size_t           heap_lens[SR_MAX_THREADS];
} sr_lex_p2_ctx_t;

static void sr_task_lex_p2_chunked(void *raw, int tid, int n_threads) {
    sr_lex_p2_ctx_t *c = (sr_lex_p2_ctx_t *)raw;
    size_t n_chunks = (c->n_words_u + SR_LEX_CHUNK_WORDS - 1U) / SR_LEX_CHUNK_WORDS;
    size_t ch0 = 0, ch1 = 0;
    sr_partition_range(n_chunks, tid, n_threads, &ch0, &ch1);
    sr_score_item_t *my_heap = c->heaps + (size_t)tid * c->k_use;
    size_t hlen = 0;

    if (ch0 >= ch1 || c->n_tokens == 0 || c->k_use == 0) {
        c->heap_lens[tid] = 0;
        return;
    }

    float    local_scores[SR_LEX_CHUNK_DOCS];
    uint16_t local_touched[SR_LEX_CHUNK_DOCS];
    memset(local_scores, 0, sizeof(local_scores));

    float min_score = -1.0f;

    for (size_t ch = ch0; ch < ch1; ++ch) {
        size_t w0 = ch * SR_LEX_CHUNK_WORDS;
        size_t w1 = w0 + SR_LEX_CHUNK_WORDS;
        if (w1 > c->n_words_u) {
            w1 = c->n_words_u;
        }
        size_t doc_base = w0 << 6;
        size_t n_touched = 0;

        for (size_t t = 0; t < c->n_tokens; ++t) {
            float w_t = c->nw_arr[t];
            if (!(w_t > 0.0f) || !isfinite(w_t)) {
                continue;
            }
            uint32_t b0 = c->tok_copy[t * 4U + 0U];
            uint32_t b1 = c->tok_copy[t * 4U + 1U];
            uint32_t b2 = c->tok_copy[t * 4U + 2U];
            uint32_t b3 = c->tok_copy[t * 4U + 3U];
            const uint8_t *r0 = c->bs_ptr + (size_t)b0 * c->row_u64_bytes;
            const uint8_t *r1 = c->bs_ptr + (size_t)b1 * c->row_u64_bytes;
            const uint8_t *r2 = c->bs_ptr + (size_t)b2 * c->row_u64_bytes;
            const uint8_t *r3 = c->bs_ptr + (size_t)b3 * c->row_u64_bytes;

            for (size_t w = w0; w < w1; ++w) {
                size_t off = w * sizeof(uint64_t);
                uint64_t v = sr_load_u64(r0 + off) & sr_load_u64(r1 + off)
                           & sr_load_u64(r2 + off) & sr_load_u64(r3 + off);
                if (w + 1 == c->n_words_u) {
                    v &= c->last_word_mask;
                }
                if (c->mask_u64_ptr != NULL) {
                    v &= sr_load_u64_once(c->mask_u64_ptr + off);
                }
                if (v == 0ULL) {
                    continue;
                }
                size_t loc_w_base = (w - w0) << 6;
                while (v != 0ULL) {
                    uint32_t bit = sr_ctz64(v);
                    v &= (v - 1ULL);
                    size_t loc = loc_w_base + (size_t)bit;
                    if (loc >= SR_LEX_CHUNK_DOCS) {
                        continue;
                    }
                    size_t rid = doc_base + loc;
                    if (rid >= c->n_entries) {
                        continue;
                    }
                    if (c->mask_u8_ptr != NULL && c->mask_u8_ptr[rid] == 0) {
                        continue;
                    }
                    float prev = local_scores[loc];
                    float next = prev + w_t;
                    /* FTZ-safe guard: never double-push loc even if subnormal flushes to 0 */
                    if (next > 0.0f) {
                        if (prev == 0.0f && n_touched < SR_LEX_CHUNK_DOCS) {
                            local_touched[n_touched++] = (uint16_t)loc;
                        }
                        local_scores[loc] = next;
                    }
                }
            }
        }

        for (size_t i = 0; i < n_touched; ++i) {
            uint16_t loc = local_touched[i];
            float sc = local_scores[loc];
            local_scores[loc] = 0.0f;
            int64_t rid = (int64_t)(doc_base + (size_t)loc);
            if (hlen < c->k_use || sc >= min_score) {
                sr_score_push(my_heap, &hlen, c->k_use, sc, rid);
                if (hlen == c->k_use) {
                    min_score = my_heap[0].score;
                }
            }
        }
    }

    c->heap_lens[tid] = hlen;
}

typedef struct {
    int            isa;
    const uint8_t *mat;
    const uint8_t *vec;
    size_t         n_rows;
    size_t         dim;
    uint8_t       *out_bytes;
} sr_matvec_ctx_t;

static void sr_task_matvec(void *raw, int tid, int n_threads) {
    sr_matvec_ctx_t *c = (sr_matvec_ctx_t *)raw;
    size_t r0 = 0, r1 = 0;
    sr_partition_range(c->n_rows, tid, n_threads, &r0, &r1);
    if (r0 >= r1) {
        return;
    }
#if SR_ARCH_NEON
    sr_matvec_range_neon(c->mat, c->vec, r0, r1, c->dim, c->out_bytes);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
    if (c->isa == SR_ISA_AVX512) {
        sr_matvec_range_avx512(c->mat, c->vec, r0, r1, c->dim, c->out_bytes);
    } else
#endif
    if (c->isa == SR_ISA_AVX2) {
        sr_matvec_range_avx2(c->mat, c->vec, r0, r1, c->dim, c->out_bytes);
    } else {
        sr_matvec_range_scalar(c->mat, c->vec, r0, r1, c->dim, c->out_bytes);
    }
#else
    sr_matvec_range_scalar(c->mat, c->vec, r0, r1, c->dim, c->out_bytes);
#endif
}

typedef struct {
    int              isa;
    const uint8_t   *mat;
    const uint8_t   *vec;
    size_t           n_rows;
    size_t           dim;
    const uint8_t   *dead_mask;
    size_t           cap;
    sr_score_item_t *heaps;
    size_t           heap_lens[SR_MAX_THREADS];
} sr_matvec_topk_ctx_t;

static void sr_task_matvec_topk(void *raw, int tid, int n_threads) {
    sr_matvec_topk_ctx_t *c = (sr_matvec_topk_ctx_t *)raw;
    size_t r0 = 0, r1 = 0;
    sr_partition_range(c->n_rows, tid, n_threads, &r0, &r1);
    size_t hlen = 0;
    sr_score_item_t *my_heap = c->heaps + (size_t)tid * c->cap;
    if (r0 < r1) {
#if SR_ARCH_NEON
        sr_matvec_topk_range_neon(c->mat, c->vec, r0, r1, c->dim, c->dead_mask, my_heap, &hlen, c->cap);
#elif SR_ARCH_X86
#if SR_HAVE_AVX512
        if (c->isa == SR_ISA_AVX512) {
            sr_matvec_topk_range_avx512(c->mat, c->vec, r0, r1, c->dim, c->dead_mask, my_heap, &hlen, c->cap);
        } else
#endif
        if (c->isa == SR_ISA_AVX2) {
            sr_matvec_topk_range_avx2(c->mat, c->vec, r0, r1, c->dim, c->dead_mask, my_heap, &hlen, c->cap);
        } else {
            sr_matvec_topk_range_scalar(c->mat, c->vec, r0, r1, c->dim, c->dead_mask, my_heap, &hlen, c->cap);
        }
#else
        sr_matvec_topk_range_scalar(c->mat, c->vec, r0, r1, c->dim, c->dead_mask, my_heap, &hlen, c->cap);
#endif
    }
    c->heap_lens[tid] = hlen;
}

/* -------------------------------------------------------------------------
 * Python C-API helpers & wrappers
 * ------------------------------------------------------------------------- */

static int sr_get_buffer(PyObject *obj, Py_buffer *buf) {
    if (PyObject_GetBuffer(obj, buf, PyBUF_SIMPLE) < 0) {
        return -1;
    }
    if (buf->len < 0 || (buf->len > 0 && buf->buf == NULL)) {
        PyBuffer_Release(buf);
        PyErr_SetString(PyExc_BufferError, "invalid buffer: NULL data pointer with non-zero length");
        return -1;
    }
    return 0;
}

static int sr_get_opt_buffer(PyObject *obj, Py_buffer *buf, int *has_buf) {
    *has_buf = 0;
    if (obj == NULL || obj == Py_None) {
        return 0;
    }
    if (sr_get_buffer(obj, buf) < 0) {
        return -1;
    }
    *has_buf = 1;
    return 0;
}

static PyObject *sr_pack_ham_result(const sr_ham_item_t *heap, size_t n) {
    if (n > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        PyErr_SetString(PyExc_OverflowError, "Hamming result length overflow");
        return NULL;
    }
    PyObject *dists_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * sizeof(uint16_t)));
    if (dists_obj == NULL) {
        return NULL;
    }
    PyObject *idxs_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * sizeof(int64_t)));
    if (idxs_obj == NULL) {
        Py_DECREF(dists_obj);
        return NULL;
    }
    uint8_t *d_dst = (uint8_t *)PyBytes_AS_STRING(dists_obj);
    uint8_t *i_dst = (uint8_t *)PyBytes_AS_STRING(idxs_obj);
    for (size_t k = 0; k < n; ++k) {
        memcpy(d_dst + k * sizeof(uint16_t), &heap[k].dist, sizeof(uint16_t));
        memcpy(i_dst + k * sizeof(int64_t),  &heap[k].idx,  sizeof(int64_t));
    }
    PyObject *tup = PyTuple_New(2);
    if (tup == NULL) {
        Py_DECREF(dists_obj);
        Py_DECREF(idxs_obj);
        return NULL;
    }
    PyTuple_SET_ITEM(tup, 0, dists_obj);
    PyTuple_SET_ITEM(tup, 1, idxs_obj);
    return tup;
}

static void sr_merge_ham_heaps(
    sr_ham_item_t *heaps, const size_t *heap_lens, int n_threads, size_t cap, size_t *out_len
) {
    size_t hlen = heap_lens[0];
    uint16_t worst = (hlen == cap) ? heaps[0].dist : (uint16_t)65535U;
    for (int t = 1; t < n_threads; ++t) {
        const sr_ham_item_t *src = heaps + (size_t)t * cap;
        size_t slen = heap_lens[t];
        for (size_t i = 0; i < slen; ++i) {
            if (hlen < cap || src[i].dist <= worst) {
                sr_ham_push(heaps, &hlen, cap, src[i].dist, src[i].idx);
                if (hlen == cap) {
                    worst = heaps[0].dist;
                }
            }
        }
    }
    sr_ham_sort_asc(heaps, hlen);
    *out_len = hlen;
}

static void sr_merge_score_heaps(
    sr_score_item_t *heaps, const size_t *heap_lens, int n_threads, size_t cap, size_t *out_len
) {
    size_t hlen = heap_lens[0];
    float worst = (hlen == cap) ? heaps[0].score : sr_neg_inf();
    for (int t = 1; t < n_threads; ++t) {
        const sr_score_item_t *src = heaps + (size_t)t * cap;
        size_t slen = heap_lens[t];
        for (size_t i = 0; i < slen; ++i) {
            if (hlen < cap || src[i].score >= worst) {
                sr_score_push(heaps, &hlen, cap, src[i].score, src[i].idx);
                if (hlen == cap) {
                    worst = heaps[0].score;
                }
            }
        }
    }
    sr_score_sort_desc(heaps, hlen);
    *out_len = hlen;
}

#include "_fast_cpu_kernels.h"

/* (1) hamming_scan_topk(db_bytes, n_rows, row_bytes, q_bytes, k_cand, active_mask_bytes=None) */
static PyObject *py_hamming_scan_topk(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *db_obj = NULL;
    PyObject *q_obj = NULL;
    PyObject *mask_obj = Py_None;
    Py_ssize_t n_rows = 0;
    Py_ssize_t row_bytes = 0;
    Py_ssize_t k_cand = 0;

    if (!PyArg_ParseTuple(
            args, "OnnOn|O:hamming_scan_topk",
            &db_obj, &n_rows, &row_bytes, &q_obj, &k_cand, &mask_obj)) {
        return NULL;
    }
    if (n_rows < 0 || row_bytes < 0 || k_cand < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows, row_bytes, and k_cand must be non-negative");
        return NULL;
    }

    Py_buffer db_buf, q_buf, mask_buf;
    int has_mask = 0;
    if (sr_get_buffer(db_obj, &db_buf) < 0) return NULL;
    if (sr_get_buffer(q_obj, &q_buf) < 0) {
        PyBuffer_Release(&db_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(mask_obj, &mask_buf, &has_mask) < 0) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&db_buf);
        return NULL;
    }

    if (row_bytes > 0 && (size_t)n_rows > SIZE_MAX / (size_t)row_bytes) {
        PyErr_SetString(PyExc_OverflowError, "n_rows * row_bytes overflow");
        goto err_release;
    }
    if ((size_t)db_buf.len < (size_t)n_rows * (size_t)row_bytes) {
        PyErr_SetString(PyExc_ValueError, "db_bytes buffer smaller than n_rows * row_bytes");
        goto err_release;
    }
    if ((size_t)q_buf.len < (size_t)row_bytes) {
        PyErr_SetString(PyExc_ValueError, "q_bytes buffer smaller than row_bytes");
        goto err_release;
    }
    if (has_mask && (size_t)mask_buf.len < (size_t)n_rows) {
        PyErr_SetString(PyExc_ValueError, "active_mask_bytes buffer smaller than n_rows");
        goto err_release;
    }

    if (n_rows == 0 || k_cand == 0) {
        if (has_mask) PyBuffer_Release(&mask_buf);
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&db_buf);
        return sr_pack_ham_result(NULL, 0);
    }

    size_t cap = ((size_t)k_cand < (size_t)n_rows) ? (size_t)k_cand : (size_t)n_rows;
    if (cap > (size_t)PY_SSIZE_T_MAX / sizeof(sr_ham_item_t) ||
        cap > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        PyErr_SetString(PyExc_OverflowError, "k_cand exceeds maximum representable buffer size");
        goto err_release;
    }

    const uint8_t *db_ptr = sr_buf_ptr(&db_buf);
    const uint8_t *q_ptr  = sr_buf_ptr(&q_buf);
    const uint8_t *m_ptr  = has_mask ? sr_buf_ptr(&mask_buf) : NULL;

    /* O(cap) fast-path when row_bytes == 0: every active row has exact Hamming distance 0 */
    if (row_bytes == 0) {
        sr_ham_item_t *heap0 = (sr_ham_item_t *)malloc(cap * sizeof(sr_ham_item_t));
        if (heap0 == NULL) {
            PyErr_NoMemory();
            goto err_release;
        }
        size_t flen = 0;
        Py_BEGIN_ALLOW_THREADS
        for (size_t i = 0; i < (size_t)n_rows && flen < cap; ++i) {
            if (m_ptr != NULL && m_ptr[i] == 0) {
                continue;
            }
            heap0[flen].idx = (int64_t)i;
            heap0[flen].dist = 0;
            ++flen;
        }
        Py_END_ALLOW_THREADS
        PyObject *res0 = sr_pack_ham_result(heap0, flen);
        free(heap0);
        if (has_mask) PyBuffer_Release(&mask_buf);
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&db_buf);
        return res0;
    }

    /* Allocate heaps / histogram scratch BEFORE acquiring pool ownership (zero malloc under g_owner_mu) */
    int use_hist = (cap >= 256U && (size_t)n_rows >= 4096U &&
                    (size_t)row_bytes > 0U && (size_t)row_bytes <= SR_HAM_HIST_MAX_DIST / 8U &&
                    (size_t)n_rows <= (size_t)UINT32_MAX &&
                    (size_t)n_rows <= SIZE_MAX / sizeof(uint16_t));
    size_t work_bytes = ((size_t)row_bytes > 0U) ? ((size_t)n_rows * (size_t)row_bytes) : 0U;
    int max_t = (work_bytes >= 32768U * 128U && (use_hist || cap <= 8192U)) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    if (!use_hist && plan_t > 1 && cap > SIZE_MAX / (size_t)plan_t / sizeof(sr_ham_item_t)) {
        plan_t = 1;
    }

    int isa = sr_detect_isa();
    size_t final_len = 0;
    sr_ham_item_t *heaps = NULL;

    if (use_hist) {
        size_t hist_bins   = (size_t)row_bytes * 8U + 1U;
        size_t hist_stride = (hist_bins + 31U) & ~(size_t)31U;
        heaps = (sr_ham_item_t *)malloc(cap * sizeof(sr_ham_item_t));
        uint16_t *dists_buf = (uint16_t *)malloc((size_t)n_rows * sizeof(uint16_t));
        uint32_t *hists_buf = (uint32_t *)malloc(((size_t)plan_t + 2U) * hist_stride * sizeof(uint32_t));
        if (!heaps || !dists_buf || !hists_buf) {
            free(heaps); free(dists_buf); free(hists_buf);
            PyErr_NoMemory();
            goto err_release;
        }
        uint32_t *total_hist = hists_buf + (size_t)plan_t * hist_stride;
        uint32_t *offsets    = total_hist + hist_stride;

        Py_BEGIN_ALLOW_THREADS
        int n_threads = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
        sr_ham_hist_ctx_t hctx;
        memset(&hctx, 0, sizeof(hctx));
        hctx.isa         = isa;
        hctx.db          = db_ptr;
        hctx.total_scan  = (size_t)n_rows;
        hctx.row_bytes   = (size_t)row_bytes;
        hctx.q           = q_ptr;
        hctx.active_mask = m_ptr;
        hctx.dists_out   = dists_buf;
        hctx.hists       = hists_buf;
        hctx.hist_bins   = hist_bins;
        hctx.hist_stride = hist_stride;
        if (n_threads == 1) {
            sr_task_ham_hist_dense(&hctx, 0, 1);
        } else {
            sr_pool_run_locked(sr_task_ham_hist_dense, &hctx, n_threads);
            sr_pool_end();
        }
        final_len = sr_ham_hist_collect(
            dists_buf, NULL, (size_t)n_rows, hists_buf, n_threads,
            hist_bins, hist_stride, cap, total_hist, offsets, heaps
        );
        Py_END_ALLOW_THREADS

        free(dists_buf);
        free(hists_buf);
    } else {
        heaps = (sr_ham_item_t *)malloc((size_t)plan_t * cap * sizeof(sr_ham_item_t));
        if (heaps == NULL) {
            PyErr_NoMemory();
            goto err_release;
        }

        Py_BEGIN_ALLOW_THREADS
        int n_threads = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
        if (n_threads == 1) {
            sr_dispatch_hamming_range(isa, db_ptr, 0, (size_t)n_rows, (size_t)row_bytes, q_ptr, m_ptr, heaps, &final_len, cap);
            sr_ham_sort_asc(heaps, final_len);
        } else {
            sr_ham_dense_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.isa = isa;
            ctx.db = db_ptr;
            ctx.n_rows = (size_t)n_rows;
            ctx.row_bytes = (size_t)row_bytes;
            ctx.q = q_ptr;
            ctx.active_mask = m_ptr;
            ctx.cap = cap;
            ctx.heaps = heaps;
            sr_pool_run_locked(sr_task_ham_dense, &ctx, n_threads);
            sr_pool_end();
            sr_merge_ham_heaps(heaps, ctx.heap_lens, n_threads, cap, &final_len);
        }
        Py_END_ALLOW_THREADS
    }

    PyObject *res = sr_pack_ham_result(heaps, final_len);
    free(heaps);
    if (has_mask) PyBuffer_Release(&mask_buf);
    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&db_buf);
    return res;

err_release:
    if (has_mask) PyBuffer_Release(&mask_buf);
    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&db_buf);
    return NULL;
}

/* (2) hamming_scan_slices_topk(...) */
static PyObject *py_hamming_scan_slices_topk(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *ivf_db_obj = NULL;
    PyObject *ivf_ids_obj = NULL;
    PyObject *starts_obj = NULL;
    PyObject *ends_obj = NULL;
    Py_ssize_t n_slices = 0;
    Py_ssize_t row_bytes = 0;
    PyObject *q_obj = NULL;
    Py_ssize_t k_cand = 0;
    PyObject *delta_db_obj = Py_None;
    PyObject *delta_ids_obj = Py_None;
    Py_ssize_t n_delta = 0;
    PyObject *mask_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOOOnnOn|OOnO:hamming_scan_slices_topk",
            &ivf_db_obj, &ivf_ids_obj, &starts_obj, &ends_obj,
            &n_slices, &row_bytes, &q_obj, &k_cand,
            &delta_db_obj, &delta_ids_obj, &n_delta, &mask_obj)) {
        return NULL;
    }
    if (n_slices < 0 || row_bytes < 0 || k_cand < 0 || n_delta < 0) {
        PyErr_SetString(PyExc_ValueError, "n_slices, row_bytes, k_cand, and n_delta must be non-negative");
        return NULL;
    }

    Py_buffer ivf_db_buf, ivf_ids_buf, starts_buf, ends_buf, q_buf;
    Py_buffer delta_db_buf, delta_ids_buf, mask_buf;
    int has_delta_db = 0, has_delta_ids = 0, has_mask = 0;

    if (sr_get_buffer(ivf_db_obj, &ivf_db_buf) < 0) return NULL;
    if (sr_get_buffer(ivf_ids_obj, &ivf_ids_buf) < 0) {
        PyBuffer_Release(&ivf_db_buf);
        return NULL;
    }
    if (sr_get_buffer(starts_obj, &starts_buf) < 0) {
        PyBuffer_Release(&ivf_ids_buf);
        PyBuffer_Release(&ivf_db_buf);
        return NULL;
    }
    if (sr_get_buffer(ends_obj, &ends_buf) < 0) {
        PyBuffer_Release(&starts_buf);
        PyBuffer_Release(&ivf_ids_buf);
        PyBuffer_Release(&ivf_db_buf);
        return NULL;
    }
    if (sr_get_buffer(q_obj, &q_buf) < 0) {
        PyBuffer_Release(&ends_buf);
        PyBuffer_Release(&starts_buf);
        PyBuffer_Release(&ivf_ids_buf);
        PyBuffer_Release(&ivf_db_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(delta_db_obj, &delta_db_buf, &has_delta_db) < 0 ||
        sr_get_opt_buffer(delta_ids_obj, &delta_ids_buf, &has_delta_ids) < 0 ||
        sr_get_opt_buffer(mask_obj, &mask_buf, &has_mask) < 0) {
        goto err_release;
    }

    if ((size_t)q_buf.len < (size_t)row_bytes) {
        PyErr_SetString(PyExc_ValueError, "q_bytes buffer smaller than row_bytes");
        goto err_release;
    }
    if ((size_t)n_slices > SIZE_MAX / sizeof(int64_t) ||
        (size_t)n_slices > SIZE_MAX / sizeof(size_t) - 2U) {
        PyErr_SetString(PyExc_OverflowError, "n_slices overflow");
        goto err_release;
    }
    if ((size_t)starts_buf.len < (size_t)n_slices * sizeof(int64_t) ||
        (size_t)ends_buf.len < (size_t)n_slices * sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "slice_starts or slice_ends buffer smaller than n_slices * 8");
        goto err_release;
    }
    if (n_delta > 0) {
        if (!has_delta_db || !has_delta_ids) {
            PyErr_SetString(PyExc_ValueError, "delta_db_bytes and delta_doc_ids_i32_bytes required when n_delta > 0");
            goto err_release;
        }
        if ((size_t)n_delta > SIZE_MAX / sizeof(int32_t) ||
            (row_bytes > 0 && (size_t)n_delta > SIZE_MAX / (size_t)row_bytes)) {
            PyErr_SetString(PyExc_OverflowError, "n_delta buffer size overflow");
            goto err_release;
        }
        if ((size_t)delta_db_buf.len < (size_t)n_delta * (size_t)row_bytes ||
            (size_t)delta_ids_buf.len < (size_t)n_delta * sizeof(int32_t)) {
            PyErr_SetString(PyExc_ValueError, "delta buffer too small for n_delta");
            goto err_release;
        }
    }

    size_t n_ivf_ids = (size_t)ivf_ids_buf.len / sizeof(int32_t);
    size_t n_ivf_rows = (row_bytes > 0) ? ((size_t)ivf_db_buf.len / (size_t)row_bytes) : n_ivf_ids;
    size_t max_ivf = (n_ivf_rows < n_ivf_ids) ? n_ivf_rows : n_ivf_ids;

    const uint8_t *starts_ptr = sr_buf_ptr(&starts_buf);
    const uint8_t *ends_ptr   = sr_buf_ptr(&ends_buf);

    /* Snapshot validated starts & prefix under GIL (zero TOCTOU across Py_BEGIN_ALLOW_THREADS) */
    size_t prefix_stack[258];
    size_t starts_stack[256];
    size_t *prefix = NULL, *prefix_heap = NULL;
    size_t *starts_copy = NULL, *starts_heap = NULL;
    if ((size_t)n_slices <= 256U) {
        prefix = prefix_stack;
        starts_copy = starts_stack;
    } else {
        prefix_heap = (size_t *)malloc(((size_t)n_slices + 2U) * sizeof(size_t));
        starts_heap = (size_t *)malloc((size_t)n_slices * sizeof(size_t));
        if (prefix_heap == NULL || starts_heap == NULL) {
            free(prefix_heap);
            free(starts_heap);
            PyErr_NoMemory();
            goto err_release;
        }
        prefix = prefix_heap;
        starts_copy = starts_heap;
    }

    size_t total_scan = 0;
    prefix[0] = 0;
    for (Py_ssize_t s = 0; s < n_slices; ++s) {
        int64_t s0 = sr_load_i64(starts_ptr + (size_t)s * sizeof(int64_t));
        int64_t s1 = sr_load_i64(ends_ptr + (size_t)s * sizeof(int64_t));
        if (s0 < 0 || s1 < s0 || (uint64_t)s1 > (uint64_t)max_ivf) {
            free(prefix_heap);
            free(starts_heap);
            PyErr_SetString(PyExc_ValueError, "slice range [start, end) out of bounds");
            goto err_release;
        }
        size_t slen = (size_t)(s1 - s0);
        if (slen > SIZE_MAX - total_scan) {
            free(prefix_heap);
            free(starts_heap);
            PyErr_SetString(PyExc_OverflowError, "total_scan overflow");
            goto err_release;
        }
        starts_copy[s] = (size_t)s0;
        total_scan += slen;
        prefix[s + 1] = total_scan;
    }
    if ((size_t)n_delta > SIZE_MAX - total_scan) {
        free(prefix_heap);
        free(starts_heap);
        PyErr_SetString(PyExc_OverflowError, "total_scan overflow");
        goto err_release;
    }
    total_scan += (size_t)n_delta;
    prefix[n_slices + 1] = total_scan;

    if (k_cand == 0 || total_scan == 0) {
        free(prefix_heap);
        free(starts_heap);
        if (has_mask) PyBuffer_Release(&mask_buf);
        if (has_delta_ids) PyBuffer_Release(&delta_ids_buf);
        if (has_delta_db) PyBuffer_Release(&delta_db_buf);
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&ends_buf);
        PyBuffer_Release(&starts_buf);
        PyBuffer_Release(&ivf_ids_buf);
        PyBuffer_Release(&ivf_db_buf);
        return sr_pack_ham_result(NULL, 0);
    }

    size_t cap = ((size_t)k_cand < total_scan) ? (size_t)k_cand : total_scan;
    if (cap > (size_t)PY_SSIZE_T_MAX / sizeof(sr_ham_item_t) ||
        cap > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        free(prefix_heap);
        free(starts_heap);
        PyErr_SetString(PyExc_OverflowError, "k_cand exceeds maximum representable buffer size");
        goto err_release;
    }

    int use_hist = (cap >= 256U && total_scan >= 4096U &&
                    (size_t)row_bytes > 0U && (size_t)row_bytes <= SR_HAM_HIST_MAX_DIST / 8U &&
                    total_scan <= (size_t)UINT32_MAX &&
                    total_scan <= SIZE_MAX / sizeof(int32_t));
    size_t s_work_bytes = ((size_t)row_bytes > 0U && total_scan <= SIZE_MAX / (size_t)row_bytes)
        ? (total_scan * (size_t)row_bytes) : SIZE_MAX;
    int max_t = (s_work_bytes >= 16384U * 128U && (use_hist || cap <= 8192U)) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    if (!use_hist && plan_t > 1 && cap > SIZE_MAX / (size_t)plan_t / sizeof(sr_ham_item_t)) {
        plan_t = 1;
    }

    const uint8_t *ivf_db_ptr  = sr_buf_ptr(&ivf_db_buf);
    const uint8_t *ivf_ids_ptr = sr_buf_ptr(&ivf_ids_buf);
    const uint8_t *q_ptr       = sr_buf_ptr(&q_buf);
    const uint8_t *m_ptr       = has_mask ? sr_buf_ptr(&mask_buf) : NULL;
    size_t m_len               = has_mask ? (size_t)mask_buf.len : 0;
    const uint8_t *ddb_ptr     = (n_delta > 0) ? sr_buf_ptr(&delta_db_buf) : NULL;
    const uint8_t *dids_ptr    = (n_delta > 0) ? sr_buf_ptr(&delta_ids_buf) : NULL;
    int isa = sr_detect_isa();
    size_t final_len = 0;
    sr_ham_item_t *heaps = NULL;

    if (use_hist) {
        size_t hist_bins   = (size_t)row_bytes * 8U + 1U;
        size_t hist_stride = (hist_bins + 31U) & ~(size_t)31U;
        heaps = (sr_ham_item_t *)malloc(cap * sizeof(sr_ham_item_t));
        uint16_t *dists_buf = (uint16_t *)malloc(total_scan * sizeof(uint16_t));
        int32_t  *dids_buf  = (int32_t *)malloc(total_scan * sizeof(int32_t));
        uint32_t *hists_buf = (uint32_t *)malloc(((size_t)plan_t + 2U) * hist_stride * sizeof(uint32_t));
        if (!heaps || !dists_buf || !dids_buf || !hists_buf) {
            free(heaps); free(dists_buf); free(dids_buf); free(hists_buf);
            free(prefix_heap); free(starts_heap);
            PyErr_NoMemory();
            goto err_release;
        }
        uint32_t *total_hist = hists_buf + (size_t)plan_t * hist_stride;
        uint32_t *offsets    = total_hist + hist_stride;

        Py_BEGIN_ALLOW_THREADS
        int n_threads = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
        sr_ham_hist_ctx_t hctx;
        memset(&hctx, 0, sizeof(hctx));
        hctx.isa             = isa;
        hctx.db              = ivf_db_ptr;
        hctx.ids             = ivf_ids_ptr;
        hctx.starts_copy     = starts_copy;
        hctx.prefix          = prefix;
        hctx.n_slices        = (size_t)n_slices;
        hctx.delta_db        = ddb_ptr;
        hctx.delta_ids       = dids_ptr;
        hctx.n_delta         = (size_t)n_delta;
        hctx.total_scan      = total_scan;
        hctx.row_bytes       = (size_t)row_bytes;
        hctx.q               = q_ptr;
        hctx.active_mask     = m_ptr;
        hctx.active_mask_len = m_len;
        hctx.dists_out       = dists_buf;
        hctx.doc_ids_out     = dids_buf;
        hctx.hists           = hists_buf;
        hctx.hist_bins       = hist_bins;
        hctx.hist_stride     = hist_stride;
        if (n_threads == 1) {
            sr_task_ham_hist_slices(&hctx, 0, 1);
        } else {
            sr_pool_run_locked(sr_task_ham_hist_slices, &hctx, n_threads);
            sr_pool_end();
        }
        final_len = sr_ham_hist_collect(
            dists_buf, dids_buf, total_scan, hists_buf, n_threads,
            hist_bins, hist_stride, cap, total_hist, offsets, heaps
        );
        Py_END_ALLOW_THREADS

        free(dists_buf);
        free(dids_buf);
        free(hists_buf);
    } else {
        heaps = (sr_ham_item_t *)malloc((size_t)plan_t * cap * sizeof(sr_ham_item_t));
        if (heaps == NULL) {
            free(prefix_heap);
            free(starts_heap);
            PyErr_NoMemory();
            goto err_release;
        }

        Py_BEGIN_ALLOW_THREADS
        int n_threads = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
        if (n_threads == 1) {
            for (Py_ssize_t s = 0; s < n_slices; ++s) {
                size_t s0 = starts_copy[s];
                size_t slen = prefix[s + 1] - prefix[s];
                if (slen > 0) {
                    sr_dispatch_hamming_indexed(
                        isa, ivf_db_ptr, ivf_ids_ptr, s0, s0 + slen, (size_t)row_bytes,
                        q_ptr, m_ptr, m_len, heaps, &final_len, cap
                    );
                }
            }
            if (n_delta > 0) {
                sr_dispatch_hamming_indexed(
                    isa, ddb_ptr, dids_ptr, 0, (size_t)n_delta, (size_t)row_bytes,
                    q_ptr, m_ptr, m_len, heaps, &final_len, cap
                );
            }
            sr_ham_sort_asc(heaps, final_len);
        } else {
            sr_ham_slices_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.isa = isa;
            ctx.ivf_db = ivf_db_ptr;
            ctx.ivf_ids = ivf_ids_ptr;
            ctx.starts_copy = starts_copy;
            ctx.n_slices = (size_t)n_slices;
            ctx.prefix = prefix;
            ctx.total_scan = total_scan;
            ctx.row_bytes = (size_t)row_bytes;
            ctx.q = q_ptr;
            ctx.delta_db = ddb_ptr;
            ctx.delta_ids = dids_ptr;
            ctx.n_delta = (size_t)n_delta;
            ctx.active_mask = m_ptr;
            ctx.active_mask_len = m_len;
            ctx.cap = cap;
            ctx.heaps = heaps;
            sr_pool_run_locked(sr_task_ham_slices, &ctx, n_threads);
            sr_pool_end();
            sr_merge_ham_heaps(heaps, ctx.heap_lens, n_threads, cap, &final_len);
        }
        Py_END_ALLOW_THREADS
    }

    free(prefix_heap);
    free(starts_heap);
    PyObject *res = sr_pack_ham_result(heaps, final_len);
    free(heaps);
    if (has_mask) PyBuffer_Release(&mask_buf);
    if (has_delta_ids) PyBuffer_Release(&delta_ids_buf);
    if (has_delta_db) PyBuffer_Release(&delta_db_buf);
    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&ends_buf);
    PyBuffer_Release(&starts_buf);
    PyBuffer_Release(&ivf_ids_buf);
    PyBuffer_Release(&ivf_db_buf);
    return res;

err_release:
    if (has_mask) PyBuffer_Release(&mask_buf);
    if (has_delta_ids) PyBuffer_Release(&delta_ids_buf);
    if (has_delta_db) PyBuffer_Release(&delta_db_buf);
    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&ends_buf);
    PyBuffer_Release(&starts_buf);
    PyBuffer_Release(&ivf_ids_buf);
    PyBuffer_Release(&ivf_db_buf);
    return NULL;
}

/* (3) rabitq4_score_candidates(...) */
static PyObject *py_rabitq4_score_candidates(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *p4_obj = NULL;
    Py_ssize_t n_rows = 0;
    Py_ssize_t d_half = 0;
    PyObject *alpha_obj = NULL;
    PyObject *zq_obj = NULL;
    PyObject *cand_obj = NULL;
    Py_ssize_t n_cand = 0;
    double lim4 = 0.0;
    PyObject *erased_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "OnnOOOnd|O:rabitq4_score_candidates",
            &p4_obj, &n_rows, &d_half, &alpha_obj, &zq_obj, &cand_obj, &n_cand, &lim4, &erased_obj)) {
        return NULL;
    }
    if (n_rows < 0 || d_half < 0 || n_cand < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows, d_half, and n_cand must be non-negative");
        return NULL;
    }

    Py_buffer p4_buf, alpha_buf, zq_buf, cand_buf, erased_buf;
    int has_erased = 0;
    if (sr_get_buffer(p4_obj, &p4_buf) < 0) return NULL;
    if (sr_get_buffer(alpha_obj, &alpha_buf) < 0) {
        PyBuffer_Release(&p4_buf);
        return NULL;
    }
    if (sr_get_buffer(zq_obj, &zq_buf) < 0) {
        PyBuffer_Release(&alpha_buf);
        PyBuffer_Release(&p4_buf);
        return NULL;
    }
    if (sr_get_buffer(cand_obj, &cand_buf) < 0) {
        PyBuffer_Release(&zq_buf);
        PyBuffer_Release(&alpha_buf);
        PyBuffer_Release(&p4_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(erased_obj, &erased_buf, &has_erased) < 0) {
        goto err_release;
    }

    if ((size_t)n_rows > SIZE_MAX / sizeof(float) ||
        (size_t)d_half > SIZE_MAX / (2U * sizeof(float)) ||
        (size_t)n_cand > (size_t)PY_SSIZE_T_MAX / sizeof(float) ||
        (size_t)n_cand > SIZE_MAX / sizeof(int64_t) ||
        (d_half > 0 && (size_t)n_rows > SIZE_MAX / (size_t)d_half)) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow");
        goto err_release;
    }
    if ((size_t)p4_buf.len < (size_t)n_rows * (size_t)d_half) {
        PyErr_SetString(PyExc_ValueError, "packed4_bytes buffer smaller than n_rows * d_half");
        goto err_release;
    }
    if ((size_t)alpha_buf.len < (size_t)n_rows * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "alpha_f32_bytes buffer smaller than n_rows * 4");
        goto err_release;
    }
    if ((size_t)zq_buf.len < (size_t)d_half * 2U * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "zq_f32_bytes buffer smaller than 2 * d_half * 4");
        goto err_release;
    }
    if ((size_t)cand_buf.len < (size_t)n_cand * sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "cand_idxs_i64_bytes buffer smaller than n_cand * 8");
        goto err_release;
    }
    if (has_erased && (size_t)erased_buf.len < (size_t)n_rows) {
        PyErr_SetString(PyExc_ValueError, "erased_mask_bytes buffer smaller than n_rows");
        goto err_release;
    }

    PyObject *out_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_cand * sizeof(float)));
    if (out_obj == NULL) {
        goto err_release;
    }
    if (n_cand == 0) {
        if (has_erased) PyBuffer_Release(&erased_buf);
        PyBuffer_Release(&cand_buf);
        PyBuffer_Release(&zq_buf);
        PyBuffer_Release(&alpha_buf);
        PyBuffer_Release(&p4_buf);
        return out_obj;
    }

    /* 4 KiB stack fast-path covers up to d_key = 1024 (d_half = 512) safely */
    float zq_stack[1024];
    float *zq_split = NULL;
    float *zq_even = NULL;
    float *zq_odd  = NULL;
    if ((size_t)d_half <= 512U) {
        zq_even = zq_stack;
        zq_odd  = zq_stack + 512U;
    } else {
        zq_split = (float *)malloc((size_t)d_half * 2U * sizeof(float));
        if (zq_split == NULL) {
            Py_DECREF(out_obj);
            PyErr_NoMemory();
            goto err_release;
        }
        zq_even = zq_split;
        zq_odd  = zq_split + (size_t)d_half;
    }

    const uint8_t *zq_raw     = sr_buf_ptr(&zq_buf);
    const uint8_t *p4_ptr     = sr_buf_ptr(&p4_buf);
    const uint8_t *alpha_ptr  = sr_buf_ptr(&alpha_buf);
    const uint8_t *cand_ptr   = sr_buf_ptr(&cand_buf);
    const uint8_t *erased_ptr = has_erased ? sr_buf_ptr(&erased_buf) : NULL;
    uint8_t *out_bytes        = (uint8_t *)PyBytes_AS_STRING(out_obj);
    int isa = sr_detect_isa();

    /* Unconditionally snapshot cand_buf under GIL (blocks read-only views of mutable buffers TOCTOU) */
    int64_t cand_stack[256];
    int64_t *cand_heap = NULL;
    if (n_cand > 0) {
        int64_t *cand_dst = NULL;
        if ((size_t)n_cand <= 256U) {
            cand_dst = cand_stack;
        } else {
            cand_heap = (int64_t *)malloc((size_t)n_cand * sizeof(int64_t));
            if (cand_heap == NULL) {
                free(zq_split);
                Py_DECREF(out_obj);
                PyErr_NoMemory();
                goto err_release;
            }
            cand_dst = cand_heap;
        }
        memcpy(cand_dst, cand_ptr, (size_t)n_cand * sizeof(int64_t));
        cand_ptr = (const uint8_t *)cand_dst;
    }

    double zq_sum = 0.0;
    for (size_t j = 0; j < (size_t)d_half; ++j) {
        float ze = sr_load_f32(zq_raw + (2U * j) * sizeof(float));
        float zo = sr_load_f32(zq_raw + (2U * j + 1U) * sizeof(float));
        zq_even[j] = ze;
        zq_odd[j]  = zo;
        zq_sum += (double)ze + (double)zo;
    }

    Py_BEGIN_ALLOW_THREADS
    float scale_q = (float)(lim4 / 8.0);
    float bias_q  = (float)(0.9375 * lim4);
    float bias_term = bias_q * (float)zq_sum;

    sr_rq4_ctx_t ctx;
    ctx.isa = isa;
    ctx.packed4 = p4_ptr;
    ctx.n_rows = (size_t)n_rows;
    ctx.d_half = (size_t)d_half;
    ctx.alpha_bytes = alpha_ptr;
    ctx.zq_even = zq_even;
    ctx.zq_odd = zq_odd;
    ctx.cand_bytes = cand_ptr;
    ctx.n_cand = (size_t)n_cand;
    ctx.scale_q = scale_q;
    ctx.bias_term = bias_term;
    ctx.erased_mask = erased_ptr;
    ctx.out_bytes = out_bytes;

    int max_t = ((size_t)n_cand >= 768U) ? SR_MAX_THREADS : 1;
    int n_threads = sr_pool_try_begin(max_t);
    if (n_threads == 1) {
        sr_task_rq4(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_rq4, &ctx, n_threads);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    free(cand_heap);
    free(zq_split);
    if (has_erased) PyBuffer_Release(&erased_buf);
    PyBuffer_Release(&cand_buf);
    PyBuffer_Release(&zq_buf);
    PyBuffer_Release(&alpha_buf);
    PyBuffer_Release(&p4_buf);
    return out_obj;

err_release:
    if (has_erased) PyBuffer_Release(&erased_buf);
    PyBuffer_Release(&cand_buf);
    PyBuffer_Release(&zq_buf);
    PyBuffer_Release(&alpha_buf);
    PyBuffer_Release(&p4_buf);
    return NULL;
}

/* (4) rabitq1_score_candidates(...) */
static PyObject *py_rabitq1_score_candidates(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *ps_obj = NULL;
    Py_ssize_t n_rows = 0;
    Py_ssize_t row_bytes = 0;
    PyObject *alpha_obj = NULL;
    PyObject *zq_obj = NULL;
    PyObject *cand_obj = NULL;
    Py_ssize_t n_cand = 0;
    PyObject *erased_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "OnnOOOn|O:rabitq1_score_candidates",
            &ps_obj, &n_rows, &row_bytes, &alpha_obj, &zq_obj, &cand_obj, &n_cand, &erased_obj)) {
        return NULL;
    }
    if (n_rows < 0 || row_bytes < 0 || n_cand < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows, row_bytes, and n_cand must be non-negative");
        return NULL;
    }

    Py_buffer ps_buf, alpha_buf, zq_buf, cand_buf, erased_buf;
    int has_erased = 0;
    if (sr_get_buffer(ps_obj, &ps_buf) < 0) return NULL;
    if (sr_get_buffer(alpha_obj, &alpha_buf) < 0) {
        PyBuffer_Release(&ps_buf);
        return NULL;
    }
    if (sr_get_buffer(zq_obj, &zq_buf) < 0) {
        PyBuffer_Release(&alpha_buf);
        PyBuffer_Release(&ps_buf);
        return NULL;
    }
    if (sr_get_buffer(cand_obj, &cand_buf) < 0) {
        PyBuffer_Release(&zq_buf);
        PyBuffer_Release(&alpha_buf);
        PyBuffer_Release(&ps_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(erased_obj, &erased_buf, &has_erased) < 0) {
        goto err_release;
    }

    if ((size_t)n_rows > SIZE_MAX / sizeof(float) ||
        (size_t)row_bytes > SIZE_MAX / (32U * sizeof(float)) ||
        (size_t)n_cand > (size_t)PY_SSIZE_T_MAX / sizeof(float) ||
        (size_t)n_cand > SIZE_MAX / sizeof(int64_t) ||
        (row_bytes > 0 && (size_t)n_rows > SIZE_MAX / (size_t)row_bytes)) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow");
        goto err_release;
    }
    size_t d_key = (size_t)row_bytes * 8U;
    if ((size_t)ps_buf.len < (size_t)n_rows * (size_t)row_bytes) {
        PyErr_SetString(PyExc_ValueError, "packed_sign buffer smaller than n_rows * row_bytes");
        goto err_release;
    }
    if ((size_t)alpha_buf.len < (size_t)n_rows * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "alpha_f32 buffer smaller than n_rows * 4");
        goto err_release;
    }
    if ((size_t)zq_buf.len < d_key * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "zq_f32 buffer smaller than row_bytes * 8 * 4");
        goto err_release;
    }
    if ((size_t)cand_buf.len < (size_t)n_cand * sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "cand_idxs_i64 buffer smaller than n_cand * 8");
        goto err_release;
    }
    if (has_erased && (size_t)erased_buf.len < (size_t)n_rows) {
        PyErr_SetString(PyExc_ValueError, "erased_mask buffer smaller than n_rows");
        goto err_release;
    }

    PyObject *out_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_cand * sizeof(float)));
    if (out_obj == NULL) {
        goto err_release;
    }
    if (n_cand == 0) {
        if (has_erased) PyBuffer_Release(&erased_buf);
        PyBuffer_Release(&cand_buf);
        PyBuffer_Release(&zq_buf);
        PyBuffer_Release(&alpha_buf);
        PyBuffer_Release(&ps_buf);
        return out_obj;
    }

    /* Keep caller stack <= 4 KiB; heap-allocate larger nibble LUTs (16 KiB for d=1024) */
    float lut_stack[1024];
    float *lut_heap = NULL;
    float *lut_hi = NULL;
    float *lut_lo = NULL;
    if ((size_t)row_bytes <= 32U) {
        lut_hi = lut_stack;
        lut_lo = lut_stack + 512U;
    } else {
        lut_heap = (float *)malloc((size_t)row_bytes * 32U * sizeof(float));
        if (lut_heap == NULL) {
            Py_DECREF(out_obj);
            PyErr_NoMemory();
            goto err_release;
        }
        lut_hi = lut_heap;
        lut_lo = lut_heap + (size_t)row_bytes * 16U;
    }

    const uint8_t *zq_raw     = sr_buf_ptr(&zq_buf);
    const uint8_t *ps_ptr     = sr_buf_ptr(&ps_buf);
    const uint8_t *alpha_ptr  = sr_buf_ptr(&alpha_buf);
    const uint8_t *cand_ptr   = sr_buf_ptr(&cand_buf);
    const uint8_t *erased_ptr = has_erased ? sr_buf_ptr(&erased_buf) : NULL;
    uint8_t *out_bytes        = (uint8_t *)PyBytes_AS_STRING(out_obj);

    /* Unconditionally snapshot cand_buf under GIL (blocks read-only views of mutable buffers TOCTOU) */
    int64_t cand_stack[256];
    int64_t *cand_heap = NULL;
    if (n_cand > 0) {
        int64_t *cand_dst = NULL;
        if ((size_t)n_cand <= 256U) {
            cand_dst = cand_stack;
        } else {
            cand_heap = (int64_t *)malloc((size_t)n_cand * sizeof(int64_t));
            if (cand_heap == NULL) {
                free(lut_heap);
                Py_DECREF(out_obj);
                PyErr_NoMemory();
                goto err_release;
            }
            cand_dst = cand_heap;
        }
        memcpy(cand_dst, cand_ptr, (size_t)n_cand * sizeof(int64_t));
        cand_ptr = (const uint8_t *)cand_dst;
    }

    float inv_sqrt_d = (d_key > 0) ? (float)(1.0 / sqrt((double)d_key)) : 0.0f;
    for (size_t j = 0; j < (size_t)row_bytes; ++j) {
        float z0 = sr_load_f32(zq_raw + (j * 8U + 0U) * sizeof(float)) * inv_sqrt_d;
        float z1 = sr_load_f32(zq_raw + (j * 8U + 1U) * sizeof(float)) * inv_sqrt_d;
        float z2 = sr_load_f32(zq_raw + (j * 8U + 2U) * sizeof(float)) * inv_sqrt_d;
        float z3 = sr_load_f32(zq_raw + (j * 8U + 3U) * sizeof(float)) * inv_sqrt_d;
        float z4 = sr_load_f32(zq_raw + (j * 8U + 4U) * sizeof(float)) * inv_sqrt_d;
        float z5 = sr_load_f32(zq_raw + (j * 8U + 5U) * sizeof(float)) * inv_sqrt_d;
        float z6 = sr_load_f32(zq_raw + (j * 8U + 6U) * sizeof(float)) * inv_sqrt_d;
        float z7 = sr_load_f32(zq_raw + (j * 8U + 7U) * sizeof(float)) * inv_sqrt_d;
        float *hi_dst = lut_hi + (j << 4);
        float *lo_dst = lut_lo + (j << 4);
        for (int nib = 0; nib < 16; ++nib) {
            float s0 = (nib & 8) ? z0 : -z0;
            float s1 = (nib & 4) ? z1 : -z1;
            float s2 = (nib & 2) ? z2 : -z2;
            float s3 = (nib & 1) ? z3 : -z3;
            hi_dst[nib] = (s0 + s1) + (s2 + s3);

            float s4 = (nib & 8) ? z4 : -z4;
            float s5 = (nib & 4) ? z5 : -z5;
            float s6 = (nib & 2) ? z6 : -z6;
            float s7 = (nib & 1) ? z7 : -z7;
            lo_dst[nib] = (s4 + s5) + (s6 + s7);
        }
    }

    Py_BEGIN_ALLOW_THREADS
    sr_rq1_ctx_t ctx;
    ctx.packed_sign = ps_ptr;
    ctx.n_rows = (size_t)n_rows;
    ctx.row_bytes = (size_t)row_bytes;
    ctx.alpha_bytes = alpha_ptr;
    ctx.lut_hi = lut_hi;
    ctx.lut_lo = lut_lo;
    ctx.cand_bytes = cand_ptr;
    ctx.n_cand = (size_t)n_cand;
    ctx.erased_mask = erased_ptr;
    ctx.out_bytes = out_bytes;

    int max_t = ((size_t)n_cand >= 2048U) ? SR_MAX_THREADS : 1;
    int n_threads = sr_pool_try_begin(max_t);
    if (n_threads == 1) {
        sr_task_rq1(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_rq1, &ctx, n_threads);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    free(cand_heap);
    free(lut_heap);
    if (has_erased) PyBuffer_Release(&erased_buf);
    PyBuffer_Release(&cand_buf);
    PyBuffer_Release(&zq_buf);
    PyBuffer_Release(&alpha_buf);
    PyBuffer_Release(&ps_buf);
    return out_obj;

err_release:
    if (has_erased) PyBuffer_Release(&erased_buf);
    PyBuffer_Release(&cand_buf);
    PyBuffer_Release(&zq_buf);
    PyBuffer_Release(&alpha_buf);
    PyBuffer_Release(&ps_buf);
    return NULL;
}

/* (5) lexbloom_bitsliced_scan(...) — ZERO mmap/calloc(N), L1-chunked parallel C! */
static PyObject *py_lexbloom_bitsliced_scan(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *bs_obj = NULL;
    Py_ssize_t n_bits = 0;
    Py_ssize_t n_words = 0;
    Py_ssize_t n_entries = 0;
    PyObject *tok_bits_obj = NULL;
    PyObject *boosts_obj = NULL;
    Py_ssize_t n_tokens = 0;
    PyObject *mask_u64_obj = Py_None;
    PyObject *mask_u8_obj = Py_None;
    Py_ssize_t topk = 64;

    if (!PyArg_ParseTuple(
            args, "OnnnOOn|OOn:lexbloom_bitsliced_scan",
            &bs_obj, &n_bits, &n_words, &n_entries,
            &tok_bits_obj, &boosts_obj, &n_tokens,
            &mask_u64_obj, &mask_u8_obj, &topk)) {
        return NULL;
    }
    if (n_bits < 0 || n_words < 0 || n_entries < 0 || n_tokens < 0 || topk < 0) {
        PyErr_SetString(PyExc_ValueError, "n_bits, n_words, n_entries, n_tokens, and topk must be non-negative");
        return NULL;
    }
    if ((size_t)n_entries > SIZE_MAX - 63U) {
        PyErr_SetString(PyExc_OverflowError, "n_entries overflow");
        return NULL;
    }
    size_t n_words_u = ((size_t)n_entries + 63U) / 64U;
    if (n_entries > 0 && (size_t)n_words < n_words_u) {
        PyErr_SetString(PyExc_ValueError, "n_words too small for n_entries");
        return NULL;
    }

    Py_buffer bs_buf, tok_buf, boosts_buf, mask_u64_buf, mask_u8_buf;
    int has_mask_u64 = 0, has_mask_u8 = 0;

    if (sr_get_buffer(bs_obj, &bs_buf) < 0) return NULL;
    if (sr_get_buffer(tok_bits_obj, &tok_buf) < 0) {
        PyBuffer_Release(&bs_buf);
        return NULL;
    }
    if (sr_get_buffer(boosts_obj, &boosts_buf) < 0) {
        PyBuffer_Release(&tok_buf);
        PyBuffer_Release(&bs_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(mask_u64_obj, &mask_u64_buf, &has_mask_u64) < 0 ||
        sr_get_opt_buffer(mask_u8_obj, &mask_u8_buf, &has_mask_u8) < 0) {
        goto err_release;
    }

    if ((size_t)n_words > SIZE_MAX / sizeof(uint64_t) ||
        (size_t)n_tokens > (size_t)PY_SSIZE_T_MAX / sizeof(float) ||
        (size_t)n_tokens > SIZE_MAX / (4U * sizeof(int32_t))) {
        PyErr_SetString(PyExc_OverflowError, "n_words or n_tokens overflow");
        goto err_release;
    }
    size_t row_u64_bytes = (size_t)n_words * sizeof(uint64_t);
    if (row_u64_bytes > 0 && (size_t)n_bits > SIZE_MAX / row_u64_bytes) {
        PyErr_SetString(PyExc_OverflowError, "n_bits * n_words * 8 overflow");
        goto err_release;
    }
    if ((size_t)bs_buf.len < (size_t)n_bits * row_u64_bytes) {
        PyErr_SetString(PyExc_ValueError, "bs_u64_bytes buffer smaller than n_bits * n_words * 8");
        goto err_release;
    }
    if ((size_t)tok_buf.len < (size_t)n_tokens * 4U * sizeof(int32_t)) {
        PyErr_SetString(PyExc_ValueError, "tok_bits_i32_bytes buffer smaller than n_tokens * 16");
        goto err_release;
    }
    if ((size_t)boosts_buf.len < (size_t)n_tokens * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "boosts_f32_bytes buffer smaller than n_tokens * 4");
        goto err_release;
    }
    if (has_mask_u64 && (size_t)mask_u64_buf.len < n_words_u * sizeof(uint64_t)) {
        PyErr_SetString(PyExc_ValueError, "active_mask_u64_bytes buffer smaller than ceil(n_entries/64) * 8");
        goto err_release;
    }
    if (has_mask_u8 && (size_t)mask_u8_buf.len < (size_t)n_entries) {
        PyErr_SetString(PyExc_ValueError, "active_mask_u8_bytes buffer smaller than n_entries");
        goto err_release;
    }

    /* Snapshot & validate tok_bits and sanitized boosts under GIL (zero TOCTOU!) */
    uint32_t tok_stack[256];
    float    boost_stack[64];
    float    nw_stack[64];
    uint64_t df_stack[64];
    uint32_t *tok_copy = NULL, *tok_heap = NULL;
    float    *boost_copy = NULL, *boost_heap = NULL;
    float    *nw_arr = NULL, *nw_heap = NULL;
    uint64_t *df_arr = NULL, *df_heap = NULL;

    if (n_tokens > 0) {
        if ((size_t)n_tokens <= 64U) {
            tok_copy = tok_stack;
            boost_copy = boost_stack;
            nw_arr = nw_stack;
            df_arr = df_stack;
        } else {
            tok_heap   = (uint32_t *)malloc((size_t)n_tokens * 4U * sizeof(uint32_t));
            boost_heap = (float *)malloc((size_t)n_tokens * sizeof(float));
            nw_heap    = (float *)malloc((size_t)n_tokens * sizeof(float));
            df_heap    = (uint64_t *)malloc((size_t)n_tokens * sizeof(uint64_t));
            if (tok_heap == NULL || boost_heap == NULL || nw_heap == NULL || df_heap == NULL) {
                free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);
                PyErr_NoMemory();
                goto err_release;
            }
            tok_copy = tok_heap;
            boost_copy = boost_heap;
            nw_arr = nw_heap;
            df_arr = df_heap;
        }
    }

    const uint8_t *tok_ptr    = sr_buf_ptr(&tok_buf);
    const uint8_t *boosts_ptr = sr_buf_ptr(&boosts_buf);
    for (Py_ssize_t t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < 4; ++h) {
            int32_t b = sr_load_i32(tok_ptr + ((size_t)t * 4U + (size_t)h) * sizeof(int32_t));
            if (b < 0 || b >= n_bits) {
                free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);
                PyErr_SetString(PyExc_ValueError, "token bit index out of range [0, n_bits)");
                goto err_release;
            }
            tok_copy[(size_t)t * 4U + (size_t)h] = (uint32_t)b;
        }
        float bv = sr_load_f32(boosts_ptr + (size_t)t * sizeof(float));
        if (!isfinite(bv) || !(bv > 0.0f)) {
            bv = 0.0f;
        }
        boost_copy[t] = bv;
    }

    PyObject *raw_idf_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_tokens * sizeof(float)));
    if (raw_idf_obj == NULL) {
        free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);
        goto err_release;
    }
    uint8_t *raw_idf_bytes = (uint8_t *)PyBytes_AS_STRING(raw_idf_obj);

    if (n_entries == 0) {
        for (Py_ssize_t t = 0; t < n_tokens; ++t) {
            sr_store_f32(raw_idf_bytes + (size_t)t * sizeof(float), 0.1f * boost_copy[t]);
        }
        free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);
        PyObject *idxs_obj = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *scores_obj = (idxs_obj != NULL) ? PyBytes_FromStringAndSize(NULL, 0) : NULL;
        PyObject *tup = (scores_obj != NULL) ? PyTuple_New(3) : NULL;
        if (tup == NULL) {
            Py_XDECREF(idxs_obj);
            Py_XDECREF(scores_obj);
            Py_DECREF(raw_idf_obj);
            goto err_release;
        }
        PyTuple_SET_ITEM(tup, 0, idxs_obj);
        PyTuple_SET_ITEM(tup, 1, scores_obj);
        PyTuple_SET_ITEM(tup, 2, raw_idf_obj);
        if (has_mask_u8) PyBuffer_Release(&mask_u8_buf);
        if (has_mask_u64) PyBuffer_Release(&mask_u64_buf);
        PyBuffer_Release(&boosts_buf);
        PyBuffer_Release(&tok_buf);
        PyBuffer_Release(&bs_buf);
        return tup;
    }

    size_t k_use = ((size_t)topk < (size_t)n_entries) ? (size_t)topk : (size_t)n_entries;
    if (k_use > (size_t)PY_SSIZE_T_MAX / sizeof(sr_score_item_t) ||
        k_use > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);
        Py_DECREF(raw_idf_obj);
        PyErr_SetString(PyExc_OverflowError, "topk exceeds maximum representable buffer size");
        goto err_release;
    }

    size_t n_chunks = (n_words_u + SR_LEX_CHUNK_WORDS - 1U) / SR_LEX_CHUNK_WORDS;
    int max_t2 = 1;
    if (k_use > 0 && n_tokens > 0 && n_chunks >= 64U && k_use <= 4096U) {
        max_t2 = (n_chunks < (size_t)SR_MAX_THREADS) ? (int)n_chunks : SR_MAX_THREADS;
    }
    int plan_t2 = sr_pool_plan_threads(max_t2);
    if (plan_t2 > 1 && k_use > SIZE_MAX / (size_t)plan_t2 / sizeof(sr_score_item_t)) {
        plan_t2 = 1;
    }

    sr_score_item_t *heaps = NULL;
    if (k_use > 0) {
        heaps = (sr_score_item_t *)malloc((size_t)plan_t2 * k_use * sizeof(sr_score_item_t));
        if (heaps == NULL) {
            free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);
            Py_DECREF(raw_idf_obj);
            PyErr_NoMemory();
            goto err_release;
        }
    }

    const uint8_t *bs_ptr       = sr_buf_ptr(&bs_buf);
    const uint8_t *mask_u64_ptr = has_mask_u64 ? sr_buf_ptr(&mask_u64_buf) : NULL;
    const uint8_t *mask_u8_ptr  = has_mask_u8  ? sr_buf_ptr(&mask_u8_buf)  : NULL;
    uint64_t rem_bits = (uint64_t)n_entries & 63ULL;
    uint64_t last_word_mask = (rem_bits != 0ULL) ? ((1ULL << rem_bits) - 1ULL) : ~0ULL;
    int isa = sr_detect_isa();

    int64_t *pos_ids = NULL;
    int alloc_failed = 0;
    size_t heap_len = 0;

    Py_BEGIN_ALLOW_THREADS
    /* Pass 1: exact df[t] across all n_entries */
    if (n_tokens > 0) {
        sr_lex_p1_ctx_t p1;
        memset(&p1, 0, sizeof(p1));
        p1.isa = isa;
        p1.bs_ptr = bs_ptr;
        p1.row_u64_bytes = row_u64_bytes;
        p1.n_words_u = n_words_u;
        p1.last_word_mask = last_word_mask;
        p1.tok_copy = tok_copy;
        p1.n_tokens = (size_t)n_tokens;
        p1.df_out = df_arr;

        int max_t1 = 1;
        if (n_tokens >= 2 && n_words_u >= 2048U) {
            max_t1 = ((size_t)n_tokens < (size_t)SR_MAX_THREADS) ? (int)n_tokens : SR_MAX_THREADS;
        } else if (n_tokens == 1 && n_words_u >= 4096U) {
            max_t1 = SR_MAX_THREADS;
        }
        int nt1 = sr_pool_try_begin(max_t1);
        if (nt1 == 1) {
            sr_task_lex_p1_by_tok(&p1, 0, 1);
        } else if (n_tokens >= 2) {
            sr_pool_run_locked(sr_task_lex_p1_by_tok, &p1, nt1);
            sr_pool_end();
        } else {
            sr_pool_run_locked(sr_task_lex_p1_single_tok, &p1, nt1);
            sr_pool_end();
            uint64_t s = 0;
            for (int t = 0; t < nt1; ++t) s += p1.partial_df[t];
            df_arr[0] = s;
        }

        double log_n1 = log((double)n_entries + 1.0);
        double sum_idf = 0.0;
        for (Py_ssize_t t = 0; t < n_tokens; ++t) {
            double val = log_n1 - log((double)df_arr[t] + 1.0);
            if (val < 0.1) val = 0.1;
            float r_idf = (float)val * boost_copy[t];
            if (!isfinite(r_idf) || !(r_idf > 0.0f)) r_idf = 0.0f;
            sr_store_f32(raw_idf_bytes + (size_t)t * sizeof(float), r_idf);
            sum_idf += (double)r_idf;
        }
        double denom = sum_idf + 1e-6;
        for (Py_ssize_t t = 0; t < n_tokens; ++t) {
            float r_idf = sr_load_f32(raw_idf_bytes + (size_t)t * sizeof(float));
            float w = (r_idf > 0.0f && isfinite(denom) && denom > 0.0) ? (float)((double)r_idf / denom) : 0.0f;
            nw_arr[t] = (isfinite(w) && w > 0.0f) ? w : 0.0f;
        }
    }

    /* Pass 2: L1-chunked parallel scan (ZERO full-N calloc/malloc/mmap!) */
    if (k_use > 0) {
        int nt2 = (plan_t2 > 1) ? sr_pool_try_begin(plan_t2) : 1;
        sr_lex_p2_ctx_t p2;
        memset(&p2, 0, sizeof(p2));
        p2.bs_ptr = bs_ptr;
        p2.row_u64_bytes = row_u64_bytes;
        p2.n_words_u = n_words_u;
        p2.n_entries = (size_t)n_entries;
        p2.last_word_mask = last_word_mask;
        p2.tok_copy = tok_copy;
        p2.nw_arr = nw_arr;
        p2.n_tokens = (size_t)n_tokens;
        p2.mask_u64_ptr = mask_u64_ptr;
        p2.mask_u8_ptr = mask_u8_ptr;
        p2.k_use = k_use;
        p2.heaps = heaps;

        if (nt2 == 1) {
            sr_task_lex_p2_chunked(&p2, 0, 1);
            heap_len = p2.heap_lens[0];
            sr_score_sort_desc(heaps, heap_len);
        } else {
            sr_pool_run_locked(sr_task_lex_p2_chunked, &p2, nt2);
            sr_pool_end();
            sr_merge_score_heaps(heaps, p2.heap_lens, nt2, k_use, &heap_len);
        }

        /* Top up remaining slots with lowest-idx active zero-score rows (O(k_use) RAM!) */
        if (heap_len < k_use) {
            size_t n_pos = heap_len;
            int64_t pos_stack[256];
            int64_t *pos_ptr = NULL;
            if (n_pos > 0) {
                if (n_pos <= 256U) {
                    pos_ptr = pos_stack;
                } else {
                    pos_ids = (int64_t *)malloc(n_pos * sizeof(int64_t));
                    if (pos_ids == NULL) {
                        alloc_failed = 1;
                    }
                    pos_ptr = pos_ids;
                }
                if (!alloc_failed) {
                    for (size_t i = 0; i < n_pos; ++i) {
                        pos_ptr[i] = heaps[i].idx;
                    }
                    qsort(pos_ptr, n_pos, sizeof(int64_t), sr_cmp_i64_asc);
                }
            }
            if (!alloc_failed) {
                size_t p_cur = 0;
                if (mask_u64_ptr != NULL) {
                    for (size_t w = 0; w < n_words_u && heap_len < k_use; ++w) {
                        uint64_t m = sr_load_u64_once(mask_u64_ptr + w * sizeof(uint64_t));
                        if (w + 1 == n_words_u) m &= last_word_mask;
                        size_t base = w << 6;
                        while (m != 0ULL && heap_len < k_use) {
                            uint32_t bit = sr_ctz64(m);
                            m &= (m - 1ULL);
                            size_t rid = base + (size_t)bit;
                            if (rid >= (size_t)n_entries) continue;
                            if (mask_u8_ptr != NULL && mask_u8_ptr[rid] == 0) continue;
                            while (p_cur < n_pos && pos_ptr[p_cur] < (int64_t)rid) ++p_cur;
                            if (p_cur < n_pos && pos_ptr[p_cur] == (int64_t)rid) continue;
                            heaps[heap_len].idx = (int64_t)rid;
                            heaps[heap_len].score = 0.0f;
                            ++heap_len;
                        }
                    }
                } else if (mask_u8_ptr != NULL) {
                    for (size_t rid = 0; rid < (size_t)n_entries && heap_len < k_use; ++rid) {
                        if (mask_u8_ptr[rid] == 0) continue;
                        while (p_cur < n_pos && pos_ptr[p_cur] < (int64_t)rid) ++p_cur;
                        if (p_cur < n_pos && pos_ptr[p_cur] == (int64_t)rid) continue;
                        heaps[heap_len].idx = (int64_t)rid;
                        heaps[heap_len].score = 0.0f;
                        ++heap_len;
                    }
                } else {
                    for (size_t rid = 0; rid < (size_t)n_entries && heap_len < k_use; ++rid) {
                        while (p_cur < n_pos && pos_ptr[p_cur] < (int64_t)rid) ++p_cur;
                        if (p_cur < n_pos && pos_ptr[p_cur] == (int64_t)rid) continue;
                        heaps[heap_len].idx = (int64_t)rid;
                        heaps[heap_len].score = 0.0f;
                        ++heap_len;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(pos_ids);
    free(tok_heap); free(boost_heap); free(nw_heap); free(df_heap);

    if (alloc_failed) {
        free(heaps);
        Py_DECREF(raw_idf_obj);
        PyErr_NoMemory();
        goto err_release;
    }

    PyObject *idxs_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(heap_len * sizeof(int64_t)));
    PyObject *scores_obj = (idxs_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(heap_len * sizeof(float))) : NULL;
    PyObject *tup = (scores_obj != NULL) ? PyTuple_New(3) : NULL;
    if (tup == NULL) {
        Py_XDECREF(idxs_obj);
        Py_XDECREF(scores_obj);
        free(heaps);
        Py_DECREF(raw_idf_obj);
        goto err_release;
    }
    if (heap_len > 0) {
        uint8_t *i_dst = (uint8_t *)PyBytes_AS_STRING(idxs_obj);
        uint8_t *s_dst = (uint8_t *)PyBytes_AS_STRING(scores_obj);
        for (size_t k = 0; k < heap_len; ++k) {
            memcpy(i_dst + k * sizeof(int64_t), &heaps[k].idx,   sizeof(int64_t));
            memcpy(s_dst + k * sizeof(float),   &heaps[k].score, sizeof(float));
        }
    }
    PyTuple_SET_ITEM(tup, 0, idxs_obj);
    PyTuple_SET_ITEM(tup, 1, scores_obj);
    PyTuple_SET_ITEM(tup, 2, raw_idf_obj);

    free(heaps);
    if (has_mask_u8) PyBuffer_Release(&mask_u8_buf);
    if (has_mask_u64) PyBuffer_Release(&mask_u64_buf);
    PyBuffer_Release(&boosts_buf);
    PyBuffer_Release(&tok_buf);
    PyBuffer_Release(&bs_buf);
    return tup;

err_release:
    if (has_mask_u8) PyBuffer_Release(&mask_u8_buf);
    if (has_mask_u64) PyBuffer_Release(&mask_u64_buf);
    PyBuffer_Release(&boosts_buf);
    PyBuffer_Release(&tok_buf);
    PyBuffer_Release(&bs_buf);
    return NULL;
}

/* (6) lexbloom_score_candidates_split(...) — snapshot validated tokens + GIL release! */
static PyObject *py_lexbloom_score_candidates_split(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *bs_obj = NULL;
    Py_ssize_t n_bits = 0, n_words = 0, n_entries = 0;
    PyObject *tok_obj = NULL, *idf_obj = NULL, *cmask_obj = NULL;
    Py_ssize_t n_tokens = 0;
    PyObject *cand_obj = NULL;
    Py_ssize_t n_cand = 0;

    if (!PyArg_ParseTuple(
            args, "OnnnOOOnOn:lexbloom_score_candidates_split",
            &bs_obj, &n_bits, &n_words, &n_entries,
            &tok_obj, &idf_obj, &cmask_obj, &n_tokens, &cand_obj, &n_cand)) {
        return NULL;
    }
    if (n_bits < 0 || n_words < 0 || n_entries < 0 || n_tokens < 0 || n_cand < 0) {
        PyErr_SetString(PyExc_ValueError, "dimensions must be non-negative");
        return NULL;
    }
    if ((size_t)n_entries > SIZE_MAX - 63U) {
        PyErr_SetString(PyExc_OverflowError, "n_entries overflow");
        return NULL;
    }
    if (n_entries > 0 && (size_t)n_words < ((size_t)n_entries + 63U) / 64U) {
        PyErr_SetString(PyExc_ValueError, "n_words too small for n_entries");
        return NULL;
    }

    Py_buffer bs_buf, tok_buf, idf_buf, cmask_buf, cand_buf;
    if (sr_get_buffer(bs_obj, &bs_buf) < 0) return NULL;
    if (sr_get_buffer(tok_obj, &tok_buf) < 0) {
        PyBuffer_Release(&bs_buf);
        return NULL;
    }
    if (sr_get_buffer(idf_obj, &idf_buf) < 0) {
        PyBuffer_Release(&tok_buf);
        PyBuffer_Release(&bs_buf);
        return NULL;
    }
    if (sr_get_buffer(cmask_obj, &cmask_buf) < 0) {
        PyBuffer_Release(&idf_buf);
        PyBuffer_Release(&tok_buf);
        PyBuffer_Release(&bs_buf);
        return NULL;
    }
    if (sr_get_buffer(cand_obj, &cand_buf) < 0) {
        PyBuffer_Release(&cmask_buf);
        PyBuffer_Release(&idf_buf);
        PyBuffer_Release(&tok_buf);
        PyBuffer_Release(&bs_buf);
        return NULL;
    }

    if ((size_t)n_words > SIZE_MAX / sizeof(uint64_t) ||
        (size_t)n_tokens > SIZE_MAX / (4U * sizeof(int32_t)) ||
        (size_t)n_cand > (size_t)PY_SSIZE_T_MAX / sizeof(float) ||
        (size_t)n_cand > SIZE_MAX / sizeof(int64_t)) {
        PyErr_SetString(PyExc_OverflowError, "buffer size overflow");
        goto err_release;
    }
    size_t row_u64_bytes = (size_t)n_words * sizeof(uint64_t);
    if (row_u64_bytes > 0 && (size_t)n_bits > SIZE_MAX / row_u64_bytes) {
        PyErr_SetString(PyExc_OverflowError, "n_bits * row_u64_bytes overflow");
        goto err_release;
    }
    if ((size_t)bs_buf.len < (size_t)n_bits * row_u64_bytes ||
        (size_t)tok_buf.len < (size_t)n_tokens * 4U * sizeof(int32_t) ||
        (size_t)idf_buf.len < (size_t)n_tokens * sizeof(float) ||
        (size_t)cmask_buf.len < (size_t)n_tokens ||
        (size_t)cand_buf.len < (size_t)n_cand * sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "input buffer too small");
        goto err_release;
    }

    uint32_t tok_stack[256];
    float    idf_stack[64];
    uint8_t  cm_stack[64];
    uint32_t *tok_copy = NULL, *tok_heap = NULL;
    float    *idf_copy = NULL, *idf_heap = NULL;
    uint8_t  *cm_copy  = NULL, *cm_heap  = NULL;

    if (n_tokens > 0) {
        if ((size_t)n_tokens <= 64U) {
            tok_copy = tok_stack;
            idf_copy = idf_stack;
            cm_copy  = cm_stack;
        } else {
            tok_heap = (uint32_t *)malloc((size_t)n_tokens * 4U * sizeof(uint32_t));
            idf_heap = (float *)malloc((size_t)n_tokens * sizeof(float));
            cm_heap  = (uint8_t *)malloc((size_t)n_tokens);
            if (tok_heap == NULL || idf_heap == NULL || cm_heap == NULL) {
                free(tok_heap); free(idf_heap); free(cm_heap);
                PyErr_NoMemory();
                goto err_release;
            }
            tok_copy = tok_heap;
            idf_copy = idf_heap;
            cm_copy  = cm_heap;
        }
    }

    const uint8_t *tok_ptr   = sr_buf_ptr(&tok_buf);
    const uint8_t *idf_ptr   = sr_buf_ptr(&idf_buf);
    const uint8_t *cmask_ptr = sr_buf_ptr(&cmask_buf);
    for (Py_ssize_t t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < 4; ++h) {
            int32_t b = sr_load_i32(tok_ptr + ((size_t)t * 4U + (size_t)h) * sizeof(int32_t));
            if (b < 0 || b >= n_bits) {
                free(tok_heap); free(idf_heap); free(cm_heap);
                PyErr_SetString(PyExc_ValueError, "token bit index out of range [0, n_bits)");
                goto err_release;
            }
            tok_copy[(size_t)t * 4U + (size_t)h] = (uint32_t)b;
        }
        float v = sr_load_f32(idf_ptr + (size_t)t * sizeof(float));
        idf_copy[t] = (isfinite(v) && v > 0.0f) ? v : 0.0f;
        cm_copy[t]  = (cmask_ptr[t] != 0) ? 1U : 0U;
    }

    PyObject *sw_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_cand * sizeof(float)));
    PyObject *sc_obj = (sw_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_cand * sizeof(float))) : NULL;
    if (sc_obj == NULL) {
        free(tok_heap); free(idf_heap); free(cm_heap);
        Py_XDECREF(sw_obj);
        Py_XDECREF(sc_obj);
        goto err_release;
    }
    uint8_t *sw_bytes = (uint8_t *)PyBytes_AS_STRING(sw_obj);
    uint8_t *sc_bytes = (uint8_t *)PyBytes_AS_STRING(sc_obj);
    const uint8_t *bs_ptr   = sr_buf_ptr(&bs_buf);
    const uint8_t *cand_ptr = sr_buf_ptr(&cand_buf);
    int has_code = 0;

    /* Unconditionally snapshot cand_buf under GIL (blocks read-only views of mutable buffers TOCTOU) */
    int64_t cand_stack[256];
    int64_t *cand_heap = NULL;
    if (n_cand > 0) {
        int64_t *cand_dst = NULL;
        if ((size_t)n_cand <= 256U) {
            cand_dst = cand_stack;
        } else {
            cand_heap = (int64_t *)malloc((size_t)n_cand * sizeof(int64_t));
            if (cand_heap == NULL) {
                free(tok_heap); free(idf_heap); free(cm_heap);
                Py_DECREF(sw_obj);
                Py_DECREF(sc_obj);
                PyErr_NoMemory();
                goto err_release;
            }
            cand_dst = cand_heap;
        }
        memcpy(cand_dst, cand_ptr, (size_t)n_cand * sizeof(int64_t));
        cand_ptr = (const uint8_t *)cand_dst;
    }

    Py_BEGIN_ALLOW_THREADS
    if (n_cand > 0) {
        memset(sw_bytes, 0, (size_t)n_cand * sizeof(float));
        memset(sc_bytes, 0, (size_t)n_cand * sizeof(float));
    }
    if (n_cand > 0 && n_tokens > 0 && n_entries > 0) {
        double ww_sum = 0.0, wc_sum = 0.0;
        for (Py_ssize_t t = 0; t < n_tokens; ++t) {
            float idf = idf_copy[t];
            if (idf <= 0.0f) continue;
            if (cm_copy[t] != 0) {
                wc_sum += (double)idf;
            } else {
                ww_sum += (double)idf;
            }
        }
        if (wc_sum > 1e-6) {
            has_code = 1;
        }
        for (Py_ssize_t t = 0; t < n_tokens; ++t) {
            float idf = idf_copy[t];
            int is_c = (cm_copy[t] != 0);
            float ww = (!is_c && ww_sum > 1e-6 && idf > 0.0f) ? (float)((double)idf / ww_sum) : 0.0f;
            float wc = (is_c  && wc_sum > 1e-6 && idf > 0.0f) ? (float)((double)idf / wc_sum) : 0.0f;
            if (ww == 0.0f && wc == 0.0f) {
                continue;
            }
            const uint8_t *r0 = bs_ptr + (size_t)tok_copy[(size_t)t * 4U + 0U] * row_u64_bytes;
            const uint8_t *r1 = bs_ptr + (size_t)tok_copy[(size_t)t * 4U + 1U] * row_u64_bytes;
            const uint8_t *r2 = bs_ptr + (size_t)tok_copy[(size_t)t * 4U + 2U] * row_u64_bytes;
            const uint8_t *r3 = bs_ptr + (size_t)tok_copy[(size_t)t * 4U + 3U] * row_u64_bytes;

            for (Py_ssize_t c = 0; c < n_cand; ++c) {
                int64_t rid = sr_load_i64(cand_ptr + (size_t)c * sizeof(int64_t));
                if (rid < 0 || (uint64_t)rid >= (uint64_t)n_entries) {
                    continue;
                }
                size_t off = ((size_t)rid >> 6) * sizeof(uint64_t);
                uint64_t bit = 1ULL << ((uint64_t)rid & 63ULL);
                if ((sr_load_u64(r0 + off) & bit) &&
                    (sr_load_u64(r1 + off) & bit) &&
                    (sr_load_u64(r2 + off) & bit) &&
                    (sr_load_u64(r3 + off) & bit)) {
                    if (ww > 0.0f) {
                        float cur = sr_load_f32(sw_bytes + (size_t)c * sizeof(float));
                        sr_store_f32(sw_bytes + (size_t)c * sizeof(float), cur + ww);
                    }
                    if (wc > 0.0f) {
                        float cur = sr_load_f32(sc_bytes + (size_t)c * sizeof(float));
                        sr_store_f32(sc_bytes + (size_t)c * sizeof(float), cur + wc);
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    free(cand_heap);
    free(tok_heap); free(idf_heap); free(cm_heap);

    PyObject *hc_obj = PyBool_FromLong(has_code);
    PyObject *tup = (hc_obj != NULL) ? PyTuple_New(3) : NULL;
    if (tup == NULL) {
        Py_XDECREF(hc_obj);
        Py_DECREF(sw_obj);
        Py_DECREF(sc_obj);
        goto err_release;
    }
    PyTuple_SET_ITEM(tup, 0, sw_obj);
    PyTuple_SET_ITEM(tup, 1, sc_obj);
    PyTuple_SET_ITEM(tup, 2, hc_obj);

    PyBuffer_Release(&cand_buf);
    PyBuffer_Release(&cmask_buf);
    PyBuffer_Release(&idf_buf);
    PyBuffer_Release(&tok_buf);
    PyBuffer_Release(&bs_buf);
    return tup;

err_release:
    PyBuffer_Release(&cand_buf);
    PyBuffer_Release(&cmask_buf);
    PyBuffer_Release(&idf_buf);
    PyBuffer_Release(&tok_buf);
    PyBuffer_Release(&bs_buf);
    return NULL;
}

/* (7) matvec_f32(mat_f32, n_rows, dim, vec_f32) -> out_f32_bytes */
static PyObject *py_matvec_f32(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *mat_obj = NULL, *vec_obj = NULL;
    Py_ssize_t n_rows = 0, dim = 0;
    if (!PyArg_ParseTuple(args, "OnnO:matvec_f32", &mat_obj, &n_rows, &dim, &vec_obj)) {
        return NULL;
    }
    if (n_rows < 0 || dim < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows and dim must be non-negative");
        return NULL;
    }
    Py_buffer mat_buf, vec_buf;
    if (sr_get_buffer(mat_obj, &mat_buf) < 0) return NULL;
    if (sr_get_buffer(vec_obj, &vec_buf) < 0) {
        PyBuffer_Release(&mat_buf);
        return NULL;
    }

    if ((size_t)n_rows > (size_t)PY_SSIZE_T_MAX / sizeof(float) ||
        (size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)dim * sizeof(float)))) {
        PyErr_SetString(PyExc_OverflowError, "matvec_f32 size overflow");
        goto err_release;
    }
    if ((size_t)mat_buf.len < (size_t)n_rows * (size_t)dim * sizeof(float) ||
        (size_t)vec_buf.len < (size_t)dim * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "matvec_f32 buffer too small");
        goto err_release;
    }

    PyObject *out_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)((size_t)n_rows * sizeof(float)));
    if (out_obj == NULL) {
        goto err_release;
    }
    if (n_rows == 0) {
        PyBuffer_Release(&vec_buf);
        PyBuffer_Release(&mat_buf);
        return out_obj;
    }
    uint8_t *out_bytes = (uint8_t *)PyBytes_AS_STRING(out_obj);
    if (dim == 0) {
        memset(out_bytes, 0, (size_t)n_rows * sizeof(float));
        PyBuffer_Release(&vec_buf);
        PyBuffer_Release(&mat_buf);
        return out_obj;
    }

    sr_matvec_ctx_t ctx;
    ctx.isa = sr_detect_isa();
    ctx.mat = sr_buf_ptr(&mat_buf);
    ctx.vec = sr_buf_ptr(&vec_buf);
    ctx.n_rows = (size_t)n_rows;
    ctx.dim = (size_t)dim;
    ctx.out_bytes = out_bytes;

    Py_BEGIN_ALLOW_THREADS
    int max_t = ((size_t)n_rows >= 256U && (size_t)n_rows * (size_t)dim >= 2097152U) ? SR_MAX_THREADS : 1;
    int nt = sr_pool_try_begin(max_t);
    if (nt == 1) {
        sr_task_matvec(&ctx, 0, 1);
    } else {
        sr_pool_run_locked(sr_task_matvec, &ctx, nt);
        sr_pool_end();
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&vec_buf);
    PyBuffer_Release(&mat_buf);
    return out_obj;

err_release:
    PyBuffer_Release(&vec_buf);
    PyBuffer_Release(&mat_buf);
    return NULL;
}

/* (8) matvec_topk_f32(mat_f32, n_rows, dim, vec_f32, topk, dead_mask_u8=None) -> (scores_f32, idxs_i64) */
static PyObject *py_matvec_topk_f32(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *mat_obj = NULL, *vec_obj = NULL, *dead_obj = Py_None;
    Py_ssize_t n_rows = 0, dim = 0, topk = 0;
    if (!PyArg_ParseTuple(args, "OnnOn|O:matvec_topk_f32", &mat_obj, &n_rows, &dim, &vec_obj, &topk, &dead_obj)) {
        return NULL;
    }
    if (n_rows < 0 || dim < 0 || topk < 0) {
        PyErr_SetString(PyExc_ValueError, "n_rows, dim, and topk must be non-negative");
        return NULL;
    }

    Py_buffer mat_buf, vec_buf, dead_buf;
    int has_dead = 0;
    if (sr_get_buffer(mat_obj, &mat_buf) < 0) return NULL;
    if (sr_get_buffer(vec_obj, &vec_buf) < 0) {
        PyBuffer_Release(&mat_buf);
        return NULL;
    }
    if (sr_get_opt_buffer(dead_obj, &dead_buf, &has_dead) < 0) {
        PyBuffer_Release(&vec_buf);
        PyBuffer_Release(&mat_buf);
        return NULL;
    }

    if ((size_t)dim > SIZE_MAX / sizeof(float) ||
        (dim > 0 && (size_t)n_rows > SIZE_MAX / ((size_t)dim * sizeof(float)))) {
        PyErr_SetString(PyExc_OverflowError, "matvec_topk_f32 size overflow");
        goto err_release;
    }
    if ((size_t)mat_buf.len < (size_t)n_rows * (size_t)dim * sizeof(float) ||
        (size_t)vec_buf.len < (size_t)dim * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "matvec_topk_f32 buffer too small");
        goto err_release;
    }
    if (has_dead && (size_t)dead_buf.len < (size_t)n_rows) {
        PyErr_SetString(PyExc_ValueError, "dead_mask buffer smaller than n_rows");
        goto err_release;
    }

    if (n_rows == 0 || topk == 0) {
        PyObject *s_obj = PyBytes_FromStringAndSize(NULL, 0);
        PyObject *i_obj = (s_obj != NULL) ? PyBytes_FromStringAndSize(NULL, 0) : NULL;
        PyObject *tup = (i_obj != NULL) ? PyTuple_New(2) : NULL;
        if (tup == NULL) {
            Py_XDECREF(s_obj);
            Py_XDECREF(i_obj);
            goto err_release;
        }
        PyTuple_SET_ITEM(tup, 0, s_obj);
        PyTuple_SET_ITEM(tup, 1, i_obj);
        if (has_dead) PyBuffer_Release(&dead_buf);
        PyBuffer_Release(&vec_buf);
        PyBuffer_Release(&mat_buf);
        return tup;
    }

    size_t cap = ((size_t)topk < (size_t)n_rows) ? (size_t)topk : (size_t)n_rows;
    if (cap > (size_t)PY_SSIZE_T_MAX / sizeof(sr_score_item_t) ||
        cap > (size_t)PY_SSIZE_T_MAX / sizeof(int64_t)) {
        PyErr_SetString(PyExc_OverflowError, "topk exceeds maximum representable buffer size");
        goto err_release;
    }

    const uint8_t *mat_ptr  = sr_buf_ptr(&mat_buf);
    const uint8_t *vec_ptr  = sr_buf_ptr(&vec_buf);
    const uint8_t *dead_ptr = has_dead ? sr_buf_ptr(&dead_buf) : NULL;

    /* O(cap) fast-path when dim == 0: every live row has exact dot product 0.0f */
    if (dim == 0) {
        sr_score_item_t *heap0 = (sr_score_item_t *)malloc(cap * sizeof(sr_score_item_t));
        if (heap0 == NULL) {
            PyErr_NoMemory();
            goto err_release;
        }
        size_t flen = 0;
        Py_BEGIN_ALLOW_THREADS
        for (size_t i = 0; i < (size_t)n_rows && flen < cap; ++i) {
            if (dead_ptr != NULL && dead_ptr[i] != 0) continue;
            heap0[flen].idx = (int64_t)i;
            heap0[flen].score = 0.0f;
            ++flen;
        }
        Py_END_ALLOW_THREADS
        PyObject *s_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(flen * sizeof(float)));
        PyObject *i_obj = (s_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(flen * sizeof(int64_t))) : NULL;
        PyObject *tup = (i_obj != NULL) ? PyTuple_New(2) : NULL;
        if (tup == NULL) {
            Py_XDECREF(s_obj);
            Py_XDECREF(i_obj);
            free(heap0);
            goto err_release;
        }
        uint8_t *s_dst = (uint8_t *)PyBytes_AS_STRING(s_obj);
        uint8_t *i_dst = (uint8_t *)PyBytes_AS_STRING(i_obj);
        for (size_t k = 0; k < flen; ++k) {
            memcpy(s_dst + k * sizeof(float),   &heap0[k].score, sizeof(float));
            memcpy(i_dst + k * sizeof(int64_t), &heap0[k].idx,   sizeof(int64_t));
        }
        PyTuple_SET_ITEM(tup, 0, s_obj);
        PyTuple_SET_ITEM(tup, 1, i_obj);
        free(heap0);
        if (has_dead) PyBuffer_Release(&dead_buf);
        PyBuffer_Release(&vec_buf);
        PyBuffer_Release(&mat_buf);
        return tup;
    }

    int max_t = ((size_t)n_rows >= 256U && (size_t)n_rows * (size_t)dim >= 2097152U && cap <= 4096U) ? SR_MAX_THREADS : 1;
    int plan_t = sr_pool_plan_threads(max_t);
    if (plan_t > 1 && cap > SIZE_MAX / (size_t)plan_t / sizeof(sr_score_item_t)) {
        plan_t = 1;
    }
    sr_score_item_t *heaps = (sr_score_item_t *)malloc((size_t)plan_t * cap * sizeof(sr_score_item_t));
    if (heaps == NULL) {
        PyErr_NoMemory();
        goto err_release;
    }

    int isa = sr_detect_isa();
    size_t final_len = 0;

    Py_BEGIN_ALLOW_THREADS
    int n_threads = (plan_t > 1) ? sr_pool_try_begin(plan_t) : 1;
    sr_matvec_topk_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.isa = isa;
    ctx.mat = mat_ptr;
    ctx.vec = vec_ptr;
    ctx.n_rows = (size_t)n_rows;
    ctx.dim = (size_t)dim;
    ctx.dead_mask = dead_ptr;
    ctx.cap = cap;
    ctx.heaps = heaps;
    if (n_threads == 1) {
        sr_task_matvec_topk(&ctx, 0, 1);
        final_len = ctx.heap_lens[0];
        sr_score_sort_desc(heaps, final_len);
    } else {
        sr_pool_run_locked(sr_task_matvec_topk, &ctx, n_threads);
        sr_pool_end();
        sr_merge_score_heaps(heaps, ctx.heap_lens, n_threads, cap, &final_len);
    }
    Py_END_ALLOW_THREADS

    PyObject *s_obj = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(final_len * sizeof(float)));
    PyObject *i_obj = (s_obj != NULL) ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(final_len * sizeof(int64_t))) : NULL;
    PyObject *tup = (i_obj != NULL) ? PyTuple_New(2) : NULL;
    if (tup == NULL) {
        Py_XDECREF(s_obj);
        Py_XDECREF(i_obj);
        free(heaps);
        goto err_release;
    }
    if (final_len > 0) {
        uint8_t *s_dst = (uint8_t *)PyBytes_AS_STRING(s_obj);
        uint8_t *i_dst = (uint8_t *)PyBytes_AS_STRING(i_obj);
        for (size_t k = 0; k < final_len; ++k) {
            memcpy(s_dst + k * sizeof(float),   &heaps[k].score, sizeof(float));
            memcpy(i_dst + k * sizeof(int64_t), &heaps[k].idx,   sizeof(int64_t));
        }
    }
    PyTuple_SET_ITEM(tup, 0, s_obj);
    PyTuple_SET_ITEM(tup, 1, i_obj);

    free(heaps);
    if (has_dead) PyBuffer_Release(&dead_buf);
    PyBuffer_Release(&vec_buf);
    PyBuffer_Release(&mat_buf);
    return tup;

err_release:
    if (has_dead) PyBuffer_Release(&dead_buf);
    PyBuffer_Release(&vec_buf);
    PyBuffer_Release(&mat_buf);
    return NULL;
}

/* (9) Threading & backend introspection */
static PyObject *py_get_num_threads(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    (void)self;
    sr_pool_ensure_init();
    return PyLong_FromLong((long)sr_atomic_load_i32_acq(&g_target_threads));
}

static PyObject *py_set_num_threads(PyObject *self, PyObject *args) {
    (void)self;
    int n = 0;
    if (!PyArg_ParseTuple(args, "i:set_num_threads", &n)) {
        return NULL;
    }
    if (n < 1 || n > SR_MAX_THREADS) {
        PyErr_Format(PyExc_ValueError, "num_threads must be in [1, %d], got %d", SR_MAX_THREADS, n);
        return NULL;
    }
    sr_pool_ensure_init();
    sr_atomic_store_i32_sc(&g_target_threads, n);
    return PyLong_FromLong((long)n);
}

static PyObject *py_simd_backend(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    (void)self;
    int isa = sr_detect_isa();
    switch (isa) {
        case SR_ISA_AVX512:
            return PyUnicode_FromString("avx512");
        case SR_ISA_AVX2:
            return PyUnicode_FromString("avx2");
        case SR_ISA_NEON:
            return PyUnicode_FromString("neon");
        default:
            return PyUnicode_FromString("c_scalar");
    }
}

#include "_fast_cpu_lexical.h"
#include "_fast_cpu_build.h"

static PyMethodDef fast_cpu_methods[] = {
    {"hamming_scan_topk", py_hamming_scan_topk, METH_VARARGS,
     "Multi-threaded SIMD Hamming scan with inline max-heap top-k."},
    {"hamming_scan_slices_topk", py_hamming_scan_slices_topk, METH_VARARGS,
     "Multi-threaded row-balanced SIMD Hamming scan over IVF slices + delta rows."},
    {"rabitq4_score_candidates", py_rabitq4_score_candidates, METH_VARARGS,
     "Multi-threaded prefetched SIMD 4-bit asymmetric RaBitQ candidate scorer."},
    {"rabitq1_score_candidates", py_rabitq1_score_candidates, METH_VARARGS,
     "Multi-threaded L1 nibble-LUT 1-bit asymmetric RaBitQ candidate scorer."},
    {"lexbloom_bitsliced_scan", py_lexbloom_bitsliced_scan, METH_VARARGS,
     "Zero-mmap L1-chunked multi-threaded bit-sliced uint64 LexBloom scan."},
    {"lexbloom_score_candidates_split", py_lexbloom_score_candidates_split, METH_VARARGS,
     "GIL-free exact C split word/code candidate scorer over bit-sliced LexBloom."},
    {"matvec_f32", py_matvec_f32, METH_VARARGS,
     "Multi-threaded SIMD FMA float32 matrix-vector product."},
    {"matvec_topk_f32", py_matvec_topk_f32, METH_VARARGS,
     "Multi-threaded SIMD FMA float32 dot-product with inline top-k min-heap."},
    {"exrabitq4_quantize_batch", py_exrabitq4_quantize_batch, METH_VARARGS,
     "Multi-threaded optimal-t* 1b+3b Extended RaBitQ residual quantizer."},
    {"fastscan_pack_blocks", py_fastscan_pack_blocks, METH_VARARGS,
     "Pack 1-bit sign rows into 32-vector interleaved nibble FastScan blocks."},
    {"fastscan_ivf_residual_topk", py_fastscan_ivf_residual_topk, METH_VARARGS,
     "Multi-threaded SIMD 4-bit-query x 1-bit-DB FastScan IVF residual top-k."},
    {"exrabitq_score_candidates", py_exrabitq_score_candidates, METH_VARARGS,
     "Multi-threaded SIMD orthogonal residual 1b or 1b+3b ExRaBitQ candidate scorer."},
    {"kbm25_bmw_search", py_kbm25_bmw_search, METH_VARARGS,
     "Exact 128-doc Block-Max WAND BM25 search over keyed BLAKE2b-64 postings."},
    {"kbm25_score_candidates", py_kbm25_score_candidates, METH_VARARGS,
     "Exact O(1)-block-skip KeyedBM25 candidate scorer."},
    {"dual_plane_search_cpu", py_dual_plane_search_cpu, METH_VARARGS,
     "Fused single-wakeup multi-threaded C99 dual-plane FastScan + ExRaBitQ + KeyedBM25 engine."},
    {"kbm25_build_batch", py_kbm25_build_batch, METH_VARARGS,
     "Multi-threaded C99 KeyedBM25 tokenizer, BLAKE2b-64 hasher, radix sorter, and 128-doc BMW encoder."},
    {"kbm25_tokenize_batch", py_kbm25_tokenize_batch, METH_VARARGS,
     "Multi-threaded C99 KeyedBM25 incremental batch tokenizer and BLAKE2b-64 hasher."},
    {"kbm25_compact_merge", py_kbm25_compact_merge, METH_VARARGS,
     "Multi-threaded C99 streaming 2-way BMW posting compaction merge."},
    {"lexbloom_encode_batch", py_lexbloom_encode_batch, METH_VARARGS,
     "Multi-threaded C99 LexBloom tokenizer and keyed BLAKE2b-128 bit-filter encoder."},
    {"normalize_rows_f32", py_normalize_rows_f32, METH_VARARGS,
     "Multi-threaded SIMD float32 row L2 normalization, finite check, and optional float64 sum."},
    {"exrabitq_residual_quantize_batch", py_exrabitq_residual_quantize_batch, METH_VARARGS,
     "Multi-threaded fused residual subtraction, sign packing, and 4-way SIMD ExRaBitQ quantizer."},
    {"argmax_rows_f32", py_argmax_rows_f32, METH_VARARGS,
     "Multi-threaded SIMD float32 row argmax with optional inline dead-cluster mask."},
    {"kmeans_argmax_scatter", py_kmeans_argmax_scatter, METH_VARARGS,
     "Multi-threaded SIMD argmax, O(N) counting sort, and deterministic cluster scatter-add."},
    {"fastscan_build_ivf_csr", py_fastscan_build_ivf_csr, METH_VARARGS,
     "O(N) stable counting sort and balanced multi-threaded 32-vector FastScan IVF CSR packer."},
    {"get_num_threads", py_get_num_threads, METH_NOARGS,
     "Return current target worker thread count for native C SIMD kernels."},
    {"set_num_threads", py_set_num_threads, METH_VARARGS,
     "Set target worker thread count (1..32) for native C SIMD kernels."},
    {"simd_backend", py_simd_backend, METH_NOARGS,
     "Return active runtime-dispatched SIMD backend string."},
    {NULL, NULL, 0, NULL}
};

static void sr_module_free(void *m) {
    (void)m;
    sr_pool_shutdown();
}

static struct PyModuleDef fast_cpu_module = {
    PyModuleDef_HEAD_INIT,
    "_fast_cpu",
    "Portable multi-threaded C99 SIMD CPU kernels for simeron-recall.",
    -1,
    fast_cpu_methods,
    NULL,
    NULL,
    NULL,
    sr_module_free
};

static sr_atomic_i32_t g_atexit_registered = 0;

PyMODINIT_FUNC PyInit__fast_cpu(void) {
    sr_pool_ensure_init();
    if (sr_atomic_fetch_add_i32_sc(&g_atexit_registered, 1) == 0) {
        if (Py_AtExit(sr_pool_shutdown) != 0) {
            sr_atomic_store_i32_sc(&g_atexit_registered, 0);
        }
    }
    return PyModule_Create(&fast_cpu_module);
}
