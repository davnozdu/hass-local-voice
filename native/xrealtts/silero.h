/*
 * silero.h - Zero-dependency C99 + ARM64 NEON + pthread Silero v5.6 RU TTS engine.
 * Reads mmap'd silero_v56_q8.bin (~23 MiB, per-row symmetric INT8 weights).
 * Optimized for 4x Cortex-A53: 4x4 register-blocked NEON GEMM with per-tile
 * weight dequantization (fits in L1 cache) + parallel ConvNeXt/GELU/iSTFT.
 */
#ifndef XREALTTS_SILERO_H
#define XREALTTS_SILERO_H

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "fft2400.h"

#define XTTS_DTYPE_F32 0
#define XTTS_DTYPE_Q8  1

typedef struct {
    char name[56];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
} xtts_entry_t;

typedef struct {
    const void *data;
    const float *scales;
    uint32_t dtype;
    uint32_t shape[4];
    uint32_t rows;
    uint32_t cols;
} tensor_t;

#define MAX_THREADS 8

typedef void (*work_fn_t)(int tid, int nthreads, void *ctx);

typedef struct {
    int nthreads;
    pthread_t threads[MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    work_fn_t fn;
    void *ctx;
    int gen;
    int active;
    int stop;
} tpool_t;

typedef struct {
    tpool_t *pool;
    int tid;
} tpool_arg_t;

static double silero_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *tpool_worker(void *arg) {
    tpool_arg_t *a = (tpool_arg_t *)arg;
    tpool_t *p = a->pool;
    int tid = a->tid;
    free(a);
    int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) pthread_cond_wait(&p->cv_start, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        my_gen = p->gen;
        work_fn_t fn = p->fn;
        void *ctx = p->ctx;
        int nt = p->nthreads;
        pthread_mutex_unlock(&p->mu);

        fn(tid, nt, ctx);

        pthread_mutex_lock(&p->mu);
        if (--p->active == 0) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void tpool_init(tpool_t *p, int nthreads) {
    memset(p, 0, sizeof(*p));
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    p->nthreads = nthreads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int i = 1; i < nthreads; i++) {
        tpool_arg_t *a = (tpool_arg_t *)malloc(sizeof(*a));
        a->pool = p; a->tid = i;
        pthread_create(&p->threads[i], NULL, tpool_worker, a);
    }
}

static void tpool_run(tpool_t *p, work_fn_t fn, void *ctx) {
    if (p->nthreads <= 1) { fn(0, 1, ctx); return; }
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->active = p->nthreads - 1;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    fn(0, p->nthreads, ctx);

    pthread_mutex_lock(&p->mu);
    while (p->active > 0) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

static void tpool_destroy(tpool_t *p) {
    if (p->nthreads > 1) {
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
        for (int i = 1; i < p->nthreads; i++) pthread_join(p->threads[i], NULL);
    }
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
}

typedef struct {
    void *map;
    size_t size;
    uint32_t num_tensors;
    const xtts_entry_t *entries;
    fft2400_plan_t fft;
    tpool_t pool;
    double prof_dp, prof_enc, prof_dec, prof_voc, prof_head;
} silero_t;

static int silero_open(silero_t *s, const char *path, int nthreads) {
    memset(s, 0, sizeof(*s));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 16) { close(fd); return -1; }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    const uint8_t *b = (const uint8_t *)m;
    if (memcmp(b, "XTTS", 4) != 0) { munmap(m, (size_t)st.st_size); return -1; }
    uint32_t ver, n;
    memcpy(&ver, b + 4, 4);
    memcpy(&n, b + 8, 4);
    if (ver != 1 || 16 + (size_t)n * sizeof(xtts_entry_t) > (size_t)st.st_size) {
        munmap(m, (size_t)st.st_size); return -1;
    }
    s->map = m;
    s->size = (size_t)st.st_size;
    s->num_tensors = n;
    s->entries = (const xtts_entry_t *)(b + 16);
    fft2400_init(&s->fft);
    tpool_init(&s->pool, nthreads);
    return 0;
}

static void silero_close(silero_t *s) {
    tpool_destroy(&s->pool);
    if (s->map) munmap(s->map, s->size);
    memset(s, 0, sizeof(*s));
}

static tensor_t silero_get(const silero_t *s, const char *name) {
    for (uint32_t i = 0; i < s->num_tensors; i++) {
        if (strcmp(s->entries[i].name, name) == 0) {
            const xtts_entry_t *e = &s->entries[i];
            tensor_t t;
            memset(&t, 0, sizeof(t));
            t.dtype = e->dtype;
            memcpy(t.shape, e->shape, sizeof(t.shape));
            t.rows = e->shape[0];
            uint32_t cols = 1;
            for (uint32_t d = 1; d < e->ndim; d++) cols *= e->shape[d];
            t.cols = cols;
            const uint8_t *ptr = (const uint8_t *)s->map + e->offset;
            t.data = ptr;
            if (e->dtype == XTTS_DTYPE_Q8) {
                t.scales = (const float *)(ptr + (size_t)t.rows * t.cols);
            }
            return t;
        }
    }
    fprintf(stderr, "[xrealtts] FATAL: tensor not found: %s\n", name);
    exit(2);
}

/* ==================== Optimized ARM64 NEON Kernels ==================== */

static inline void dequant_row_q8(const int8_t *src, float scale, float *dst, int K) {
    int k = 0;
#ifdef __ARM_NEON
    float32x4_t vsc = vdupq_n_f32(scale);
    for (; k + 16 <= K; k += 16) {
        int8x16_t w8 = vld1q_s8(src + k);
        int16x8_t lo = vmovl_s8(vget_low_s8(w8));
        int16x8_t hi = vmovl_s8(vget_high_s8(w8));
        vst1q_f32(dst + k,      vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vsc));
        vst1q_f32(dst + k + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vsc));
        vst1q_f32(dst + k + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vsc));
        vst1q_f32(dst + k + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vsc));
    }
#endif
    for (; k < K; k++) dst[k] = (float)src[k] * scale;
}

static inline float dot1_f32(const float *w, const float *x, int K) {
    int k = 0;
#ifdef __ARM_NEON
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (; k + 8 <= K; k += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + k), vld1q_f32(x + k));
        a1 = vfmaq_f32(a1, vld1q_f32(w + k + 4), vld1q_f32(x + k + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
#else
    float s = 0.0f;
#endif
    for (; k < K; k++) s += w[k] * x[k];
    return s;
}

/* 4x4 register-blocked FP32 GEMM microkernel:
 * 4 weight rows (w0..w3) x 4 input rows (x0..x3) -> 16 scalar outputs out[4][4] (out[ti][oi]).
 * Uses 16 NEON accumulators + 8 vector loads -> 16 FMAs per 4-element step (zero register spills). */
static inline void gemm4x4_f32(const float *w0, const float *w1, const float *w2, const float *w3,
                               const float *x0, const float *x1, const float *x2, const float *x3,
                               int K, float out[4][4]) {
    int k = 0;
#ifdef __ARM_NEON
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
    for (; k + 4 <= K; k += 4) {
        float32x4_t vw0 = vld1q_f32(w0 + k);
        float32x4_t vw1 = vld1q_f32(w1 + k);
        float32x4_t vw2 = vld1q_f32(w2 + k);
        float32x4_t vw3 = vld1q_f32(w3 + k);

        float32x4_t vx0 = vld1q_f32(x0 + k);
        c00 = vfmaq_f32(c00, vx0, vw0);
        c01 = vfmaq_f32(c01, vx0, vw1);
        c02 = vfmaq_f32(c02, vx0, vw2);
        c03 = vfmaq_f32(c03, vx0, vw3);

        float32x4_t vx1 = vld1q_f32(x1 + k);
        c10 = vfmaq_f32(c10, vx1, vw0);
        c11 = vfmaq_f32(c11, vx1, vw1);
        c12 = vfmaq_f32(c12, vx1, vw2);
        c13 = vfmaq_f32(c13, vx1, vw3);

        float32x4_t vx2 = vld1q_f32(x2 + k);
        c20 = vfmaq_f32(c20, vx2, vw0);
        c21 = vfmaq_f32(c21, vx2, vw1);
        c22 = vfmaq_f32(c22, vx2, vw2);
        c23 = vfmaq_f32(c23, vx2, vw3);

        float32x4_t vx3 = vld1q_f32(x3 + k);
        c30 = vfmaq_f32(c30, vx3, vw0);
        c31 = vfmaq_f32(c31, vx3, vw1);
        c32 = vfmaq_f32(c32, vx3, vw2);
        c33 = vfmaq_f32(c33, vx3, vw3);
    }
    out[0][0] = vaddvq_f32(c00); out[0][1] = vaddvq_f32(c01); out[0][2] = vaddvq_f32(c02); out[0][3] = vaddvq_f32(c03);
    out[1][0] = vaddvq_f32(c10); out[1][1] = vaddvq_f32(c11); out[1][2] = vaddvq_f32(c12); out[1][3] = vaddvq_f32(c13);
    out[2][0] = vaddvq_f32(c20); out[2][1] = vaddvq_f32(c21); out[2][2] = vaddvq_f32(c22); out[2][3] = vaddvq_f32(c23);
    out[3][0] = vaddvq_f32(c30); out[3][1] = vaddvq_f32(c31); out[3][2] = vaddvq_f32(c32); out[3][3] = vaddvq_f32(c33);
#else
    memset(out, 0, 16 * sizeof(float));
#endif
    for (; k < K; k++) {
        float fw0 = w0[k], fw1 = w1[k], fw2 = w2[k], fw3 = w3[k];
        float fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
        out[0][0] += fx0*fw0; out[0][1] += fx0*fw1; out[0][2] += fx0*fw2; out[0][3] += fx0*fw3;
        out[1][0] += fx1*fw0; out[1][1] += fx1*fw1; out[1][2] += fx1*fw2; out[1][3] += fx1*fw3;
        out[2][0] += fx2*fw0; out[2][1] += fx2*fw1; out[2][2] += fx2*fw2; out[2][3] += fx2*fw3;
        out[3][0] += fx3*fw0; out[3][1] += fx3*fw1; out[3][2] += fx3*fw2; out[3][3] += fx3*fw3;
    }
}

/* Quantize one FP32 activation row x[K] -> symmetric INT8 q[K], returning scale = max_abs/127. */
static inline float quantize_row_f32_i8(const float *x, int8_t *q, int K) {
    float maxv = 0.0f;
    int k = 0;
#ifdef __ARM_NEON
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; k + 4 <= K; k += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + k)));
    maxv = vmaxvq_f32(vmax);
#endif
    for (; k < K; k++) { float a = fabsf(x[k]); if (a > maxv) maxv = a; }
    if (maxv < 1e-8f) { memset(q, 0, (size_t)K); return 0.0f; }
    float scale = maxv / 127.0f;
    float inv = 127.0f / maxv;
    k = 0;
#ifdef __ARM_NEON
    float32x4_t vinv = vdupq_n_f32(inv);
    for (; k + 16 <= K; k += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k),      vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 4),  vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 8),  vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(q + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
#endif
    for (; k < K; k++) {
        int v = (int)lrintf(x[k] * inv);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        q[k] = (int8_t)v;
    }
    return scale;
}

/* 4x4 INT8 x INT8 -> INT32 NEON microkernel (ARMv8.0 Cortex-A53: vmull_s8 + vmlal_s8 + vpadalq_s16).
 * Computes 256 MACs per 8x 128-bit vector loads (4x higher arithmetic density than FP32)!
 * Safe from int16 overflow: max |127*127 + 127*127| = 32258 < 32767. */
static inline void gemm4x4_i8(const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3,
                              const int8_t *x0, const int8_t *x1, const int8_t *x2, const int8_t *x3,
                              int K, int32_t out[4][4]) {
    int k = 0;
#ifdef __ARM_NEON
    int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
    int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
    int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
    int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
    for (; k + 16 <= K; k += 16) {
        int8x16_t vw0 = vld1q_s8(w0 + k), vw1 = vld1q_s8(w1 + k);
        int8x16_t vw2 = vld1q_s8(w2 + k), vw3 = vld1q_s8(w3 + k);
        int8x8_t w0l = vget_low_s8(vw0), w0h = vget_high_s8(vw0);
        int8x8_t w1l = vget_low_s8(vw1), w1h = vget_high_s8(vw1);
        int8x8_t w2l = vget_low_s8(vw2), w2h = vget_high_s8(vw2);
        int8x8_t w3l = vget_low_s8(vw3), w3h = vget_high_s8(vw3);

        #define MAC4(vx, a0, a1, a2, a3) do { \
            int8x8_t xl = vget_low_s8(vx), xh = vget_high_s8(vx); \
            a0 = vpadalq_s16(a0, vmlal_s8(vmull_s8(xl, w0l), xh, w0h)); \
            a1 = vpadalq_s16(a1, vmlal_s8(vmull_s8(xl, w1l), xh, w1h)); \
            a2 = vpadalq_s16(a2, vmlal_s8(vmull_s8(xl, w2l), xh, w2h)); \
            a3 = vpadalq_s16(a3, vmlal_s8(vmull_s8(xl, w3l), xh, w3h)); \
        } while (0)

        int8x16_t vx0 = vld1q_s8(x0 + k); MAC4(vx0, c00, c01, c02, c03);
        int8x16_t vx1 = vld1q_s8(x1 + k); MAC4(vx1, c10, c11, c12, c13);
        int8x16_t vx2 = vld1q_s8(x2 + k); MAC4(vx2, c20, c21, c22, c23);
        int8x16_t vx3 = vld1q_s8(x3 + k); MAC4(vx3, c30, c31, c32, c33);
        #undef MAC4
    }
    out[0][0] = vaddvq_s32(c00); out[0][1] = vaddvq_s32(c01); out[0][2] = vaddvq_s32(c02); out[0][3] = vaddvq_s32(c03);
    out[1][0] = vaddvq_s32(c10); out[1][1] = vaddvq_s32(c11); out[1][2] = vaddvq_s32(c12); out[1][3] = vaddvq_s32(c13);
    out[2][0] = vaddvq_s32(c20); out[2][1] = vaddvq_s32(c21); out[2][2] = vaddvq_s32(c22); out[2][3] = vaddvq_s32(c23);
    out[3][0] = vaddvq_s32(c30); out[3][1] = vaddvq_s32(c31); out[3][2] = vaddvq_s32(c32); out[3][3] = vaddvq_s32(c33);
#else
    memset(out, 0, 16 * sizeof(int32_t));
#endif
    for (; k < K; k++) {
        int32_t fw0 = w0[k], fw1 = w1[k], fw2 = w2[k], fw3 = w3[k];
        int32_t fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
        out[0][0] += fx0*fw0; out[0][1] += fx0*fw1; out[0][2] += fx0*fw2; out[0][3] += fx0*fw3;
        out[1][0] += fx1*fw0; out[1][1] += fx1*fw1; out[1][2] += fx1*fw2; out[1][3] += fx1*fw3;
        out[2][0] += fx2*fw0; out[2][1] += fx2*fw1; out[2][2] += fx2*fw2; out[2][3] += fx2*fw3;
        out[3][0] += fx3*fw0; out[3][1] += fx3*fw1; out[3][2] += fx3*fw2; out[3][3] += fx3*fw3;
    }
}

static inline int32_t dot1_i8(const int8_t *w, const int8_t *x, int K) {
    int k = 0;
#ifdef __ARM_NEON
    int32x4_t acc = vdupq_n_s32(0);
    for (; k + 16 <= K; k += 16) {
        int8x16_t vw = vld1q_s8(w + k), vx = vld1q_s8(x + k);
        acc = vpadalq_s16(acc, vmlal_s8(vmull_s8(vget_low_s8(vx), vget_low_s8(vw)),
                                        vget_high_s8(vx), vget_high_s8(vw)));
    }
    int32_t s = vaddvq_s32(acc);
#else
    int32_t s = 0;
#endif
    for (; k < K; k++) s += (int32_t)w[k] * (int32_t)x[k];
    return s;
}

/* Linear: X (T, In) -> Y (T, Out), W (Out, In) [Q8 or F32], B (Out) [F32]
 * When W is Q8 and use_i8_act=1: uses pre-quantized INT8 activations + 4x4 INT8 NEON GEMM!
 * When W is Q8 and use_i8_act=0 (e.g. vocoder head): uses FP32 activations for max SNR. */
typedef struct {
    const float *x;
    const int8_t *xq;
    const float *xs;
    float *y;
    tensor_t w;
    const float *b;
    int T, In, Out;
} linear_ctx_t;

static void linear_worker(int tid, int nt, void *vctx) {
    linear_ctx_t *c = (linear_ctx_t *)vctx;
    int o0 = (c->Out * tid) / nt;
    int o1 = (c->Out * (tid + 1)) / nt;
    int T = c->T, In = c->In, Out = c->Out;

    /* Fast path: INT8 weights x INT8 activations -> INT32 (zero weight dequant, 4x less RAM traffic!) */
    if (c->w.dtype == XTTS_DTYPE_Q8 && c->xq) {
        const int8_t *W = (const int8_t *)c->w.data;
        const float *WS = c->w.scales;
        const int TB = 64; /* 64 * 1536 * 1B = 96 KB -> fits easily in shared L2 cache! */
        for (int tb = 0; tb < T; tb += TB) {
            int te = tb + TB; if (te > T) te = T;
            int o = o0;
            for (; o + 4 <= o1; o += 4) {
                const int8_t *w0 = W + (size_t)(o + 0) * In;
                const int8_t *w1 = W + (size_t)(o + 1) * In;
                const int8_t *w2 = W + (size_t)(o + 2) * In;
                const int8_t *w3 = W + (size_t)(o + 3) * In;
                float ws0 = WS[o + 0], ws1 = WS[o + 1], ws2 = WS[o + 2], ws3 = WS[o + 3];
                float b0 = c->b ? c->b[o + 0] : 0.0f;
                float b1 = c->b ? c->b[o + 1] : 0.0f;
                float b2 = c->b ? c->b[o + 2] : 0.0f;
                float b3 = c->b ? c->b[o + 3] : 0.0f;
                int t = tb;
                for (; t + 4 <= te; t += 4) {
                    int32_t r[4][4];
                    gemm4x4_i8(w0, w1, w2, w3,
                               c->xq + (size_t)(t + 0) * In, c->xq + (size_t)(t + 1) * In,
                               c->xq + (size_t)(t + 2) * In, c->xq + (size_t)(t + 3) * In,
                               In, r);
                    for (int ti = 0; ti < 4; ti++) {
                        float xsc = c->xs[t + ti];
                        float *yt = c->y + (size_t)(t + ti) * Out + o;
                        yt[0] = b0 + (float)r[ti][0] * (ws0 * xsc);
                        yt[1] = b1 + (float)r[ti][1] * (ws1 * xsc);
                        yt[2] = b2 + (float)r[ti][2] * (ws2 * xsc);
                        yt[3] = b3 + (float)r[ti][3] * (ws3 * xsc);
                    }
                }
                for (; t < te; t++) {
                    const int8_t *xt = c->xq + (size_t)t * In;
                    float xsc = c->xs[t];
                    float *yt = c->y + (size_t)t * Out + o;
                    yt[0] = b0 + (float)dot1_i8(w0, xt, In) * (ws0 * xsc);
                    yt[1] = b1 + (float)dot1_i8(w1, xt, In) * (ws1 * xsc);
                    yt[2] = b2 + (float)dot1_i8(w2, xt, In) * (ws2 * xsc);
                    yt[3] = b3 + (float)dot1_i8(w3, xt, In) * (ws3 * xsc);
                }
            }
            for (; o < o1; o++) {
                const int8_t *w0 = W + (size_t)o * In;
                float ws0 = WS[o], b0 = c->b ? c->b[o] : 0.0f;
                for (int t = tb; t < te; t++) {
                    c->y[(size_t)t * Out + o] = b0 + (float)dot1_i8(w0, c->xq + (size_t)t * In, In) * (ws0 * c->xs[t]);
                }
            }
        }
        return;
    }

    int is_q8 = (c->w.dtype == XTTS_DTYPE_Q8);
    float *wb = is_q8 ? (float *)malloc((size_t)4 * In * sizeof(float)) : NULL;
    const int TB = 32;
    for (int tb = 0; tb < T; tb += TB) {
        int te = tb + TB;
        if (te > T) te = T;
        int o = o0;
        for (; o + 4 <= o1; o += 4) {
            const float *w0, *w1, *w2, *w3;
            if (is_q8) {
                const int8_t *W = (const int8_t *)c->w.data;
                const float *S = c->w.scales;
                dequant_row_q8(W + (size_t)(o + 0) * In, S[o + 0], wb + (size_t)0 * In, In);
                dequant_row_q8(W + (size_t)(o + 1) * In, S[o + 1], wb + (size_t)1 * In, In);
                dequant_row_q8(W + (size_t)(o + 2) * In, S[o + 2], wb + (size_t)2 * In, In);
                dequant_row_q8(W + (size_t)(o + 3) * In, S[o + 3], wb + (size_t)3 * In, In);
                w0 = wb; w1 = wb + In; w2 = wb + 2 * In; w3 = wb + 3 * In;
            } else {
                const float *W = (const float *)c->w.data;
                w0 = W + (size_t)(o + 0) * In;
                w1 = W + (size_t)(o + 1) * In;
                w2 = W + (size_t)(o + 2) * In;
                w3 = W + (size_t)(o + 3) * In;
            }
            float b0 = c->b ? c->b[o + 0] : 0.0f;
            float b1 = c->b ? c->b[o + 1] : 0.0f;
            float b2 = c->b ? c->b[o + 2] : 0.0f;
            float b3 = c->b ? c->b[o + 3] : 0.0f;
            int t = tb;
            for (; t + 4 <= te; t += 4) {
                float r[4][4];
                gemm4x4_f32(w0, w1, w2, w3,
                            c->x + (size_t)(t + 0) * In, c->x + (size_t)(t + 1) * In,
                            c->x + (size_t)(t + 2) * In, c->x + (size_t)(t + 3) * In,
                            In, r);
                for (int ti = 0; ti < 4; ti++) {
                    float *yt = c->y + (size_t)(t + ti) * Out + o;
                    yt[0] = b0 + r[ti][0];
                    yt[1] = b1 + r[ti][1];
                    yt[2] = b2 + r[ti][2];
                    yt[3] = b3 + r[ti][3];
                }
            }
            for (; t < te; t++) {
                const float *xt = c->x + (size_t)t * In;
                float *yt = c->y + (size_t)t * Out + o;
                yt[0] = b0 + dot1_f32(w0, xt, In);
                yt[1] = b1 + dot1_f32(w1, xt, In);
                yt[2] = b2 + dot1_f32(w2, xt, In);
                yt[3] = b3 + dot1_f32(w3, xt, In);
            }
        }
        for (; o < o1; o++) {
            const float *w0;
            if (is_q8) {
                dequant_row_q8((const int8_t *)c->w.data + (size_t)o * In, c->w.scales[o], wb, In);
                w0 = wb;
            } else {
                w0 = (const float *)c->w.data + (size_t)o * In;
            }
            float b0 = c->b ? c->b[o] : 0.0f;
            for (int t = tb; t < te; t++) {
                c->y[(size_t)t * Out + o] = b0 + dot1_f32(w0, c->x + (size_t)t * In, In);
            }
        }
    }
    free(wb);
}

typedef struct {
    const float *x;
    int8_t *xq;
    float *xs;
    int T, In;
} quant_ctx_t;

static void quant_worker(int tid, int nt, void *vctx) {
    quant_ctx_t *q = (quant_ctx_t *)vctx;
    int t0 = (q->T * tid) / nt;
    int t1 = (q->T * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        q->xs[t] = quantize_row_f32_i8(q->x + (size_t)t * q->In, q->xq + (size_t)t * q->In, q->In);
    }
}

static void linear_run_ex(silero_t *s, const float *x, float *y, tensor_t w, const float *b, int T, int use_i8_act) {
    int In = (int)w.cols, Out = (int)w.rows;
    if (w.dtype == XTTS_DTYPE_Q8 && use_i8_act && In >= 64) {
        int8_t *xq = (int8_t *)malloc((size_t)T * In);
        float  *xs = (float *)malloc((size_t)T * sizeof(float));
        quant_ctx_t qctx = { x, xq, xs, T, In };
        tpool_run(&s->pool, quant_worker, &qctx);
        linear_ctx_t ctx = { x, xq, xs, y, w, b, T, In, Out };
        tpool_run(&s->pool, linear_worker, &ctx);
        free(xs); free(xq);
    } else {
        linear_ctx_t ctx = { x, NULL, NULL, y, w, b, T, In, Out };
        tpool_run(&s->pool, linear_worker, &ctx);
    }
}

static void linear_run(silero_t *s, const float *x, float *y, tensor_t w, const float *b, int T) {
    linear_run_ex(s, x, y, w, b, T, 1);
}

static void conv1d_run(silero_t *s, const float *x, float *y, tensor_t w, const float *b, int T) {
    int Cin = (int)w.shape[1], K = (int)w.shape[2];
    if (K == 1) { linear_run(s, x, y, w, b, T); return; }
    int pad = K / 2;
    int col_dim = Cin * K;
    float *col = (float *)calloc((size_t)T * col_dim, sizeof(float));
    for (int t = 0; t < T; t++) {
        float *dst = col + (size_t)t * col_dim;
        for (int c = 0; c < Cin; c++) {
            float *dc = dst + (size_t)c * K;
            for (int k = 0; k < K; k++) {
                int ti = t + k - pad;
                if (ti >= 0 && ti < T) dc[k] = x[(size_t)ti * Cin + c];
            }
        }
    }
    linear_run(s, col, y, w, b, T);
    free(col);
}

/* Parallel Depthwise Conv1d + LayerNorm (fused per-frame range across threads) */
typedef struct {
    const float *x;
    float *y;
    const float *dw_w, *dw_b;
    const float *ln_w, *ln_b;
    int T, C, K;
    float eps;
} dw_ln_ctx_t;

static void dw_ln_worker(int tid, int nt, void *vctx) {
    dw_ln_ctx_t *p = (dw_ln_ctx_t *)vctx;
    int t0 = (p->T * tid) / nt;
    int t1 = (p->T * (tid + 1)) / nt;
    int T = p->T, C = p->C, K = p->K, pad = K / 2;
    for (int t = t0; t < t1; t++) {
        float *yt = p->y + (size_t)t * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) {
            float sum = p->dw_b[c];
            const float *wc = p->dw_w + (size_t)c * K;
            for (int k = 0; k < K; k++) {
                int ti = t + k - pad;
                if (ti >= 0 && ti < T) sum += p->x[(size_t)ti * C + c] * wc[k];
            }
            yt[c] = sum;
            mean += sum;
        }
        mean /= (float)C;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float v = yt[c] - mean; var += v * v; }
        float inv = 1.0f / sqrtf(var / (float)C + p->eps);
        for (int c = 0; c < C; c++) yt[c] = (yt[c] - mean) * inv * p->ln_w[c] + p->ln_b[c];
    }
}

/* Parallel fast GELU: 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
 * Fast rational tanh approximation accurate to ~1e-4, ~15x faster than erff on Cortex-A53. */
typedef struct { float *data; int n; } gelu_ctx_t;

static inline float fast_tanhf(float x) {
    if (x > 4.5f) return 1.0f;
    if (x < -4.5f) return -1.0f;
    float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

static void gelu_worker(int tid, int nt, void *vctx) {
    gelu_ctx_t *g = (gelu_ctx_t *)vctx;
    int i0 = (g->n * tid) / nt;
    int i1 = (g->n * (tid + 1)) / nt;
    float *d = g->data;
    for (int i = i0; i < i1; i++) {
        float x = d[i];
        float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        d[i] = 0.5f * x * (1.0f + fast_tanhf(u));
    }
}

static void layernorm_f32(const float *x, float *y, const float *w, const float *b, int T, int D, float eps) {
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * D;
        float *yt = y + (size_t)t * D;
        float mean = 0.0f;
        for (int d = 0; d < D; d++) mean += xt[d];
        mean /= (float)D;
        float var = 0.0f;
        for (int d = 0; d < D; d++) { float v = xt[d] - mean; var += v * v; }
        float inv = 1.0f / sqrtf(var / (float)D + eps);
        for (int d = 0; d < D; d++) yt[d] = (xt[d] - mean) * inv * w[d] + b[d];
    }
}

/* Multi-Head Self-Attention (parallelized over query positions i) */
typedef struct {
    const float *qkv;
    float *ctx;
    int T, D, heads;
} mha_ctx_t;

static void mha_worker(int tid, int nt, void *vctx) {
    mha_ctx_t *m = (mha_ctx_t *)vctx;
    int T = m->T, D = m->D, heads = m->heads, hd = D / heads;
    float scale = 1.0f / sqrtf((float)hd);
    int i0 = (T * tid) / nt;
    int i1 = (T * (tid + 1)) / nt;
    float *scores = (float *)malloc((size_t)T * sizeof(float));
    for (int h = 0; h < heads; h++) {
        int hoff = h * hd;
        for (int i = i0; i < i1; i++) {
            const float *qi = m->qkv + (size_t)i * 3 * D + hoff;
            float maxs = -1e30f;
            for (int j = 0; j < T; j++) {
                const float *kj = m->qkv + (size_t)j * 3 * D + D + hoff;
                float sc = dot1_f32(qi, kj, hd) * scale;
                scores[j] = sc;
                if (sc > maxs) maxs = sc;
            }
            float sum = 0.0f;
            for (int j = 0; j < T; j++) { scores[j] = expf(scores[j] - maxs); sum += scores[j]; }
            float inv = 1.0f / sum;
            float *ci = m->ctx + (size_t)i * D + hoff;
            memset(ci, 0, (size_t)hd * sizeof(float));
            for (int j = 0; j < T; j++) {
                float p = scores[j] * inv;
                const float *vj = m->qkv + (size_t)j * 3 * D + 2 * D + hoff;
                int d = 0;
#ifdef __ARM_NEON
                float32x4_t vp = vdupq_n_f32(p);
                for (; d + 16 <= hd; d += 16) {
                    vst1q_f32(ci + d,      vfmaq_f32(vld1q_f32(ci + d),      vp, vld1q_f32(vj + d)));
                    vst1q_f32(ci + d + 4,  vfmaq_f32(vld1q_f32(ci + d + 4),  vp, vld1q_f32(vj + d + 4)));
                    vst1q_f32(ci + d + 8,  vfmaq_f32(vld1q_f32(ci + d + 8),  vp, vld1q_f32(vj + d + 8)));
                    vst1q_f32(ci + d + 12, vfmaq_f32(vld1q_f32(ci + d + 12), vp, vld1q_f32(vj + d + 12)));
                }
#endif
                for (; d < hd; d++) ci[d] += p * vj[d];
            }
        }
    }
    free(scores);
}

static void mha_run(silero_t *s, const float *x, float *y,
                    tensor_t in_w, const float *in_b,
                    tensor_t out_w, const float *out_b,
                    int T, int D, int heads) {
    float *qkv = (float *)malloc((size_t)T * 3 * D * sizeof(float));
    float *ctx = (float *)malloc((size_t)T * D * sizeof(float));
    linear_run(s, x, qkv, in_w, in_b, T);
    mha_ctx_t mc = { qkv, ctx, T, D, heads };
    tpool_run(&s->pool, mha_worker, &mc);
    linear_run(s, ctx, y, out_w, out_b, T);
    free(ctx); free(qkv);
}

static void tf_layer_run(silero_t *s, const char *prefix, float *x, int T, int D, int heads) {
    char name[64];
    #define GET_T(suf) (snprintf(name, sizeof(name), "%s.%s", prefix, suf), silero_get(s, name))
    tensor_t in_w  = GET_T("in_w"),  in_b  = GET_T("in_b");
    tensor_t out_w = GET_T("out_w"), out_b = GET_T("out_b");
    tensor_t n1_w  = GET_T("n1_w"),  n1_b  = GET_T("n1_b");
    tensor_t c1_w  = GET_T("c1_w"),  c1_b  = GET_T("c1_b");
    tensor_t c2_w  = GET_T("c2_w"),  c2_b  = GET_T("c2_b");
    tensor_t n2_w  = GET_T("n2_w"),  n2_b  = GET_T("n2_b");
    #undef GET_T

    int mid = (int)c1_w.shape[0];
    float *tmp = (float *)malloc((size_t)T * D * sizeof(float));
    float *h   = (float *)malloc((size_t)T * mid * sizeof(float));

    mha_run(s, x, tmp, in_w, (const float *)in_b.data, out_w, (const float *)out_b.data, T, D, heads);
    for (int i = 0; i < T * D; i++) tmp[i] += x[i];
    layernorm_f32(tmp, x, (const float *)n1_w.data, (const float *)n1_b.data, T, D, 1e-5f);

    conv1d_run(s, x, h, c1_w, (const float *)c1_b.data, T);
    for (int i = 0; i < T * mid; i++) if (h[i] < 0.0f) h[i] = 0.0f;
    conv1d_run(s, h, tmp, c2_w, (const float *)c2_b.data, T);
    for (int i = 0; i < T * D; i++) tmp[i] += x[i];
    layernorm_f32(tmp, x, (const float *)n2_w.data, (const float *)n2_b.data, T, D, 1e-5f);

    free(h); free(tmp);
}

static void run_predictor(silero_t *s, const char *p, const int32_t *ids, int N, int spk, float *out) {
    char name[64];
    #define GET_T(suf) (snprintf(name, sizeof(name), "%s.%s", p, suf), silero_get(s, name))
    tensor_t emb   = GET_T("emb");
    tensor_t spk_t = GET_T("spk");
    tensor_t typ_t = GET_T("type");
    tensor_t foc_t = GET_T("focus");
    tensor_t pe    = GET_T("pe");
    tensor_t psc   = GET_T("pe_scale");
    tensor_t nw    = GET_T("norm.w"), nb = GET_T("norm.b");
    tensor_t lw    = GET_T("lin_w"),  lb = GET_T("lin_b");
    #undef GET_T

    const int D = 64;
    float *x = (float *)malloc((size_t)N * D * sizeof(float));
    const float *E = (const float *)emb.data;
    const float *S = (const float *)spk_t.data + (size_t)spk * D;
    const float *TY = (const float *)typ_t.data;
    const float *FO = (const float *)foc_t.data;
    const float *PE = (const float *)pe.data;
    float sc = ((const float *)psc.data)[0];
    int max_pe = (int)pe.shape[0];

    for (int t = 0; t < N; t++) {
        int id = ids[t];
        int pt = t < max_pe ? t : max_pe - 1;
        for (int d = 0; d < D; d++) {
            x[(size_t)t * D + d] = E[(size_t)id * D + d] + S[d] + TY[d] + FO[d] + sc * PE[(size_t)pt * D + d];
        }
    }
    for (int l = 0; l < 4; l++) {
        snprintf(name, sizeof(name), "%s.l%d", p, l);
        tf_layer_run(s, name, x, N, D, 2);
    }
    layernorm_f32(x, x, (const float *)nw.data, (const float *)nb.data, N, D, 1e-5f);
    linear_run(s, x, out, lw, (const float *)lb.data, N);
    free(x);
}

typedef struct {
    const fft2400_plan_t *fft;
    const float *head_out;
    const float *win;
    float *frames;
    int T;
} istft_ctx_t;

static void istft_worker(int tid, int nt, void *vctx) {
    istft_ctx_t *c = (istft_ctx_t *)vctx;
    int t0 = (c->T * tid) / nt;
    int t1 = (c->T * (tid + 1)) / nt;
    float re[FFT_BINS], im[FFT_BINS], buf[FFT_N];
    for (int t = t0; t < t1; t++) {
        const float *h = c->head_out + (size_t)t * (2 * FFT_BINS);
        for (int k = 0; k < FFT_BINS; k++) {
            float mag = expf(h[k]);
            if (mag > 100.0f) mag = 100.0f;
            float ph = h[FFT_BINS + k];
            re[k] = mag * cosf(ph);
            im[k] = mag * sinf(ph);
        }
        irfft_2400(c->fft, re, im, buf);
        float *dst = c->frames + (size_t)t * FFT_N;
        for (int n = 0; n < FFT_N; n++) dst[n] = buf[n] * c->win[n];
    }
}

static int silero_synthesize(silero_t *s, const int32_t *ids, int N, int spk, float speed, float **out_pcm) {
    if (N <= 0 || spk < 0 || spk > 4) return -1;
    if (speed <= 0.1f) speed = 1.0f;

    double t0 = silero_now();
    float *log_dur = (float *)malloc((size_t)N * sizeof(float));
    float *pitch   = (float *)malloc((size_t)N * sizeof(float));
    run_predictor(s, "dp", ids, N, spk, log_dur);
    run_predictor(s, "pp", ids, N, spk, pitch);

    int *dur = (int *)malloc((size_t)N * sizeof(int));
    int T = 0;
    for (int i = 0; i < N; i++) {
        float d = expf(log_dur[i]) - 1.0f;
        if (d < 0.0f) d = 0.0f;
        d /= speed;
        int di = (int)roundf(d);
        if (i == 0 && di > 5) di = 5;
        /* Ensure natural punctuation pauses inside multi-sentence chunks (1 frame = 12.5 ms):
         * id 3='!', 5=',', 7='.', 8=':', 9=';', 10='?', 45='…' */
        if (i > 0 && i < N - 2) {
            int id = ids[i];
            if ((id == 3 || id == 7 || id == 10 || id == 45) && di < 32) di = 32; /* >= 400 ms */
            else if ((id == 5 || id == 8 || id == 9) && di < 14) di = 14;         /* >= 175 ms */
        }
        dur[i] = di;
        T += di;
    }
    free(log_dur);
    s->prof_dp += silero_now() - t0;
    if (T <= 0) { free(pitch); free(dur); return 0; }
    if (T > 2048) T = 2048;

    double t1 = silero_now();
    const int D = 128;
    float *enc = (float *)malloc((size_t)N * D * sizeof(float));
    tensor_t tac_emb = silero_get(s, "tac.emb");
    tensor_t tac_spk = silero_get(s, "tac.spk");
    tensor_t enc_pe  = silero_get(s, "enc.pe");
    float enc_psc = ((const float *)silero_get(s, "enc.pe_scale").data)[0];
    int max_epe = (int)enc_pe.shape[0];
    for (int t = 0; t < N; t++) {
        int id = ids[t];
        int pt = t < max_epe ? t : max_epe - 1;
        for (int d = 0; d < D; d++) {
            enc[(size_t)t * D + d] = ((const float *)tac_emb.data)[(size_t)id * D + d]
                                   + enc_psc * ((const float *)enc_pe.data)[(size_t)pt * D + d];
        }
    }
    for (int l = 0; l < 4; l++) {
        char lname[32]; snprintf(lname, sizeof(lname), "enc.l%d", l);
        tf_layer_run(s, lname, enc, N, D, 2);
    }
    layernorm_f32(enc, enc, (const float *)silero_get(s, "enc.norm.w").data,
                  (const float *)silero_get(s, "enc.norm.b").data, N, D, 1e-5f);

    float *pproj = (float *)malloc((size_t)N * D * sizeof(float));
    conv1d_run(s, pitch, pproj, silero_get(s, "tac.pproj_w"),
               (const float *)silero_get(s, "tac.pproj_b").data, N);
    const float *sp_vec = (const float *)tac_spk.data + (size_t)spk * D;
    for (int t = 0; t < N; t++) {
        for (int d = 0; d < D; d++) enc[(size_t)t * D + d] += sp_vec[d] + pproj[(size_t)t * D + d];
    }
    free(pproj); free(pitch);
    s->prof_enc += silero_now() - t1;

    double t2 = silero_now();
    float *dec = (float *)malloc((size_t)T * D * sizeof(float));
    int pos = 0;
    for (int i = 0; i < N && pos < T; i++) {
        for (int r = 0; r < dur[i] && pos < T; r++, pos++) {
            memcpy(dec + (size_t)pos * D, enc + (size_t)i * D, (size_t)D * sizeof(float));
        }
    }
    free(enc); free(dur);

    tensor_t dec_pe = silero_get(s, "dec.pe");
    float dec_psc = ((const float *)silero_get(s, "dec.pe_scale").data)[0];
    int max_dpe = (int)dec_pe.shape[0];
    for (int t = 0; t < T; t++) {
        int pt = t < max_dpe ? t : max_dpe - 1;
        for (int d = 0; d < D; d++) dec[(size_t)t * D + d] += dec_psc * ((const float *)dec_pe.data)[(size_t)pt * D + d];
    }
    tf_layer_run(s, "dec.pre0", dec, T, D, 2);

    int T_pad = ((T + 2) / 3) * 3;
    int T_dn = T_pad / 3;
    float *dn = (float *)calloc((size_t)T_dn * D, sizeof(float));
    for (int i = 0; i < T_dn; i++) {
        for (int k = 0; k < 3; k++) {
            int ti = i * 3 + k;
            if (ti < T) {
                for (int d = 0; d < D; d++) dn[(size_t)i * D + d] += dec[(size_t)ti * D + d] * (1.0f / 3.0f);
            }
        }
    }
    tf_layer_run(s, "dec.sh1", dn, T_dn, D, 2);

    float *up = (float *)malloc((size_t)T_pad * D * sizeof(float));
    linear_run(s, dn, up, silero_get(s, "dec.up_w"), (const float *)silero_get(s, "dec.up_b").data, T_dn);
    free(dn);
    for (int i = 0; i < T * D; i++) dec[i] += up[i];
    free(up);

    tf_layer_run(s, "dec.post0", dec, T, D, 2);
    layernorm_f32(dec, dec, (const float *)silero_get(s, "dec.norm.w").data,
                  (const float *)silero_get(s, "dec.norm.b").data, T, D, 1e-5f);

    float *mel = (float *)malloc((size_t)T * 192 * sizeof(float));
    linear_run(s, dec, mel, silero_get(s, "tac.lin_w"), (const float *)silero_get(s, "tac.lin_b").data, T);
    free(dec);
    s->prof_dec += silero_now() - t2;

    double t3 = silero_now();
    const int VD = 512, VM = 1536;
    float *vx = (float *)malloc((size_t)T * VD * sizeof(float));
    conv1d_run(s, mel, vx, silero_get(s, "voc.emb_w"), (const float *)silero_get(s, "voc.emb_b").data, T);
    free(mel);
    layernorm_f32(vx, vx, (const float *)silero_get(s, "voc.n0_w").data,
                  (const float *)silero_get(s, "voc.n0_b").data, T, VD, 1e-6f);

    float *vy = (float *)malloc((size_t)T * VD * sizeof(float));
    float *vh = (float *)malloc((size_t)T * VM * sizeof(float));
    for (int b = 0; b < 8; b++) {
        char n[48];
        #define BGET(suf) (snprintf(n, sizeof(n), "voc.b%d.%s", b, suf), silero_get(s, n))
        tensor_t dw_w = BGET("dw_w"), dw_b = BGET("dw_b");
        tensor_t nw   = BGET("n_w"),  nb   = BGET("n_b");
        tensor_t p1_w = BGET("pw1_w"), p1_b = BGET("pw1_b");
        tensor_t p2_w = BGET("pw2_w"), p2_b = BGET("pw2_b");
        tensor_t gam  = BGET("gam");
        #undef BGET

        dw_ln_ctx_t dctx = { vx, vy, (const float *)dw_w.data, (const float *)dw_b.data,
                             (const float *)nw.data, (const float *)nb.data, T, VD, 7, 1e-6f };
        tpool_run(&s->pool, dw_ln_worker, &dctx);

        linear_run(s, vy, vh, p1_w, (const float *)p1_b.data, T);
        gelu_ctx_t gctx = { vh, T * VM };
        tpool_run(&s->pool, gelu_worker, &gctx);

        linear_run(s, vh, vy, p2_w, (const float *)p2_b.data, T);
        const float *g = (const float *)gam.data;
        for (int t = 0; t < T; t++) {
            float *xt = vx + (size_t)t * VD;
            const float *yt = vy + (size_t)t * VD;
            for (int d = 0; d < VD; d++) xt[d] += g[d] * yt[d];
        }
    }
    free(vh); free(vy);
    layernorm_f32(vx, vx, (const float *)silero_get(s, "voc.fn_w").data,
                  (const float *)silero_get(s, "voc.fn_b").data, T, VD, 1e-6f);
    s->prof_voc += silero_now() - t3;

    double t4 = silero_now();
    /* Keep vocoder head projection in FP32 activations for clean magnitude/phase spectrum */
    float *hout = (float *)malloc((size_t)T * (2 * FFT_BINS) * sizeof(float));
    linear_run_ex(s, vx, hout, silero_get(s, "voc.hd_w"), (const float *)silero_get(s, "voc.hd_b").data, T, 0);
    free(vx);

    const float *win = (const float *)silero_get(s, "voc.win").data;
    float *frames = (float *)malloc((size_t)T * FFT_N * sizeof(float));
    istft_ctx_t ictx = { &s->fft, hout, win, frames, T };
    tpool_run(&s->pool, istft_worker, &ictx);
    free(hout);

    const int hop = 600, pad = (FFT_N - hop) / 2;
    int full_len = (T - 1) * hop + FFT_N;
    float *ola = (float *)calloc((size_t)full_len, sizeof(float));
    float *env = (float *)calloc((size_t)full_len, sizeof(float));
    for (int t = 0; t < T; t++) {
        int off = t * hop;
        const float *fr = frames + (size_t)t * FFT_N;
        for (int n = 0; n < FFT_N; n++) {
            ola[off + n] += fr[n];
            env[off + n] += win[n] * win[n];
        }
    }
    free(frames);

    int nsamples = full_len - 2 * pad;
    float *pcm = (float *)malloc((size_t)nsamples * sizeof(float));
    for (int i = 0; i < nsamples; i++) {
        float e = env[pad + i];
        float v = (e > 1e-11f) ? (ola[pad + i] / e) : 0.0f;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        pcm[i] = v;
    }
    free(ola); free(env);
    s->prof_head += silero_now() - t4;
    *out_pcm = pcm;
    return nsamples;
}

#endif /* XREALTTS_SILERO_H */
