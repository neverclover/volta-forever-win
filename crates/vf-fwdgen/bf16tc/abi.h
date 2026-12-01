/* Kernel arguments of the bf16 cuBLAS runtime (crates/vf-fwdgen/bf16tc/runtime.c, gcc) and its kernels
 * (crates/vf-fwdgen/bf16tc/kernels.cu, nvcc). Plain C types only, so that both compilers lay them out alike
 * (x86-64 LP64): the runtime passes each structure by value as the kernel's only parameter. */
#ifndef VF_BF16_ABI_H
#define VF_BF16_ABI_H

#define VF_BF16_SENT (-32768)              /* exponent of a row or column that failed the check */
#define VF_BF16_FB_TN_SMEM (44 * 1024)     /* dynamic shared memory of vf_bf16_fallback_tn */

/* One operand of the tensor-core path: R vectors of length k along the reduction dimension.
 * Element l of vector v is src[v * vstride + l * lstride] (bf16 bits). Its fp16 copy is
 * dst[v * dvstride + l * dlstride] for l < kp (zero for k <= l < kp). */
typedef struct {
    const unsigned short *src;
    long long vstride, lstride;
    unsigned short *dst;
    long long dvstride, dlstride;
    int *e;          /* exponent per vector, or VF_BF16_SENT */
    int *list;       /* indices (base + v) of the failed vectors, in no particular order */
    int *count;      /* number of failed vectors (zeroed by the runtime once per call); NULL: not counted */
    int R;           /* number of vectors (0: segment absent) */
    int contig;      /* lstride == 1: one warp per vector */
    int vec;         /* contig and 16-byte loads possible */
    int nblocks;     /* blocks of the launch that serve this segment */
    int base;        /* index in the call of vector 0 (the chunk's first row or column) */
    int lim;         /* entries of list (the call's rows or columns) */
} VfSeg;

typedef struct {
    VfSeg seg[2];    /* 0: rows of op(A), 1: columns of op(B) */
    int k, kp;
} VfScaleArgs;

/* Output side, shared by the epilogue, the fallback and the skinny kernels.
 * D(i, j) = alpha * acc, then + beta * C(i, j) by one fused multiply-add when beta != 0, then
 * + bias[i]. C is read only when beta != 0. */
typedef struct {
    const void *C;
    long long ldc;
    void *D;
    long long ldd;
    const void *bias;
    const float *alpha_p, *beta_p;  /* device pointer mode: read when the kernel runs */
    float alpha, beta;              /* host pointer mode */
    int dtype;                      /* C and D: 0 fp32, 1 bf16 */
    int btype;                      /* bias: -1 none, 0 fp32, 1 bf16 */
    int beta_mode;                  /* 0: host beta == 0, 1: host beta != 0, 2: device */
    int pad_;
} VfOut;

typedef struct {
    const float *cp;      /* partials: element (i, j) of slice s at cp[s * cpstride + j * mc + i] */
    long long cpstride;
    const int *eA, *eB;
    int ns, mc, n, pad_;
    VfOut o;
} VfEpiArgs;

typedef struct {
    const unsigned short *A;   /* op(A)(i, l) = A[i * a_si + l * a_sl] */
    long long a_si, a_sl;
    const unsigned short *B;   /* op(B)(l, j) = B[l * b_sl + j * b_sj] */
    long long b_sl, b_sj;
    const int *cntA, *listA, *eA;
    const int *cntB, *listB, *eB;
    unsigned long long *stats; /* the context's counters for the exit report, or NULL: [0] calls with failed rows or
                                * columns, [1] those with more than a quarter of their rows or of their columns
                                * failed, [2] the elements the fallback computed */
    int mc, n, k, pad_;
    VfOut o;
} VfFbArgs;

/* The skinny path: every element is one fp32 fused multiply-add chain over l = 0..k-1 of the bf16
 * operands, as in the fallback; no workspace. */
typedef struct {
    const unsigned short *A;   /* op(A)(i, l) = A[i * a_si + l * a_sl] */
    long long a_si, a_sl;
    const unsigned short *B;   /* op(B)(l, j) = B[l * b_sl + j * b_sj] */
    long long b_sl, b_sj;
    int m, n, k, pad_;
    VfOut o;
} VfSkArgs;

/* Verify mode (VF_CUBLAS_BF16_VERIFY=1): a call's output against cuBLAS 12.9's result of the same call, written to a
 * scratch buffer, bit for bit: every element, or (eA and eB given) the tensor-core path's fallback elements, those of
 * a failed row or column. */
typedef struct {
    const void *D;             /* the call's output */
    long long ldd;
    const void *S;             /* 12.9's output, in the scratch buffer */
    long long lds;
    const int *eA, *eB;        /* the tensor-core path's check results (VF_BF16_SENT: failed), or NULL */
    unsigned long long *slot;  /* the call's signature: [0] calls verified, [1] calls that differed, [2] elements that
                                * differed, [3] the first element that differed (1 + i + j m; 0: none yet), [4] its
                                * bits: the call's in the high half, 12.9's in the low half */
    unsigned *call;            /* the stream's counters of one call: [0] elements that differed, [1] blocks done;
                                * zero before and after each call */
    int m, n, dtype, pad_;
} VfCmpArgs;

/* A copy of n 2-byte units: C into the scratch buffer, before a call that reads C writes D, which may be C. */
typedef struct {
    const unsigned short *src;
    unsigned short *dst;
    long long n;
} VfCopyArgs;

/* Exact INT8 -> FP16 conversion (one segment per operand A/B, combined in one launch).
 * Element l of vector v is src[v * vstride + l * lstride] (signed int8).
 * Written as exact fp16 at dst[v * dvstride + l * dlstride] for l < k, zero for k <= l < kp. */
typedef struct {
    const signed char *src;
    long long vstride, lstride;
    unsigned short *dst;
    long long dvstride, dlstride;
    int R;       /* number of vectors (0: segment absent) */
    int contig;  /* lstride == 1: contiguous along k */
    int vec;     /* contig and 16-byte aligned src & vstride % 16 == 0 */
    int nblocks; /* blocks in the combined launch serving this segment */
} VfI8Seg;

typedef struct {
    VfI8Seg seg[2];
    int k, kp;
} VfI8ConvArgs;

/* Exact INT8 epilogue: sums ns FP32 k-slices (each slice <= 1024, so every partial is an exact integer
 * in [-2^24, +2^24]) into int32_t with exact two's-complement wraparound, then applies alpha/beta/C/bias. */
typedef struct {
    const float *cp;
    long long cpstride;
    const void *C;
    long long ldc;
    void *D;
    long long ldd;
    const void *bias;
    const void *alpha_p, *beta_p;
    float alpha_f, beta_f;
    int alpha_i, beta_i;
    int ns, mc, n;
    int out_dtype;  /* 0: int32, 1: fp32, 2: fp16, 3: bf16 */
    int scale_i32;  /* 1: CUDA_R_32I alpha/beta, 0: CUDA_R_32F alpha/beta */
    int beta_mode;  /* 0: host beta == 0, 1: host beta != 0, 2: device pointer */
    int btype;      /* -1: none, 0: fp32, 1: bf16, 2: fp16 */
    int pad_;
} VfI8EpiArgs;

/* Batched BF16 fast scale (gridDim.y == batch): supports arbitrary strideA/strideB (including 0 broadcast). */
typedef struct {
    VfScaleArgs base;
    long long stride_src[2];
    long long stride_dst[2];
    long long stride_e[2];
    int batch, pad_;
} VfScaleBatchArgs;

/* Batched / FP16-partial BF16 epilogue (gridDim.z == batch): supports fp16_cp for VF_CUBLAS_FP16_ACC=1. */
typedef struct {
    VfEpiArgs base;
    long long stride_cp;
    long long stride_eA, stride_eB;
    long long stride_C, stride_D;
    int batch;
    int fp16_cp; /* 0: cp is float*, 1: cp is unsigned short* (fp16) */
} VfEpiBatchArgs;

/* Batched INT8 -> FP16 conversion (gridDim.y == batch). */
typedef struct {
    VfI8ConvArgs base;
    long long stride_src[2];
    long long stride_dst[2];
    int batch, pad_;
} VfI8ConvBatchArgs;

/* Batched INT8 epilogue (gridDim.z == batch). */
typedef struct {
    VfI8EpiArgs base;
    long long stride_cp;
    long long stride_C, stride_D;
    int batch, pad_;
} VfI8EpiBatchArgs;

/* Native FP8 (E4M3 / E5M2) -> FP16 conversion (single or batched, contiguous or strided). */
typedef struct {
    const unsigned char *src;
    long long vstride, lstride;
    unsigned short *dst;
    long long dvstride, dlstride;
    long long stride_src, stride_dst;
    int R;
    int contig;
    int vec;
    int is_e5m2; /* 0: E4M3fn, 1: E5M2 */
    int nblocks;
    int pad_;
} VfFp8Seg;

typedef struct {
    VfFp8Seg seg[2];
    int k, kp, batch, pad_;
} VfFp8ConvArgs;

/* Native FP8 epilogue: supports scalar & outer-vec scale_a/scale_b, scale_d, amax_d, bias, ReLU/GELU,
 * fp16_cp (for VF_CUBLAS_FP16_ACC=1), batched output, and f32/f16/bf16/e4m3/e5m2 output dtypes. */
typedef struct {
    const void *cp;
    long long stride_cp;
    const void *C;
    long long ldc, stride_C;
    void *D;
    long long ldd, stride_D;
    const void *bias;
    const float *scale_a;
    const float *scale_b;
    const float *scale_d;
    float *amax_d;
    const float *alpha_p, *beta_p;
    float alpha, beta;
    int mc, n, batch;
    int out_dtype;    /* 0: f32, 1: f16, 2: bf16, 3: e4m3, 4: e5m2 */
    int btype;        /* -1: none, 0: f32, 1: bf16, 2: f16 */
    int a_scale_mode; /* 0: none, 1: scalar_32f, 2: outer_vec_32f (len m) */
    int b_scale_mode; /* 0: none, 1: scalar_32f, 2: outer_vec_32f (len n) */
    int beta_mode;    /* 0: host 0, 1: host nonzero, 2: device */
    int act;          /* 0: none, 1: relu, 2: gelu */
    int fp16_cp;      /* 0: cp is float*, 1: cp is unsigned short* (fp16) */
} VfFp8EpiArgs;

/* Native sm_70 zero-workspace fused SMEM-convert HMMA.884 GEMM (TN layout: A and B contiguous along K).
 * mode: 0 = INT8 (s8 x s8), 1 = FP8 E4M3 x E4M3, 2 = FP8 E5M2 x E5M2, 3 = E4M3 x E5M2, 4 = E5M2 x E4M3. */
#define VF_FUSED_8BIT_SMEM (40 * 1024)
typedef struct {
    const unsigned char *A, *B;
    long long lda, ldb;
    const void *C;
    long long ldc;
    void *D;
    long long ldd;
    const void *bias;
    const float *scale_a, *scale_b, *scale_d;
    const void *alpha_p, *beta_p;
    float alpha_f, beta_f;
    int alpha_i, beta_i;
    int m, n, k;
    int mode;         /* 0: s8xs8, 1: e4m3xe4m3, 2: e5m2xe5m2, 3: e4m3xe5m2, 4: e5m2xe4m3 */
    int out_dtype;    /* mode==0: 0=i32,1=f32,2=f16,3=bf16; mode>0: 0=f32,1=f16,2=bf16,3=e4m3,4=e5m2 */
    int scale_i32;    /* mode==0 only: 1=i32 alpha/beta, 0=f32 */
    int btype;        /* -1: none, 0: f32, 1: bf16, 2: f16 */
    int a_scale_mode; /* 0: none, 1: scalar_32f, 2: outer_vec_32f */
    int b_scale_mode; /* 0: none, 1: scalar_32f, 2: outer_vec_32f */
    int beta_mode;    /* 0: host 0, 1: host nonzero, 2: device */
    int act;          /* 0: none, 1: relu, 2: gelu */
} VfFused8BitArgs;

#endif
