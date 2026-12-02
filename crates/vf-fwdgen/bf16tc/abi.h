/* Kernel arguments of the bf16 cuBLAS runtime (crates/vf-fwdgen/bf16tc/runtime.c, gcc/cl) and its kernels
 * (crates/vf-fwdgen/bf16tc/kernels.cu, nvcc). Plain C types only, so that both compilers lay them out alike
 * (x86-64 LP64 / LLP64: long long is 64-bit on both): the runtime passes each structure by value as the
 * kernel's only parameter. */
#ifndef VF_BF16_ABI_H
#define VF_BF16_ABI_H

#define VF_BF16_SENT (-32768)              /* exponent of a row or column that failed the check */
#define VF_BF16_FB_TN_SMEM (44 * 1024)     /* dynamic shared memory of vf_bf16_fallback_tn */

/* Shared memory sizes for zero-bank-conflict XOR-swizzled (SLD=32) HMMA.884 kernels */
#define VF_FUSED_128_SMEM    (32 * 1024)   /* As[2][128][32] + Bs[2][128][32] * 2B = 32,768 B (2 CTAs/SM) */
#define VF_FUSED_64_SMEM     (16 * 1024)   /* As[2][64][32]  + Bs[2][64][32]  * 2B = 16,384 B (4 CTAs/SM) */
#define VF_FUSED_BLK_SMEM    (24 * 1024)   /* As[2][128][32] + Bs[2][64][32]  * 2B = 24,576 B (2 CTAs/SM) */
#define VF_SKINNY_TC_32_SMEM (20 * 1024)   /* As[2][128][32] + Bs[2][32][32]  * 2B = 20,480 B (3 CTAs/SM) */
#define VF_SKINNY_TC_64_SMEM (24 * 1024)   /* As[2][128][32] + Bs[2][64][32]  * 2B = 24,576 B (2 CTAs/SM) */
#define VF_FUSED_8BIT_SMEM   VF_FUSED_128_SMEM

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
 * + bias[bias_col ? j : i]. C is read only when beta != 0. */
typedef struct {
    const void *C;
    long long ldc;
    void *D;
    long long ldd;
    const void *bias;
    const float *alpha_p, *beta_p;  /* device pointer mode: read when the kernel runs */
    float alpha, beta;              /* host pointer mode */
    int dtype;                      /* C and D: 0 fp32, 1 bf16 */
    int btype;                      /* bias: -1 none, 0 fp32, 1 bf16, 2 fp16 */
    int beta_mode;                  /* 0: host beta == 0, 1: host beta != 0, 2: device */
    int bias_col;                   /* 0: bias[i] (ORDER_COL), 1: bias[j] (ORDER_ROW) */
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
    unsigned long long *stats; /* the context's counters for the exit report, or NULL */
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

/* Verify mode (VF_CUBLAS_BF16_VERIFY=1): a call's output against cuBLAS 12.9's result of the same call. */
typedef struct {
    const void *D;
    long long ldd;
    const void *S;
    long long lds;
    const int *eA, *eB;
    unsigned long long *slot;
    unsigned *call;
    int m, n, dtype, pad_;
} VfCmpArgs;

/* A copy of n 2-byte units: C into the scratch buffer, before a call that reads C writes D, which may be C. */
typedef struct {
    const unsigned short *src;
    unsigned short *dst;
    long long n;
} VfCopyArgs;

/* Exact INT8 -> FP16 conversion (one segment per operand A/B, combined in one launch).
 * When !contig && dlstride == 1, transposes 64x32 tiles in SMEM so A16/B16 are always K-contiguous (TN). */
typedef struct {
    const signed char *src;
    long long vstride, lstride;
    unsigned short *dst;
    long long dvstride, dlstride;
    int R;       /* number of vectors (0: segment absent) */
    int contig;  /* lstride == 1: contiguous along k */
    int vec;     /* contig and 8-byte aligned src & vstride % 8 == 0 */
    int nblocks; /* blocks in the combined launch serving this segment */
} VfI8Seg;

typedef struct {
    VfI8Seg seg[2];
    int k, kp;
} VfI8ConvArgs;

/* Exact INT8 epilogue: sums ns FP32 k-slices into int32_t with exact two's-complement wraparound,
 * then applies alpha/beta/C/bias (supporting independent c_dtype, bias_col, and vec4 fast path). */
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
    int c_dtype;    /* 0: int32, 1: fp32, 2: fp16, 3: bf16 */
    int scale_i32;  /* 1: CUDA_R_32I alpha/beta, 0: CUDA_R_32F alpha/beta */
    int beta_mode;  /* 0: host beta == 0, 1: host beta != 0, 2: device pointer */
    int btype;      /* -1: none, 0: fp32, 1: bf16, 2: fp16 */
    int bias_col;   /* 0: bias[i], 1: bias[j] */
    int vec4;       /* 1: 4 contiguous rows per thread (mc % 4 == 0, aligned) */
} VfI8EpiArgs;

/* Batched BF16 fast scale (gridDim.y == batch): supports strided batch or device pointer arrays. */
typedef struct {
    VfScaleArgs base;
    const void *const *src_ptrs[2];
    long long stride_src[2];
    long long stride_dst[2];
    long long stride_e[2];
    int batch, pad_;
} VfScaleBatchArgs;

/* Batched / FP16-partial BF16 epilogue (gridDim.z == batch): supports strided or pointer-array C/D and vec4. */
typedef struct {
    VfEpiArgs base;
    const void *const *C_ptrs;
    void *const *D_ptrs;
    long long stride_cp;
    long long stride_eA, stride_eB;
    long long stride_C, stride_D;
    long long bias_stride;
    int batch;
    int fp16_cp; /* 0: cp is float*, 1: cp is unsigned short* (fp16) */
    int vec4;    /* 1: 4 contiguous rows per thread */
    int pad_;
} VfEpiBatchArgs;

/* Batched INT8 -> FP16 conversion (gridDim.y == batch). */
typedef struct {
    VfI8ConvArgs base;
    const void *const *src_ptrs[2];
    long long stride_src[2];
    long long stride_dst[2];
    int batch, pad_;
} VfI8ConvBatchArgs;

/* Batched INT8 epilogue (gridDim.z == batch). */
typedef struct {
    VfI8EpiArgs base;
    const void *const *C_ptrs;
    void *const *D_ptrs;
    long long stride_cp;
    long long stride_C, stride_D;
    long long bias_stride;
    int batch, pad_;
} VfI8EpiBatchArgs;

/* Native FP8 (E4M3 / E5M2) -> FP16 conversion (single or batched, contiguous or SMEM-transposed strided). */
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

/* Native FP8 epilogue: supports scalar & outer-vec scale_a/scale_b, scale_c, scale_d, CTA-reduced amax_d,
 * bias (ORDER_COL & ORDER_ROW), ReLU/GELU, fp16_cp, batched output, independent c_dtype, and vec4. */
typedef struct {
    const void *cp;
    long long stride_cp;
    const void *C;
    long long ldc, stride_C;
    void *D;
    long long ldd, stride_D;
    const void *bias;
    long long bias_stride;
    const float *scale_a;
    const float *scale_b;
    const float *scale_c;
    const float *scale_d;
    float *amax_d;
    const float *alpha_p, *beta_p;
    float alpha, beta;
    int mc, n, batch;
    int out_dtype;    /* 0: f32, 1: f16, 2: bf16, 3: e4m3, 4: e5m2 */
    int c_dtype;      /* 0: f32, 1: f16, 2: bf16, 3: e4m3, 4: e5m2 */
    int btype;        /* -1: none, 0: f32, 1: bf16, 2: f16, 3: e4m3, 4: e5m2 */
    int bias_col;     /* 0: bias[i] (ORDER_COL), 1: bias[j] (ORDER_ROW) */
    int a_scale_mode; /* 0: none, 1: scalar_32f, 2: outer_vec_32f (len m) */
    int b_scale_mode; /* 0: none, 1: scalar_32f, 2: outer_vec_32f (len n) */
    int beta_mode;    /* 0: host 0, 1: host nonzero, 2: device */
    int act;          /* 0: none, 1: relu, 2: gelu */
    int fp16_cp;      /* 0: cp is float*, 1: cp is unsigned short* (fp16) */
    int vec4;         /* 1: 4 contiguous rows per thread */
    int pad_;
} VfFp8EpiArgs;

/* Read-only BF16 max-exponent pre-pass for Fused BF16 GEMM/BMM and Skinny-TC (writes only 4B/vec eA & eB). */
typedef struct {
    const unsigned short *src;
    const void *const *src_ptrs;
    long long vstride, lstride;
    long long stride_src;
    int *e;
    long long stride_e;
    int R, contig, vec, nblocks;
} VfBf16ExpSeg;

typedef struct {
    VfBf16ExpSeg seg[2];
    int k, batch;
} VfBf16ExpArgs;

/* Unified arguments for:
 *  - Fused 128x128x32 & 64x64x32 HMMA.884 GEMM/BMM (INT8, E4M3, E5M2, Mixed FP8, BF16; TN/NN/NT/TT; Batched)
 *  - Fused Blockwise FP8 128x64x32 HMMA.884 GEMM/BMM (VEC128_32F & BLK128x128_32F + Split-K)
 *  - Tier 2 Split-K Skinny HMMA.884 (BM=128, BN=32/64, BK=32; INT8, FP8, BF16; TN/NN; BMM)
 *  - Tier 1 Universal Decode GEMV (n_col=1..8; INT8, FP8, BF16; TN/NN; SMEM-cached B; Split-K; BMM)
 *  - Split-K Reduction Epilogue (vf_univ_splitk_reduce) */
typedef struct {
    const void *A, *B;
    const void *const *A_ptrs, *const *B_ptrs;
    long long lda, ldb;
    long long strideA, strideB;
    const void *C;
    const void *const *C_ptrs;
    long long ldc, strideC;
    void *D;
    void *const *D_ptrs;
    long long ldd, strideD;
    const void *bias;
    long long bias_stride;
    const float *scale_a, *scale_b, *scale_c, *scale_d;
    float *amax_d;
    const int *eA, *eB;
    long long stride_eA, stride_eB;
    void *partial_d;  /* Split-K partial buffer (int* when mode==0 && split_k>1, else float*) */
    const void *alpha_p, *beta_p;
    float alpha_f, beta_f;
    int alpha_i, beta_i;
    int m, n, k;
    int batch, split_k;
    int a_contig, b_contig; /* 1: contiguous along K, 0: contiguous along M/N */
    int mode;         /* 0: s8xs8, 1: e4m3xe4m3, 2: e5m2xe5m2, 3: e4m3xe5m2, 4: e5m2xe4m3, 5: bf16xbf16 */
    int out_dtype;    /* mode==0: 0=i32,1=f32,2=f16,3=bf16; mode>0: 0=f32,1=f16,2=bf16,3=e4m3,4=e5m2 */
    int c_dtype;      /* same encoding as out_dtype */
    int scale_i32;    /* mode==0 only: 1=i32 alpha/beta, 0=f32 */
    int btype;        /* -1: none, 0: f32, 1: bf16, 2: f16, 3: e4m3, 4: e5m2 */
    int bias_col;     /* 0: bias[i] (ORDER_COL), 1: bias[j] (ORDER_ROW) */
    int a_scale_mode; /* 0: none, 1: scalar, 2: outer_vec, 3: vec128 (M-major), 4: blk128x128 (K-major L4) */
    int b_scale_mode; /* 0: none, 1: scalar, 2: outer_vec, 3: vec128 (N-major), 4: blk128x128 (K-major L4) */
    int beta_mode;    /* 0: host 0, 1: host nonzero, 2: device */
    int act;          /* 0: none, 1: relu, 2: gelu */
    int d_trans;      /* 0: D[j * ldd + i], 1: D[i * ldd + j] (swapped skinny m <= 128, n > 128) */
} VfFusedArgs;

typedef VfFusedArgs VfFused8BitArgs;

#endif
