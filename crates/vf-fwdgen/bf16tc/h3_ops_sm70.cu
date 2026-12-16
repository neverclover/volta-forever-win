// Native Volta (sm_70) Fused Row-Scaled FP16 <-> BF16 & SwiGLU Kernels for MiniMax-H3
// Eliminates eager PyTorch row-scale reductions, intermediate BF16 allocations, and extra memory sweeps.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float ops_bf16_to_f32(uint16_t u) {
    return __uint_as_float((unsigned)u << 16);
}

static __device__ __forceinline__ uint16_t ops_f32_to_bf16_u16(float a) {
    unsigned u = __float_as_uint(a);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ bool ops_bf16_is_finite(uint16_t u) {
    return (u & 0x7F80u) < 0x7F80u;
}

static __device__ __forceinline__ bool ops_f32_is_finite(float f) {
    return (__float_as_uint(f) & 0x7F800000u) < 0x7F800000u;
}

static __device__ __forceinline__ float ops_block_max256(float val) {
    __shared__ float s_w[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, off));
    }
    if (lane == 0) s_w[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            w = fmaxf(w, __shfl_xor_sync(0xffffffff, w, off));
        }
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    return s_w[0];
}

// ============================================================================
// 1. BF16 [M, K] -> Row-Scaled FP16 [M, K] + row_scale [M] (FP32)
//    row_scale = clamp(absmax * 0.125, 1.0, 1e30); out = bf16_in / row_scale
// ============================================================================
__global__ void __launch_bounds__(256, 4)
vf_bf16_row_scale_to_fp16_kernel(
    const uint16_t *__restrict__ x_bf16,
    uint16_t *__restrict__ out_fp16,
    float *__restrict__ row_scale,
    int K)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t *xr = x_bf16 + (long long)m * K;
    uint16_t *orow = out_fp16 + (long long)m * K;

    const bool vec_ok = ((K & 7) == 0) && (((uintptr_t)xr & 15u) == 0u) && (((uintptr_t)orow & 15u) == 0u);
    float amax = 0.0f;

    if (vec_ok) {
        const int K8 = K >> 3;
        const uint4 *xr8 = reinterpret_cast<const uint4 *>(xr);
        for (int i = tid; i < K8; i += 256) {
            const uint4 v = xr8[i];
            const uint16_t *p = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (ops_bf16_is_finite(p[k])) {
                    amax = fmaxf(amax, fabsf(ops_bf16_to_f32(p[k])));
                }
            }
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            const uint16_t u = xr[i];
            if (ops_bf16_is_finite(u)) {
                amax = fmaxf(amax, fabsf(ops_bf16_to_f32(u)));
            }
        }
    }

    const float row_max = ops_block_max256(amax);
    const float rs = fminf(fmaxf(row_max * 0.125f, 1.0f), 1e30f);
    if (tid == 0) row_scale[m] = rs;
    const float inv_s = 1.0f / rs;

    if (vec_ok) {
        const int K8 = K >> 3;
        const uint4 *xr8 = reinterpret_cast<const uint4 *>(xr);
        uint4 *or8 = reinterpret_cast<uint4 *>(orow);
        for (int i = tid; i < K8; i += 256) {
            const uint4 v = xr8[i];
            const uint16_t *p = reinterpret_cast<const uint16_t *>(&v);
            uint4 ov;
            __half2 *oh2 = reinterpret_cast<__half2 *>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float f0 = ops_bf16_to_f32(p[k * 2 + 0]) * inv_s;
                const float f1 = ops_bf16_to_f32(p[k * 2 + 1]) * inv_s;
                oh2[k] = __floats2half2_rn(f0, f1);
            }
            or8[i] = ov;
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            const float f = ops_bf16_to_f32(xr[i]) * inv_s;
            const __half h = __float2half_rn(f);
            orow[i] = *reinterpret_cast<const uint16_t *>(&h);
        }
    }
}

// ============================================================================
// 2. FP16 [M, N] * row_scale [M] (+ optional bias_bf16 [N]) -> BF16 [M, N]
// ============================================================================
__global__ void __launch_bounds__(256, 4)
vf_fp16_unscale_to_bf16_kernel(
    const uint16_t *__restrict__ x_fp16,
    const float *__restrict__ row_scale,
    const uint16_t *__restrict__ bias_bf16,
    uint16_t *__restrict__ out_bf16,
    int N)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float rs = row_scale[m];
    const uint16_t *xr = x_fp16 + (long long)m * N;
    uint16_t *orow = out_bf16 + (long long)m * N;

    const bool vec_ok = ((N & 7) == 0)
        && (((uintptr_t)xr & 15u) == 0u)
        && (((uintptr_t)orow & 15u) == 0u)
        && (bias_bf16 == nullptr || (((uintptr_t)bias_bf16 & 15u) == 0u));

    if (vec_ok) {
        const int N8 = N >> 3;
        const uint4 *xr8 = reinterpret_cast<const uint4 *>(xr);
        const uint4 *br8 = bias_bf16 ? reinterpret_cast<const uint4 *>(bias_bf16) : nullptr;
        uint4 *or8 = reinterpret_cast<uint4 *>(orow);
        for (int i = tid; i < N8; i += 256) {
            const uint4 v = xr8[i];
            const __half2 *h2 = reinterpret_cast<const __half2 *>(&v);
            uint4 ov;
            uint16_t *op = reinterpret_cast<uint16_t *>(&ov);
            if (br8 != nullptr) {
                const uint4 bv = br8[i];
                const uint16_t *bp = reinterpret_cast<const uint16_t *>(&bv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f2 = __half22float2(h2[k]);
                    op[k * 2 + 0] = ops_f32_to_bf16_u16(f2.x * rs + ops_bf16_to_f32(bp[k * 2 + 0]));
                    op[k * 2 + 1] = ops_f32_to_bf16_u16(f2.y * rs + ops_bf16_to_f32(bp[k * 2 + 1]));
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f2 = __half22float2(h2[k]);
                    op[k * 2 + 0] = ops_f32_to_bf16_u16(f2.x * rs);
                    op[k * 2 + 1] = ops_f32_to_bf16_u16(f2.y * rs);
                }
            }
            or8[i] = ov;
        }
    } else {
        for (int i = tid; i < N; i += 256) {
            const uint16_t xu = xr[i];
            float f = __half2float(*reinterpret_cast<const __half *>(&xu)) * rs;
            if (bias_bf16 != nullptr) f += ops_bf16_to_f32(bias_bf16[i]);
            orow[i] = ops_f32_to_bf16_u16(f);
        }
    }
}

// ============================================================================
// 3. Fused Unscale(h1, s1) -> FP32 SwiGLU -> Dynamic Row-Scale -> FP16(out, s2)
//    Zero BF16 intermediate VRAM, handles 1e5+ MiniMax-H3 audio spikes cleanly!
// ============================================================================
static __device__ __forceinline__ float ops_swiglu_f32(float gate, float up) {
    float sig;
    if (gate >= 0.0f) {
        sig = 1.0f / (1.0f + __expf(-gate));
    } else {
        const float eg = __expf(gate);
        sig = eg / (1.0f + eg);
    }
    return gate * sig * up;
}

__global__ void __launch_bounds__(256, 2)
vf_fp16_unscale_swiglu_rescale_fp16_smem_kernel(
    const uint16_t *__restrict__ h1_fp16,
    const float *__restrict__ s1_f32,
    uint16_t *__restrict__ out_fp16,
    float *__restrict__ s2_f32,
    int N_half)
{
    extern __shared__ uint16_t s_mid[]; // N_half BF16 elements (e.g. 28.7 KB for 14336)
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float s1 = s1_f32[m];
    const uint16_t *ar = h1_fp16 + (long long)m * (2LL * N_half);
    const uint16_t *br = ar + N_half;
    uint16_t *orow = out_fp16 + (long long)m * N_half;

    const bool vec_ok = ((N_half & 7) == 0)
        && (((uintptr_t)ar & 15u) == 0u)
        && (((uintptr_t)br & 15u) == 0u)
        && (((uintptr_t)orow & 15u) == 0u);

    float amax = 0.0f;
    if (vec_ok) {
        const int NH8 = N_half >> 3;
        const uint4 *ar8 = reinterpret_cast<const uint4 *>(ar);
        const uint4 *br8 = reinterpret_cast<const uint4 *>(br);
        uint4 *sm8 = reinterpret_cast<uint4 *>(s_mid);
        for (int i = tid; i < NH8; i += 256) {
            const uint4 av = ar8[i];
            const uint4 bv = br8[i];
            const __half2 *ah2 = reinterpret_cast<const __half2 *>(&av);
            const __half2 *bh2 = reinterpret_cast<const __half2 *>(&bv);
            uint4 mv;
            uint16_t *mp = reinterpret_cast<uint16_t *>(&mv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 af = __half22float2(ah2[k]);
                const float2 bf = __half22float2(bh2[k]);
                const float v0 = ops_swiglu_f32(af.x * s1, bf.x * s1);
                const float v1 = ops_swiglu_f32(af.y * s1, bf.y * s1);
                if (ops_f32_is_finite(v0)) amax = fmaxf(amax, fabsf(v0));
                if (ops_f32_is_finite(v1)) amax = fmaxf(amax, fabsf(v1));
                mp[k * 2 + 0] = ops_f32_to_bf16_u16(v0);
                mp[k * 2 + 1] = ops_f32_to_bf16_u16(v1);
            }
            sm8[i] = mv;
        }
    } else {
        for (int i = tid; i < N_half; i += 256) {
            const uint16_t au = ar[i], bu = br[i];
            const float af = __half2float(*reinterpret_cast<const __half *>(&au)) * s1;
            const float bf = __half2float(*reinterpret_cast<const __half *>(&bu)) * s1;
            const float v = ops_swiglu_f32(af, bf);
            if (ops_f32_is_finite(v)) amax = fmaxf(amax, fabsf(v));
            s_mid[i] = ops_f32_to_bf16_u16(v);
        }
    }

    const float row_max = ops_block_max256(amax);
    const float rs2 = fminf(fmaxf(row_max * 0.125f, 1.0f), 1e30f);
    if (tid == 0) s2_f32[m] = rs2;
    const float inv_s2 = 1.0f / rs2;

    if (vec_ok) {
        const int NH8 = N_half >> 3;
        const uint4 *sm8 = reinterpret_cast<const uint4 *>(s_mid);
        uint4 *or8 = reinterpret_cast<uint4 *>(orow);
        for (int i = tid; i < NH8; i += 256) {
            const uint4 mv = sm8[i];
            const uint16_t *mp = reinterpret_cast<const uint16_t *>(&mv);
            uint4 ov;
            __half2 *oh2 = reinterpret_cast<__half2 *>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float f0 = ops_bf16_to_f32(mp[k * 2 + 0]) * inv_s2;
                const float f1 = ops_bf16_to_f32(mp[k * 2 + 1]) * inv_s2;
                oh2[k] = __floats2half2_rn(f0, f1);
            }
            or8[i] = ov;
        }
    } else {
        for (int i = tid; i < N_half; i += 256) {
            const float f = ops_bf16_to_f32(s_mid[i]) * inv_s2;
            const __half h = __float2half_rn(f);
            orow[i] = *reinterpret_cast<const uint16_t *>(&h);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
vf_fp16_unscale_swiglu_rescale_fp16_gmem_kernel(
    const uint16_t *__restrict__ h1_fp16,
    const float *__restrict__ s1_f32,
    uint16_t *__restrict__ out_fp16,
    float *__restrict__ s2_f32,
    int N_half)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float s1 = s1_f32[m];
    const uint16_t *ar = h1_fp16 + (long long)m * (2LL * N_half);
    const uint16_t *br = ar + N_half;
    uint16_t *orow = out_fp16 + (long long)m * N_half;

    float amax = 0.0f;
    for (int i = tid; i < N_half; i += 256) {
        const uint16_t au = ar[i], bu = br[i];
        const float af = __half2float(*reinterpret_cast<const __half *>(&au)) * s1;
        const float bf = __half2float(*reinterpret_cast<const __half *>(&bu)) * s1;
        const float v = ops_swiglu_f32(af, bf);
        if (ops_f32_is_finite(v)) amax = fmaxf(amax, fabsf(v));
    }

    const float row_max = ops_block_max256(amax);
    const float rs2 = fminf(fmaxf(row_max * 0.125f, 1.0f), 1e30f);
    if (tid == 0) s2_f32[m] = rs2;
    const float inv_s2 = 1.0f / rs2;

    for (int i = tid; i < N_half; i += 256) {
        const uint16_t au = ar[i], bu = br[i];
        const float af = __half2float(*reinterpret_cast<const __half *>(&au)) * s1;
        const float bf = __half2float(*reinterpret_cast<const __half *>(&bu)) * s1;
        const float v = ops_swiglu_f32(af, bf) * inv_s2;
        const __half h = __float2half_rn(v);
        orow[i] = *reinterpret_cast<const uint16_t *>(&h);
    }
}

// ============================================================================
// Exported C Entry Points
// ============================================================================
extern "C" __declspec(dllexport)
int vf_bf16_row_scale_to_fp16(
    const void *x_bf16, void *out_fp16, void *row_scale_f32,
    int M, int K, void *stream_ptr)
{
    if (M <= 0 || K <= 0) return -1;
    vf_bf16_row_scale_to_fp16_kernel<<<dim3(M, 1, 1), dim3(256, 1, 1), 0, (cudaStream_t)stream_ptr>>>(
        (const uint16_t *)x_bf16, (uint16_t *)out_fp16, (float *)row_scale_f32, K);
    return (int)cudaPeekAtLastError();
}

extern "C" __declspec(dllexport)
int vf_fp16_unscale_to_bf16(
    const void *x_fp16, const void *row_scale_f32, const void *bias_bf16,
    void *out_bf16, int M, int N, void *stream_ptr)
{
    if (M <= 0 || N <= 0) return -1;
    vf_fp16_unscale_to_bf16_kernel<<<dim3(M, 1, 1), dim3(256, 1, 1), 0, (cudaStream_t)stream_ptr>>>(
        (const uint16_t *)x_fp16, (const float *)row_scale_f32,
        (const uint16_t *)bias_bf16, (uint16_t *)out_bf16, N);
    return (int)cudaPeekAtLastError();
}

extern "C" __declspec(dllexport)
int vf_fp16_unscale_swiglu_rescale_fp16(
    const void *h1_fp16, const void *row_scale1_f32,
    void *out_fp16, void *row_scale2_f32,
    int M, int N_half, void *stream_ptr)
{
    if (M <= 0 || N_half <= 0) return -1;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    if (N_half <= 16384) {
        size_t smem = (size_t)N_half * sizeof(uint16_t);
        vf_fp16_unscale_swiglu_rescale_fp16_smem_kernel<<<dim3(M, 1, 1), dim3(256, 1, 1), smem, st>>>(
            (const uint16_t *)h1_fp16, (const float *)row_scale1_f32,
            (uint16_t *)out_fp16, (float *)row_scale2_f32, N_half);
    } else {
        vf_fp16_unscale_swiglu_rescale_fp16_gmem_kernel<<<dim3(M, 1, 1), dim3(256, 1, 1), 0, st>>>(
            (const uint16_t *)h1_fp16, (const float *)row_scale1_f32,
            (uint16_t *)out_fp16, (float *)row_scale2_f32, N_half);
    }
    return (int)cudaPeekAtLastError();
}
