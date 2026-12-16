// Native Volta (sm_70) HMMA.884 Block-Sparse Attention (SOL-Attn / SLA / VSA) Kernels
// Zero external dependencies, 0 bytes stack/spills, XOR-swizzled 40 KB SMEM (2 CTAs/SM).
// Pure FP16 Q/K/V/Kc/Vc inner loop with full FP32 softmax & HMMA.884 FP32 accumulation.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <atomic>

static __device__ __forceinline__ void sol_mma_m8n8k4_rc_f32(float d[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void sol_mma_m8n8k4_rr_f32(float d[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ float sol_bf16_to_f32(uint16_t u) {
    return __uint_as_float((unsigned)u << 16);
}

static __device__ __forceinline__ uint16_t sol_f32_to_bf16_u16(float a) {
    unsigned u = __float_as_uint(a);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ uint16_t sol_clamp_f32_to_f16_u16(float a) {
    unsigned u = __float_as_uint(a);
    if ((u & 0x7FFFFFFFu) <= 0x7F800000u && (u & 0x7FFFFFFFu) != 0x7F800000u) {
        a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    }
    __half h = __float2half_rn(a);
    return *reinterpret_cast<const uint16_t *>(&h);
}

static __device__ __forceinline__ unsigned sol_pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned *>(&h2);
}

static __device__ __forceinline__ unsigned sol_pack_bf16x2(float a, float b) {
    return ((unsigned)sol_f32_to_bf16_u16(a) & 0xFFFFu) | ((unsigned)sol_f32_to_bf16_u16(b) << 16);
}

static __device__ __forceinline__ unsigned sol_pack_out2(float a, float b, bool is_bf16) {
    return is_bf16 ? sol_pack_bf16x2(a, b) : sol_pack_h2(a, b);
}

static __device__ __forceinline__ unsigned sol_bf16x2_to_f16x2(unsigned u) {
    float f0 = __uint_as_float((u & 0xFFFFu) << 16);
    float f1 = __uint_as_float(u & 0xFFFF0000u);
    if ((u & 0x7FFFu) < 0x7F80u) f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
    if (((u >> 16) & 0x7FFFu) < 0x7F80u) f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
    return sol_pack_h2(f0, f1);
}

static __device__ __forceinline__ uint4 sol_cvt_in8(uint4 v, bool is_bf16) {
    if (!is_bf16) return v;
    return make_uint4(
        sol_bf16x2_to_f16x2(v.x),
        sol_bf16x2_to_f16x2(v.y),
        sol_bf16x2_to_f16x2(v.z),
        sol_bf16x2_to_f16x2(v.w));
}

static __device__ __forceinline__ int sol_swiz128(int r, int c8) { return c8 ^ (r & 7); }
static __device__ __forceinline__ int sol_swiz64(int r, int c8)  { return c8 ^ (r & 7); }

template <typename KernelT>
static inline void sol_ensure_carveout_100(KernelT kernel, std::atomic<uint32_t> &dev_mask) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return;
    }
    const uint32_t bit = 1u << (unsigned)dev;
    if ((dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess) {
            dev_mask.fetch_or(bit, std::memory_order_release);
        }
    }
}

// ============================================================================
// 1. Single-pass QKV Producer (BF16 [M, 3*H*128] -> FP16 [H, S, 128] + Block Means [H, NTB, 128])
//    Fuses Q/K RMSNorm + split-half RoPE + FP16 conversion + block mean pooling in ONE pass!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
vf_sol_qkv_produce_sm70_kernel(
    const uint16_t *__restrict__ qkv_bf16,
    const float *__restrict__ fab_f32,
    const uint16_t *__restrict__ qw_bf16,
    const uint16_t *__restrict__ kw_bf16,
    const int *__restrict__ block_len,
    uint16_t *__restrict__ Q_fp16,
    uint16_t *__restrict__ K_fp16,
    uint16_t *__restrict__ V_fp16,
    uint16_t *__restrict__ Qm_fp16,
    uint16_t *__restrict__ Km_fp16,
    uint16_t *__restrict__ Vm_fp16,
    int t0, int M, int S, int H, int rot, float eps)
{
    const int blk_local = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int blk = (t0 >> 6) + blk_local;
    const int NTB = (S + 63) >> 6;
    if (blk >= NTB) return;

    const int row_base_chunk = blk_local << 6;
    const int chunk_rows = min(64, M - row_base_chunk);
    const int gt_base = blk << 6;
    const int max_live = min(64, S - gt_base);
    int live_len = max_live;
    if (block_len != nullptr) {
        int bl = block_len[blk];
        live_len = bl < 0 ? 0 : (bl > max_live ? max_live : bl);
    }

    const float qw = sol_bf16_to_f32(qw_bf16[d]);
    const float kw = sol_bf16_to_f32(kw_bf16[d]);
    const int half_rot = rot >> 1;
    const int partner = (d < half_rot) ? (d + half_rot) : (d - half_rot);
    const long long stride_qkv = (long long)3 * H * 128;
    const long long q_col_off = (long long)h * 128 + d;
    const long long k_col_off = (long long)(H + h) * 128 + d;
    const long long v_col_off = (long long)(2 * H + h) * 128 + d;
    const long long head_s_off = (long long)h * S * 128;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_warp_q[4];
    __shared__ float s_warp_k[4];

    const int warp = d >> 5;
    const int lane = d & 31;

    float sum_q = 0.0f, sum_k = 0.0f, sum_v = 0.0f;

    for (int r = 0; r < chunk_rows; ++r) {
        const int gt = gt_base + r;
        const long long row_off = (long long)(row_base_chunk + r) * stride_qkv;
        const float qv = sol_bf16_to_f32(qkv_bf16[row_off + q_col_off]);
        const float kv = sol_bf16_to_f32(qkv_bf16[row_off + k_col_off]);
        const float vv = sol_bf16_to_f32(qkv_bf16[row_off + v_col_off]);

        float sq_q = qv * qv;
        float sq_k = kv * kv;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sq_q += __shfl_xor_sync(0xffffffff, sq_q, off);
            sq_k += __shfl_xor_sync(0xffffffff, sq_k, off);
        }
        if (lane == 0) {
            s_warp_q[warp] = sq_q;
            s_warp_k[warp] = sq_k;
        }
        __syncthreads();
        float tot_q = s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3];
        float tot_k = s_warp_k[0] + s_warp_k[1] + s_warp_k[2] + s_warp_k[3];

        const float qn = qv * rsqrtf(tot_q * (1.0f / 128.0f) + eps) * qw;
        const float kn = kv * rsqrtf(tot_k * (1.0f / 128.0f) + eps) * kw;
        s_q[d] = qn;
        s_k[d] = kn;
        __syncthreads();

        float q_rot = qn;
        float k_rot = kn;
        if (d < rot) {
            const float c0 = fab_f32[((long long)gt * rot + d) * 2 + 0];
            const float c1 = fab_f32[((long long)gt * rot + d) * 2 + 1];
            q_rot = qn * c0 + s_q[partner] * c1;
            k_rot = kn * c0 + s_k[partner] * c1;
        }
        __syncthreads();

        const long long dst = head_s_off + (long long)gt * 128 + d;
        Q_fp16[dst] = sol_clamp_f32_to_f16_u16(q_rot);
        K_fp16[dst] = sol_clamp_f32_to_f16_u16(k_rot);
        V_fp16[dst] = sol_clamp_f32_to_f16_u16(vv);

        if (r < live_len) {
            sum_q += q_rot;
            sum_k += k_rot;
            sum_v += vv;
        }
    }

    const float inv_len = live_len > 0 ? (1.0f / (float)live_len) : 0.0f;
    const long long m_dst = ((long long)h * NTB + blk) * 128 + d;
    Qm_fp16[m_dst] = sol_clamp_f32_to_f16_u16(sum_q * inv_len);
    Km_fp16[m_dst] = sol_clamp_f32_to_f16_u16(sum_k * inv_len);
    Vm_fp16[m_dst] = sol_clamp_f32_to_f16_u16(sum_v * inv_len);
}

// ============================================================================
// 2. Direct Q/K/V Prep for sol_attn(q, k, v): [B, S, H, 128] strided BF16/FP16 -> [BH, S, 128] FP16 + Means
// ============================================================================
template <bool IS_BF16>
__global__ void __launch_bounds__(128, 4)
vf_sol_prep_qkv_sm70_kernel(
    const uint16_t *__restrict__ Q_in,
    const uint16_t *__restrict__ K_in,
    const uint16_t *__restrict__ V_in,
    const int *__restrict__ block_len,
    uint16_t *__restrict__ Q_fp16,
    uint16_t *__restrict__ K_fp16,
    uint16_t *__restrict__ V_fp16,
    uint16_t *__restrict__ Qm_fp16,
    uint16_t *__restrict__ Km_fp16,
    uint16_t *__restrict__ Vm_fp16,
    int H, int S, int NTB,
    long long q_bs, long long q_ts, long long q_hs,
    long long k_bs, long long k_ts, long long k_hs,
    long long v_bs, long long v_ts, long long v_hs)
{
    const int blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    if (blk >= NTB) return;

    const int b = bh / H;
    const int h = bh - b * H;
    const int gt_base = blk << 6;
    const int max_live = min(64, S - gt_base);
    int live_len = max_live;
    if (block_len != nullptr) {
        int bl = block_len[blk];
        live_len = bl < 0 ? 0 : (bl > max_live ? max_live : bl);
    }

    const uint16_t *Qb = Q_in + (long long)b * q_bs + (long long)h * q_hs + d;
    const uint16_t *Kb = K_in + (long long)b * k_bs + (long long)h * k_hs + d;
    const uint16_t *Vb = V_in + (long long)b * v_bs + (long long)h * v_hs + d;
    const long long out_base = (long long)bh * S * 128 + d;

    float sum_q = 0.0f, sum_k = 0.0f, sum_v = 0.0f;
    for (int r = 0; r < max_live; ++r) {
        const int gt = gt_base + r;
        const uint16_t qr = Qb[(long long)gt * q_ts];
        const uint16_t kr = Kb[(long long)gt * k_ts];
        const uint16_t vr = Vb[(long long)gt * v_ts];
        float qf, kf, vf;
        if (IS_BF16) {
            qf = sol_bf16_to_f32(qr);
            kf = sol_bf16_to_f32(kr);
            vf = sol_bf16_to_f32(vr);
            Q_fp16[out_base + (long long)gt * 128] = sol_clamp_f32_to_f16_u16(qf);
            K_fp16[out_base + (long long)gt * 128] = sol_clamp_f32_to_f16_u16(kf);
            V_fp16[out_base + (long long)gt * 128] = sol_clamp_f32_to_f16_u16(vf);
        } else {
            Q_fp16[out_base + (long long)gt * 128] = qr;
            K_fp16[out_base + (long long)gt * 128] = kr;
            V_fp16[out_base + (long long)gt * 128] = vr;
            qf = __half2float(*reinterpret_cast<const __half *>(&qr));
            kf = __half2float(*reinterpret_cast<const __half *>(&kr));
            vf = __half2float(*reinterpret_cast<const __half *>(&vr));
        }
        if (r < live_len) {
            sum_q += qf;
            sum_k += kf;
            sum_v += vf;
        }
    }

    const float inv_len = live_len > 0 ? (1.0f / (float)live_len) : 0.0f;
    const long long m_dst = ((long long)bh * NTB + blk) * 128 + d;
    Qm_fp16[m_dst] = sol_clamp_f32_to_f16_u16(sum_q * inv_len);
    Km_fp16[m_dst] = sol_clamp_f32_to_f16_u16(sum_k * inv_len);
    Vm_fp16[m_dst] = sol_clamp_f32_to_f16_u16(sum_v * inv_len);
}

// ============================================================================
// 3. Bitmask & CSR Route Builders on GPU
// ============================================================================
__global__ void __launch_bounds__(128, 4)
vf_sol_scores_to_bitmask_sm70_kernel(
    const float *__restrict__ scores,     // [H_slice, NTB, NTB]
    const float *__restrict__ thr,        // [H_slice, NTB]
    const int *__restrict__ block_len,    // [NTB] or NULL
    uint32_t *__restrict__ bitmask,       // [BH, NTB, mask_words]
    int *__restrict__ row_cnt,            // [BH, NTB]
    int h_offset, int H_slice, int NTB, int mask_words,
    int sink_b0, int sink_b1, int sink_q0, int sink_q1)
{
    const int q_blk = blockIdx.x;
    const int h_loc = blockIdx.y;
    if (q_blk >= NTB || h_loc >= H_slice) return;
    const int h_glb = h_offset + h_loc;
    const int row = h_glb * NTB + q_blk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t *bm_row = bitmask + (long long)row * mask_words;
    if (q_blk >= sink_q0 && q_blk < sink_q1) {
        for (int w = tid; w < mask_words; w += 128) {
            bm_row[w] = 0u;
        }
        if (tid == 0) row_cnt[row] = 0;
        return;
    }

    const float th = thr[h_loc * NTB + q_blk];
    const float *s_row = scores + ((long long)h_loc * NTB + q_blk) * NTB;
    __shared__ int s_warp_cnt[4];
    int my_cnt = 0;

    // 128 threads = 4 warps; each warp iteration processes 128 consecutive kb -> 4 words per step
    const int n_steps = (mask_words + 3) >> 2;
    for (int st = 0; st < n_steps; ++st) {
        const int word = st * 4 + warp;
        const int kb = word * 32 + lane;
        bool keep = false;
        if (kb < NTB) {
            bool live = (block_len == nullptr) || (block_len[kb] > 0);
            if (live) {
                keep = (kb == q_blk) || (kb >= sink_b0 && kb < sink_b1) || (s_row[kb] >= th);
            }
        }
        const unsigned mask32 = __ballot_sync(0xffffffff, keep);
        if (word < mask_words && lane == 0) {
            bm_row[word] = mask32;
            my_cnt += __popc(mask32);
        }
    }

    if (lane == 0) s_warp_cnt[warp] = my_cnt;
    __syncthreads();
    if (tid == 0) {
        row_cnt[row] = s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
    }
}

__global__ void __launch_bounds__(128, 4)
vf_sol_bitmask_to_csr_sm70_kernel(
    const uint32_t *__restrict__ bitmask, // [BH * NTB, mask_words]
    const int *__restrict__ row_ptr,      // [BH * NTB + 1]
    int *__restrict__ col_idx,            // [total_nnz]
    int NTB, int mask_words)
{
    const int q_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int row = bh * NTB + q_blk;
    const int start = row_ptr[row];
    const int end = row_ptr[row + 1];
    if (end <= start) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t *bm_row = bitmask + (long long)row * mask_words;

    __shared__ int s_out_pos;
    if (tid == 0) s_out_pos = start;
    __syncthreads();

    // Process 1 word per warp per step to preserve sorted column order cleanly with zero conflicts
    for (int w = 0; w < mask_words; w += 4) {
        const int word = w + warp;
        const int kb = word * 32 + lane;
        bool hit = false;
        if (word < mask_words && kb < NTB) {
            hit = ((bm_row[word] >> lane) & 1u) != 0u;
        }
        // Serialize across the 4 warps in order (w+0, w+1, w+2, w+3)
        for (int target_w = 0; target_w < 4; ++target_w) {
            if (warp == target_w && (w + target_w) < mask_words) {
                const unsigned m = __ballot_sync(0xffffffff, hit);
                const int w_cnt = __popc(m);
                int base = 0;
                if (lane == 0 && w_cnt > 0) {
                    base = s_out_pos;
                    s_out_pos = base + w_cnt;
                }
                base = __shfl_sync(0xffffffff, base, 0);
                if (hit) {
                    const unsigned lt_mask = (1u << lane) - 1u;
                    const int pos = base + __popc(m & lt_mask);
                    col_idx[pos] = kb;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 4. Native sm_70 HMMA.884 Block-Sparse + Centroid-Tail FlashAttention-2 (D = 128)
//    Br = 64, Bc = 64, 4 warps (128 threads), 40.0 KB SMEM -> 2 CTAs/SM, 0 spills!
// ============================================================================
template <bool IS_BF16_OUT, bool USE_TAIL>
__global__ void __launch_bounds__(128, 2)
vf_sol_fa2_sm70_d128_kernel(
    const uint16_t *__restrict__ Q,       // [BH, S, 128] FP16
    const uint16_t *__restrict__ K,       // [BH, S, 128] FP16
    const uint16_t *__restrict__ V,       // [BH, S, 128] FP16
    const uint16_t *__restrict__ Kc,      // [BH, NTB, 128] FP16
    const uint16_t *__restrict__ Vc,      // [BH, NTB, 128] FP16
    const uint32_t *__restrict__ bitmask, // [BH, NTB, mask_words]
    const int *__restrict__ row_ptr,      // [BH * NTB + 1]
    const int *__restrict__ col_idx,      // [total_nnz]
    const int *__restrict__ block_len,    // [NTB] or NULL
    uint16_t *__restrict__ O,             // [B, S, H, 128] or strided
    int H, int S, int NTB, int mask_words,
    int sink_q0, int sink_q1,
    long long o_bs, long long o_hs, long long o_rs,
    float scale_log2e)
{
    constexpr int BR = 64, BC = 64, D = 128;
    __shared__ __align__(16) half sQ[BR * D];   // 16 KB
    __shared__ __align__(16) half sKV[BC * D];  // 16 KB
    __shared__ __align__(16) half sP[BR * BC];  //  8 KB -> 40.0 KB total (2 CTAs/SM!)

    const int q_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b_idx = bh / H;
    const int h_idx = bh - b_idx * H;
    const int row = bh * NTB + q_blk;
    const int q_block = q_blk * BR;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, qp_r = qp & 1, qp_c = qp >> 1;
    const int hw = lane >> 4, t4 = lane & 3, odd = t4 & 1;

    const int a_row_local = qp_r * 8 + hw * 4 + t4;
    const int b_col_local = qp_c * 8 + hw * 4 + t4;
    const int w_row_base  = warp * 16;
    const int r0_local    = qp_r * 8 + hw * 4 + odd;
    const int r1_local    = r0_local + 2;
    const int c0_local    = qp_c * 8 + (t4 & 2);
    const int gr0         = q_block + w_row_base + r0_local;
    const int gr1         = q_block + w_row_base + r1_local;

    const long long head_s_off = (long long)bh * S * D;
    const long long head_c_off = (long long)bh * NTB * D;
    const uint16_t *Qb  = Q  + head_s_off;
    const uint16_t *Kb  = K  + head_s_off;
    const uint16_t *Vb  = V  + head_s_off;
    const uint16_t *Kcb = Kc + head_c_off;
    const uint16_t *Vcb = Vc + head_c_off;
    uint16_t *Ob        = O  + (long long)b_idx * o_bs + (long long)h_idx * o_hs;

    const int ld_r0 = tid >> 4, ld_c8 = tid & 15;
    const uint4 z4 = {0u, 0u, 0u, 0u};

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = ld_r0 + it * 8, gr = q_block + r;
        uint4 raw = (gr < S) ? __ldg(reinterpret_cast<const uint4 *>(Qb + (long long)gr * D + (ld_c8 << 3))) : z4;
        *reinterpret_cast<uint4 *>(sQ + r * D + (sol_swiz128(r, ld_c8) << 3)) = raw;
    }

    float accO[8][8];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
        for (int r = 0; r < 8; ++r) accO[nd][r] = 0.0f;

    float m0s = -1e30f, m1s = -1e30f;
    float l0  = 0.0f,   l1  = 0.0f;

    const int qr = w_row_base + a_row_local;
    const int pr0 = w_row_base + r0_local;
    const int pr1 = w_row_base + r1_local;
    half *p_r0 = sP + pr0 * BC;
    half *p_r1 = sP + pr1 * BC;
    const int v_col_c8 = (qp_c * 8 + hw * 4) >> 3;
    const int v_col_sub = (qp_c * 8 + hw * 4) & 7;
    const bool is_dense_q = (q_blk >= sink_q0 && q_blk < sink_q1);

    // ------------------------------------------------------------------------
    // Stage A: Centroid Tail for unrouted blocks (when USE_TAIL && !is_dense_q)
    // ------------------------------------------------------------------------
    if (USE_TAIL && !is_dense_q) {
        const uint32_t *bm_row = bitmask + (long long)row * mask_words;
        const int n_ct = (NTB + BC - 1) / BC;
        for (int ct = 0; ct < n_ct; ++ct) {
            const int c_base = ct * BC;
            const bool full_c = (c_base + BC <= NTB);
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = ld_r0 + it * 8, gc = c_base + r;
                uint4 raw = (full_c || gc < NTB) ? __ldg(reinterpret_cast<const uint4 *>(Kcb + (long long)gc * D + (ld_c8 << 3))) : z4;
                *reinterpret_cast<uint4 *>(sKV + r * D + (sol_swiz128(r, ld_c8) << 3)) = raw;
            }
            __syncthreads();

            float accS[4][8];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj)
#pragma unroll
                for (int r = 0; r < 8; ++r) accS[nj][r] = 0.0f;

#pragma unroll 1
            for (int c8 = 0; c8 < 16; ++c8) {
                const uint4 qf = *reinterpret_cast<const uint4 *>(sQ + qr * D + (sol_swiz128(qr, c8) << 3));
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const int kr = nj * 16 + b_col_local;
                    const uint4 kf = *reinterpret_cast<const uint4 *>(sKV + kr * D + (sol_swiz128(kr, c8) << 3));
                    sol_mma_m8n8k4_rc_f32(accS[nj], qf.x, qf.y, kf.x, kf.y);
                    sol_mma_m8n8k4_rc_f32(accS[nj], qf.z, qf.w, kf.z, kf.w);
                }
            }
            __syncthreads();

#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int r = ld_r0 + it * 8, gc = c_base + r;
                uint4 raw = (full_c || gc < NTB) ? __ldg(reinterpret_cast<const uint4 *>(Vcb + (long long)gc * D + (ld_c8 << 3))) : z4;
                *reinterpret_cast<uint4 *>(sKV + r * D + (sol_swiz128(r, ld_c8) << 3)) = raw;
            }

            // Weight unrouted centroids by log2(block_len) and mask routed/empty/OOB centroids
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int gc_base = c_base + nj * 16 + c0_local;
                const int cs[4] = { gc_base + 0, gc_base + 1, gc_base + 4, gc_base + 5 };
                float bias[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int gc = cs[k];
                    bool valid = (gc < NTB);
                    if (valid) {
                        const uint32_t w = bm_row[gc >> 5];
                        if ((w >> (gc & 31)) & 1u) valid = false;
                    }
                    int len = 0;
                    if (valid) {
                        const int max_l = min(64, S - gc * 64);
                        len = block_len ? min(max_l, max(0, block_len[gc])) : max_l;
                        if (len <= 0) valid = false;
                    }
                    bias[k] = valid ? __log2f((float)len) : -1e30f;
                }
                if (bias[0] > -1e20f) { accS[nj][0] = accS[nj][0] * scale_log2e + bias[0]; accS[nj][2] = accS[nj][2] * scale_log2e + bias[0]; }
                else { accS[nj][0] = -1e30f; accS[nj][2] = -1e30f; }
                if (bias[1] > -1e20f) { accS[nj][1] = accS[nj][1] * scale_log2e + bias[1]; accS[nj][3] = accS[nj][3] * scale_log2e + bias[1]; }
                else { accS[nj][1] = -1e30f; accS[nj][3] = -1e30f; }
                if (bias[2] > -1e20f) { accS[nj][4] = accS[nj][4] * scale_log2e + bias[2]; accS[nj][6] = accS[nj][6] * scale_log2e + bias[2]; }
                else { accS[nj][4] = -1e30f; accS[nj][6] = -1e30f; }
                if (bias[3] > -1e20f) { accS[nj][5] = accS[nj][5] * scale_log2e + bias[3]; accS[nj][7] = accS[nj][7] * scale_log2e + bias[3]; }
                else { accS[nj][5] = -1e30f; accS[nj][7] = -1e30f; }
            }

            float m0c = -1e30f, m1c = -1e30f;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                m0c = fmaxf(m0c, fmaxf(fmaxf(accS[nj][0], accS[nj][1]), fmaxf(accS[nj][4], accS[nj][5])));
                m1c = fmaxf(m1c, fmaxf(fmaxf(accS[nj][2], accS[nj][3]), fmaxf(accS[nj][6], accS[nj][7])));
            }
            m0c = fmaxf(m0c, __shfl_xor_sync(0xffffffff, m0c, 2));
            m0c = fmaxf(m0c, __shfl_xor_sync(0xffffffff, m0c, 8));
            m1c = fmaxf(m1c, __shfl_xor_sync(0xffffffff, m1c, 2));
            m1c = fmaxf(m1c, __shfl_xor_sync(0xffffffff, m1c, 8));

            const bool v0 = (m0c > -1e20f);
            const bool v1 = (m1c > -1e20f);
            const float m0n = v0 ? fmaxf(m0s, m0c) : m0s;
            const float m1n = v1 ? fmaxf(m1s, m1c) : m1s;
            const float a0  = !v0 ? 1.0f : ((m0s > -1e20f) ? exp2f(m0s - m0n) : 0.0f);
            const float a1  = !v1 ? 1.0f : ((m1s > -1e20f) ? exp2f(m1s - m1n) : 0.0f);

            if (v0 || v1) {
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    accO[nd][0] *= a0; accO[nd][1] *= a0; accO[nd][4] *= a0; accO[nd][5] *= a0;
                    accO[nd][2] *= a1; accO[nd][3] *= a1; accO[nd][6] *= a1; accO[nd][7] *= a1;
                }
            }

            float l0c = 0.0f, l1c = 0.0f;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const float p0 = (v0 && accS[nj][0] > -1e20f) ? exp2f(accS[nj][0] - m0n) : 0.0f;
                const float p1 = (v0 && accS[nj][1] > -1e20f) ? exp2f(accS[nj][1] - m0n) : 0.0f;
                const float p4 = (v0 && accS[nj][4] > -1e20f) ? exp2f(accS[nj][4] - m0n) : 0.0f;
                const float p5 = (v0 && accS[nj][5] > -1e20f) ? exp2f(accS[nj][5] - m0n) : 0.0f;
                l0c += (p0 + p1) + (p4 + p5);
                const float p2 = (v1 && accS[nj][2] > -1e20f) ? exp2f(accS[nj][2] - m1n) : 0.0f;
                const float p3 = (v1 && accS[nj][3] > -1e20f) ? exp2f(accS[nj][3] - m1n) : 0.0f;
                const float p6 = (v1 && accS[nj][6] > -1e20f) ? exp2f(accS[nj][6] - m1n) : 0.0f;
                const float p7 = (v1 && accS[nj][7] > -1e20f) ? exp2f(accS[nj][7] - m1n) : 0.0f;
                l1c += (p2 + p3) + (p6 + p7);
                const int pc_c8 = (nj * 16 + c0_local) >> 3;
                const int pc_sub = c0_local & 7;
                const int sw0 = (sol_swiz64(pr0, pc_c8) << 3) + pc_sub;
                const int sw1 = (sol_swiz64(pr1, pc_c8) << 3) + pc_sub;
                *reinterpret_cast<unsigned *>(p_r0 + sw0 + 0) = sol_pack_h2(p0, p1);
                *reinterpret_cast<unsigned *>(p_r0 + sw0 + 4) = sol_pack_h2(p4, p5);
                *reinterpret_cast<unsigned *>(p_r1 + sw1 + 0) = sol_pack_h2(p2, p3);
                *reinterpret_cast<unsigned *>(p_r1 + sw1 + 4) = sol_pack_h2(p6, p7);
            }
            l0c += __shfl_xor_sync(0xffffffff, l0c, 2);
            l0c += __shfl_xor_sync(0xffffffff, l0c, 8);
            l1c += __shfl_xor_sync(0xffffffff, l1c, 2);
            l1c += __shfl_xor_sync(0xffffffff, l1c, 8);
            if (v0) { l0 = l0 * a0 + l0c; m0s = m0n; }
            if (v1) { l1 = l1 * a1 + l1c; m1s = m1n; }
            __syncthreads();

#pragma unroll 1
            for (int c8 = 0; c8 < 8; ++c8) {
                const int pk = c8 << 3;
                const uint4 pf = *reinterpret_cast<const uint4 *>(sP + qr * BC + (sol_swiz64(qr, c8) << 3));
                const int vk0 = pk + t4, vk1 = pk + 4 + t4;
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    const int vc8 = nd * 2 + v_col_c8;
                    const uint2 vf0 = *reinterpret_cast<const uint2 *>(sKV + vk0 * D + (sol_swiz128(vk0, vc8) << 3) + v_col_sub);
                    const uint2 vf1 = *reinterpret_cast<const uint2 *>(sKV + vk1 * D + (sol_swiz128(vk1, vc8) << 3) + v_col_sub);
                    sol_mma_m8n8k4_rr_f32(accO[nd], pf.x, pf.y, vf0.x, vf0.y);
                    sol_mma_m8n8k4_rr_f32(accO[nd], pf.z, pf.w, vf1.x, vf1.y);
                }
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Stage B: Exact Routed Key Blocks (or All Live Blocks for dense sink_q)
    // ------------------------------------------------------------------------
    const int p_start = is_dense_q ? 0 : row_ptr[row];
    const int p_end   = is_dense_q ? NTB : row_ptr[row + 1];

    for (int p = p_start; p < p_end; ++p) {
        const int kb = is_dense_q ? p : col_idx[p];
        const int kv_base = kb * BC;
        const int max_l = min(64, S - kv_base);
        const int len = block_len ? min(max_l, max(0, block_len[kb])) : max_l;
        if (len <= 0) continue;
        const bool full_kv = (len == 64);

#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = ld_r0 + it * 8, gr = kv_base + r;
            uint4 raw = (full_kv || r < len) ? __ldg(reinterpret_cast<const uint4 *>(Kb + (long long)gr * D + (ld_c8 << 3))) : z4;
            *reinterpret_cast<uint4 *>(sKV + r * D + (sol_swiz128(r, ld_c8) << 3)) = raw;
        }
        __syncthreads();

        float accS[4][8];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
#pragma unroll
            for (int r = 0; r < 8; ++r) accS[nj][r] = 0.0f;

#pragma unroll 1
        for (int c8 = 0; c8 < 16; ++c8) {
            const uint4 qf = *reinterpret_cast<const uint4 *>(sQ + qr * D + (sol_swiz128(qr, c8) << 3));
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int kr = nj * 16 + b_col_local;
                const uint4 kf = *reinterpret_cast<const uint4 *>(sKV + kr * D + (sol_swiz128(kr, c8) << 3));
                sol_mma_m8n8k4_rc_f32(accS[nj], qf.x, qf.y, kf.x, kf.y);
                sol_mma_m8n8k4_rc_f32(accS[nj], qf.z, qf.w, kf.z, kf.w);
            }
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = ld_r0 + it * 8, gr = kv_base + r;
            uint4 raw = (full_kv || r < len) ? __ldg(reinterpret_cast<const uint4 *>(Vb + (long long)gr * D + (ld_c8 << 3))) : z4;
            *reinterpret_cast<uint4 *>(sKV + r * D + (sol_swiz128(r, ld_c8) << 3)) = raw;
        }

#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
#pragma unroll
            for (int r = 0; r < 8; ++r) accS[nj][r] *= scale_log2e;
        }

        if (!full_kv) {
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int lc = nj * 16 + c0_local;
                if (lc + 0 >= len) { accS[nj][0] = -1e30f; accS[nj][2] = -1e30f; }
                if (lc + 1 >= len) { accS[nj][1] = -1e30f; accS[nj][3] = -1e30f; }
                if (lc + 4 >= len) { accS[nj][4] = -1e30f; accS[nj][6] = -1e30f; }
                if (lc + 5 >= len) { accS[nj][5] = -1e30f; accS[nj][7] = -1e30f; }
            }
        }

        float m0c = -1e30f, m1c = -1e30f;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            m0c = fmaxf(m0c, fmaxf(fmaxf(accS[nj][0], accS[nj][1]), fmaxf(accS[nj][4], accS[nj][5])));
            m1c = fmaxf(m1c, fmaxf(fmaxf(accS[nj][2], accS[nj][3]), fmaxf(accS[nj][6], accS[nj][7])));
        }
        m0c = fmaxf(m0c, __shfl_xor_sync(0xffffffff, m0c, 2));
        m0c = fmaxf(m0c, __shfl_xor_sync(0xffffffff, m0c, 8));
        m1c = fmaxf(m1c, __shfl_xor_sync(0xffffffff, m1c, 2));
        m1c = fmaxf(m1c, __shfl_xor_sync(0xffffffff, m1c, 8));

        const bool v0 = (m0c > -1e20f);
        const bool v1 = (m1c > -1e20f);
        const float m0n = v0 ? fmaxf(m0s, m0c) : m0s;
        const float m1n = v1 ? fmaxf(m1s, m1c) : m1s;
        const float a0  = !v0 ? 1.0f : ((m0s > -1e20f) ? exp2f(m0s - m0n) : 0.0f);
        const float a1  = !v1 ? 1.0f : ((m1s > -1e20f) ? exp2f(m1s - m1n) : 0.0f);

#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            accO[nd][0] *= a0; accO[nd][1] *= a0; accO[nd][4] *= a0; accO[nd][5] *= a0;
            accO[nd][2] *= a1; accO[nd][3] *= a1; accO[nd][6] *= a1; accO[nd][7] *= a1;
        }

        float l0c = 0.0f, l1c = 0.0f;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const float p0 = (v0 && accS[nj][0] > -1e20f) ? exp2f(accS[nj][0] - m0n) : 0.0f;
            const float p1 = (v0 && accS[nj][1] > -1e20f) ? exp2f(accS[nj][1] - m0n) : 0.0f;
            const float p4 = (v0 && accS[nj][4] > -1e20f) ? exp2f(accS[nj][4] - m0n) : 0.0f;
            const float p5 = (v0 && accS[nj][5] > -1e20f) ? exp2f(accS[nj][5] - m0n) : 0.0f;
            l0c += (p0 + p1) + (p4 + p5);
            const float p2 = (v1 && accS[nj][2] > -1e20f) ? exp2f(accS[nj][2] - m1n) : 0.0f;
            const float p3 = (v1 && accS[nj][3] > -1e20f) ? exp2f(accS[nj][3] - m1n) : 0.0f;
            const float p6 = (v1 && accS[nj][6] > -1e20f) ? exp2f(accS[nj][6] - m1n) : 0.0f;
            const float p7 = (v1 && accS[nj][7] > -1e20f) ? exp2f(accS[nj][7] - m1n) : 0.0f;
            l1c += (p2 + p3) + (p6 + p7);
            const int pc_c8 = (nj * 16 + c0_local) >> 3;
            const int pc_sub = c0_local & 7;
            const int sw0 = (sol_swiz64(pr0, pc_c8) << 3) + pc_sub;
            const int sw1 = (sol_swiz64(pr1, pc_c8) << 3) + pc_sub;
            *reinterpret_cast<unsigned *>(p_r0 + sw0 + 0) = sol_pack_h2(p0, p1);
            *reinterpret_cast<unsigned *>(p_r0 + sw0 + 4) = sol_pack_h2(p4, p5);
            *reinterpret_cast<unsigned *>(p_r1 + sw1 + 0) = sol_pack_h2(p2, p3);
            *reinterpret_cast<unsigned *>(p_r1 + sw1 + 4) = sol_pack_h2(p6, p7);
        }
        l0c += __shfl_xor_sync(0xffffffff, l0c, 2);
        l0c += __shfl_xor_sync(0xffffffff, l0c, 8);
        l1c += __shfl_xor_sync(0xffffffff, l1c, 2);
        l1c += __shfl_xor_sync(0xffffffff, l1c, 8);
        if (v0) { l0 = l0 * a0 + l0c; m0s = m0n; }
        if (v1) { l1 = l1 * a1 + l1c; m1s = m1n; }
        __syncthreads();

#pragma unroll 1
        for (int c8 = 0; c8 < 8; ++c8) {
            const int pk = c8 << 3;
            const uint4 pf = *reinterpret_cast<const uint4 *>(sP + qr * BC + (sol_swiz64(qr, c8) << 3));
            const int vk0 = pk + t4, vk1 = pk + 4 + t4;
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int vc8 = nd * 2 + v_col_c8;
                const uint2 vf0 = *reinterpret_cast<const uint2 *>(sKV + vk0 * D + (sol_swiz128(vk0, vc8) << 3) + v_col_sub);
                const uint2 vf1 = *reinterpret_cast<const uint2 *>(sKV + vk1 * D + (sol_swiz128(vk1, vc8) << 3) + v_col_sub);
                sol_mma_m8n8k4_rr_f32(accO[nd], pf.x, pf.y, vf0.x, vf0.y);
                sol_mma_m8n8k4_rr_f32(accO[nd], pf.z, pf.w, vf1.x, vf1.y);
            }
        }
        __syncthreads();
    }

    const float il0 = (l0 > 0.0f) ? (1.0f / fmaxf(l0, 1e-20f)) : 0.0f;
    const float il1 = (l1 > 0.0f) ? (1.0f / fmaxf(l1, 1e-20f)) : 0.0f;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int col = nd * 16 + c0_local;
        if (gr0 < S) {
            *reinterpret_cast<unsigned *>(Ob + (long long)gr0 * o_rs + col + 0) = sol_pack_out2(accO[nd][0] * il0, accO[nd][1] * il0, IS_BF16_OUT);
            *reinterpret_cast<unsigned *>(Ob + (long long)gr0 * o_rs + col + 4) = sol_pack_out2(accO[nd][4] * il0, accO[nd][5] * il0, IS_BF16_OUT);
        }
        if (gr1 < S) {
            *reinterpret_cast<unsigned *>(Ob + (long long)gr1 * o_rs + col + 0) = sol_pack_out2(accO[nd][2] * il1, accO[nd][3] * il1, IS_BF16_OUT);
            *reinterpret_cast<unsigned *>(Ob + (long long)gr1 * o_rs + col + 4) = sol_pack_out2(accO[nd][6] * il1, accO[nd][7] * il1, IS_BF16_OUT);
        }
    }
}

// ============================================================================
// Exported C Entry Points
// ============================================================================
extern "C" __declspec(dllexport)
int vf_sol_qkv_produce_sm70(
    const void *qkv_bf16, const void *fab_f32,
    const void *qw_bf16, const void *kw_bf16, const void *block_len,
    void *Q_fp16, void *K_fp16, void *V_fp16,
    void *Qm_fp16, void *Km_fp16, void *Vm_fp16,
    int t0, int M, int S, int H, int rot, float eps, void *stream_ptr)
{
    if (M <= 0 || S <= 0 || H <= 0 || (t0 & 63) != 0 || rot <= 0 || rot > 128 || (rot & 1) != 0) return -1;
    const int n_blks = (M + 63) >> 6;
    dim3 g(n_blks, H, 1), b(128, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    vf_sol_qkv_produce_sm70_kernel<<<g, b, 0, st>>>(
        (const uint16_t *)qkv_bf16, (const float *)fab_f32,
        (const uint16_t *)qw_bf16, (const uint16_t *)kw_bf16, (const int *)block_len,
        (uint16_t *)Q_fp16, (uint16_t *)K_fp16, (uint16_t *)V_fp16,
        (uint16_t *)Qm_fp16, (uint16_t *)Km_fp16, (uint16_t *)Vm_fp16,
        t0, M, S, H, rot, eps);
    return (int)cudaPeekAtLastError();
}

extern "C" __declspec(dllexport)
int vf_sol_prep_qkv_sm70(
    const void *Q_in, const void *K_in, const void *V_in, const void *block_len,
    void *Q_fp16, void *K_fp16, void *V_fp16,
    void *Qm_fp16, void *Km_fp16, void *Vm_fp16,
    int B, int S, int H, int is_bf16,
    long long q_bs, long long q_ts, long long q_hs,
    long long k_bs, long long k_ts, long long k_hs,
    long long v_bs, long long v_ts, long long v_hs,
    void *stream_ptr)
{
    if (B <= 0 || S <= 0 || H <= 0 || B * H > 65535) return -1;
    const int NTB = (S + 63) >> 6;
    dim3 g(NTB, B * H, 1), b(128, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    if (is_bf16) {
        vf_sol_prep_qkv_sm70_kernel<true><<<g, b, 0, st>>>(
            (const uint16_t *)Q_in, (const uint16_t *)K_in, (const uint16_t *)V_in, (const int *)block_len,
            (uint16_t *)Q_fp16, (uint16_t *)K_fp16, (uint16_t *)V_fp16,
            (uint16_t *)Qm_fp16, (uint16_t *)Km_fp16, (uint16_t *)Vm_fp16,
            H, S, NTB, q_bs, q_ts, q_hs, k_bs, k_ts, k_hs, v_bs, v_ts, v_hs);
    } else {
        vf_sol_prep_qkv_sm70_kernel<false><<<g, b, 0, st>>>(
            (const uint16_t *)Q_in, (const uint16_t *)K_in, (const uint16_t *)V_in, (const int *)block_len,
            (uint16_t *)Q_fp16, (uint16_t *)K_fp16, (uint16_t *)V_fp16,
            (uint16_t *)Qm_fp16, (uint16_t *)Km_fp16, (uint16_t *)Vm_fp16,
            H, S, NTB, q_bs, q_ts, q_hs, k_bs, k_ts, k_hs, v_bs, v_ts, v_hs);
    }
    return (int)cudaPeekAtLastError();
}

extern "C" __declspec(dllexport)
int vf_sol_scores_to_bitmask_sm70(
    const void *scores, const void *thr, const void *block_len,
    void *bitmask, void *row_cnt,
    int h_offset, int H_slice, int NTB, int mask_words,
    int sink_b0, int sink_b1, int sink_q0, int sink_q1,
    void *stream_ptr)
{
    if (H_slice <= 0 || NTB <= 0 || mask_words <= 0) return -1;
    dim3 g(NTB, H_slice, 1), b(128, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    vf_sol_scores_to_bitmask_sm70_kernel<<<g, b, 0, st>>>(
        (const float *)scores, (const float *)thr, (const int *)block_len,
        (uint32_t *)bitmask, (int *)row_cnt,
        h_offset, H_slice, NTB, mask_words,
        sink_b0, sink_b1, sink_q0, sink_q1);
    return (int)cudaPeekAtLastError();
}

extern "C" __declspec(dllexport)
int vf_sol_bitmask_to_csr_sm70(
    const void *bitmask, const void *row_ptr, void *col_idx,
    int BH, int NTB, int mask_words, void *stream_ptr)
{
    if (BH <= 0 || NTB <= 0 || mask_words <= 0 || BH > 65535) return -1;
    dim3 g(NTB, BH, 1), b(128, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    vf_sol_bitmask_to_csr_sm70_kernel<<<g, b, 0, st>>>(
        (const uint32_t *)bitmask, (const int *)row_ptr, (int *)col_idx,
        NTB, mask_words);
    return (int)cudaPeekAtLastError();
}

extern "C" __declspec(dllexport)
int vf_sol_fa2_sm70_d128(
    const void *Q, const void *K, const void *V,
    const void *Kc, const void *Vc,
    const void *bitmask, const void *row_ptr, const void *col_idx,
    const void *block_len, void *O,
    int B, int H, int S, int NTB, int mask_words,
    int sink_q0, int sink_q1,
    long long o_bs, long long o_hs, long long o_rs,
    int is_bf16_out, int use_tail, float scale, void *stream_ptr)
{
    if (B <= 0 || H <= 0 || S <= 0 || NTB <= 0 || B * H > 65535) return -1;
    const int BH = B * H;
    const float sc_log2e = scale * 1.4426950408889634f;
    dim3 g(NTB, BH, 1), b(128, 1, 1);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    static std::atomic<uint32_t> m00{0}, m01{0}, m10{0}, m11{0};
    if (is_bf16_out) {
        if (use_tail) {
            sol_ensure_carveout_100(vf_sol_fa2_sm70_d128_kernel<true, true>, m11);
            vf_sol_fa2_sm70_d128_kernel<true, true><<<g, b, 0, st>>>(
                (const uint16_t *)Q, (const uint16_t *)K, (const uint16_t *)V,
                (const uint16_t *)Kc, (const uint16_t *)Vc,
                (const uint32_t *)bitmask, (const int *)row_ptr, (const int *)col_idx,
                (const int *)block_len, (uint16_t *)O,
                H, S, NTB, mask_words, sink_q0, sink_q1, o_bs, o_hs, o_rs, sc_log2e);
        } else {
            sol_ensure_carveout_100(vf_sol_fa2_sm70_d128_kernel<true, false>, m10);
            vf_sol_fa2_sm70_d128_kernel<true, false><<<g, b, 0, st>>>(
                (const uint16_t *)Q, (const uint16_t *)K, (const uint16_t *)V,
                (const uint16_t *)Kc, (const uint16_t *)Vc,
                (const uint32_t *)bitmask, (const int *)row_ptr, (const int *)col_idx,
                (const int *)block_len, (uint16_t *)O,
                H, S, NTB, mask_words, sink_q0, sink_q1, o_bs, o_hs, o_rs, sc_log2e);
        }
    } else {
        if (use_tail) {
            sol_ensure_carveout_100(vf_sol_fa2_sm70_d128_kernel<false, true>, m01);
            vf_sol_fa2_sm70_d128_kernel<false, true><<<g, b, 0, st>>>(
                (const uint16_t *)Q, (const uint16_t *)K, (const uint16_t *)V,
                (const uint16_t *)Kc, (const uint16_t *)Vc,
                (const uint32_t *)bitmask, (const int *)row_ptr, (const int *)col_idx,
                (const int *)block_len, (uint16_t *)O,
                H, S, NTB, mask_words, sink_q0, sink_q1, o_bs, o_hs, o_rs, sc_log2e);
        } else {
            sol_ensure_carveout_100(vf_sol_fa2_sm70_d128_kernel<false, false>, m00);
            vf_sol_fa2_sm70_d128_kernel<false, false><<<g, b, 0, st>>>(
                (const uint16_t *)Q, (const uint16_t *)K, (const uint16_t *)V,
                (const uint16_t *)Kc, (const uint16_t *)Vc,
                (const uint32_t *)bitmask, (const int *)row_ptr, (const int *)col_idx,
                (const int *)block_len, (uint16_t *)O,
                H, S, NTB, mask_words, sink_q0, sink_q1, o_bs, o_hs, o_rs, sc_log2e);
        }
    }
    return (int)cudaPeekAtLastError();
}
