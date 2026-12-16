// Loads that say to the cache how much to fetch with them: `.L2::64B` and `.L2::128B` of PTX,
// which sm_75 machine code has as LTC64B and LTC128B on LDG and LD (CUTLASS and cuBLAS put them on
// the loads of their matrix products). sm_70 has no such thing to say: the sm_70 build of this
// file has the same loads without it, which is what the translation must give. With the other
// modifiers of a load that both architectures have: .CONSTANT (`.nc`), .STRONG.GPU
// (`.relaxed.gpu`), .EL (`.L1::evict_last`), 16, 64 and 128 bits, a generic address, an address
// with a uniform part, loads under guards. For the differential test of the translator
// (diffrun.c), which also computes each result on the CPU.
//   toolkits/cuda-12.9.2/bin/nvcc -arch=sm_70 -O3 -cubin -o k_hints.sm70.cubin k_hints.cu
//   toolkits/cuda-13.5.0/bin/nvcc -arch=sm_75 -O3 -cubin -o k_hints.sm75.cubin k_hints.cu
#include <stdint.h>
#define I (blockIdx.x * blockDim.x + threadIdx.x)

#if __CUDA_ARCH__ >= 750
#define L2_64 ".L2::64B"
#define L2_128 ".L2::128B"
#else
#define L2_64 ""
#define L2_128 ""
#endif

// LDG.E.LTC128B, LDG.E.LTC128B.CONSTANT, LDG.E.EL.LTC128B
__device__ __forceinline__ uint32_t ld_l2(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global" L2_128 ".u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_nc(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc" L2_128 ".u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_last(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_last" L2_128 ".u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
// LDG.E.LTC128B.128, LDG.E.LTC128B.64.CONSTANT
__device__ __forceinline__ uint4 ld_v4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global" L2_128 ".v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld_nc_v2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.nc" L2_128 ".v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
// LDG.E.LTC64B.U16, LDG.E.LTC128B.STRONG.GPU
__device__ __forceinline__ uint16_t ld_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global" L2_64 ".u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global" L2_128 ".u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
// LD.E.LTC128B: a generic address
__device__ __forceinline__ uint32_t ld_generic(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld" L2_128 ".u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

extern "C" __global__ void k_hint_gather(uint32_t* out, const uint32_t* a, const uint32_t* b, int n) {
    int i = I;
    if (i < n)
        out[i] = ld_l2(a + (b[i] & (n - 1))) * 2u + (ld_nc(a + ((i * 7) & (n - 1))) ^ ld_last(a + ((i * 3) & (n - 1))));
}

extern "C" __global__ void k_hint_wide(uint32_t* out, const uint32_t* a, int n) {
    int i = I;
    if (i < n / 4) {
        uint4 v = ld_v4((const uint4*)a + i);
        uint2 w = ld_nc_v2((const uint2*)a + ((i * 5) & (n / 2 - 1)));
        out[i] = v.x + v.y * 3u + v.z * 5u + v.w * 7u + (w.x ^ w.y);
    }
}

// `a` has 2 n halves.
extern "C" __global__ void k_hint_small(uint32_t* out, const uint16_t* a, const uint32_t* b, int n) {
    int i = I;
    if (i < n) out[i] = ld_u16(a + ((i * 11) & (2 * n - 1))) * 3u + ld_relaxed(b + ((i * 13) & (n - 1)));
}

// Shared memory or global memory, as `which` says, through the same generic load. Blocks of 256.
extern "C" __global__ void k_hint_generic(uint32_t* out, const uint32_t* a, int n, int which) {
    __shared__ uint32_t s[256];
    s[threadIdx.x & 255] = threadIdx.x * 3u + 1u;
    __syncthreads();
    int i = I;
    const uint32_t* p = which ? a + ((i * 9) & (n - 1)) : s + ((threadIdx.x * 5) & 255);
    if (i < n) out[i] = ld_generic(p) + 1u;
}

// The loads of a product of tiles: four at a time, each under its guard.
extern "C" __global__ void k_hint_tiles(uint32_t* out, const uint32_t* a, int n, int k) {
    int i = I;
    uint32_t acc = 0;
    for (int t = 0; t < k; t += 4) {
        uint32_t x0 = t + 0 < k ? ld_nc(a + ((i + 0 + t * 33) & (n - 1))) : 0u;
        uint32_t x1 = t + 1 < k ? ld_nc(a + ((i + 1 + t * 33) & (n - 1))) : 0u;
        uint32_t x2 = t + 2 < k ? ld_nc(a + ((i + 2 + t * 33) & (n - 1))) : 0u;
        uint32_t x3 = t + 3 < k ? ld_nc(a + ((i + 3 + t * 33) & (n - 1))) : 0u;
        acc = acc * 3u + x0 + x1 * 2u + x2 * 3u + x3 * 4u;
    }
    if (i < n) out[i] = acc;
}

// Rows of 1,024 bytes, at an offset that each thread reads from `b`: the row is a uniform
// value, so the address has a uniform part ([R.64+UR]). `k` rows at most 63.
extern "C" __global__ void k_hint_rows(uint32_t* out, const uint32_t* a, const uint32_t* b, int k) {
    int64_t offset = (int64_t)(b[threadIdx.x] & 255) * 4;
    uint32_t acc = 0;
    for (int t = 0; t < k; t++) acc = acc * 5u + ld_l2((const uint32_t*)((const char*)a + t * 1024 + offset));
    out[I] = acc;
}
