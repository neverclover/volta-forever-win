// Kernels of the bf16 cuBLAS runtime (crates/vf-fwdgen/bf16tc/runtime.c): exact power-of-two scaling of bf16
// operands to fp16 under the strict check, the epilogue over fixed k-slice partials, the fallback
// for the rows and columns that fail the check, and the skinny path. docs/emulations.md, "cuBLAS
// bf16 paths", states the arithmetic.
//
// Built by scripts/build-bf16-kernels.sh into kernels.fatbin (sm_70 machine code only), which is
// checked in with kernels.manifest. The source uses no routine of NVIDIA's headers: conversions are
// written here, and every rounding operation is an explicitly rounded one (__fmaf_rn, __fmul_rn,
// __fadd_rn, cvt.rn), so that no rounding is the compiler's choice (the build adds -fmad=false).
// What nvcc's forced cuda_runtime.h provides and is used here is one instruction each: __ldg,
// __shfl_xor_sync, __any_sync, atomicAdd (to append to the lists of failed vectors, whose order
// does not matter, to add a call's figures to the counters of the exit report, and in verify mode
// to count the elements that differ), atomicCAS and __threadfence (verify mode: the first element
// that differs, the last block of a comparison), __uint_as_float, __float_as_uint. No module
// variable: the counters are the runtime's memory, passed with the call.
#include "abi.h"

// Controls (tests/gpu/forward-bf16.sh builds them apart, never into kernels.fatbin): each breaks one
// property so that the test of that property can be seen to fail.
#if defined(VF_KERNEL_CONTROL_MULADD)  // the chains as separate multiply and add
#define CHAIN(a, b, acc) __fadd_rn(__fmul_rn((a), (b)), (acc))
#else  // one fused multiply-add per term: the product is exact, one rounding per step
#define CHAIN(a, b, acc) __fmaf_rn((a), (b), (acc))
#endif

static __device__ __forceinline__ unsigned umax32(unsigned a, unsigned b) { return a > b ? a : b; }
static __device__ __forceinline__ int imin32(int a, int b) { return a < b ? a : b; }
static __device__ __forceinline__ int imax32(int a, int b) { return a > b ? a : b; }
static __device__ __forceinline__ int cdiv(int a, int b) { return (a + b - 1) / b; }

static __device__ __forceinline__ const void *ldg_cptr(const void *const *p)
{
    return reinterpret_cast<const void *>(__ldg(reinterpret_cast<const unsigned long long *>(p)));
}
static __device__ __forceinline__ void *ldg_mptr(void *const *p)
{
    return reinterpret_cast<void *>(__ldg(reinterpret_cast<const unsigned long long *>(p)));
}

static __device__ __forceinline__ unsigned warp_max_u(unsigned x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = umax32(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// bf16 to fp32: exact (the fp32 value with the same 16 high bits).
static __device__ __forceinline__ float bf2f(unsigned b) { return __uint_as_float(b << 16); }

// fp32 to bf16, rounded to nearest even; every NaN becomes 0x7fff (what cuBLAS 12.9 writes on
// this GPU; tests/gpu/forward/bf16-arith.c).
static __device__ __forceinline__ unsigned short f2bf(float v)
{
    const unsigned u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// fp32 to fp16 rounded to nearest even, and fp16 to fp32 (exact): the hardware conversions.
static __device__ __forceinline__ unsigned short f2h_rn(float y)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(y));
    return h;
}
static __device__ __forceinline__ float h2f(unsigned short h)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// 2^s as a normal fp32 (s in [-126, 127]).
static __device__ __forceinline__ float pow2f(int s) { return __uint_as_float((unsigned)(s + 127) << 23); }

static __device__ __forceinline__ uint4 zero4()
{
    uint4 z;
    z.x = z.y = z.z = z.w = 0u;
    return z;
}

// Strict check of one element: returns 1 unless the bf16 value (bits b) times the power of two
// `scale` is exactly an fp16. Within the exponent window the product is exact in fp32 (no fp32
// underflow), so comparing the fp16 round trip with it is exact; a nonzero value must not
// become zero.
static __device__ __forceinline__ unsigned conv1(unsigned b, float scale, unsigned short &h)
{
    const float y = __fmul_rn(bf2f(b), scale);
    h = f2h_rn(y);
    const float back = h2f(h);
    return (unsigned)(back != y) | (unsigned)(((b & 0x7fffu) != 0u) & (back == 0.0f));
}

static __device__ __forceinline__ unsigned conv2(unsigned w, float scale, unsigned &out)
{
    unsigned short h0, h1;
    const unsigned bad = conv1(w & 0xffffu, scale, h0) | conv1(w >> 16, scale, h1);
    out = (unsigned)h0 | ((unsigned)h1 << 16);
    return bad;
}

static __device__ __forceinline__ unsigned absmax2(unsigned w) { return umax32(w & 0x7fffu, (w >> 16) & 0x7fffu); }

// From the largest |bits| of a vector: 1 if it fails before conversion (inf/NaN present, maximum
// subnormal, or exponent outside the window [-24, 31]); else e = exponent of the maximum
// (15 for an all-zero vector, which converts exactly with scale 1).
static __device__ __forceinline__ int classify(unsigned mx, int &e)
{
    e = 15;
    if (mx >= 0x7f80u) return 1;   // an infinity or a NaN
    if (mx == 0u) return 0;        // all elements are zeros
    const int bexp = (int)(mx >> 7);
    if (bexp == 0) return 1;       // subnormal maximum: exponent below -126
    e = bexp - 127;
    return (e < -24) | (e > 31);
}

// The call's list of failed vectors gets each one once: a segment scaled again (the rows of op(A), at each
// chunk of columns) comes without a count.
static __device__ __forceinline__ void finish(const VfSeg &s, int v, int bad, int e)
{
    s.e[v] = bad ? VF_BF16_SENT : e;
    if (bad && s.count) {
        const int pos = atomicAdd(s.count, 1);
        if (pos >= 0 && pos < s.lim) s.list[pos] = s.base + v;
    }
}

// Vectors contiguous along k: one warp per vector, two passes (maximum, then convert + check).
static __device__ __forceinline__ void scale_contig(const VfSeg &s, int blk, const VfScaleArgs &a)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blk * 8 + warp;
    if (v >= s.R) return;
    const unsigned short *p = s.src + (long long)v * s.vstride;
    unsigned short *q = s.dst + (long long)v * s.dvstride;
    const int k = a.k, kp = a.kp;
    const int k8 = s.vec ? (k & ~7) : 0;
    unsigned mx = 0;
    if (s.vec) {
        const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
        for (int i = lane; i < (k8 >> 3); i += 32) {
            const uint4 w = __ldg(p4 + i);
            mx = umax32(mx, umax32(umax32(absmax2(w.x), absmax2(w.y)), umax32(absmax2(w.z), absmax2(w.w))));
        }
    }
    for (int l = k8 + lane; l < k; l += 32) mx = umax32(mx, (unsigned)__ldg(p + l) & 0x7fffu);
    mx = warp_max_u(mx);
    int e;
    int bad = classify(mx, e);
    if (bad) {
        for (int l = lane; l < kp; l += 32) q[l] = 0;
    } else {
        const float scale = pow2f(15 - e);
        unsigned badl = 0;
        if (s.vec) {
            const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
            uint4 *q4 = reinterpret_cast<uint4 *>(q);
            for (int i = lane; i < (k8 >> 3); i += 32) {
                const uint4 w = __ldg(p4 + i);
                uint4 o;
                badl |= conv2(w.x, scale, o.x) | conv2(w.y, scale, o.y) | conv2(w.z, scale, o.z) |
                        conv2(w.w, scale, o.w);
                q4[i] = o;
            }
        }
        for (int l = k8 + lane; l < k; l += 32) {
            unsigned short h;
            badl |= conv1(__ldg(p + l), scale, h);
            q[l] = h;
        }
        for (int l = k + lane; l < kp; l += 32) q[l] = 0;
        bad = __any_sync(0xffffffffu, badl != 0u);
    }
    if (lane == 0) finish(s, v, bad, e);
}

// Vectors strided along k (unit stride between vectors): a block takes 64 vectors, its 8 warps
// split k; maxima and failures are reduced through shared memory.
static __device__ __forceinline__ void scale_strided(const VfSeg &s, int blk, const VfScaleArgs &a)
{
    __shared__ unsigned sred[8][64];
    __shared__ float sscale[64];
    __shared__ int sexp[64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v0 = blk * 64;
    const int va = v0 + lane, vb = v0 + lane + 32;
    const bool oka = va < s.R, okb = vb < s.R;
    const long long oa = (long long)va * s.vstride, ob = (long long)vb * s.vstride;
    unsigned mxa = 0, mxb = 0;
    for (int l = warp; l < a.k; l += 8) {
        const unsigned short *row = s.src + (long long)l * s.lstride;
        if (oka) mxa = umax32(mxa, (unsigned)__ldg(row + oa) & 0x7fffu);
        if (okb) mxb = umax32(mxb, (unsigned)__ldg(row + ob) & 0x7fffu);
    }
    sred[warp][lane] = mxa;
    sred[warp][lane + 32] = mxb;
    __syncthreads();
    if (threadIdx.x < 64) {
        unsigned mx = 0;
        for (int w = 0; w < 8; ++w) mx = umax32(mx, sred[w][threadIdx.x]);
        int e;
        const int bad = classify(mx, e);
        sexp[threadIdx.x] = bad ? VF_BF16_SENT : e;
        sscale[threadIdx.x] = pow2f(15 - e);
    }
    __syncthreads();
    const float sca = sscale[lane], scb = sscale[lane + 32];
    const bool cva = oka && sexp[lane] != VF_BF16_SENT, cvb = okb && sexp[lane + 32] != VF_BF16_SENT;
    unsigned bada = 0, badb = 0;
    const long long da = (long long)va * s.dvstride, db = (long long)vb * s.dvstride;
    for (int l = warp; l < a.kp; l += 8) {
        unsigned short *drow = s.dst + (long long)l * s.dlstride;
        unsigned short ha = 0, hb = 0;
        if (l < a.k) {
            const unsigned short *row = s.src + (long long)l * s.lstride;
            if (cva) bada |= conv1(__ldg(row + oa), sca, ha);
            if (cvb) badb |= conv1(__ldg(row + ob), scb, hb);
        }
        if (oka) drow[da] = ha;
        if (okb) drow[db] = hb;
    }
    __syncthreads();
    sred[warp][lane] = bada;
    sred[warp][lane + 32] = badb;
    __syncthreads();
    if (threadIdx.x < 64 && v0 + (int)threadIdx.x < s.R) {
        unsigned b = 0;
        for (int w = 0; w < 8; ++w) b |= sred[w][threadIdx.x];
        const int e = sexp[threadIdx.x];
        const int bad = (e == VF_BF16_SENT) | (b != 0u);
        finish(s, v0 + threadIdx.x, bad, e);
    }
}

extern "C" __global__ void __launch_bounds__(256) vf_bf16_scale(VfScaleArgs a)
{
    int blk = blockIdx.x;
    if (blk < a.seg[0].nblocks) {
        if (a.seg[0].contig)
            scale_contig(a.seg[0], blk, a);
        else
            scale_strided(a.seg[0], blk, a);
    } else {
        blk -= a.seg[0].nblocks;
        if (a.seg[1].contig)
            scale_contig(a.seg[1], blk, a);
        else
            scale_strided(a.seg[1], blk, a);
    }
}

// ---- output side ----------------------------------------------------------------------------

struct Scal {
    float alpha, beta;
    bool readc;
};

static __device__ __forceinline__ Scal scalars(const VfOut &o)
{
    Scal s;
    s.alpha = o.alpha_p ? *o.alpha_p : o.alpha;
    if (o.beta_mode == 2) {
        s.beta = *o.beta_p;
        s.readc = s.beta != 0.0f;
    } else {
        s.beta = o.beta;
        s.readc = o.beta_mode == 1;
    }
    return s;
}

static __device__ __forceinline__ float rd_c(const VfOut &o, long long idx)
{
    return o.dtype ? bf2f(reinterpret_cast<const unsigned short *>(o.C)[idx]) : reinterpret_cast<const float *>(o.C)[idx];
}

static __device__ __forceinline__ void wr_d(const VfOut &o, long long idx, float v)
{
#ifdef VF_KERNEL_CONTROL_NAN_BITS  // the control writes every NaN as a negative quiet NaN, not as 12.9 does
    if (v != v) {
        if (o.dtype)
            reinterpret_cast<unsigned short *>(o.D)[idx] = 0xffc0u;
        else
            reinterpret_cast<unsigned *>(o.D)[idx] = 0xffc00000u;
        return;
    }
#endif
    if (o.dtype)
        reinterpret_cast<unsigned short *>(o.D)[idx] = f2bf(v);
    else
        reinterpret_cast<float *>(o.D)[idx] = v;
}

static __device__ __forceinline__ float rd_bias(const VfOut &o, int idx)
{
    if (o.btype == 1) return bf2f(__ldg(reinterpret_cast<const unsigned short *>(o.bias) + idx));
    if (o.btype == 2) return h2f(__ldg(reinterpret_cast<const unsigned short *>(o.bias) + idx));
    return __ldg(reinterpret_cast<const float *>(o.bias) + idx);
}

// v = alpha * acc already rounded. cuBLAS 12.9 always adds a bias term to it: the element of a
// cuBLASLt bias, or +0 without a bias. So without a bias +0 is added first: alpha * acc = -0 becomes
// +0, also when beta * C = -0 follows (-0 + -0 would stay -0); any other value is unchanged. With a
// bias nothing is added here, and a result is -0 when alpha * acc, beta * C and the bias all are.
// Then beta * C by one fused multiply-add (C is not read when beta is +0 or -0), then the bias
// (tests/gpu/forward/bf16-arith.c: signed zeros, the epilogue's order).
static __device__ __forceinline__ float finalize_ij(const VfOut &o, const Scal &sc, float v, int i, int j, long long cidx)
{
#if defined(VF_KERNEL_CONTROL_NO_ZERO_TERM)  // the control leaves alpha * acc as it is
#elif defined(VF_KERNEL_CONTROL_ZERO_BETA0)  // the control adds +0 only when beta is zero
    if (!sc.readc) v = __fadd_rn(v, 0.0f);
#elif defined(VF_KERNEL_CONTROL_ZERO_ALWAYS)  // the control adds +0 with a bias too
    v = __fadd_rn(v, 0.0f);
#else
    if (o.btype < 0) v = __fadd_rn(v, 0.0f);
#endif
#ifdef VF_KERNEL_CONTROL_EPI_SEPARATE  // beta * C rounded before it is added
    if (sc.readc) v = __fadd_rn(v, __fmul_rn(sc.beta, rd_c(o, cidx)));
#else
    if (sc.readc) v = __fmaf_rn(sc.beta, rd_c(o, cidx), v);
#endif
    if (o.btype >= 0) v = __fadd_rn(v, rd_bias(o, o.bias_col ? j : i));
    return v;
}

#define VF_EPI_J 8

// Tensor-core elements: partials summed in slice order 0, 1, ... (fp32), exact rescale by
// 2^(e_i + f_j - 30), then alpha, beta * C, bias. Elements of failed rows/columns are left to
// the fallback (one writer per element; an in-place C stays intact for it).
extern "C" __global__ void __launch_bounds__(128, 8) vf_bf16_epilogue(VfEpiArgs p)
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.mc) return;
    const int ea = p.eA[i];
#ifndef VF_KERNEL_CONTROL_EPI_ALL  // the control writes the elements of failed rows and columns too
    if (ea == VF_BF16_SENT) return;
#endif
    const Scal sc = scalars(p.o);
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    for (int j = j0; j < j1; ++j) {
        const int eb = p.eB[j];
#ifndef VF_KERNEL_CONTROL_EPI_ALL
        if (eb == VF_BF16_SENT) continue;
#endif
        const long long off = (long long)j * p.mc + i;
        float acc = 0.0f;  // +0 start: an all-zero sum is +0, as in a plain fp32 accumulation
        for (int s = 0; s < p.ns; ++s) acc = __fadd_rn(acc, p.cp[s * p.cpstride + off]);
        float v = __fmul_rn(sc.alpha, __fmul_rn(acc, pow2f(ea + eb - 30)));
        v = finalize_ij(p.o, sc, v, i, j, (long long)j * p.o.ldc + i);
        wr_d(p.o, (long long)j * p.o.ldd + i, v);
    }
}

// A call's figures for the exit report, added by one thread of the fallback's grid to the context's counters
// (p.stats, NULL for none): a call with failed rows or columns; one with more than a quarter of its rows or of its
// columns failed (such products can run below cuBLAS 12.9's speed, LIMITS.md); the elements the fallback computes
// (the failed columns' elements in every row, and the failed rows' in the other columns).
static __device__ __forceinline__ void count_call(const VfFbArgs &p, int ca, int cb)
{
#ifndef VF_KERNEL_CONTROL_NO_STATS  // the control adds nothing
    if (!p.stats || blockIdx.x != 0 || threadIdx.x != 0 || (ca == 0 && cb == 0)) return;
    atomicAdd(p.stats, 1ull);
    if (4LL * ca > p.mc || 4LL * cb > p.n) atomicAdd(p.stats + 1, 1ull);
    atomicAdd(p.stats + 2, (unsigned long long)cb * (unsigned long long)p.mc +
                               (unsigned long long)ca * (unsigned long long)(p.n - cb));
#endif
}

// Fallback, launched once per call: tiles over (all rows x failed columns of op(B)) and (failed rows
// of op(A) x columns that passed). Each element is one fp32 FMA chain over l = 0, 1, ..., k-1 of the
// original bf16 operands (exact products, fp32 sums): its value does not depend on the tile
// shape, the list order or the position in the tile. A persistent grid walks the tiles; with
// empty lists every block exits after reading the two counts. Counts are clamped and list
// entries bounds-checked.
template <int BM, int BN, int BK, int TM, int TN>
static __device__ __forceinline__ void fallback_body(const VfFbArgs &p)
{
    constexpr int TC = BN / TN;
    constexpr int TR = BM / TM;
    static_assert(TR * TC == 256, "256 threads");
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    __shared__ int rowIdx[BM];
    __shared__ int colIdx[BN];
    __shared__ unsigned char colOk[BN];
    const int tid = threadIdx.x;
    const int tr = tid / TC, tc = tid % TC;
    const int ca = imin32(imax32(*p.cntA, 0), p.mc);
    const int cb = imin32(imax32(*p.cntB, 0), p.n);
    count_call(p, ca, cb);
    const int mt = (p.mc + BM - 1) / BM, nt = (p.n + BN - 1) / BN;
    const int colTiles = ((cb + BN - 1) / BN) * mt;
    const int total = colTiles + ((ca + BM - 1) / BM) * nt;
    if ((int)blockIdx.x >= total) return;
    const Scal sc = scalars(p.o);
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
        __syncthreads();
        if (t < colTiles) {
            const int rt = t % mt, ct = t / mt;
            for (int r = tid; r < BM; r += 256) {
                const int i = rt * BM + r;
                rowIdx[r] = i < p.mc ? i : -1;
            }
            for (int c = tid; c < BN; c += 256) {
                const int li = ct * BN + c;
                int j = -1;
                if (li < cb) {
                    j = p.listB[li];
                    if (j < 0 || j >= p.n) j = -1;
                }
                colIdx[c] = j;
                colOk[c] = j >= 0;
            }
        } else {
            const int t2 = t - colTiles;
            const int ct = t2 % nt, rt = t2 / nt;
            for (int r = tid; r < BM; r += 256) {
                const int li = rt * BM + r;
                int i = -1;
                if (li < ca) {
                    i = p.listA[li];
                    if (i < 0 || i >= p.mc) i = -1;
                }
                rowIdx[r] = i;
            }
            for (int c = tid; c < BN; c += 256) {
                const int j = ct * BN + c;
                const bool ok = j < p.n;
                colIdx[c] = ok ? j : -1;
                colOk[c] = ok && p.eB[j] != VF_BF16_SENT;  // failed columns belong to column tiles
            }
        }
        __syncthreads();
        float acc[TM][TN];
#pragma unroll
        for (int a = 0; a < TM; ++a)
#pragma unroll
            for (int b = 0; b < TN; ++b) acc[a][b] = 0.0f;
        for (int l0 = 0; l0 < p.k; l0 += BK) {
            if (p.a_sl == 1) {
                for (int e = tid; e < BM * BK; e += 256) {
                    const int r = e / BK, l = e % BK, gl = l0 + l, i = rowIdx[r];
                    As[l][r] = (i >= 0 && gl < p.k) ? bf2f(__ldg(p.A + (long long)i * p.a_si + gl)) : 0.0f;
                }
            } else {
                for (int e = tid; e < BM * BK; e += 256) {
                    const int r = e % BM, l = e / BM, gl = l0 + l, i = rowIdx[r];
                    As[l][r] = (i >= 0 && gl < p.k) ? bf2f(__ldg(p.A + (long long)i * p.a_si + (long long)gl * p.a_sl)) : 0.0f;
                }
            }
            if (p.b_sl == 1) {
                for (int e = tid; e < BN * BK; e += 256) {
                    const int c = e / BK, l = e % BK, gl = l0 + l, j = colIdx[c];
                    Bs[l][c] = (j >= 0 && gl < p.k) ? bf2f(__ldg(p.B + gl + (long long)j * p.b_sj)) : 0.0f;
                }
            } else {
                for (int e = tid; e < BN * BK; e += 256) {
                    const int c = e % BN, l = e / BN, gl = l0 + l, j = colIdx[c];
                    Bs[l][c] = (j >= 0 && gl < p.k) ? bf2f(__ldg(p.B + (long long)gl * p.b_sl + (long long)j * p.b_sj)) : 0.0f;
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int l = 0; l < BK; ++l) {
                float av[TM], bv[TN];
#pragma unroll
                for (int a = 0; a < TM; ++a) av[a] = As[l][tr * TM + a];
#pragma unroll
                for (int b = 0; b < TN; ++b) bv[b] = Bs[l][tc * TN + b];
#pragma unroll
                for (int a = 0; a < TM; ++a)
#pragma unroll
                    for (int b = 0; b < TN; ++b) acc[a][b] = CHAIN(av[a], bv[b], acc[a][b]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int a = 0; a < TM; ++a)
#pragma unroll
            for (int b = 0; b < TN; ++b) {
                const int r = tr * TM + a, c = tc * TN + b;
                const int i = rowIdx[r], j = colIdx[c];
                if (i >= 0 && j >= 0 && colOk[c]) {
                    const float v = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, acc[a][b]), i, j, (long long)j * p.o.ldc + i);
                    wr_d(p.o, (long long)j * p.o.ldd + i, v);
                }
            }
    }
}

extern "C" __global__ void __launch_bounds__(256) vf_bf16_fallback_wide(VfFbArgs p) { fallback_body<64, 64, 16, 4, 4>(p); }

extern "C" __global__ void __launch_bounds__(256) vf_bf16_fallback_narrow(VfFbArgs p) { fallback_body<64, 8, 128, 1, 2>(p); }

// ---- fast fallback for the TN layout --------------------------------------------------------
// op(A) rows and op(B) columns contiguous along k, rows 16-byte aligned (lda, ldb multiples of 8,
// aligned bases), k a multiple of 8. Double-buffered shared memory, the next k-step's global
// loads prefetched into registers, 16-byte loads. Same arithmetic as the generic kernel: one fp32
// FMA chain per element over l = 0..k-1 (the zero padding after k leaves it unchanged), so its
// values do not depend on the tile configuration. The tile shape follows the number of failed columns
// and the rows (read on the device): the cost scales with the failed fraction, and a few failed
// columns cost one short chain over k.

template <int BM_, int BN_, int BK_, int TM_, int TN_, bool RF_>
struct FbCfg {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, TM = TM_, TN = TN_;
    static constexpr bool RF = RF_;  // consecutive threads take consecutive rows
    static constexpr int TR = BM / TM, TC = BN / TN;
    static_assert(TR * TC == 256, "256 threads");
    static constexpr int KC = BK / 8;  // 16-byte chunks per row per k-step
    static constexpr int NA = (BM * KC + 255) / 256, NB = (BN * KC + 255) / 256;
    static constexpr int SA = BM + 4, SB = BN + 4;
    static constexpr int SMEM = 2 * BK * (SA + SB) * 4 + (BM + BN) * 4 + BN;
};

using FbC1 = FbCfg<64, 32, 16, 4, 2, false>;   // 9..32 failed columns
using FbC2 = FbCfg<128, 64, 16, 8, 4, false>;  // more
using FbC3 = FbCfg<64, 64, 16, 4, 4, false>;   // more, when 128x64 tiles would not fill the GPU
static_assert(FbC1::SMEM <= VF_BF16_FB_TN_SMEM && FbC2::SMEM <= VF_BF16_FB_TN_SMEM && FbC3::SMEM <= VF_BF16_FB_TN_SMEM,
              "smem");

// k-major variant for few columns (chosen by the time of its waves, above) and for the failed rows of op(A):
// one output per thread (32 rows x 8 columns), tiles stored row by row along k in shared memory,
// so that 16-byte global loads become 16-byte shared stores and the operands are read as float4
// (4 consecutive k per load, still accumulated one after the other).
struct FbK {
    static constexpr int BM = 32, BN = 8, BK = 128;
    static constexpr int KC = BK / 8;
    static constexpr int SK = BK + 4;  // row stride in floats (16-byte multiple)
    static constexpr int NA = BM * KC / 256, NB = (BN * KC + 255) / 256;
    static constexpr int SMEM = 2 * (BM + BN) * SK * 4 + (BM + BN) * 4 + BN;
};
static_assert(FbK::SMEM <= VF_BF16_FB_TN_SMEM, "smem");

// Position in the tile of the a-th row (column) of thread t: groups of 4 contiguous, so that the
// operand reads are 16-byte shared loads.
template <int T, int B>
static __device__ __forceinline__ int tpos(int t, int a)
{
    if constexpr (T >= 4)
        return (a / 4) * (B / (T / 4)) + t * 4 + (a % 4);
    else
        return t * T + a;
}

static __device__ __forceinline__ void unpack8(const uint4 &w, float *dst, int stride)
{
    dst[0 * stride] = bf2f(w.x & 0xffffu);
    dst[1 * stride] = bf2f(w.x >> 16);
    dst[2 * stride] = bf2f(w.y & 0xffffu);
    dst[3 * stride] = bf2f(w.y >> 16);
    dst[4 * stride] = bf2f(w.z & 0xffffu);
    dst[5 * stride] = bf2f(w.z >> 16);
    dst[6 * stride] = bf2f(w.w & 0xffffu);
    dst[7 * stride] = bf2f(w.w >> 16);
}

template <class C>
static __device__ __forceinline__ void fb_tile(const VfFbArgs &p, const Scal &sc, unsigned char *smem, bool rows_list,
                                               int r0, bool cols_list, int c0, int ca, int cb)
{
    float *As = reinterpret_cast<float *>(smem);
    float *Bs = As + 2 * C::BK * C::SA;
    int *rowIdx = reinterpret_cast<int *>(Bs + 2 * C::BK * C::SB);
    int *colIdx = rowIdx + C::BM;
    unsigned char *colOk = reinterpret_cast<unsigned char *>(colIdx + C::BN);
    const int tid = threadIdx.x;
    __syncthreads();  // the previous tile no longer uses the shared arrays
    for (int r = tid; r < C::BM; r += 256) {
        int i = -1;
        if (rows_list) {
            const int li = r0 + r;
            if (li < ca) {
                i = p.listA[li];
                if (i < 0 || i >= p.mc) i = -1;
            }
        } else if (r0 + r < p.mc)
            i = r0 + r;
        rowIdx[r] = i;
    }
    for (int c = tid; c < C::BN; c += 256) {
        int j = -1;
        bool ok;
        if (cols_list) {
            const int li = c0 + c;
            if (li < cb) {
                j = p.listB[li];
                if (j < 0 || j >= p.n) j = -1;
            }
            ok = j >= 0;
        } else {
            if (c0 + c < p.n) j = c0 + c;
            ok = j >= 0 && p.eB[j] != VF_BF16_SENT;  // failed columns belong to column tiles
        }
        colIdx[c] = j;
        colOk[c] = ok;
    }
    __syncthreads();
    const uint4 *pa[C::NA], *pb[C::NB];
    int oa[C::NA], ob[C::NB], ka[C::NA], kb[C::NB];
    bool va[C::NA], vb[C::NB], sa_[C::NA], sb_[C::NB];
#pragma unroll
    for (int q = 0; q < C::NA; ++q) {
        const int e = tid + 256 * q;
        sa_[q] = e < C::BM * C::KC;
        const int r = e / C::KC, kc = e % C::KC;
        const int i = sa_[q] ? rowIdx[r] : -1;
        va[q] = i >= 0;
        pa[q] = reinterpret_cast<const uint4 *>(p.A + (long long)(i >= 0 ? i : 0) * p.a_si) + kc;
        oa[q] = kc * 8 * C::SA + r;
        ka[q] = kc * 8;
    }
#pragma unroll
    for (int q = 0; q < C::NB; ++q) {
        const int e = tid + 256 * q;
        sb_[q] = e < C::BN * C::KC;
        const int c = e / C::KC, kc = e % C::KC;
        const int j = sb_[q] ? colIdx[c] : -1;
        vb[q] = j >= 0;
        pb[q] = reinterpret_cast<const uint4 *>(p.B + (long long)(j >= 0 ? j : 0) * p.b_sj) + kc;
        ob[q] = kc * 8 * C::SB + c;
        kb[q] = kc * 8;
    }
    uint4 ra[C::NA], rb[C::NB];
    const uint4 z = zero4();
    auto gload = [&](int s) {
        const int l0 = s * C::BK;
#pragma unroll
        for (int q = 0; q < C::NA; ++q) ra[q] = (va[q] && l0 + ka[q] < p.k) ? __ldg(pa[q] + s * C::KC) : z;
#pragma unroll
        for (int q = 0; q < C::NB; ++q) rb[q] = (vb[q] && l0 + kb[q] < p.k) ? __ldg(pb[q] + s * C::KC) : z;
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int q = 0; q < C::NA; ++q)
            if (sa_[q]) unpack8(ra[q], As + buf * C::BK * C::SA + oa[q], C::SA);
#pragma unroll
        for (int q = 0; q < C::NB; ++q)
            if (sb_[q]) unpack8(rb[q], Bs + buf * C::BK * C::SB + ob[q], C::SB);
    };
    int ty, tx;
    if (C::RF) {
        ty = tid % C::TR;
        tx = tid / C::TR;
    } else {
        tx = tid % C::TC;
        ty = tid / C::TC;
    }
    float acc[C::TM][C::TN];
#pragma unroll
    for (int a = 0; a < C::TM; ++a)
#pragma unroll
        for (int b = 0; b < C::TN; ++b) acc[a][b] = 0.0f;
    const int nsteps = (p.k + C::BK - 1) / C::BK;
    gload(0);
    sstore(0);
    __syncthreads();
    for (int s = 0; s < nsteps; ++s) {
        const int cur = s & 1;
        if (s + 1 < nsteps) gload(s + 1);
        const float *Ac = As + cur * C::BK * C::SA;
        const float *Bc = Bs + cur * C::BK * C::SB;
#pragma unroll
        for (int l = 0; l < C::BK; ++l) {
            float av[C::TM], bv[C::TN];
            if constexpr (C::TM >= 4) {
#pragma unroll
                for (int g = 0; g < C::TM / 4; ++g) {
                    const float4 t4 = *reinterpret_cast<const float4 *>(Ac + l * C::SA + tpos<C::TM, C::BM>(ty, 4 * g));
                    av[4 * g] = t4.x, av[4 * g + 1] = t4.y, av[4 * g + 2] = t4.z, av[4 * g + 3] = t4.w;
                }
            } else {
#pragma unroll
                for (int a = 0; a < C::TM; ++a) av[a] = Ac[l * C::SA + tpos<C::TM, C::BM>(ty, a)];
            }
            if constexpr (C::TN >= 4) {
#pragma unroll
                for (int g = 0; g < C::TN / 4; ++g) {
                    const float4 t4 = *reinterpret_cast<const float4 *>(Bc + l * C::SB + tpos<C::TN, C::BN>(tx, 4 * g));
                    bv[4 * g] = t4.x, bv[4 * g + 1] = t4.y, bv[4 * g + 2] = t4.z, bv[4 * g + 3] = t4.w;
                }
            } else {
#pragma unroll
                for (int b = 0; b < C::TN; ++b) bv[b] = Bc[l * C::SB + tpos<C::TN, C::BN>(tx, b)];
            }
#pragma unroll
            for (int a = 0; a < C::TM; ++a)
#pragma unroll
                for (int b = 0; b < C::TN; ++b) acc[a][b] = CHAIN(av[a], bv[b], acc[a][b]);
        }
        if (s + 1 < nsteps) sstore(cur ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < C::TM; ++a) {
        const int i = rowIdx[tpos<C::TM, C::BM>(ty, a)];
        if (i < 0) continue;
#pragma unroll
        for (int b = 0; b < C::TN; ++b) {
            const int c = tpos<C::TN, C::BN>(tx, b);
            if (!colOk[c]) continue;
            const int j = colIdx[c];
            const float v = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, acc[a][b]), i, j, (long long)j * p.o.ldc + i);
            wr_d(p.o, (long long)j * p.o.ldd + i, v);
        }
    }
}

static __device__ __forceinline__ void unpack8v(const uint4 &w, float *dst)
{
    float4 lo, hi;
    lo.x = bf2f(w.x & 0xffffu), lo.y = bf2f(w.x >> 16), lo.z = bf2f(w.y & 0xffffu), lo.w = bf2f(w.y >> 16);
    hi.x = bf2f(w.z & 0xffffu), hi.y = bf2f(w.z >> 16), hi.z = bf2f(w.w & 0xffffu), hi.w = bf2f(w.w >> 16);
    reinterpret_cast<float4 *>(dst)[0] = lo;
    reinterpret_cast<float4 *>(dst)[1] = hi;
}

static __device__ __forceinline__ void fb_tile_k(const VfFbArgs &p, const Scal &sc, unsigned char *smem,
                                                 bool rows_list, int r0, bool cols_list, int c0, int ca, int cb)
{
    using C = FbK;
    float *As = reinterpret_cast<float *>(smem);       // [2][BM][SK]
    float *Bs = As + 2 * C::BM * C::SK;                 // [2][BN][SK]
    int *rowIdx = reinterpret_cast<int *>(Bs + 2 * C::BN * C::SK);
    int *colIdx = rowIdx + C::BM;
    unsigned char *colOk = reinterpret_cast<unsigned char *>(colIdx + C::BN);
    const int tid = threadIdx.x;
    __syncthreads();
    if (tid < C::BM) {
        int i = -1;
        if (rows_list) {
            const int li = r0 + tid;
            if (li < ca) {
                i = p.listA[li];
                if (i < 0 || i >= p.mc) i = -1;
            }
        } else if (r0 + tid < p.mc)
            i = r0 + tid;
        rowIdx[tid] = i;
    } else if (tid < C::BM + C::BN) {
        const int c = tid - C::BM;
        int j = -1;
        bool ok;
        if (cols_list) {
            const int li = c0 + c;
            if (li < cb) {
                j = p.listB[li];
                if (j < 0 || j >= p.n) j = -1;
            }
            ok = j >= 0;
        } else {
            if (c0 + c < p.n) j = c0 + c;
            ok = j >= 0 && p.eB[j] != VF_BF16_SENT;
        }
        colIdx[c] = j;
        colOk[c] = ok;
    }
    __syncthreads();
    const uint4 *pa[C::NA], *pb[C::NB];
    int oa[C::NA], ob[C::NB], ka[C::NA], kb[C::NB];
    bool va[C::NA], vb[C::NB], sb_[C::NB];
#pragma unroll
    for (int q = 0; q < C::NA; ++q) {
        const int e = tid + 256 * q, r = e / C::KC, kc = e % C::KC, i = rowIdx[r];
        va[q] = i >= 0;
        pa[q] = reinterpret_cast<const uint4 *>(p.A + (long long)(i >= 0 ? i : 0) * p.a_si) + kc;
        oa[q] = r * C::SK + kc * 8;
        ka[q] = kc * 8;
    }
#pragma unroll
    for (int q = 0; q < C::NB; ++q) {
        const int e = tid + 256 * q;
        sb_[q] = e < C::BN * C::KC;
        const int c = e / C::KC, kc = e % C::KC, j = sb_[q] ? colIdx[c] : -1;
        vb[q] = j >= 0;
        pb[q] = reinterpret_cast<const uint4 *>(p.B + (long long)(j >= 0 ? j : 0) * p.b_sj) + kc;
        ob[q] = c * C::SK + kc * 8;
        kb[q] = kc * 8;
    }
    uint4 ra[C::NA], rb[C::NB];
    const uint4 z = zero4();
    auto gload = [&](int s) {
        const int l0 = s * C::BK;
#pragma unroll
        for (int q = 0; q < C::NA; ++q) ra[q] = (va[q] && l0 + ka[q] < p.k) ? __ldg(pa[q] + s * C::KC) : z;
#pragma unroll
        for (int q = 0; q < C::NB; ++q) rb[q] = (vb[q] && l0 + kb[q] < p.k) ? __ldg(pb[q] + s * C::KC) : z;
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int q = 0; q < C::NA; ++q) unpack8v(ra[q], As + buf * C::BM * C::SK + oa[q]);
#pragma unroll
        for (int q = 0; q < C::NB; ++q)
            if (sb_[q]) unpack8v(rb[q], Bs + buf * C::BN * C::SK + ob[q]);
    };
    const int ty = tid % C::BM, tx = tid / C::BM;  // a warp: 32 rows, one column
    float acc = 0.0f;
    const int nsteps = (p.k + C::BK - 1) / C::BK;
    gload(0);
    sstore(0);
    __syncthreads();
    for (int s = 0; s < nsteps; ++s) {
        const int cur = s & 1;
        if (s + 1 < nsteps) gload(s + 1);
        const float4 *a4 = reinterpret_cast<const float4 *>(As + cur * C::BM * C::SK + ty * C::SK);
        const float4 *b4 = reinterpret_cast<const float4 *>(Bs + cur * C::BN * C::SK + tx * C::SK);
#pragma unroll
        for (int l = 0; l < C::BK / 4; ++l) {
            const float4 a = a4[l], b = b4[l];
            acc = CHAIN(a.x, b.x, acc);
            acc = CHAIN(a.y, b.y, acc);
            acc = CHAIN(a.z, b.z, acc);
            acc = CHAIN(a.w, b.w, acc);
        }
        if (s + 1 < nsteps) sstore(cur ^ 1);
        __syncthreads();
    }
    const int i = rowIdx[ty];
    if (i >= 0 && colOk[tx]) {
        const int j = colIdx[tx];
        const float v = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, acc), i, j, (long long)j * p.o.ldc + i);
        wr_d(p.o, (long long)j * p.o.ldd + i, v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) vf_bf16_fallback_tn(VfFbArgs p)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int ca = imin32(imax32(*p.cntA, 0), p.mc);
    const int cb = imin32(imax32(*p.cntB, 0), p.n);
    count_call(p, ca, cb);
    // Column tiles: the configuration whose waves over the persistent grid take the least time, a tile
    // taking its whole chain over k. Times of one tile per element of k, measured on a V100 with the
    // grid busy: 32x8 k-major 15 ns, 64x32 63 ns, 64x64 100 ns, 128x64 150 ns, in units of 1.875 ns
    // below, the k-major tile's raised to 9 (17 ns). Timed as whole calls (103 TN products, m = 896 to
    // 4096, k = 2048 to 9728, n = 64 to 2048, 1 to 75 % of the columns failing, each configuration
    // forced), four waves of k-major tiles took up to 22 % longer than one wave of 64x32 tiles, which
    // runs faster per block than its busy-grid time when its wave leaves SMs to it; with 9, the choice
    // was within 3 % of the fastest configuration on every product. A few failed columns, or a few tens
    // over few rows, take the short k-major tiles, more of them at once; many take the wide ones. The
    // values do not depend on the choice.
    int cfg = 0;
    if (cb > 0) {
        const int G = (int)gridDim.x;
        const int t0 = cdiv(cdiv(cb, FbK::BN) * cdiv(p.mc, FbK::BM), G) * 9;
        const int t1 = cdiv(cdiv(cb, FbC1::BN) * cdiv(p.mc, FbC1::BM), G) * 32;
        const int t3 = cdiv(cdiv(cb, FbC3::BN) * cdiv(p.mc, FbC3::BM), G) * 52;
        const int t2 = cdiv(cdiv(cb, FbC2::BN) * cdiv(p.mc, FbC2::BM), G) * 80;
        int best = t0;
        if (t1 < best) best = t1, cfg = 1;
        if (t3 < best) best = t3, cfg = 3;
        if (t2 < best) best = t2, cfg = 2;
    }
    const int mtile = cfg == 2 ? FbC2::BM : cfg == 3 ? FbC3::BM : cfg == 1 ? FbC1::BM : FbK::BM;
    const int ntile = cfg == 2 ? FbC2::BN : cfg == 3 ? FbC3::BN : cfg == 1 ? FbC1::BN : FbK::BN;
    const int mt = cdiv(p.mc, mtile);
    const int colTiles = cdiv(cb, ntile) * mt;
    const int nt0 = cdiv(p.n, FbK::BN);
    const int total = colTiles + cdiv(ca, FbK::BM) * nt0;
    if ((int)blockIdx.x >= total) return;
    const Scal sc = scalars(p.o);
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
        if (t < colTiles) {
            const int r0 = (t % mt) * mtile, c0 = (t / mt) * ntile;
            if (cfg == 2)
                fb_tile<FbC2>(p, sc, smem, false, r0, true, c0, ca, cb);
            else if (cfg == 3)
                fb_tile<FbC3>(p, sc, smem, false, r0, true, c0, ca, cb);
            else if (cfg == 1)
                fb_tile<FbC1>(p, sc, smem, false, r0, true, c0, ca, cb);
            else
                fb_tile_k(p, sc, smem, false, r0, true, c0, ca, cb);
        } else {
            const int t2 = t - colTiles;
            fb_tile_k(p, sc, smem, true, (t2 / nt0) * FbK::BM, false, (t2 % nt0) * FbK::BN, ca, cb);
        }
    }
}

// ---- the skinny path, workspace-free -----------------------------------------------------------
// C(i, j) = alpha * sum_{l=0}^{k-1} op(A)(i, l) op(B)(l, j) (+ beta C + bias): one fp32 FMA chain per
// element over l = 0, 1, ..., k-1 from +0, the fallback's arithmetic, so its values do not depend
// on the tile configuration. A CTA takes RB rows of op(A) and all (<= NCP) columns of op(B): every
// row of A is read from memory once. One output per thread; operands staged in shared memory as
// fp32 (converted once, when stored), double-buffered, the next k-step prefetched into registers.
// FAST: rows of op(A) and columns of op(B) contiguous along k, 16-byte aligned, k a multiple of 8
// (16-byte loads); else element loads (same values).
template <int NCP, int RB, bool FAST>
static __device__ __forceinline__ void skinny_body(const VfSkArgs &p)
{
    constexpr int T = NCP * RB;
    constexpr int BK = 128;
    constexpr int SK16 = BK + 8;          // bf16s per shared row: 16-byte aligned, bank-conflict-free
    constexpr int KC = BK / 8;            // 16-byte chunks per row per k-step
    constexpr int CA = RB * KC, CB = NCP * KC;
    constexpr int NA = (CA + T - 1) / T, NB = (CB + T - 1) / T;
    // Packed bf16 in shared memory halves footprint (42.2 KiB -> 21.8 KiB for 8x32), doubling V100 occupancy
    // while executing the exact same sequential fp32 FMA chain bit for bit.
    __shared__ __align__(16) unsigned short As[2][RB][SK16];
    __shared__ __align__(16) unsigned short Bs[2][NCP][SK16];
    const int tid = threadIdx.x;
    const int c = tid % NCP, r = tid / NCP;
    const int i0 = blockIdx.x * RB;
    uint4 ra[NA], rb[NB];
    const uint4 z = zero4();
    auto gload = [&](int s) {
        const int l0 = s * BK;
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int e = tid + q * T;
            uint4 v = z;
            if (e < CA) {
                const int row = e / KC, kc = e % KC, i = i0 + row, l = l0 + kc * 8;
                if (i < p.m) {
                    if (FAST) {
                        if (l < p.k) v = __ldg(reinterpret_cast<const uint4 *>(p.A + (long long)i * p.a_si + l));
                    } else {
                        unsigned short h[8];
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            h[t] = (l + t < p.k) ? __ldg(p.A + (long long)i * p.a_si + (long long)(l + t) * p.a_sl) : 0;
                        v.x = h[0] | ((unsigned)h[1] << 16), v.y = h[2] | ((unsigned)h[3] << 16);
                        v.z = h[4] | ((unsigned)h[5] << 16), v.w = h[6] | ((unsigned)h[7] << 16);
                    }
                }
            }
            ra[q] = v;
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int e = tid + q * T;
            uint4 v = z;
            if (e < CB) {
                const int col = e / KC, kc = e % KC, l = l0 + kc * 8;
                if (col < p.n) {
                    if (FAST) {
                        if (l < p.k) v = __ldg(reinterpret_cast<const uint4 *>(p.B + l + (long long)col * p.b_sj));
                    } else {
                        unsigned short h[8];
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            h[t] = (l + t < p.k) ? __ldg(p.B + (long long)(l + t) * p.b_sl + (long long)col * p.b_sj) : 0;
                        v.x = h[0] | ((unsigned)h[1] << 16), v.y = h[2] | ((unsigned)h[3] << 16);
                        v.z = h[4] | ((unsigned)h[5] << 16), v.w = h[6] | ((unsigned)h[7] << 16);
                    }
                }
            }
            rb[q] = v;
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int e = tid + q * T;
            if (e < CA)
                *reinterpret_cast<uint4 *>(&As[buf][e / KC][(e % KC) * 8]) = ra[q];
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int e = tid + q * T;
            if (e < CB)
                *reinterpret_cast<uint4 *>(&Bs[buf][e / KC][(e % KC) * 8]) = rb[q];
        }
    };
    float acc = 0.0f;
#ifdef VF_KERNEL_CONTROL_SPLITK  // two chains, over even and odd k-steps, added at the end
    float acc2 = 0.0f;
#endif
    const int nsteps = (p.k + BK - 1) / BK;
    gload(0);
    sstore(0);
    __syncthreads();
    for (int s = 0; s < nsteps; ++s) {
#ifdef VF_KERNEL_CONTROL_SPLITK
        { float t = acc; acc = acc2; acc2 = t; }
#endif
        const int cur = s & 1;
        if (s + 1 < nsteps) gload(s + 1);
        const uint4 *a4 = reinterpret_cast<const uint4 *>(&As[cur][r][0]);
        const uint4 *b4 = reinterpret_cast<const uint4 *>(&Bs[cur][c][0]);
        // zero padding past k (FAST: k % 8 == 0 and whole chunks; else zeros) leaves the chain
        // unchanged: fma(0, 0, acc) == acc for every acc, and acc is never -0 from a +0 start
#pragma unroll
        for (int l8 = 0; l8 < BK / 8; ++l8) {
            const uint4 a = a4[l8], b = b4[l8];
            acc = CHAIN(bf2f(a.x & 0xffffu), bf2f(b.x & 0xffffu), acc);
            acc = CHAIN(bf2f(a.x >> 16), bf2f(b.x >> 16), acc);
            acc = CHAIN(bf2f(a.y & 0xffffu), bf2f(b.y & 0xffffu), acc);
            acc = CHAIN(bf2f(a.y >> 16), bf2f(b.y >> 16), acc);
            acc = CHAIN(bf2f(a.z & 0xffffu), bf2f(b.z & 0xffffu), acc);
            acc = CHAIN(bf2f(a.z >> 16), bf2f(b.z >> 16), acc);
            acc = CHAIN(bf2f(a.w & 0xffffu), bf2f(b.w & 0xffffu), acc);
            acc = CHAIN(bf2f(a.w >> 16), bf2f(b.w >> 16), acc);
        }
        if (s + 1 < nsteps) sstore(cur ^ 1);
        __syncthreads();
    }
#ifdef VF_KERNEL_CONTROL_SPLITK
    acc = __fadd_rn(acc, acc2);
#endif
    const int i = i0 + r;
    if (i < p.m && c < p.n) {
        const Scal sc = scalars(p.o);
        const float v = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, acc), i, c, (long long)c * p.o.ldc + i);
        wr_d(p.o, (long long)c * p.o.ldd + i, v);
#ifdef VF_KERNEL_CONTROL_PERTURB  // the control changes the last bit of the skinny path's element (0, 0)
        if (i == 0 && c == 0) {
            if (p.o.dtype)
                reinterpret_cast<unsigned short *>(p.o.D)[0] ^= 1u;
            else
                reinterpret_cast<unsigned *>(p.o.D)[0] ^= 1u;
        }
#endif
    }
}

#define VF_SKINNY(NCP, RB)                                                                                  \
    extern "C" __global__ void __launch_bounds__(NCP * RB) vf_bf16_skinny_##NCP##_##RB(VfSkArgs p)          \
    {                                                                                                       \
        skinny_body<NCP, RB, true>(p);                                                                      \
    }                                                                                                       \
    extern "C" __global__ void __launch_bounds__(NCP * RB) vf_bf16_skinny_g_##NCP##_##RB(VfSkArgs p)        \
    {                                                                                                       \
        skinny_body<NCP, RB, false>(p);                                                                     \
    }
VF_SKINNY(8, 16)
VF_SKINNY(8, 32)
VF_SKINNY(16, 8)
VF_SKINNY(16, 16)
VF_SKINNY(32, 4)
VF_SKINNY(32, 8)

// ---- verify mode ---------------------------------------------------------------------------------
// The copy of C into the scratch buffer, before the call writes D (D may be C): 16 bytes at a time when both ends
// are aligned (the scratch buffer has C's address modulo 256), else 2 bytes.
extern "C" __global__ void __launch_bounds__(256) vf_bf16_copy(VfCopyArgs a)
{
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x, st = (long long)gridDim.x * blockDim.x;
    long long done = 0;
    if ((reinterpret_cast<unsigned long long>(a.src) | reinterpret_cast<unsigned long long>(a.dst)) % 16 == 0) {
        const long long n8 = a.n / 8;
        const uint4 *s = reinterpret_cast<const uint4 *>(a.src);
        uint4 *d = reinterpret_cast<uint4 *>(a.dst);
        for (long long i = t; i < n8; i += st) d[i] = s[i];
        done = n8 * 8;
    }
    for (long long i = done + t; i < a.n; i += st) a.dst[i] = a.src[i];
}

// The call's output against 12.9's, bit for bit (a NaN's payload too): each block counts the elements that differ,
// the first of them is kept in the signature (once), and the last block to finish adds the call to its signature
// and clears the call's counters for the next call on the stream.
extern "C" __global__ void __launch_bounds__(256) vf_bf16_compare(VfCmpArgs p)
{
    __shared__ unsigned cnt;
    __shared__ int last;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    const long long total = (long long)p.m * p.n, st = (long long)gridDim.x * blockDim.x;
    unsigned mine = 0;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += st) {
        const int i = (int)(e % p.m), j = (int)(e / p.m);
        if (p.eA && p.eA[i] != VF_BF16_SENT && p.eB[j] != VF_BF16_SENT) continue;
        unsigned a, b;
        if (p.dtype) {
            a = reinterpret_cast<const unsigned short *>(p.D)[(long long)j * p.ldd + i];
            b = reinterpret_cast<const unsigned short *>(p.S)[(long long)j * p.lds + i];
        } else {
            a = reinterpret_cast<const unsigned *>(p.D)[(long long)j * p.ldd + i];
            b = reinterpret_cast<const unsigned *>(p.S)[(long long)j * p.lds + i];
        }
        if (a != b) {
            ++mine;
            if (atomicCAS(p.slot + 3, 0ull, (unsigned long long)(1 + e)) == 0ull)
                p.slot[4] = (static_cast<unsigned long long>(a) << 32) | b;
        }
    }
    if (mine) atomicAdd(&cnt, mine);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (cnt) atomicAdd(p.call, cnt);
        __threadfence();
        last = atomicAdd(p.call + 1, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence();
        const unsigned d = atomicAdd(p.call, 0u);
        atomicAdd(p.slot, 1ull);
        if (d) {
            atomicAdd(p.slot + 1, 1ull);
            atomicAdd(p.slot + 2, static_cast<unsigned long long>(d));
        }
        p.call[0] = 0u;
        p.call[1] = 0u;
    }
}


// ---- Common sm_70 zero-bank-conflict swizzle, dynamic range & conversion primitives -------------

// Zero-bank-conflict 128-byte XOR swizzle for SLD=32 FP16 tiles (4 x uint4 chunks per row):
// Eliminates 100% of SMEM bank conflicts on STS.128, STS.32 strided transpose, and HMMA.884 LDS.U.128.
static __device__ __forceinline__ int swiz_c4(int row, int c4)
{
    return c4 ^ (((row >> 1) & 1) | ((((row >> 2) ^ (row >> 3)) & 1) << 1));
}

// Exact multiplication by 2^s for wide exponent spans s in [-252, +254] (preserves full 2^127 BF16 range).
static __device__ __forceinline__ float mul_pow2_wide(float x, int s)
{
    if (s >= -126 && s <= 127) return __fmul_rn(x, pow2f(s));
    const int s1 = s < -126 ? -126 : (s > 127 ? 127 : s);
    const int rem = s - s1;
    const int s2 = rem < -126 ? -126 : (rem > 127 ? 127 : rem);
    return __fmul_rn(__fmul_rn(x, pow2f(s1)), pow2f(s2));
}

static __device__ __forceinline__ float warp_sum_f(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

template <int NWARPS>
static __device__ __forceinline__ void cta_reduce_amax(unsigned local_bits, unsigned *smax, float *amax_d)
{
    local_bits = warp_max_u(local_bits);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smax[warp] = local_bits;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned bmax = 0u;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) bmax = umax32(bmax, smax[w]);
        if (bmax > 0u) atomicMax(reinterpret_cast<unsigned *>(amax_d), bmax);
    }
}

static __device__ __forceinline__ unsigned amax_track_bits(unsigned cur, float v)
{
    const unsigned bits = __float_as_uint(v) & 0x7fffffffu;
    return bits <= 0x7f800000u ? umax32(cur, bits) : cur;
}

// ---- high-throughput bf16 kernels (VF_CUBLAS_BF16_TC_FAST=1) -------------------------------------

static __device__ __forceinline__ int classify_fast(unsigned mx, int &e)
{
    e = 15;
    if (mx >= 0x7f80u) return 1;   // inf or NaN -> fallback
    if (mx == 0u) return 0;        // all zeros -> exact scale 1
    const int bexp = (int)(mx >> 7);
    if (bexp == 0) return 1;       // subnormal maximum -> fallback
    e = bexp - 127;
    // Allow wide exponent range [-48, 78] so ea + eb - 30 stays in [-126, 127] (normal fp32 pow2f).
    return (e < -48) | (e > 78);
}

// Full IEEE BF16 finite range classifier (used by Fused BF16 GEMM/BMM & Skinny-TC via mul_pow2_wide).
static __device__ __forceinline__ int classify_full_bf16(unsigned mx, int &e)
{
    e = 15;
    if (mx >= 0x7f80u) return 1;
    if (mx == 0u) return 0;
    const int bexp = (int)(mx >> 7);
    e = bexp == 0 ? -126 : (bexp - 127);
    return 0;
}

static __device__ __forceinline__ unsigned conv2_fast(unsigned w, float scale)
{
    const unsigned short h0 = f2h_rn(__fmul_rn(bf2f(w & 0xffffu), scale));
    const unsigned short h1 = f2h_rn(__fmul_rn(bf2f(w >> 16), scale));
    return (unsigned)h0 | ((unsigned)h1 << 16);
}

// Fast contiguous bf16 -> fp16 scale: single-pass register-cached for k <= 1024 (uint4 cache[4] keeps
// REG <= 64 -> 4 CTAs/SM = 100% occupancy on V100!), streaming 2-pass L2-cached for k > 1024.
static __device__ __forceinline__ void scale_contig_fast(const VfSeg &s, int blk, const VfScaleArgs &a)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blk * 8 + warp;
    if (v >= s.R) return;
    const unsigned short *p = s.src + (long long)v * s.vstride;
    unsigned short *q = s.dst + (long long)v * s.dvstride;
    const int k = a.k, kp = a.kp;
    const int k8 = s.vec ? (k & ~7) : 0;
    const int n8 = k8 >> 3;
    const uint4 z = zero4();

    if (s.vec && k == k8 && n8 <= 128) {
        uint4 cache[4];
        unsigned mx = 0;
        const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i = lane + c * 32;
            uint4 w = z;
            if (i < n8) {
                w = __ldg(p4 + i);
                mx = umax32(mx, umax32(umax32(absmax2(w.x), absmax2(w.y)), umax32(absmax2(w.z), absmax2(w.w))));
            }
            cache[c] = w;
        }
        mx = warp_max_u(mx);
        int e;
        const int bad = classify_fast(mx, e);
        uint4 *q4 = reinterpret_cast<uint4 *>(q);
        const int kp8 = kp >> 3;
        if (bad) {
            for (int i = lane; i < kp8; i += 32) q4[i] = z;
            for (int l = (kp8 << 3) + lane; l < kp; l += 32) q[l] = 0;
        } else {
            const float scale = pow2f(15 - e);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int i = lane + c * 32;
                if (i < n8) {
                    const uint4 w = cache[c];
                    uint4 o;
                    o.x = conv2_fast(w.x, scale);
                    o.y = conv2_fast(w.y, scale);
                    o.z = conv2_fast(w.z, scale);
                    o.w = conv2_fast(w.w, scale);
                    q4[i] = o;
                }
            }
            for (int i = n8 + lane; i < kp8; i += 32) q4[i] = z;
            for (int l = (kp8 << 3) + lane; l < kp; l += 32) q[l] = 0;
        }
        if (lane == 0) finish(s, v, bad, e);
        return;
    }

    unsigned mx = 0;
    if (s.vec) {
        const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
        for (int i = lane; i < n8; i += 32) {
            const uint4 w = __ldg(p4 + i);
            mx = umax32(mx, umax32(umax32(absmax2(w.x), absmax2(w.y)), umax32(absmax2(w.z), absmax2(w.w))));
        }
    }
    for (int l = k8 + lane; l < k; l += 32) mx = umax32(mx, (unsigned)__ldg(p + l) & 0x7fffu);
    mx = warp_max_u(mx);
    int e;
    const int bad = classify_fast(mx, e);
    if (bad) {
        if (s.vec) {
            uint4 *q4 = reinterpret_cast<uint4 *>(q);
            const int kp8 = kp >> 3;
            for (int i = lane; i < kp8; i += 32) q4[i] = z;
            for (int l = (kp8 << 3) + lane; l < kp; l += 32) q[l] = 0;
        } else {
            for (int l = lane; l < kp; l += 32) q[l] = 0;
        }
    } else {
        const float scale = pow2f(15 - e);
        if (s.vec) {
            const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
            uint4 *q4 = reinterpret_cast<uint4 *>(q);
            for (int i = lane; i < n8; i += 32) {
                const uint4 w = __ldg(p4 + i);
                uint4 o;
                o.x = conv2_fast(w.x, scale);
                o.y = conv2_fast(w.y, scale);
                o.z = conv2_fast(w.z, scale);
                o.w = conv2_fast(w.w, scale);
                q4[i] = o;
            }
        }
        for (int l = k8 + lane; l < k; l += 32) q[l] = f2h_rn(__fmul_rn(bf2f(__ldg(p + l)), scale));
        for (int l = k + lane; l < kp; l += 32) q[l] = 0;
    }
    if (lane == 0) finish(s, v, bad, e);
}

// Vectorized strided BF16 fast scale:
// When s.dlstride == 1 (new default in tc_fast!), transposes each 64x32 tile in 4 KB XOR-swizzled SMEM
// and writes K-contiguous uint4 (STG.E.128) so NN/NT/TT execute as peak-speed TN inside cublasLt!
static __device__ __forceinline__ void scale_strided_fast(const VfSeg &s, int blk, const VfScaleArgs &a)
{
    __shared__ union {
        unsigned sred[16][64];
        unsigned short stile[64][32];
    } u;
    __shared__ float sscale[64];
    const int tid = threadIdx.x;
    const int v0 = blk * 64;
    const int lv = tid & 15;      // 16 groups of 4 vectors = 64 vectors
    const int lk = tid >> 4;      // 16 concurrent k-rows per iteration
    const int vbase = v0 + lv * 4;
    const bool align_src = (s.vstride == 1) && (vbase + 4 <= s.R) &&
                           (((unsigned long long)(s.src + vbase) & 7ull) == 0ull) && ((s.lstride & 3) == 0);
    unsigned mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
    if (align_src) {
        for (int l = lk; l < a.k; l += 16) {
            const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s.src + (long long)l * s.lstride + vbase));
            mx0 = umax32(mx0, w.x & 0x7fffu);
            mx1 = umax32(mx1, (w.x >> 16) & 0x7fffu);
            mx2 = umax32(mx2, w.y & 0x7fffu);
            mx3 = umax32(mx3, (w.y >> 16) & 0x7fffu);
        }
    } else {
        for (int l = lk; l < a.k; l += 16) {
            const unsigned short *row = s.src + (long long)l * s.lstride;
            if (vbase + 0 < s.R) mx0 = umax32(mx0, (unsigned)__ldg(row + (long long)(vbase + 0) * s.vstride) & 0x7fffu);
            if (vbase + 1 < s.R) mx1 = umax32(mx1, (unsigned)__ldg(row + (long long)(vbase + 1) * s.vstride) & 0x7fffu);
            if (vbase + 2 < s.R) mx2 = umax32(mx2, (unsigned)__ldg(row + (long long)(vbase + 2) * s.vstride) & 0x7fffu);
            if (vbase + 3 < s.R) mx3 = umax32(mx3, (unsigned)__ldg(row + (long long)(vbase + 3) * s.vstride) & 0x7fffu);
        }
    }
    u.sred[lk][lv * 4 + 0] = mx0;
    u.sred[lk][lv * 4 + 1] = mx1;
    u.sred[lk][lv * 4 + 2] = mx2;
    u.sred[lk][lv * 4 + 3] = mx3;
    __syncthreads();
    if (tid < 64) {
        unsigned m = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) m = umax32(m, u.sred[w][tid]);
        int e;
        const int bad = classify_fast(m, e);
        sscale[tid] = bad ? 0.0f : pow2f(15 - e);
        if (v0 + tid < s.R) finish(s, v0 + tid, bad, e);
    }
    __syncthreads();

    const float sc0 = sscale[lv * 4 + 0], sc1 = sscale[lv * 4 + 1];
    const float sc2 = sscale[lv * 4 + 2], sc3 = sscale[lv * 4 + 3];

    if (s.dlstride == 1) {
        const int wr_v = tid >> 2;
        const int wr_c4 = tid & 3;
        const int sw_wr = swiz_c4(wr_v, wr_c4) << 3;
        const int sw_st0 = (swiz_c4(lv * 4 + 0, lk >> 2) << 2) | (lk & 3);
        const int sw_st1 = (swiz_c4(lv * 4 + 1, lk >> 2) << 2) | (lk & 3);
        const int sw_st2 = (swiz_c4(lv * 4 + 2, lk >> 2) << 2) | (lk & 3);
        const int sw_st3 = (swiz_c4(lv * 4 + 3, lk >> 2) << 2) | (lk & 3);
        for (int lbase = 0; lbase < a.kp; lbase += 32) {
            const int k0 = lbase + 2 * lk, k1 = k0 + 1;
            unsigned p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if (align_src) {
                if (k0 < a.k) {
                    const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s.src + (long long)k0 * s.lstride + vbase));
                    p0 = f2h_rn(__fmul_rn(bf2f(w.x & 0xffffu), sc0));
                    p1 = f2h_rn(__fmul_rn(bf2f(w.x >> 16), sc1));
                    p2 = f2h_rn(__fmul_rn(bf2f(w.y & 0xffffu), sc2));
                    p3 = f2h_rn(__fmul_rn(bf2f(w.y >> 16), sc3));
                }
                if (k1 < a.k) {
                    const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s.src + (long long)k1 * s.lstride + vbase));
                    p0 |= (unsigned)f2h_rn(__fmul_rn(bf2f(w.x & 0xffffu), sc0)) << 16;
                    p1 |= (unsigned)f2h_rn(__fmul_rn(bf2f(w.x >> 16), sc1)) << 16;
                    p2 |= (unsigned)f2h_rn(__fmul_rn(bf2f(w.y & 0xffffu), sc2)) << 16;
                    p3 |= (unsigned)f2h_rn(__fmul_rn(bf2f(w.y >> 16), sc3)) << 16;
                }
            } else {
                if (k0 < a.k) {
                    const unsigned short *r0 = s.src + (long long)k0 * s.lstride;
                    if (vbase + 0 < s.R) p0 = f2h_rn(__fmul_rn(bf2f(__ldg(r0 + (long long)(vbase + 0) * s.vstride)), sc0));
                    if (vbase + 1 < s.R) p1 = f2h_rn(__fmul_rn(bf2f(__ldg(r0 + (long long)(vbase + 1) * s.vstride)), sc1));
                    if (vbase + 2 < s.R) p2 = f2h_rn(__fmul_rn(bf2f(__ldg(r0 + (long long)(vbase + 2) * s.vstride)), sc2));
                    if (vbase + 3 < s.R) p3 = f2h_rn(__fmul_rn(bf2f(__ldg(r0 + (long long)(vbase + 3) * s.vstride)), sc3));
                }
                if (k1 < a.k) {
                    const unsigned short *r1 = s.src + (long long)k1 * s.lstride;
                    if (vbase + 0 < s.R) p0 |= (unsigned)f2h_rn(__fmul_rn(bf2f(__ldg(r1 + (long long)(vbase + 0) * s.vstride)), sc0)) << 16;
                    if (vbase + 1 < s.R) p1 |= (unsigned)f2h_rn(__fmul_rn(bf2f(__ldg(r1 + (long long)(vbase + 1) * s.vstride)), sc1)) << 16;
                    if (vbase + 2 < s.R) p2 |= (unsigned)f2h_rn(__fmul_rn(bf2f(__ldg(r1 + (long long)(vbase + 2) * s.vstride)), sc2)) << 16;
                    if (vbase + 3 < s.R) p3 |= (unsigned)f2h_rn(__fmul_rn(bf2f(__ldg(r1 + (long long)(vbase + 3) * s.vstride)), sc3)) << 16;
                }
            }
            reinterpret_cast<unsigned *>(&u.stile[lv * 4 + 0][0])[sw_st0] = p0;
            reinterpret_cast<unsigned *>(&u.stile[lv * 4 + 1][0])[sw_st1] = p1;
            reinterpret_cast<unsigned *>(&u.stile[lv * 4 + 2][0])[sw_st2] = p2;
            reinterpret_cast<unsigned *>(&u.stile[lv * 4 + 3][0])[sw_st3] = p3;
            __syncthreads();
            const int gv = v0 + wr_v;
            const int gk = lbase + (wr_c4 << 3);
            if (gv < s.R && gk < a.kp) {
                const uint4 out_v = *reinterpret_cast<const uint4 *>(&u.stile[wr_v][sw_wr]);
                unsigned short *dst_p = s.dst + (long long)gv * s.dvstride + gk;
                if (gk + 8 <= a.kp && (((unsigned long long)dst_p & 15ull) == 0ull)) {
                    *reinterpret_cast<uint4 *>(dst_p) = out_v;
                } else {
                    if (gk + 0 < a.kp) dst_p[0] = (unsigned short)(out_v.x & 0xffffu);
                    if (gk + 1 < a.kp) dst_p[1] = (unsigned short)(out_v.x >> 16);
                    if (gk + 2 < a.kp) dst_p[2] = (unsigned short)(out_v.y & 0xffffu);
                    if (gk + 3 < a.kp) dst_p[3] = (unsigned short)(out_v.y >> 16);
                    if (gk + 4 < a.kp) dst_p[4] = (unsigned short)(out_v.z & 0xffffu);
                    if (gk + 5 < a.kp) dst_p[5] = (unsigned short)(out_v.z >> 16);
                    if (gk + 6 < a.kp) dst_p[6] = (unsigned short)(out_v.w & 0xffffu);
                    if (gk + 7 < a.kp) dst_p[7] = (unsigned short)(out_v.w >> 16);
                }
            }
            __syncthreads();
        }
        return;
    }

    // Legacy non-transposed strided write (when s.dlstride != 1)
    const bool align_dst = align_src && (s.dvstride == 1) && (((unsigned long long)(s.dst + vbase) & 7ull) == 0ull) &&
                           ((s.dlstride & 3) == 0);
    if (align_dst) {
        for (int l = lk; l < a.kp; l += 16) {
            uint2 o = {0u, 0u};
            if (l < a.k) {
                const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s.src + (long long)l * s.lstride + vbase));
                o.x = (unsigned)f2h_rn(__fmul_rn(bf2f(w.x & 0xffffu), sc0)) |
                      ((unsigned)f2h_rn(__fmul_rn(bf2f(w.x >> 16), sc1)) << 16);
                o.y = (unsigned)f2h_rn(__fmul_rn(bf2f(w.y & 0xffffu), sc2)) |
                      ((unsigned)f2h_rn(__fmul_rn(bf2f(w.y >> 16), sc3)) << 16);
            }
            *reinterpret_cast<uint2 *>(s.dst + (long long)l * s.dlstride + vbase) = o;
        }
    } else {
        for (int l = lk; l < a.kp; l += 16) {
            unsigned short *drow = s.dst + (long long)l * s.dlstride;
            const unsigned short *row = s.src + (long long)l * s.lstride;
            if (vbase + 0 < s.R) drow[(long long)(vbase + 0) * s.dvstride] = l < a.k ? f2h_rn(__fmul_rn(bf2f(__ldg(row + (long long)(vbase + 0) * s.vstride)), sc0)) : 0;
            if (vbase + 1 < s.R) drow[(long long)(vbase + 1) * s.dvstride] = l < a.k ? f2h_rn(__fmul_rn(bf2f(__ldg(row + (long long)(vbase + 1) * s.vstride)), sc1)) : 0;
            if (vbase + 2 < s.R) drow[(long long)(vbase + 2) * s.dvstride] = l < a.k ? f2h_rn(__fmul_rn(bf2f(__ldg(row + (long long)(vbase + 2) * s.vstride)), sc2)) : 0;
            if (vbase + 3 < s.R) drow[(long long)(vbase + 3) * s.dvstride] = l < a.k ? f2h_rn(__fmul_rn(bf2f(__ldg(row + (long long)(vbase + 3) * s.vstride)), sc3)) : 0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) vf_bf16_scale_fast(VfScaleArgs a)
{
    int blk = blockIdx.x;
    if (blk < a.seg[0].nblocks) {
        if (a.seg[0].contig)
            scale_contig_fast(a.seg[0], blk, a);
        else
            scale_strided_fast(a.seg[0], blk, a);
    } else {
        blk -= a.seg[0].nblocks;
        if (a.seg[1].contig)
            scale_contig_fast(a.seg[1], blk, a);
        else
            scale_strided_fast(a.seg[1], blk, a);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) vf_bf16_scale_fast_batched(VfScaleBatchArgs a)
{
    const int b = blockIdx.y;
    if (b >= a.batch) return;
    int blk = blockIdx.x;
    const int si = blk < a.base.seg[0].nblocks ? 0 : 1;
    if (si == 1) blk -= a.base.seg[0].nblocks;
    VfSeg s = a.base.seg[si];
    if (a.src_ptrs[si])
        s.src = reinterpret_cast<const unsigned short *>(ldg_cptr(a.src_ptrs[si] + b));
    else
        s.src += (long long)b * a.stride_src[si];
    s.dst += (long long)b * a.stride_dst[si];
    s.e += (long long)b * a.stride_e[si];
    s.count = NULL;
    if (s.contig) {
        s.vec = (((unsigned long long)s.src & 15ull) == 0ull) && ((s.vstride & 7) == 0);
        scale_contig_fast(s, blk, a.base);
    } else {
        scale_strided_fast(s, blk, a.base);
    }
}

// Read-only BF16 max-exponent pre-pass for Fused BF16 GEMM/BMM & Skinny-TC (zero A16/B16 global write!).
static __device__ __forceinline__ void bf16_exp_seg(const VfBf16ExpSeg &s, int blk, int b, int k)
{
    const unsigned short *src_b = s.src_ptrs ? reinterpret_cast<const unsigned short *>(ldg_cptr(s.src_ptrs + b))
                                             : (s.src + (long long)b * s.stride_src);
    int *e_b = s.e + (long long)b * s.stride_e;
    if (s.contig) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int v = blk * 8 + warp;
        if (v >= s.R) return;
        const unsigned short *p = src_b + (long long)v * s.vstride;
        const bool vec = (((unsigned long long)p & 15ull) == 0ull);
        const int k8 = vec ? (k & ~7) : 0;
        unsigned mx = 0;
        if (vec) {
            const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
            for (int i = lane; i < (k8 >> 3); i += 32) {
                const uint4 w = __ldg(p4 + i);
                mx = umax32(mx, umax32(umax32(absmax2(w.x), absmax2(w.y)), umax32(absmax2(w.z), absmax2(w.w))));
            }
        }
        for (int l = k8 + lane; l < k; l += 32) mx = umax32(mx, (unsigned)__ldg(p + l) & 0x7fffu);
        mx = warp_max_u(mx);
        if (lane == 0) {
            int e;
            const int bad = classify_full_bf16(mx, e);
            e_b[v] = bad ? VF_BF16_SENT : e;
        }
    } else {
        __shared__ unsigned sred[16][64];
        const int tid = threadIdx.x;
        const int v0 = blk * 64;
        const int lv = tid & 15, lk = tid >> 4;
        const int vbase = v0 + lv * 4;
        const bool align4 = (s.vstride == 1) && (vbase + 4 <= s.R) &&
                            (((unsigned long long)(src_b + vbase) & 7ull) == 0ull) && ((s.lstride & 3) == 0);
        unsigned mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
        if (align4) {
            for (int l = lk; l < k; l += 16) {
                const uint2 w = __ldg(reinterpret_cast<const uint2 *>(src_b + (long long)l * s.lstride + vbase));
                mx0 = umax32(mx0, w.x & 0x7fffu);
                mx1 = umax32(mx1, (w.x >> 16) & 0x7fffu);
                mx2 = umax32(mx2, w.y & 0x7fffu);
                mx3 = umax32(mx3, (w.y >> 16) & 0x7fffu);
            }
        } else {
            for (int l = lk; l < k; l += 16) {
                const unsigned short *row = src_b + (long long)l * s.lstride;
                if (vbase + 0 < s.R) mx0 = umax32(mx0, (unsigned)__ldg(row + (long long)(vbase + 0) * s.vstride) & 0x7fffu);
                if (vbase + 1 < s.R) mx1 = umax32(mx1, (unsigned)__ldg(row + (long long)(vbase + 1) * s.vstride) & 0x7fffu);
                if (vbase + 2 < s.R) mx2 = umax32(mx2, (unsigned)__ldg(row + (long long)(vbase + 2) * s.vstride) & 0x7fffu);
                if (vbase + 3 < s.R) mx3 = umax32(mx3, (unsigned)__ldg(row + (long long)(vbase + 3) * s.vstride) & 0x7fffu);
            }
        }
        sred[lk][lv * 4 + 0] = mx0;
        sred[lk][lv * 4 + 1] = mx1;
        sred[lk][lv * 4 + 2] = mx2;
        sred[lk][lv * 4 + 3] = mx3;
        __syncthreads();
        if (tid < 64 && v0 + tid < s.R) {
            unsigned m = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) m = umax32(m, sred[w][tid]);
            int e;
            const int bad = classify_full_bf16(m, e);
            e_b[v0 + tid] = bad ? VF_BF16_SENT : e;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) vf_bf16_exp_prepass(VfBf16ExpArgs a)
{
    const int b = blockIdx.y;
    if (b >= a.batch) return;
    int blk = blockIdx.x;
    if (blk < a.seg[0].nblocks) {
        bf16_exp_seg(a.seg[0], blk, b, a.k);
    } else {
        blk -= a.seg[0].nblocks;
        bf16_exp_seg(a.seg[1], blk, b, a.k);
    }
}

// Batched / FP16-partial BF16 epilogue (gridDim.z == batch; supports C_ptrs/D_ptrs, bias_col, and vec4 float4/uint2!).
extern "C" __global__ void __launch_bounds__(128, 8) vf_bf16_epilogue_batched(VfEpiBatchArgs p)
{
    const int b = blockIdx.z;
    if (b >= p.batch) return;
    const int *eA = p.base.eA + (long long)b * p.stride_eA;
    const int *eB = p.base.eB + (long long)b * p.stride_eB;
    VfOut o = p.base.o;
    const size_t es = o.dtype ? 2 : 4;
    if (p.C_ptrs)
        o.C = ldg_cptr(p.C_ptrs + b);
    else if (o.C)
        o.C = reinterpret_cast<const char *>(o.C) + (long long)b * p.stride_C * (long long)es;
    if (p.D_ptrs)
        o.D = ldg_mptr(p.D_ptrs + b);
    else
        o.D = reinterpret_cast<char *>(o.D) + (long long)b * p.stride_D * (long long)es;
    if (o.btype >= 0 && o.bias && p.bias_stride) {
        const size_t bes = o.btype == 0 ? 4 : 2;
        o.bias = reinterpret_cast<const char *>(o.bias) + (long long)b * p.bias_stride * (long long)bes;
    }
    const Scal sc = scalars(o);
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.base.n);
    const long long cp_base = (long long)b * p.stride_cp;

    if (p.vec4 && !p.fp16_cp && (((unsigned long long)o.D & (o.dtype ? 7ull : 15ull)) == 0ull)) {
        const int i = (blockIdx.x * 128 + threadIdx.x) * 4;
        if (i >= p.base.mc) return;
        const int4 ea = *reinterpret_cast<const int4 *>(eA + i);
        const bool all_ok = (ea.x != VF_BF16_SENT) & (ea.y != VF_BF16_SENT) & (ea.z != VF_BF16_SENT) & (ea.w != VF_BF16_SENT);
        const bool any_ok = (ea.x != VF_BF16_SENT) | (ea.y != VF_BF16_SENT) | (ea.z != VF_BF16_SENT) | (ea.w != VF_BF16_SENT);
        if (!any_ok) return;
        const float *cpf = p.base.cp + cp_base;
        for (int j = j0; j < j1; ++j) {
            const int eb = eB[j];
            if (eb == VF_BF16_SENT) continue;
            const long long off = (long long)j * p.base.mc + i;
            float4 acc;
            if (p.base.ns == 1) {
                acc = *reinterpret_cast<const float4 *>(cpf + off);
            } else {
                acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < p.base.ns; ++s) {
                    const float4 v = *reinterpret_cast<const float4 *>(cpf + s * p.base.cpstride + off);
                    acc.x = __fadd_rn(acc.x, v.x);
                    acc.y = __fadd_rn(acc.y, v.y);
                    acc.z = __fadd_rn(acc.z, v.z);
                    acc.w = __fadd_rn(acc.w, v.w);
                }
            }
            const long long didx = (long long)j * o.ldd + i;
            const long long cidx = (long long)j * o.ldc + i;
            if (all_ok) {
                float v0 = finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.x, pow2f(ea.x + eb - 30))), i + 0, j, cidx + 0);
                float v1 = finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.y, pow2f(ea.y + eb - 30))), i + 1, j, cidx + 1);
                float v2 = finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.z, pow2f(ea.z + eb - 30))), i + 2, j, cidx + 2);
                float v3 = finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.w, pow2f(ea.w + eb - 30))), i + 3, j, cidx + 3);
                if (o.dtype) {
                    uint2 out_u2;
                    out_u2.x = (unsigned)f2bf(v0) | ((unsigned)f2bf(v1) << 16);
                    out_u2.y = (unsigned)f2bf(v2) | ((unsigned)f2bf(v3) << 16);
                    *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(o.D) + didx) = out_u2;
                } else {
                    *reinterpret_cast<float4 *>(reinterpret_cast<float *>(o.D) + didx) = make_float4(v0, v1, v2, v3);
                }
            } else {
                if (ea.x != VF_BF16_SENT) wr_d(o, didx + 0, finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.x, pow2f(ea.x + eb - 30))), i + 0, j, cidx + 0));
                if (ea.y != VF_BF16_SENT) wr_d(o, didx + 1, finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.y, pow2f(ea.y + eb - 30))), i + 1, j, cidx + 1));
                if (ea.z != VF_BF16_SENT) wr_d(o, didx + 2, finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.z, pow2f(ea.z + eb - 30))), i + 2, j, cidx + 2));
                if (ea.w != VF_BF16_SENT) wr_d(o, didx + 3, finalize_ij(o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.w, pow2f(ea.w + eb - 30))), i + 3, j, cidx + 3));
            }
        }
        return;
    }

    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.base.mc) return;
    const int ea = eA[i];
    if (ea == VF_BF16_SENT) return;
    for (int j = j0; j < j1; ++j) {
        const int eb = eB[j];
        if (eb == VF_BF16_SENT) continue;
        const long long off = (long long)j * p.base.mc + i;
        float acc = 0.0f;
        if (p.fp16_cp) {
            const unsigned short *cph = reinterpret_cast<const unsigned short *>(p.base.cp) + cp_base;
            for (int s = 0; s < p.base.ns; ++s) acc = __fadd_rn(acc, h2f(cph[s * p.base.cpstride + off]));
        } else {
            const float *cpf = p.base.cp + cp_base;
            for (int s = 0; s < p.base.ns; ++s) acc = __fadd_rn(acc, cpf[s * p.base.cpstride + off]);
        }
        float v = __fmul_rn(sc.alpha, __fmul_rn(acc, pow2f(ea + eb - 30)));
        v = finalize_ij(o, sc, v, i, j, (long long)j * o.ldc + i);
        wr_d(o, (long long)j * o.ldd + i, v);
    }
}

// Vectorized bf16 epilogue: 4 contiguous rows per thread (float4 Cp load, uint2 bf16 / float4 fp32 store).
extern "C" __global__ void __launch_bounds__(128, 8) vf_bf16_epilogue_vec(VfEpiArgs p)
{
    const int i = (blockIdx.x * 128 + threadIdx.x) * 4;
    if (i >= p.mc) return;
    const int4 ea = *reinterpret_cast<const int4 *>(p.eA + i);
    const bool all_ok = (ea.x != VF_BF16_SENT) & (ea.y != VF_BF16_SENT) & (ea.z != VF_BF16_SENT) & (ea.w != VF_BF16_SENT);
    const bool any_ok = (ea.x != VF_BF16_SENT) | (ea.y != VF_BF16_SENT) | (ea.z != VF_BF16_SENT) | (ea.w != VF_BF16_SENT);
    if (!any_ok) return;
    const Scal sc = scalars(p.o);
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    for (int j = j0; j < j1; ++j) {
        const int eb = p.eB[j];
        if (eb == VF_BF16_SENT) continue;
        const long long off = (long long)j * p.mc + i;
        float4 acc;
        if (p.ns == 1) {
            acc = *reinterpret_cast<const float4 *>(p.cp + off);
        } else {
            acc.x = acc.y = acc.z = acc.w = 0.0f;
            for (int s = 0; s < p.ns; ++s) {
                const float4 v = *reinterpret_cast<const float4 *>(p.cp + s * p.cpstride + off);
                acc.x = __fadd_rn(acc.x, v.x);
                acc.y = __fadd_rn(acc.y, v.y);
                acc.z = __fadd_rn(acc.z, v.z);
                acc.w = __fadd_rn(acc.w, v.w);
            }
        }
        const long long didx = (long long)j * p.o.ldd + i;
        const long long cidx = (long long)j * p.o.ldc + i;
        if (all_ok) {
            float v0 = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.x, pow2f(ea.x + eb - 30))), i + 0, j, cidx + 0);
            float v1 = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.y, pow2f(ea.y + eb - 30))), i + 1, j, cidx + 1);
            float v2 = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.z, pow2f(ea.z + eb - 30))), i + 2, j, cidx + 2);
            float v3 = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.w, pow2f(ea.w + eb - 30))), i + 3, j, cidx + 3);
            if (p.o.dtype) {
                uint2 out;
                out.x = (unsigned)f2bf(v0) | ((unsigned)f2bf(v1) << 16);
                out.y = (unsigned)f2bf(v2) | ((unsigned)f2bf(v3) << 16);
                *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(p.o.D) + didx) = out;
            } else {
                float4 out = make_float4(v0, v1, v2, v3);
                *reinterpret_cast<float4 *>(reinterpret_cast<float *>(p.o.D) + didx) = out;
            }
        } else {
            if (ea.x != VF_BF16_SENT) wr_d(p.o, didx + 0, finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.x, pow2f(ea.x + eb - 30))), i + 0, j, cidx + 0));
            if (ea.y != VF_BF16_SENT) wr_d(p.o, didx + 1, finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.y, pow2f(ea.y + eb - 30))), i + 1, j, cidx + 1));
            if (ea.z != VF_BF16_SENT) wr_d(p.o, didx + 2, finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.z, pow2f(ea.z + eb - 30))), i + 2, j, cidx + 2));
            if (ea.w != VF_BF16_SENT) wr_d(p.o, didx + 3, finalize_ij(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.w, pow2f(ea.w + eb - 30))), i + 3, j, cidx + 3));
        }
    }
}

template <int MAX_N>
static __device__ __forceinline__ void bf16_gemv_body(const VfSkArgs &p)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + warp;
    if (i >= p.m) return;
    const int n = p.n;
    const int k8 = p.k >> 3;
    const uint4 *pA = reinterpret_cast<const uint4 *>(p.A + (long long)i * p.a_si);
    const long long b_sj8 = p.b_sj >> 3;
    const uint4 *pB = reinterpret_cast<const uint4 *>(p.B);
    float acc[MAX_N];
#pragma unroll
    for (int j = 0; j < MAX_N; ++j) acc[j] = 0.0f;

    for (int c = lane; c < k8; c += 32) {
        const uint4 a = __ldg(pA + c);
        const float a0 = bf2f(a.x & 0xffffu), a1 = bf2f(a.x >> 16);
        const float a2 = bf2f(a.y & 0xffffu), a3 = bf2f(a.y >> 16);
        const float a4 = bf2f(a.z & 0xffffu), a5 = bf2f(a.z >> 16);
        const float a6 = bf2f(a.w & 0xffffu), a7 = bf2f(a.w >> 16);
#pragma unroll
        for (int j = 0; j < MAX_N; ++j) {
            if (j >= n) break;
            const uint4 b = __ldg(pB + (long long)j * b_sj8 + c);
            acc[j] = __fmaf_rn(a0, bf2f(b.x & 0xffffu), acc[j]);
            acc[j] = __fmaf_rn(a1, bf2f(b.x >> 16), acc[j]);
            acc[j] = __fmaf_rn(a2, bf2f(b.y & 0xffffu), acc[j]);
            acc[j] = __fmaf_rn(a3, bf2f(b.y >> 16), acc[j]);
            acc[j] = __fmaf_rn(a4, bf2f(b.z & 0xffffu), acc[j]);
            acc[j] = __fmaf_rn(a5, bf2f(b.z >> 16), acc[j]);
            acc[j] = __fmaf_rn(a6, bf2f(b.w & 0xffffu), acc[j]);
            acc[j] = __fmaf_rn(a7, bf2f(b.w >> 16), acc[j]);
        }
    }
    const Scal sc = scalars(p.o);
#pragma unroll
    for (int j = 0; j < MAX_N; ++j) {
        if (j >= n) break;
        const float sum = warp_sum_f(acc[j]);
        if (lane == 0) {
            const float v = finalize_ij(p.o, sc, __fmul_rn(sc.alpha, sum), i, j, (long long)j * p.o.ldc + i);
            wr_d(p.o, (long long)j * p.o.ldd + i, v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_1(VfSkArgs p) { bf16_gemv_body<1>(p); }
extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_4(VfSkArgs p) { bf16_gemv_body<4>(p); }
extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_8(VfSkArgs p) { bf16_gemv_body<8>(p); }
extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_16(VfSkArgs p) { bf16_gemv_body<16>(p); }

// ---- 100% bit-exact INT8-in-FP16-TensorCore kernels (VF_CUBLAS_INT8_TC=1) -------------------------
static __device__ __forceinline__ void i8x4_to_f16x4(unsigned w, unsigned &h01, unsigned &h23)
{
    const unsigned u = w ^ 0x80808080u;
    const unsigned p01 = __byte_perm(u, 0x64646464u, 0x5140u);
    const unsigned p23 = __byte_perm(u, 0x64646464u, 0x7362u);
    const unsigned neg1152 = 0xE480E480u;
    asm("add.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(p01), "r"(neg1152));
    asm("add.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(p23), "r"(neg1152));
}

static __device__ __forceinline__ unsigned short i8_to_f16_scalar(signed char x)
{
    return f2h_rn((float)(int)x);
}

static __device__ __forceinline__ int f32_to_i32_exact(float x)
{
    int i;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(x));
    return i;
}

static __device__ __forceinline__ void i8_conv_seg(const VfI8Seg &s, int blk, int k, int kp)
{
    if (s.contig) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int v = blk * 8 + warp;
        if (v >= s.R) return;
        const signed char *p = s.src + (long long)v * s.vstride;
        unsigned short *q = s.dst + (long long)v * s.dvstride;
        const int k8 = s.vec ? (k & ~7) : 0;
        if (s.vec) {
            const uint2 *p2 = reinterpret_cast<const uint2 *>(p);
            uint4 *q4 = reinterpret_cast<uint4 *>(q);
            const int n8 = k8 >> 3;
            for (int i = lane; i < n8; i += 32) {
                const uint2 w = __ldg(p2 + i);
                uint4 o;
                i8x4_to_f16x4(w.x, o.x, o.y);
                i8x4_to_f16x4(w.y, o.z, o.w);
                q4[i] = o;
            }
        }
        for (int l = k8 + lane; l < k; l += 32) q[l] = i8_to_f16_scalar(__ldg(p + l));
        for (int l = k + lane; l < kp; l += 32) q[l] = 0;
    } else if (s.dlstride == 1) {
        // SMEM 64x32 XOR-swizzled transpose -> K-contiguous A16/B16 so NN/NT/TT run as TN in cublasLt!
        __shared__ unsigned short stile[64][32];
        const int tid = threadIdx.x;
        const int vtiles = (s.R + 63) >> 6;
        const int vt = blk % vtiles;
        const int kt = blk / vtiles;
        const int v0 = vt * 64;
        const int lbase = kt * 32;
        const int lv = tid & 15;
        const int lk = tid >> 4;
        const int vbase = v0 + lv * 4;
        const int k0 = lbase + 2 * lk, k1 = k0 + 1;
        const bool align4 = (s.vstride == 1) && (vbase + 4 <= s.R) &&
                            (((unsigned long long)(s.src + vbase) & 3ull) == 0ull) && ((s.lstride & 3) == 0);
        unsigned h0_e = 0, h1_e = 0, h2_e = 0, h3_e = 0;
        unsigned h0_o = 0, h1_o = 0, h2_o = 0, h3_o = 0;
        if (align4) {
            if (k0 < k) {
                const unsigned w = __ldg(reinterpret_cast<const unsigned *>(s.src + (long long)k0 * s.lstride + vbase));
                unsigned a01, a23;
                i8x4_to_f16x4(w, a01, a23);
                h0_e = a01 & 0xffffu; h1_e = a01 >> 16; h2_e = a23 & 0xffffu; h3_e = a23 >> 16;
            }
            if (k1 < k) {
                const unsigned w = __ldg(reinterpret_cast<const unsigned *>(s.src + (long long)k1 * s.lstride + vbase));
                unsigned a01, a23;
                i8x4_to_f16x4(w, a01, a23);
                h0_o = a01 & 0xffffu; h1_o = a01 >> 16; h2_o = a23 & 0xffffu; h3_o = a23 >> 16;
            }
        } else {
            if (k0 < k) {
                const signed char *r0 = s.src + (long long)k0 * s.lstride;
                if (vbase + 0 < s.R) h0_e = i8_to_f16_scalar(__ldg(r0 + (long long)(vbase + 0) * s.vstride));
                if (vbase + 1 < s.R) h1_e = i8_to_f16_scalar(__ldg(r0 + (long long)(vbase + 1) * s.vstride));
                if (vbase + 2 < s.R) h2_e = i8_to_f16_scalar(__ldg(r0 + (long long)(vbase + 2) * s.vstride));
                if (vbase + 3 < s.R) h3_e = i8_to_f16_scalar(__ldg(r0 + (long long)(vbase + 3) * s.vstride));
            }
            if (k1 < k) {
                const signed char *r1 = s.src + (long long)k1 * s.lstride;
                if (vbase + 0 < s.R) h0_o = i8_to_f16_scalar(__ldg(r1 + (long long)(vbase + 0) * s.vstride));
                if (vbase + 1 < s.R) h1_o = i8_to_f16_scalar(__ldg(r1 + (long long)(vbase + 1) * s.vstride));
                if (vbase + 2 < s.R) h2_o = i8_to_f16_scalar(__ldg(r1 + (long long)(vbase + 2) * s.vstride));
                if (vbase + 3 < s.R) h3_o = i8_to_f16_scalar(__ldg(r1 + (long long)(vbase + 3) * s.vstride));
            }
        }
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 0][0])[(swiz_c4(lv * 4 + 0, lk >> 2) << 2) | (lk & 3)] = h0_e | (h0_o << 16);
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 1][0])[(swiz_c4(lv * 4 + 1, lk >> 2) << 2) | (lk & 3)] = h1_e | (h1_o << 16);
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 2][0])[(swiz_c4(lv * 4 + 2, lk >> 2) << 2) | (lk & 3)] = h2_e | (h2_o << 16);
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 3][0])[(swiz_c4(lv * 4 + 3, lk >> 2) << 2) | (lk & 3)] = h3_e | (h3_o << 16);
        __syncthreads();
        const int wr_v = tid >> 2, wr_c4 = tid & 3;
        const int gv = v0 + wr_v, gk = lbase + (wr_c4 << 3);
        if (gv < s.R && gk < kp) {
            const uint4 out_v = *reinterpret_cast<const uint4 *>(&stile[wr_v][swiz_c4(wr_v, wr_c4) << 3]);
            unsigned short *dst_p = s.dst + (long long)gv * s.dvstride + gk;
            if (gk + 8 <= kp && (((unsigned long long)dst_p & 15ull) == 0ull)) {
                *reinterpret_cast<uint4 *>(dst_p) = out_v;
            } else {
                if (gk + 0 < kp) dst_p[0] = (unsigned short)(out_v.x & 0xffffu);
                if (gk + 1 < kp) dst_p[1] = (unsigned short)(out_v.x >> 16);
                if (gk + 2 < kp) dst_p[2] = (unsigned short)(out_v.y & 0xffffu);
                if (gk + 3 < kp) dst_p[3] = (unsigned short)(out_v.y >> 16);
                if (gk + 4 < kp) dst_p[4] = (unsigned short)(out_v.z & 0xffffu);
                if (gk + 5 < kp) dst_p[5] = (unsigned short)(out_v.z >> 16);
                if (gk + 6 < kp) dst_p[6] = (unsigned short)(out_v.w & 0xffffu);
                if (gk + 7 < kp) dst_p[7] = (unsigned short)(out_v.w >> 16);
            }
        }
    } else {
        const int vtiles = (s.R + 63) >> 6;
        const int vt = blk % vtiles, kt = blk / vtiles;
        const int v0 = vt * 64, lbase = kt * 32;
        const int v = v0 + (threadIdx.x & 63), l0 = lbase + (threadIdx.x >> 6);
        if (v >= s.R) return;
        const int l1 = imin32(lbase + 32, kp);
        for (int l = l0; l < l1; l += 4) {
            unsigned short h = 0;
            if (l < k) h = i8_to_f16_scalar(__ldg(s.src + (long long)l * s.lstride + v));
            s.dst[(long long)l * s.dlstride + v] = h;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) vf_i8_to_f16(VfI8ConvArgs a)
{
    int blk = blockIdx.x;
    if (blk < a.seg[0].nblocks) {
        i8_conv_seg(a.seg[0], blk, a.k, a.kp);
    } else {
        blk -= a.seg[0].nblocks;
        i8_conv_seg(a.seg[1], blk, a.k, a.kp);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) vf_i8_to_f16_batched(VfI8ConvBatchArgs a)
{
    const int b = blockIdx.y;
    if (b >= a.batch) return;
    int blk = blockIdx.x;
    const int si = blk < a.base.seg[0].nblocks ? 0 : 1;
    if (si == 1) blk -= a.base.seg[0].nblocks;
    VfI8Seg s = a.base.seg[si];
    if (a.src_ptrs[si])
        s.src = reinterpret_cast<const signed char *>(ldg_cptr(a.src_ptrs[si] + b));
    else
        s.src += (long long)b * a.stride_src[si];
    s.dst += (long long)b * a.stride_dst[si];
    if (s.contig) s.vec = (((unsigned long long)s.src & 7ull) == 0ull) && ((s.vstride & 7) == 0);
    i8_conv_seg(s, blk, a.base.k, a.base.kp);
}

// Fast vectorized int32 epilogue: alpha_i == 1, beta == 0, out_dtype == int32, mc % 4 == 0, ldd % 4 == 0, 16B aligned D.
extern "C" __global__ void __launch_bounds__(128, 8) vf_i8_epilogue_vec(VfI8EpiArgs p)
{
    const int i = (blockIdx.x * 128 + threadIdx.x) * 4;
    if (i >= p.mc) return;
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    for (int j = j0; j < j1; ++j) {
        const long long off = (long long)j * p.mc + i;
        unsigned s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int s = 0; s < p.ns; ++s) {
            const float4 v = *reinterpret_cast<const float4 *>(p.cp + s * p.cpstride + off);
            s0 += (unsigned)f32_to_i32_exact(v.x);
            s1 += (unsigned)f32_to_i32_exact(v.y);
            s2 += (unsigned)f32_to_i32_exact(v.z);
            s3 += (unsigned)f32_to_i32_exact(v.w);
        }
        int4 out = make_int4((int)s0, (int)s1, (int)s2, (int)s3);
        *reinterpret_cast<int4 *>(reinterpret_cast<int *>(p.D) + (long long)j * p.ldd + i) = out;
    }
}

static __device__ __forceinline__ float rd_i8_c_elem(const void *C, int c_dtype, long long cidx)
{
    if (c_dtype == 0) return (float)reinterpret_cast<const int *>(C)[cidx];
    if (c_dtype == 1) return reinterpret_cast<const float *>(C)[cidx];
    if (c_dtype == 2) return h2f(reinterpret_cast<const unsigned short *>(C)[cidx]);
    return bf2f(reinterpret_cast<const unsigned short *>(C)[cidx]);
}

static __device__ __forceinline__ float rd_any_bias(const void *bias, int btype, int idx)
{
    if (btype == 0) return __ldg(reinterpret_cast<const float *>(bias) + idx);
    if (btype == 1) return bf2f(__ldg(reinterpret_cast<const unsigned short *>(bias) + idx));
    if (btype == 2) return h2f(__ldg(reinterpret_cast<const unsigned short *>(bias) + idx));
    if (btype == 3) {
        const unsigned char b = __ldg(reinterpret_cast<const unsigned char *>(bias) + idx);
        if ((b & 0x7fu) == 0x7fu) return __uint_as_float(0x7fffffffu);
        unsigned p = ((unsigned)(b & 0x80u) << 8) | ((unsigned)(b & 0x7fu) << 7);
        const unsigned mul256 = 0x5C005C00u;
        asm("mul.f16x2 %0, %1, %2;" : "=r"(p) : "r"(p), "r"(mul256));
        return h2f((unsigned short)(p & 0xffffu));
    }
    return h2f((unsigned short)((unsigned)__ldg(reinterpret_cast<const unsigned char *>(bias) + idx) << 8));
}

static __device__ __forceinline__ void i8_epilogue_core(const VfI8EpiArgs &p)
{
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    if (p.vec4 && !p.scale_i32 && (((unsigned long long)p.D & (p.out_dtype <= 1 ? 15ull : 7ull)) == 0ull)) {
        const int i = (blockIdx.x * 128 + threadIdx.x) * 4;
        if (i >= p.mc) return;
        const float a = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
        const float b = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
        const bool readc = (p.beta_mode == 2 ? (b != 0.0f) : (p.beta_mode == 1)) && (p.C != NULL);
        float bv0 = 0.0f, bv1 = 0.0f, bv2 = 0.0f, bv3 = 0.0f;
        if (p.btype >= 0 && p.bias && !p.bias_col) {
            bv0 = rd_any_bias(p.bias, p.btype, i + 0);
            bv1 = rd_any_bias(p.bias, p.btype, i + 1);
            bv2 = rd_any_bias(p.bias, p.btype, i + 2);
            bv3 = rd_any_bias(p.bias, p.btype, i + 3);
        }
        for (int j = j0; j < j1; ++j) {
            const long long off = (long long)j * p.mc + i;
            unsigned s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int s = 0; s < p.ns; ++s) {
                const float4 cv = *reinterpret_cast<const float4 *>(p.cp + s * p.cpstride + off);
                s0 += (unsigned)f32_to_i32_exact(cv.x);
                s1 += (unsigned)f32_to_i32_exact(cv.y);
                s2 += (unsigned)f32_to_i32_exact(cv.z);
                s3 += (unsigned)f32_to_i32_exact(cv.w);
            }
            float v0 = __fmul_rn(a, (float)(int)s0);
            float v1 = __fmul_rn(a, (float)(int)s1);
            float v2 = __fmul_rn(a, (float)(int)s2);
            float v3 = __fmul_rn(a, (float)(int)s3);
            if (readc) {
                const long long cidx = (long long)j * p.ldc + i;
                v0 = __fmaf_rn(b, rd_i8_c_elem(p.C, p.c_dtype, cidx + 0), v0);
                v1 = __fmaf_rn(b, rd_i8_c_elem(p.C, p.c_dtype, cidx + 1), v1);
                v2 = __fmaf_rn(b, rd_i8_c_elem(p.C, p.c_dtype, cidx + 2), v2);
                v3 = __fmaf_rn(b, rd_i8_c_elem(p.C, p.c_dtype, cidx + 3), v3);
            }
            if (p.btype >= 0 && p.bias) {
                if (p.bias_col) {
                    const float bvj = rd_any_bias(p.bias, p.btype, j);
                    v0 = __fadd_rn(v0, bvj); v1 = __fadd_rn(v1, bvj); v2 = __fadd_rn(v2, bvj); v3 = __fadd_rn(v3, bvj);
                } else {
                    v0 = __fadd_rn(v0, bv0); v1 = __fadd_rn(v1, bv1); v2 = __fadd_rn(v2, bv2); v3 = __fadd_rn(v3, bv3);
                }
            }
            const long long didx = (long long)j * p.ldd + i;
            if (p.out_dtype == 0) {
                *reinterpret_cast<int4 *>(reinterpret_cast<int *>(p.D) + didx) =
                    make_int4(f32_to_i32_exact(v0), f32_to_i32_exact(v1), f32_to_i32_exact(v2), f32_to_i32_exact(v3));
            } else if (p.out_dtype == 1) {
                *reinterpret_cast<float4 *>(reinterpret_cast<float *>(p.D) + didx) = make_float4(v0, v1, v2, v3);
            } else if (p.out_dtype == 2) {
                uint2 u2;
                u2.x = (unsigned)f2h_rn(v0) | ((unsigned)f2h_rn(v1) << 16);
                u2.y = (unsigned)f2h_rn(v2) | ((unsigned)f2h_rn(v3) << 16);
                *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(p.D) + didx) = u2;
            } else {
                uint2 u2;
                u2.x = (unsigned)f2bf(v0) | ((unsigned)f2bf(v1) << 16);
                u2.y = (unsigned)f2bf(v2) | ((unsigned)f2bf(v3) << 16);
                *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(p.D) + didx) = u2;
            }
        }
        return;
    }

    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.mc) return;
    for (int j = j0; j < j1; ++j) {
        const long long off = (long long)j * p.mc + i;
        unsigned acc_u = 0;
        for (int s = 0; s < p.ns; ++s) acc_u += (unsigned)f32_to_i32_exact(p.cp[s * p.cpstride + off]);
        const int acc = (int)acc_u;
        const long long cidx = (long long)j * p.ldc + i;
        const long long didx = (long long)j * p.ldd + i;
        if (p.scale_i32) {
            const int a = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
            const int b = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
            unsigned res = (unsigned)a * (unsigned)acc;
            if (b != 0 && p.C) res += (unsigned)b * (unsigned)reinterpret_cast<const int *>(p.C)[cidx];
            reinterpret_cast<int *>(p.D)[didx] = (int)res;
        } else {
            const float a = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
            const float b = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
            const bool readc = (p.beta_mode == 2 ? (b != 0.0f) : (p.beta_mode == 1)) && (p.C != NULL);
            float v = __fmul_rn(a, (float)acc);
            if (readc) v = __fmaf_rn(b, rd_i8_c_elem(p.C, p.c_dtype, cidx), v);
            if (p.btype >= 0 && p.bias) v = __fadd_rn(v, rd_any_bias(p.bias, p.btype, p.bias_col ? j : i));
            if (p.out_dtype == 0) reinterpret_cast<int *>(p.D)[didx] = f32_to_i32_exact(v);
            else if (p.out_dtype == 1) reinterpret_cast<float *>(p.D)[didx] = v;
            else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(p.D)[didx] = f2h_rn(v);
            else reinterpret_cast<unsigned short *>(p.D)[didx] = f2bf(v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) vf_i8_epilogue(VfI8EpiArgs p)
{
    i8_epilogue_core(p);
}

extern "C" __global__ void __launch_bounds__(128, 8) vf_i8_epilogue_batched(VfI8EpiBatchArgs pb)
{
    const int b = blockIdx.z;
    if (b >= pb.batch) return;
    VfI8EpiArgs p = pb.base;
    const size_t es_d = p.out_dtype <= 1 ? 4 : 2;
    const size_t es_c = p.c_dtype <= 1 ? 4 : 2;
    p.cp += (long long)b * pb.stride_cp;
    if (pb.C_ptrs)
        p.C = ldg_cptr(pb.C_ptrs + b);
    else if (p.C)
        p.C = reinterpret_cast<const char *>(p.C) + (long long)b * pb.stride_C * (long long)es_c;
    if (pb.D_ptrs)
        p.D = ldg_mptr(pb.D_ptrs + b);
    else
        p.D = reinterpret_cast<char *>(p.D) + (long long)b * pb.stride_D * (long long)es_d;
    if (p.btype >= 0 && p.bias && pb.bias_stride) {
        const size_t bes = p.btype == 0 ? 4 : 2;
        p.bias = reinterpret_cast<const char *>(p.bias) + (long long)b * pb.bias_stride * (long long)bes;
    }
    if (p.vec4 && pb.D_ptrs) {
        p.vec4 = (((unsigned long long)p.D & (p.out_dtype <= 1 ? 15ull : 7ull)) == 0ull);
    }
    if (p.vec4 && p.scale_i32 && p.out_dtype == 0 && p.beta_mode == 0 && p.btype < 0 && p.alpha_i == 1 &&
        (((unsigned long long)p.D & 15ull) == 0ull)) {
        const int i = (blockIdx.x * 128 + threadIdx.x) * 4;
        if (i >= p.mc) return;
        const int j0 = blockIdx.y * VF_EPI_J;
        const int j1 = imin32(j0 + VF_EPI_J, p.n);
        for (int j = j0; j < j1; ++j) {
            const long long off = (long long)j * p.mc + i;
            unsigned s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int s = 0; s < p.ns; ++s) {
                const float4 v = *reinterpret_cast<const float4 *>(p.cp + s * p.cpstride + off);
                s0 += (unsigned)f32_to_i32_exact(v.x);
                s1 += (unsigned)f32_to_i32_exact(v.y);
                s2 += (unsigned)f32_to_i32_exact(v.z);
                s3 += (unsigned)f32_to_i32_exact(v.w);
            }
            *reinterpret_cast<int4 *>(reinterpret_cast<int *>(p.D) + (long long)j * p.ldd + i) =
                make_int4((int)s0, (int)s1, (int)s2, (int)s3);
        }
        return;
    }
    i8_epilogue_core(p);
}

// ---- Native FP8 (E4M3fn / E5M2) -> FP16 Tensor Core kernels ---------------------------------------

static __device__ __forceinline__ void e5m2x4_to_f16x4(unsigned w, unsigned &h01, unsigned &h23)
{
    h01 = __byte_perm(w, 0u, 0x1404u);
    h23 = __byte_perm(w, 0u, 0x3424u);
}

static __device__ __forceinline__ unsigned short e5m2_to_f16_scalar(unsigned char b)
{
    return (unsigned short)((unsigned)b << 8);
}

static __device__ __forceinline__ void e4m3x4_to_f16x4(unsigned w, unsigned &h01, unsigned &h23)
{
    const unsigned u01 = __byte_perm(w, 0u, 0x4140u);
    const unsigned u23 = __byte_perm(w, 0u, 0x4342u);
    const unsigned p01 = ((u01 & 0x00800080u) << 8) | ((u01 & 0x007f007fu) << 7);
    const unsigned p23 = ((u23 & 0x00800080u) << 8) | ((u23 & 0x007f007fu) << 7);
    const unsigned mul256 = 0x5C005C00u;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(p01), "r"(mul256));
    asm("mul.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(p23), "r"(mul256));
    const unsigned inv = ~(w | 0x80808080u);
    if (((inv - 0x01010101u) & ~inv & 0x80808080u) != 0u) {
        if ((u01 & 0x7fu) == 0x7fu) h01 = (h01 & 0xffff0000u) | ((u01 & 0x80u) << 8) | 0x7fffu;
        if (((u01 >> 16) & 0x7fu) == 0x7fu) h01 = (h01 & 0x0000ffffu) | ((((u01 >> 16) & 0x80u) << 8) | 0x7fffu) << 16;
        if ((u23 & 0x7fu) == 0x7fu) h23 = (h23 & 0xffff0000u) | ((u23 & 0x80u) << 8) | 0x7fffu;
        if (((u23 >> 16) & 0x7fu) == 0x7fu) h23 = (h23 & 0x0000ffffu) | ((((u23 >> 16) & 0x80u) << 8) | 0x7fffu) << 16;
    }
}

static __device__ __forceinline__ unsigned short e4m3_to_f16_scalar(unsigned char b)
{
    if ((b & 0x7fu) == 0x7fu) return (unsigned short)(((unsigned)(b & 0x80u) << 8) | 0x7fffu);
    unsigned short h = (unsigned short)(((unsigned)(b & 0x80u) << 8) | ((unsigned)(b & 0x7fu) << 7));
    unsigned p = (unsigned)h;
    const unsigned mul256 = 0x5C005C00u;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(p) : "r"(p), "r"(mul256));
    return (unsigned short)(p & 0xffffu);
}

static __device__ __forceinline__ unsigned char f2e4m3(float v)
{
    const unsigned u = __float_as_uint(v);
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned au = u & 0x7fffffffu;
    if (au > 0x7f800000u) return (unsigned char)(sign | 0x7fu);
    if (au >= 0x43e00000u) return (unsigned char)(sign | 0x7eu);
    if (au < 0x3a000000u) return (unsigned char)sign;
    const int exp_f = (int)(au >> 23) - 127;
    const unsigned sig = 0x00800000u | (au & 0x007fffffu);
    const int sh = (exp_f < -6) ? (14 - exp_f) : 20;
    const unsigned base = (exp_f < -6) ? 0u : (unsigned)((exp_f + 6) << 3);
    const unsigned q = sig >> sh;
    const unsigned half = 1u << (sh - 1);
    const unsigned rem = sig & ((1u << sh) - 1u);
    const unsigned round_up = (rem > half) | ((rem == half) & (q & 1u));
    return (unsigned char)(sign | (base + q + round_up));
}

static __device__ __forceinline__ unsigned char f2e5m2(float v)
{
    const unsigned u = __float_as_uint(v);
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned au = u & 0x7fffffffu;
    if (au > 0x7f800000u) return (unsigned char)(sign | 0x7fu);
    if (au >= 0x47600000u) return (unsigned char)(sign | 0x7bu);
    if (au < 0x36800000u) return (unsigned char)sign;
    const int exp_f = (int)(au >> 23) - 127;
    const unsigned sig = 0x00800000u | (au & 0x007fffffu);
    const int sh = (exp_f < -14) ? (7 - exp_f) : 21;
    const unsigned base = (exp_f < -14) ? 0u : (unsigned)((exp_f + 14) << 2);
    const unsigned q = sig >> sh;
    const unsigned half = 1u << (sh - 1);
    const unsigned rem = sig & ((1u << sh) - 1u);
    const unsigned round_up = (rem > half) | ((rem == half) & (q & 1u));
    return (unsigned char)(sign | (base + q + round_up));
}

static __device__ __forceinline__ float tanh_inline(float x)
{
    const float ax = __uint_as_float(__float_as_uint(x) & 0x7fffffffu);
    if (ax < 0.004f) return x;
    if (ax > 10.0f) return x > 0.0f ? 1.0f : -1.0f;
    const float z = __fmul_rn(x, 2.8853900817779268f);
    float e2x, denom, inv;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e2x) : "f"(z));
    denom = __fadd_rn(e2x, 1.0f);
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(denom));
    return __fmaf_rn(-2.0f, inv, 1.0f);
}

static __device__ __forceinline__ float apply_act(float v, int act)
{
    if (act == 1) return v > 0.0f ? v : 0.0f;
    if (act == 2) {
        const float x2 = __fmul_rn(v, v);
        const float x3 = __fmul_rn(x2, v);
        const float inner = __fmul_rn(0.7978845608028654f, __fmaf_rn(0.044715f, x3, v));
        return __fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.0f, tanh_inline(inner)));
    }
    return v;
}

static __device__ __forceinline__ void fp8_conv_seg(const VfFp8Seg &s, int blk, int b, int k, int kp)
{
    const unsigned char *src_b = s.src + (long long)b * s.stride_src;
    unsigned short *dst_b = s.dst + (long long)b * s.stride_dst;
    if (s.contig) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int v = blk * 8 + warp;
        if (v >= s.R) return;
        const unsigned char *p = src_b + (long long)v * s.vstride;
        unsigned short *q = dst_b + (long long)v * s.dvstride;
        const int k8 = s.vec ? (k & ~7) : 0;
        if (s.vec) {
            const uint2 *p2 = reinterpret_cast<const uint2 *>(p);
            uint4 *q4 = reinterpret_cast<uint4 *>(q);
            const int n8 = k8 >> 3;
            if (s.is_e5m2) {
                for (int i = lane; i < n8; i += 32) {
                    const uint2 w = __ldg(p2 + i);
                    uint4 o;
                    e5m2x4_to_f16x4(w.x, o.x, o.y);
                    e5m2x4_to_f16x4(w.y, o.z, o.w);
                    q4[i] = o;
                }
            } else {
                for (int i = lane; i < n8; i += 32) {
                    const uint2 w = __ldg(p2 + i);
                    uint4 o;
                    e4m3x4_to_f16x4(w.x, o.x, o.y);
                    e4m3x4_to_f16x4(w.y, o.z, o.w);
                    q4[i] = o;
                }
            }
        }
        if (s.is_e5m2) {
            for (int l = k8 + lane; l < k; l += 32) q[l] = e5m2_to_f16_scalar(__ldg(p + l));
        } else {
            for (int l = k8 + lane; l < k; l += 32) q[l] = e4m3_to_f16_scalar(__ldg(p + l));
        }
        for (int l = k + lane; l < kp; l += 32) q[l] = 0;
    } else if (s.dlstride == 1) {
        // SMEM 64x32 XOR-swizzled transpose -> K-contiguous A16/B16 so NN/NT/TT run as TN in cublasLt!
        __shared__ unsigned short stile[64][32];
        const int tid = threadIdx.x;
        const int vtiles = (s.R + 63) >> 6;
        const int vt = blk % vtiles, kt = blk / vtiles;
        const int v0 = vt * 64, lbase = kt * 32;
        const int lv = tid & 15, lk = tid >> 4;
        const int vbase = v0 + lv * 4;
        const int k0 = lbase + 2 * lk, k1 = k0 + 1;
        const bool align4 = (s.vstride == 1) && (vbase + 4 <= s.R) &&
                            (((unsigned long long)(src_b + vbase) & 3ull) == 0ull) && ((s.lstride & 3) == 0);
        unsigned h0_e = 0, h1_e = 0, h2_e = 0, h3_e = 0;
        unsigned h0_o = 0, h1_o = 0, h2_o = 0, h3_o = 0;
        if (align4) {
            if (k0 < k) {
                const unsigned w = __ldg(reinterpret_cast<const unsigned *>(src_b + (long long)k0 * s.lstride + vbase));
                unsigned a01, a23;
                if (s.is_e5m2) e5m2x4_to_f16x4(w, a01, a23);
                else e4m3x4_to_f16x4(w, a01, a23);
                h0_e = a01 & 0xffffu; h1_e = a01 >> 16; h2_e = a23 & 0xffffu; h3_e = a23 >> 16;
            }
            if (k1 < k) {
                const unsigned w = __ldg(reinterpret_cast<const unsigned *>(src_b + (long long)k1 * s.lstride + vbase));
                unsigned a01, a23;
                if (s.is_e5m2) e5m2x4_to_f16x4(w, a01, a23);
                else e4m3x4_to_f16x4(w, a01, a23);
                h0_o = a01 & 0xffffu; h1_o = a01 >> 16; h2_o = a23 & 0xffffu; h3_o = a23 >> 16;
            }
        } else {
            if (k0 < k) {
                const unsigned char *r0 = src_b + (long long)k0 * s.lstride;
                if (vbase + 0 < s.R) { const unsigned char x = __ldg(r0 + (long long)(vbase + 0) * s.vstride); h0_e = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
                if (vbase + 1 < s.R) { const unsigned char x = __ldg(r0 + (long long)(vbase + 1) * s.vstride); h1_e = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
                if (vbase + 2 < s.R) { const unsigned char x = __ldg(r0 + (long long)(vbase + 2) * s.vstride); h2_e = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
                if (vbase + 3 < s.R) { const unsigned char x = __ldg(r0 + (long long)(vbase + 3) * s.vstride); h3_e = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
            }
            if (k1 < k) {
                const unsigned char *r1 = src_b + (long long)k1 * s.lstride;
                if (vbase + 0 < s.R) { const unsigned char x = __ldg(r1 + (long long)(vbase + 0) * s.vstride); h0_o = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
                if (vbase + 1 < s.R) { const unsigned char x = __ldg(r1 + (long long)(vbase + 1) * s.vstride); h1_o = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
                if (vbase + 2 < s.R) { const unsigned char x = __ldg(r1 + (long long)(vbase + 2) * s.vstride); h2_o = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
                if (vbase + 3 < s.R) { const unsigned char x = __ldg(r1 + (long long)(vbase + 3) * s.vstride); h3_o = s.is_e5m2 ? e5m2_to_f16_scalar(x) : e4m3_to_f16_scalar(x); }
            }
        }
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 0][0])[(swiz_c4(lv * 4 + 0, lk >> 2) << 2) | (lk & 3)] = h0_e | (h0_o << 16);
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 1][0])[(swiz_c4(lv * 4 + 1, lk >> 2) << 2) | (lk & 3)] = h1_e | (h1_o << 16);
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 2][0])[(swiz_c4(lv * 4 + 2, lk >> 2) << 2) | (lk & 3)] = h2_e | (h2_o << 16);
        reinterpret_cast<unsigned *>(&stile[lv * 4 + 3][0])[(swiz_c4(lv * 4 + 3, lk >> 2) << 2) | (lk & 3)] = h3_e | (h3_o << 16);
        __syncthreads();
        const int wr_v = tid >> 2, wr_c4 = tid & 3;
        const int gv = v0 + wr_v, gk = lbase + (wr_c4 << 3);
        if (gv < s.R && gk < kp) {
            const uint4 out_v = *reinterpret_cast<const uint4 *>(&stile[wr_v][swiz_c4(wr_v, wr_c4) << 3]);
            unsigned short *dst_p = dst_b + (long long)gv * s.dvstride + gk;
            if (gk + 8 <= kp && (((unsigned long long)dst_p & 15ull) == 0ull)) {
                *reinterpret_cast<uint4 *>(dst_p) = out_v;
            } else {
                if (gk + 0 < kp) dst_p[0] = (unsigned short)(out_v.x & 0xffffu);
                if (gk + 1 < kp) dst_p[1] = (unsigned short)(out_v.x >> 16);
                if (gk + 2 < kp) dst_p[2] = (unsigned short)(out_v.y & 0xffffu);
                if (gk + 3 < kp) dst_p[3] = (unsigned short)(out_v.y >> 16);
                if (gk + 4 < kp) dst_p[4] = (unsigned short)(out_v.z & 0xffffu);
                if (gk + 5 < kp) dst_p[5] = (unsigned short)(out_v.z >> 16);
                if (gk + 6 < kp) dst_p[6] = (unsigned short)(out_v.w & 0xffffu);
                if (gk + 7 < kp) dst_p[7] = (unsigned short)(out_v.w >> 16);
            }
        }
    } else {
        const int vtiles = (s.R + 63) >> 6;
        const int vt = blk % vtiles, kt = blk / vtiles;
        const int v0 = vt * 64, lbase = kt * 32;
        const int v = v0 + (threadIdx.x & 63), l0 = lbase + (threadIdx.x >> 6);
        if (v >= s.R) return;
        const int l1 = imin32(lbase + 32, kp);
        for (int l = l0; l < l1; l += 4) {
            unsigned short h = 0;
            if (l < k) {
                const unsigned char byte = __ldg(src_b + (long long)l * s.lstride + v);
                h = s.is_e5m2 ? e5m2_to_f16_scalar(byte) : e4m3_to_f16_scalar(byte);
            }
            dst_b[(long long)l * s.dlstride + v] = h;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) vf_fp8_to_f16(VfFp8ConvArgs a)
{
    const int b = blockIdx.y;
    if (b >= a.batch) return;
    int blk = blockIdx.x;
    if (blk < a.seg[0].nblocks) {
        fp8_conv_seg(a.seg[0], blk, b, a.k, a.kp);
    } else {
        blk -= a.seg[0].nblocks;
        fp8_conv_seg(a.seg[1], blk, b, a.k, a.kp);
    }
}

static __device__ __forceinline__ float rd_fp8_c_elem(const void *Cb, int c_dtype, long long cidx)
{
    if (c_dtype == 0) return reinterpret_cast<const float *>(Cb)[cidx];
    if (c_dtype == 1) return h2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
    if (c_dtype == 2) return bf2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
    if (c_dtype == 3) return h2f(e4m3_to_f16_scalar(reinterpret_cast<const unsigned char *>(Cb)[cidx]));
    return h2f(e5m2_to_f16_scalar(reinterpret_cast<const unsigned char *>(Cb)[cidx]));
}

extern "C" __global__ void __launch_bounds__(128, 8) vf_fp8_epilogue(VfFp8EpiArgs p)
{
    __shared__ unsigned smax[4];
    const int b = blockIdx.z;
    if (b >= p.batch) return;
    const float alpha = p.alpha_p ? *p.alpha_p : p.alpha;
    const float beta = p.beta_mode == 2 ? *p.beta_p : p.beta;
    const bool readc = (p.beta_mode == 2 ? (beta != 0.0f) : (p.beta_mode == 1)) && (p.C != NULL);
    const float sc_val = p.scale_c ? __ldg(p.scale_c) : 1.0f;
    const float sd = p.scale_d ? __ldg(p.scale_d) : 1.0f;
    const size_t es_d = p.out_dtype == 0 ? 4 : (p.out_dtype <= 2 ? 2 : 1);
    const size_t es_c = p.c_dtype == 0 ? 4 : (p.c_dtype <= 2 ? 2 : 1);
    const void *Cb = readc ? reinterpret_cast<const char *>(p.C) + (long long)b * p.stride_C * (long long)es_c : NULL;
    void *Db = reinterpret_cast<char *>(p.D) + (long long)b * p.stride_D * (long long)es_d;
    const void *bias_b = p.bias;
    if (p.btype >= 0 && bias_b && p.bias_stride) {
        const size_t bes = p.btype == 0 ? 4 : (p.btype <= 2 ? 2 : 1);
        bias_b = reinterpret_cast<const char *>(bias_b) + (long long)b * p.bias_stride * (long long)bes;
    }
    const long long cp_base = (long long)b * p.stride_cp;
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    unsigned local_amax_bits = 0u;

    if (p.vec4 && !p.fp16_cp && (((unsigned long long)Db & (es_d == 4 ? 15ull : (es_d == 2 ? 7ull : 3ull))) == 0ull)) {
        const int i = (blockIdx.x * 128 + threadIdx.x) * 4;
        if (i < p.mc) {
            float sa0 = 1.0f, sa1 = 1.0f, sa2 = 1.0f, sa3 = 1.0f;
            if (p.a_scale_mode == 1) {
                sa0 = sa1 = sa2 = sa3 = __ldg(p.scale_a);
            } else if (p.a_scale_mode == 2) {
                sa0 = __ldg(p.scale_a + i + 0); sa1 = __ldg(p.scale_a + i + 1);
                sa2 = __ldg(p.scale_a + i + 2); sa3 = __ldg(p.scale_a + i + 3);
            }
            float bv0 = 0.0f, bv1 = 0.0f, bv2 = 0.0f, bv3 = 0.0f;
            if (p.btype >= 0 && bias_b && !p.bias_col) {
                bv0 = rd_any_bias(bias_b, p.btype, i + 0); bv1 = rd_any_bias(bias_b, p.btype, i + 1);
                bv2 = rd_any_bias(bias_b, p.btype, i + 2); bv3 = rd_any_bias(bias_b, p.btype, i + 3);
            }
            const float *cpf = reinterpret_cast<const float *>(p.cp) + cp_base;
            for (int j = j0; j < j1; ++j) {
                const float4 acc = *reinterpret_cast<const float4 *>(cpf + (long long)j * p.mc + i);
                const float sb = p.b_scale_mode == 1 ? __ldg(p.scale_b)
                                 : p.b_scale_mode == 2 ? __ldg(p.scale_b + j) : 1.0f;
                const float asb = __fmul_rn(alpha, sb);
                float v0 = __fmul_rn(__fmul_rn(asb, sa0), acc.x);
                float v1 = __fmul_rn(__fmul_rn(asb, sa1), acc.y);
                float v2 = __fmul_rn(__fmul_rn(asb, sa2), acc.z);
                float v3 = __fmul_rn(__fmul_rn(asb, sa3), acc.w);
                if (readc) {
                    const long long cidx = (long long)j * p.ldc + i;
                    const float bsc = __fmul_rn(beta, sc_val);
                    v0 = __fmaf_rn(bsc, rd_fp8_c_elem(Cb, p.c_dtype, cidx + 0), v0);
                    v1 = __fmaf_rn(bsc, rd_fp8_c_elem(Cb, p.c_dtype, cidx + 1), v1);
                    v2 = __fmaf_rn(bsc, rd_fp8_c_elem(Cb, p.c_dtype, cidx + 2), v2);
                    v3 = __fmaf_rn(bsc, rd_fp8_c_elem(Cb, p.c_dtype, cidx + 3), v3);
                }
                if (p.btype >= 0 && bias_b) {
                    if (p.bias_col) {
                        const float bvj = rd_any_bias(bias_b, p.btype, j);
                        v0 = __fadd_rn(v0, bvj); v1 = __fadd_rn(v1, bvj); v2 = __fadd_rn(v2, bvj); v3 = __fadd_rn(v3, bvj);
                    } else {
                        v0 = __fadd_rn(v0, bv0); v1 = __fadd_rn(v1, bv1); v2 = __fadd_rn(v2, bv2); v3 = __fadd_rn(v3, bv3);
                    }
                }
                if (p.act) {
                    v0 = apply_act(v0, p.act); v1 = apply_act(v1, p.act);
                    v2 = apply_act(v2, p.act); v3 = apply_act(v3, p.act);
                }
                if (p.amax_d) {
                    local_amax_bits = amax_track_bits(local_amax_bits, v0);
                    local_amax_bits = amax_track_bits(local_amax_bits, v1);
                    local_amax_bits = amax_track_bits(local_amax_bits, v2);
                    local_amax_bits = amax_track_bits(local_amax_bits, v3);
                }
                if (p.scale_d) {
                    v0 = __fmul_rn(v0, sd); v1 = __fmul_rn(v1, sd);
                    v2 = __fmul_rn(v2, sd); v3 = __fmul_rn(v3, sd);
                }
                const long long didx = (long long)j * p.ldd + i;
                if (p.out_dtype == 0) {
                    *reinterpret_cast<float4 *>(reinterpret_cast<float *>(Db) + didx) = make_float4(v0, v1, v2, v3);
                } else if (p.out_dtype == 1) {
                    uint2 u2;
                    u2.x = (unsigned)f2h_rn(v0) | ((unsigned)f2h_rn(v1) << 16);
                    u2.y = (unsigned)f2h_rn(v2) | ((unsigned)f2h_rn(v3) << 16);
                    *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(Db) + didx) = u2;
                } else if (p.out_dtype == 2) {
                    uint2 u2;
                    u2.x = (unsigned)f2bf(v0) | ((unsigned)f2bf(v1) << 16);
                    u2.y = (unsigned)f2bf(v2) | ((unsigned)f2bf(v3) << 16);
                    *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(Db) + didx) = u2;
                } else if (p.out_dtype == 3) {
                    const unsigned pk = (unsigned)f2e4m3(v0) | ((unsigned)f2e4m3(v1) << 8) |
                                        ((unsigned)f2e4m3(v2) << 16) | ((unsigned)f2e4m3(v3) << 24);
                    *reinterpret_cast<unsigned *>(reinterpret_cast<unsigned char *>(Db) + didx) = pk;
                } else {
                    const unsigned pk = (unsigned)f2e5m2(v0) | ((unsigned)f2e5m2(v1) << 8) |
                                        ((unsigned)f2e5m2(v2) << 16) | ((unsigned)f2e5m2(v3) << 24);
                    *reinterpret_cast<unsigned *>(reinterpret_cast<unsigned char *>(Db) + didx) = pk;
                }
            }
        }
        if (p.amax_d) cta_reduce_amax<4>(local_amax_bits, smax, p.amax_d);
        return;
    }

    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.mc && !p.amax_d) return;
    if (i < p.mc) {
        const float sa = p.a_scale_mode == 1 ? __ldg(p.scale_a)
                         : p.a_scale_mode == 2 ? __ldg(p.scale_a + i) : 1.0f;
        const float bv_row = (p.btype >= 0 && bias_b && !p.bias_col) ? rd_any_bias(bias_b, p.btype, i) : 0.0f;
        for (int j = j0; j < j1; ++j) {
            const long long off = (long long)j * p.mc + i;
            float acc = p.fp16_cp ? h2f(reinterpret_cast<const unsigned short *>(p.cp)[cp_base + off])
                                  : reinterpret_cast<const float *>(p.cp)[cp_base + off];
            const float sb = p.b_scale_mode == 1 ? __ldg(p.scale_b)
                             : p.b_scale_mode == 2 ? __ldg(p.scale_b + j) : 1.0f;
            float v = __fmul_rn(__fmul_rn(alpha, __fmul_rn(sa, sb)), acc);
            if (readc) {
                const long long cidx = (long long)j * p.ldc + i;
                const float cv = __fmul_rn(sc_val, rd_fp8_c_elem(Cb, p.c_dtype, cidx));
                v = __fmaf_rn(beta, cv, v);
            }
            if (p.btype >= 0 && bias_b) {
                v = __fadd_rn(v, p.bias_col ? rd_any_bias(bias_b, p.btype, j) : bv_row);
            }
            if (p.act) v = apply_act(v, p.act);
            if (p.amax_d) local_amax_bits = amax_track_bits(local_amax_bits, v);
            if (p.scale_d) v = __fmul_rn(v, sd);
            const long long didx = (long long)j * p.ldd + i;
            if (p.out_dtype == 0) reinterpret_cast<float *>(Db)[didx] = v;
            else if (p.out_dtype == 1) reinterpret_cast<unsigned short *>(Db)[didx] = f2h_rn(v);
            else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(Db)[didx] = f2bf(v);
            else if (p.out_dtype == 3) reinterpret_cast<unsigned char *>(Db)[didx] = f2e4m3(v);
            else reinterpret_cast<unsigned char *>(Db)[didx] = f2e5m2(v);
        }
    }
    if (p.amax_d) cta_reduce_amax<4>(local_amax_bits, smax, p.amax_d);
}

// ---- Zero-Spill Bank-Conflict-Free (SLD=32 XOR Swizzle) HMMA.884 Fused & Skinny Engine ------------

static __device__ __forceinline__ void mma_m8n8k4_rc_f32(float d[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Blockwise FP8 scale lookup (applied per 128-K block ONLY for mode >= 3; mode 1 & 2 are applied once in epilogue!):
//   mode < 3: 1.0f (handled in fused_epilogue_val<1, false>)
//   mode 3: VEC128_32F       -> outer-dim-major (outer_dim, ceil(k/128)): s[k_blk * outer_dim + idx]
//   mode 4: BLK128x128_32F   -> K-major L4 (L4, ceil(outer_dim/128)):     s[(idx >> 7) * L4 + k_blk]
static __device__ __forceinline__ float rd_fp8_scale_any(const float *s, int mode, int idx, int k_blk, int outer_dim, int k_dim)
{
    if (!s || mode < 3 || idx >= outer_dim) return 1.0f;
    if (mode == 3) return __ldg(s + (long long)k_blk * outer_dim + idx);
    const int L4 = (((k_dim + 127) >> 7) + 3) & ~3;
    return __ldg(s + (long long)(idx >> 7) * L4 + k_blk);
}

template <int FMT>
static __device__ __forceinline__ uint4 cvt8_to_f16x8(uint2 raw)
{
    uint4 o;
    if constexpr (FMT == 0) {
        i8x4_to_f16x4(raw.x, o.x, o.y);
        i8x4_to_f16x4(raw.y, o.z, o.w);
    } else if constexpr (FMT == 1) {
        e4m3x4_to_f16x4(raw.x, o.x, o.y);
        e4m3x4_to_f16x4(raw.y, o.z, o.w);
    } else {
        e5m2x4_to_f16x4(raw.x, o.x, o.y);
        e5m2x4_to_f16x4(raw.y, o.z, o.w);
    }
    return o;
}

static __device__ __forceinline__ uint4 cvt_fp8_flex_to_f16x8(uint2 raw, bool is_e5m2)
{
    uint4 o;
    if (is_e5m2) {
        e5m2x4_to_f16x4(raw.x, o.x, o.y);
        e5m2x4_to_f16x4(raw.y, o.z, o.w);
    } else {
        e4m3x4_to_f16x4(raw.x, o.x, o.y);
        e4m3x4_to_f16x4(raw.y, o.z, o.w);
    }
    return o;
}

static __device__ __forceinline__ void bf16_scale_pair(int exp_v, float &sc1, float &sc2)
{
    if (exp_v == VF_BF16_SENT) {
        sc1 = 0.0f;
        sc2 = 0.0f;
        return;
    }
    const int sh = 15 - exp_v;
    const int s1 = sh < -126 ? -126 : (sh > 127 ? 127 : sh);
    sc1 = pow2f(s1);
    sc2 = pow2f(sh - s1);
}

static __device__ __forceinline__ unsigned short bf16_cvt_one(unsigned b, float sc1, float sc2)
{
    return f2h_rn(__fmul_rn(__fmul_rn(bf2f(b), sc1), sc2));
}

static __device__ __forceinline__ uint4 cvt_bf16_to_f16x8(uint4 w, int exp_v)
{
    float sc1, sc2;
    bf16_scale_pair(exp_v, sc1, sc2);
    auto cv2 = [&](unsigned pair) -> unsigned {
        return (unsigned)bf16_cvt_one(pair & 0xffffu, sc1, sc2) |
               ((unsigned)bf16_cvt_one(pair >> 16, sc1, sc2) << 16);
    };
    return make_uint4(cv2(w.x), cv2(w.y), cv2(w.z), cv2(w.w));
}

// Register-only 8-byte tail load (ZERO local byte arrays -> 0B stack frame guaranteed!).
static __device__ __forceinline__ uint2 load8_tail_reg(const unsigned char *base, long long ld, int r, int rmax, int c, int k)
{
    uint2 z = {0u, 0u};
    if (r >= rmax || c >= k) return z;
    const unsigned char *p = base + (long long)r * ld + c;
    if (c + 8 <= k && (((unsigned long long)p & 7ull) == 0ull)) {
        return __ldg(reinterpret_cast<const uint2 *>(p));
    }
    unsigned lo = 0u, hi = 0u;
    if (c + 0 < k) lo |= (unsigned)__ldg(p + 0);
    if (c + 1 < k) lo |= (unsigned)__ldg(p + 1) << 8;
    if (c + 2 < k) lo |= (unsigned)__ldg(p + 2) << 16;
    if (c + 3 < k) lo |= (unsigned)__ldg(p + 3) << 24;
    if (c + 4 < k) hi |= (unsigned)__ldg(p + 4);
    if (c + 5 < k) hi |= (unsigned)__ldg(p + 5) << 8;
    if (c + 6 < k) hi |= (unsigned)__ldg(p + 6) << 16;
    if (c + 7 < k) hi |= (unsigned)__ldg(p + 7) << 24;
    z.x = lo;
    z.y = hi;
    return z;
}

static __device__ __forceinline__ uint4 load_bf16_tail_reg(const unsigned short *base, long long ld, int r, int rmax, int c, int k)
{
    uint4 z = zero4();
    if (r >= rmax || c >= k) return z;
    const unsigned short *p = base + (long long)r * ld + c;
    if (c + 8 <= k && (((unsigned long long)p & 15ull) == 0ull)) {
        return __ldg(reinterpret_cast<const uint4 *>(p));
    }
    if (c + 0 < k) z.x = (unsigned)__ldg(p + 0);
    if (c + 1 < k) z.x |= (unsigned)__ldg(p + 1) << 16;
    if (c + 2 < k) z.y = (unsigned)__ldg(p + 2);
    if (c + 3 < k) z.y |= (unsigned)__ldg(p + 3) << 16;
    if (c + 4 < k) z.z = (unsigned)__ldg(p + 4);
    if (c + 5 < k) z.z |= (unsigned)__ldg(p + 5) << 16;
    if (c + 6 < k) z.w = (unsigned)__ldg(p + 6);
    if (c + 7 < k) z.w |= (unsigned)__ldg(p + 7) << 16;
    return z;
}

// GROUP_M = 8 L2-cache-friendly 2D CTA swizzling
template <int BM, int BN>
static __device__ __forceinline__ void swiz_cta_mn(int m, int n, int &bm, int &bn)
{
    const int grid_m = (m + BM - 1) / BM;
    const int grid_n = (n + BN - 1) / BN;
    const int pid = (int)blockIdx.x + (int)blockIdx.y * grid_m;
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = imin32(grid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    bm = pid_m * BM;
    bn = pid_n * BN;
}

// Unified per-element epilogue value computation (shared across all fused, skinny, and GEMV paths).
// MODE_KIND: 0 = INT8, 1 = FP8 (already block-scaled if BLK_SCALED==true), 2 = BF16 (with eA/eB).
template <int MODE_KIND, bool BLK_SCALED>
static __device__ __forceinline__ float fused_epilogue_val(
    const VfFusedArgs &p, const void *Cb, const void *bias_b, const int *eA_b, const int *eB_b,
    float alpha_f, float beta_f, bool readc, float sc_val, float sd_val,
    int r, int c, float acc_val, unsigned &amax_bits)
{
    const long long cidx = p.d_trans ? ((long long)r * p.ldc + c) : ((long long)c * p.ldc + r);
    if constexpr (MODE_KIND == 0) {
        float v;
        if (p.a_scale_mode || p.b_scale_mode) {
            const float sa = p.a_scale_mode == 1 ? __ldg(p.scale_a)
                             : p.a_scale_mode == 2 ? __ldg(p.scale_a + r) : 1.0f;
            const float sb = p.b_scale_mode == 1 ? __ldg(p.scale_b)
                             : p.b_scale_mode == 2 ? __ldg(p.scale_b + c) : 1.0f;
            v = __fmul_rn(__fmul_rn(alpha_f, __fmul_rn(sa, sb)), acc_val);
        } else {
            const int iacc = f32_to_i32_exact(acc_val);
            v = __fmul_rn(alpha_f, (float)iacc);
        }
        if (readc) v = __fmaf_rn(beta_f, rd_i8_c_elem(Cb, p.c_dtype, cidx), v);
        if (p.btype >= 0 && bias_b) v = __fadd_rn(v, rd_any_bias(bias_b, p.btype, p.bias_col ? c : r));
        if (p.act) v = apply_act(v, p.act);
        return v;
    } else if constexpr (MODE_KIND == 1) {
        float scale_ab = 1.0f;
        if constexpr (!BLK_SCALED) {
            const float sa = p.a_scale_mode == 1 ? __ldg(p.scale_a)
                             : p.a_scale_mode == 2 ? __ldg(p.scale_a + r) : 1.0f;
            const float sb = p.b_scale_mode == 1 ? __ldg(p.scale_b)
                             : p.b_scale_mode == 2 ? __ldg(p.scale_b + c) : 1.0f;
            scale_ab = __fmul_rn(sa, sb);
        }
        float v = __fmul_rn(__fmul_rn(alpha_f, scale_ab), acc_val);
        if (readc) v = __fmaf_rn(__fmul_rn(beta_f, sc_val), rd_fp8_c_elem(Cb, p.c_dtype, cidx), v);
        if (p.btype >= 0 && bias_b) v = __fadd_rn(v, rd_any_bias(bias_b, p.btype, p.bias_col ? c : r));
        if (p.act) v = apply_act(v, p.act);
        if (p.amax_d) amax_bits = amax_track_bits(amax_bits, v);
        if (p.scale_d) v = __fmul_rn(v, sd_val);
        return v;
    } else {
        // BF16 fused: rescale by 2^(ea + eb - 30) across full IEEE BF16 dynamic range
        const int ea = eA_b[r], eb = eB_b[c];
        float scaled = (ea == VF_BF16_SENT || eb == VF_BF16_SENT) ? 0.0f : mul_pow2_wide(acc_val, ea + eb - 30);
        float v = __fmul_rn(alpha_f, scaled);
        if (p.btype < 0) v = __fadd_rn(v, 0.0f);
        if (readc) {
            const float cv = p.c_dtype == 0 ? reinterpret_cast<const float *>(Cb)[cidx]
                             : p.c_dtype == 1 ? h2f(reinterpret_cast<const unsigned short *>(Cb)[cidx])
                                              : bf2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
            v = __fmaf_rn(beta_f, cv, v);
        }
        if (p.btype >= 0 && bias_b) v = __fadd_rn(v, rd_any_bias(bias_b, p.btype, p.bias_col ? c : r));
        if (p.act) v = apply_act(v, p.act);
        return v;
    }
}

template <int MODE_KIND>
static __device__ __forceinline__ void store_one_d(void *Db, int out_dtype, long long didx, float v)
{
    if constexpr (MODE_KIND == 0) {
        if (out_dtype == 0) reinterpret_cast<int *>(Db)[didx] = f32_to_i32_exact(v);
        else if (out_dtype == 1) reinterpret_cast<float *>(Db)[didx] = v;
        else if (out_dtype == 2) reinterpret_cast<unsigned short *>(Db)[didx] = f2h_rn(v);
        else reinterpret_cast<unsigned short *>(Db)[didx] = f2bf(v);
    } else {
        if (out_dtype == 0) reinterpret_cast<float *>(Db)[didx] = v;
        else if (out_dtype == 1) reinterpret_cast<unsigned short *>(Db)[didx] = f2h_rn(v);
        else if (out_dtype == 2) reinterpret_cast<unsigned short *>(Db)[didx] = f2bf(v);
        else if (out_dtype == 3) reinterpret_cast<unsigned char *>(Db)[didx] = f2e4m3(v);
        else reinterpret_cast<unsigned char *>(Db)[didx] = f2e5m2(v);
    }
}

// Shared-memory staged coalesced vectorized epilogue & Split-K partial writer for HMMA.884 tiles:
// Stages 32 columns at a time in Cs[32][BM + 4] (16.5 KB for BM=128, 8.5 KB for BM=64 -- fits inside existing SMEM!),
// freeing all 64 accumulator registers BEFORE running the epilogue loop once (zero stack spills, 16x smaller SASS,
// and 100% coalesced STG.E.128 / STG.E.64 / STG.E.32 writes for both col-major AND d_trans row-major!).
template <int CS_STRIDE>
static __device__ __forceinline__ void store_warp_pair_to_cs(
    float *Cs, int wm, int qp_r, int qp_c, int hw, int t4,
    const float a00[8], const float a01[8], const float a10[8], const float a11[8])
{
    const int odd = t4 & 1;
    const int c_sub0 = qp_c * 8 + (t4 & 2);
    const int c_sub1 = 16 + c_sub0;
    const int r0_0 = wm + qp_r * 8 + 4 * hw + odd;
    const int r0_1 = r0_0 + 16;

    Cs[(c_sub0 + 0) * CS_STRIDE + r0_0 + 0] = a00[0];
    Cs[(c_sub0 + 1) * CS_STRIDE + r0_0 + 0] = a00[1];
    Cs[(c_sub0 + 0) * CS_STRIDE + r0_0 + 2] = a00[2];
    Cs[(c_sub0 + 1) * CS_STRIDE + r0_0 + 2] = a00[3];
    Cs[(c_sub0 + 4) * CS_STRIDE + r0_0 + 0] = a00[4];
    Cs[(c_sub0 + 5) * CS_STRIDE + r0_0 + 0] = a00[5];
    Cs[(c_sub0 + 4) * CS_STRIDE + r0_0 + 2] = a00[6];
    Cs[(c_sub0 + 5) * CS_STRIDE + r0_0 + 2] = a00[7];

    Cs[(c_sub1 + 0) * CS_STRIDE + r0_0 + 0] = a01[0];
    Cs[(c_sub1 + 1) * CS_STRIDE + r0_0 + 0] = a01[1];
    Cs[(c_sub1 + 0) * CS_STRIDE + r0_0 + 2] = a01[2];
    Cs[(c_sub1 + 1) * CS_STRIDE + r0_0 + 2] = a01[3];
    Cs[(c_sub1 + 4) * CS_STRIDE + r0_0 + 0] = a01[4];
    Cs[(c_sub1 + 5) * CS_STRIDE + r0_0 + 0] = a01[5];
    Cs[(c_sub1 + 4) * CS_STRIDE + r0_0 + 2] = a01[6];
    Cs[(c_sub1 + 5) * CS_STRIDE + r0_0 + 2] = a01[7];

    Cs[(c_sub0 + 0) * CS_STRIDE + r0_1 + 0] = a10[0];
    Cs[(c_sub0 + 1) * CS_STRIDE + r0_1 + 0] = a10[1];
    Cs[(c_sub0 + 0) * CS_STRIDE + r0_1 + 2] = a10[2];
    Cs[(c_sub0 + 1) * CS_STRIDE + r0_1 + 2] = a10[3];
    Cs[(c_sub0 + 4) * CS_STRIDE + r0_1 + 0] = a10[4];
    Cs[(c_sub0 + 5) * CS_STRIDE + r0_1 + 0] = a10[5];
    Cs[(c_sub0 + 4) * CS_STRIDE + r0_1 + 2] = a10[6];
    Cs[(c_sub0 + 5) * CS_STRIDE + r0_1 + 2] = a10[7];

    Cs[(c_sub1 + 0) * CS_STRIDE + r0_1 + 0] = a11[0];
    Cs[(c_sub1 + 1) * CS_STRIDE + r0_1 + 0] = a11[1];
    Cs[(c_sub1 + 0) * CS_STRIDE + r0_1 + 2] = a11[2];
    Cs[(c_sub1 + 1) * CS_STRIDE + r0_1 + 2] = a11[3];
    Cs[(c_sub1 + 4) * CS_STRIDE + r0_1 + 0] = a11[4];
    Cs[(c_sub1 + 5) * CS_STRIDE + r0_1 + 0] = a11[5];
    Cs[(c_sub1 + 4) * CS_STRIDE + r0_1 + 2] = a11[6];
    Cs[(c_sub1 + 5) * CS_STRIDE + r0_1 + 2] = a11[7];
}

template <int BM, int NTHREADS, int MODE_KIND>
static __device__ __forceinline__ void flush_smem_cols_32(
    const float *Cs, const VfFusedArgs &p, const void *Cb, void *Db, const void *bias_b,
    const int *eA_b, const int *eB_b, int bm, int c_base_pass, int z_split, int sk, unsigned &amax_bits)
{
    constexpr int CS_STRIDE = BM + 4;
    const int tid = threadIdx.x;
    if (sk > 1) {
        constexpr int Q_PER_COL = BM / 4;
        constexpr int COL_STEP = NTHREADS / Q_PER_COL;
        const int r_sub = (tid & (Q_PER_COL - 1)) << 2;
        const int col_lane = tid / Q_PER_COL;
        const int gr = bm + r_sub;
        if (gr >= p.m) return;
#pragma unroll 1
        for (int c_sub = col_lane; c_sub < 32; c_sub += COL_STEP) {
            const int gc = c_base_pass + c_sub;
            if (gc >= p.n) break;
            const float4 v = *reinterpret_cast<const float4 *>(Cs + c_sub * CS_STRIDE + r_sub);
            const long long base_idx = ((long long)z_split * p.n + gc) * p.m;
            if constexpr (MODE_KIND == 0) {
                int *dst = reinterpret_cast<int *>(p.partial_d) + base_idx;
                if (gr + 4 <= p.m && ((p.m & 3) == 0)) {
                    *reinterpret_cast<int4 *>(dst + gr) =
                        make_int4(f32_to_i32_exact(v.x), f32_to_i32_exact(v.y), f32_to_i32_exact(v.z), f32_to_i32_exact(v.w));
                } else {
                    if (gr + 0 < p.m) dst[gr + 0] = f32_to_i32_exact(v.x);
                    if (gr + 1 < p.m) dst[gr + 1] = f32_to_i32_exact(v.y);
                    if (gr + 2 < p.m) dst[gr + 2] = f32_to_i32_exact(v.z);
                    if (gr + 3 < p.m) dst[gr + 3] = f32_to_i32_exact(v.w);
                }
            } else {
                float *dst = reinterpret_cast<float *>(p.partial_d) + base_idx;
                if (gr + 4 <= p.m && ((p.m & 3) == 0)) {
                    *reinterpret_cast<float4 *>(dst + gr) = v;
                } else {
                    if (gr + 0 < p.m) dst[gr + 0] = v.x;
                    if (gr + 1 < p.m) dst[gr + 1] = v.y;
                    if (gr + 2 < p.m) dst[gr + 2] = v.z;
                    if (gr + 3 < p.m) dst[gr + 3] = v.w;
                }
            }
        }
        return;
    }

    const float alpha_f = (p.beta_mode == 2 && !p.scale_i32) ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
    const float beta_f = (p.beta_mode == 2 && !p.scale_i32) ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
    const bool readc = (p.beta_mode == 2 ? (beta_f != 0.0f) : (p.beta_mode == 1)) && (Cb != NULL);
    const float sc_val = p.scale_c ? __ldg(p.scale_c) : 1.0f;
    const float sd_val = p.scale_d ? __ldg(p.scale_d) : 1.0f;

    if (p.d_trans) {
        const int c_sub = tid & 31;
        const int gc = c_base_pass + c_sub;
        if (gc >= p.n) return;
        constexpr int R_STEP = NTHREADS >> 5;
#pragma unroll 1
        for (int r_sub = tid >> 5; r_sub < BM; r_sub += R_STEP) {
            const int gr = bm + r_sub;
            if (gr >= p.m) break;
            const float acc_v = Cs[c_sub * CS_STRIDE + r_sub];
            const long long cidx = (long long)gr * p.ldc + gc;
            const long long didx = (long long)gr * p.ldd + gc;
            if constexpr (MODE_KIND == 0) {
                if (p.scale_i32) {
                    const int alpha_i = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
                    const int beta_i = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
                    unsigned res = (unsigned)alpha_i * (unsigned)f32_to_i32_exact(acc_v);
                    if (beta_i != 0 && Cb) res += (unsigned)beta_i * (unsigned)reinterpret_cast<const int *>(Cb)[cidx];
                    reinterpret_cast<int *>(Db)[didx] = (int)res;
                    continue;
                }
            }
            (void)cidx;
            const float w = fused_epilogue_val<MODE_KIND, false>(p, Cb, bias_b, eA_b, eB_b, alpha_f, beta_f,
                                                                 readc, sc_val, sd_val, gr, gc, acc_v, amax_bits);
            store_one_d<MODE_KIND>(Db, p.out_dtype, didx, w);
        }
        return;
    }

    constexpr int Q_PER_COL = BM / 4;
    constexpr int COL_STEP = NTHREADS / Q_PER_COL;
    const int r_sub = (tid & (Q_PER_COL - 1)) << 2;
    const int col_lane = tid / Q_PER_COL;
    const int gr = bm + r_sub;
    if (gr >= p.m) return;

    const size_t es_d = (MODE_KIND == 0) ? (p.out_dtype <= 1 ? 4 : 2)
                                         : (p.out_dtype == 0 ? 4 : (p.out_dtype <= 2 ? 2 : 1));
    const unsigned long long align_mask = es_d == 4 ? 15ull : (es_d == 2 ? 7ull : 3ull);
    const bool vec_ok = (gr + 4 <= p.m) && ((p.ldd & 3) == 0) && (((unsigned long long)Db & align_mask) == 0ull);

#pragma unroll 1
    for (int c_sub = col_lane; c_sub < 32; c_sub += COL_STEP) {
        const int gc = c_base_pass + c_sub;
        if (gc >= p.n) break;
        const float4 av = *reinterpret_cast<const float4 *>(Cs + c_sub * CS_STRIDE + r_sub);
        if constexpr (MODE_KIND == 0) {
            if (p.scale_i32) {
                const int alpha_i = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
                const int beta_i = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
                const long long cbase = (long long)gc * p.ldc + gr;
                const long long dbase = (long long)gc * p.ldd + gr;
                int w0 = (int)((unsigned)alpha_i * (unsigned)f32_to_i32_exact(av.x));
                int w1 = (int)((unsigned)alpha_i * (unsigned)f32_to_i32_exact(av.y));
                int w2 = (int)((unsigned)alpha_i * (unsigned)f32_to_i32_exact(av.z));
                int w3 = (int)((unsigned)alpha_i * (unsigned)f32_to_i32_exact(av.w));
                if (beta_i != 0 && Cb) {
                    const int *cp = reinterpret_cast<const int *>(Cb) + cbase;
                    if (gr + 0 < p.m) w0 = (int)((unsigned)w0 + (unsigned)beta_i * (unsigned)cp[0]);
                    if (gr + 1 < p.m) w1 = (int)((unsigned)w1 + (unsigned)beta_i * (unsigned)cp[1]);
                    if (gr + 2 < p.m) w2 = (int)((unsigned)w2 + (unsigned)beta_i * (unsigned)cp[2]);
                    if (gr + 3 < p.m) w3 = (int)((unsigned)w3 + (unsigned)beta_i * (unsigned)cp[3]);
                }
                int *dp = reinterpret_cast<int *>(Db) + dbase;
                if (vec_ok) {
                    *reinterpret_cast<int4 *>(dp) = make_int4(w0, w1, w2, w3);
                } else {
                    if (gr + 0 < p.m) dp[0] = w0;
                    if (gr + 1 < p.m) dp[1] = w1;
                    if (gr + 2 < p.m) dp[2] = w2;
                    if (gr + 3 < p.m) dp[3] = w3;
                }
                continue;
            }
        }
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (gr + 0 < p.m) w0 = fused_epilogue_val<MODE_KIND, false>(p, Cb, bias_b, eA_b, eB_b, alpha_f, beta_f, readc, sc_val, sd_val, gr + 0, gc, av.x, amax_bits);
        if (gr + 1 < p.m) w1 = fused_epilogue_val<MODE_KIND, false>(p, Cb, bias_b, eA_b, eB_b, alpha_f, beta_f, readc, sc_val, sd_val, gr + 1, gc, av.y, amax_bits);
        if (gr + 2 < p.m) w2 = fused_epilogue_val<MODE_KIND, false>(p, Cb, bias_b, eA_b, eB_b, alpha_f, beta_f, readc, sc_val, sd_val, gr + 2, gc, av.z, amax_bits);
        if (gr + 3 < p.m) w3 = fused_epilogue_val<MODE_KIND, false>(p, Cb, bias_b, eA_b, eB_b, alpha_f, beta_f, readc, sc_val, sd_val, gr + 3, gc, av.w, amax_bits);
        const long long didx = (long long)gc * p.ldd + gr;
        if (vec_ok) {
            if constexpr (MODE_KIND == 0) {
                if (p.out_dtype == 0) *reinterpret_cast<int4 *>(reinterpret_cast<int *>(Db) + didx) = make_int4(f32_to_i32_exact(w0), f32_to_i32_exact(w1), f32_to_i32_exact(w2), f32_to_i32_exact(w3));
                else if (p.out_dtype == 1) *reinterpret_cast<float4 *>(reinterpret_cast<float *>(Db) + didx) = make_float4(w0, w1, w2, w3);
                else if (p.out_dtype == 2) *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(Db) + didx) = make_uint2((unsigned)f2h_rn(w0) | ((unsigned)f2h_rn(w1) << 16), (unsigned)f2h_rn(w2) | ((unsigned)f2h_rn(w3) << 16));
                else *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(Db) + didx) = make_uint2((unsigned)f2bf(w0) | ((unsigned)f2bf(w1) << 16), (unsigned)f2bf(w2) | ((unsigned)f2bf(w3) << 16));
            } else {
                if (p.out_dtype == 0) *reinterpret_cast<float4 *>(reinterpret_cast<float *>(Db) + didx) = make_float4(w0, w1, w2, w3);
                else if (p.out_dtype == 1) *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(Db) + didx) = make_uint2((unsigned)f2h_rn(w0) | ((unsigned)f2h_rn(w1) << 16), (unsigned)f2h_rn(w2) | ((unsigned)f2h_rn(w3) << 16));
                else if (p.out_dtype == 2) *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(Db) + didx) = make_uint2((unsigned)f2bf(w0) | ((unsigned)f2bf(w1) << 16), (unsigned)f2bf(w2) | ((unsigned)f2bf(w3) << 16));
                else if (p.out_dtype == 3) *reinterpret_cast<unsigned *>(reinterpret_cast<unsigned char *>(Db) + didx) = (unsigned)f2e4m3(w0) | ((unsigned)f2e4m3(w1) << 8) | ((unsigned)f2e4m3(w2) << 16) | ((unsigned)f2e4m3(w3) << 24);
                else *reinterpret_cast<unsigned *>(reinterpret_cast<unsigned char *>(Db) + didx) = (unsigned)f2e5m2(w0) | ((unsigned)f2e5m2(w1) << 8) | ((unsigned)f2e5m2(w2) << 16) | ((unsigned)f2e5m2(w3) << 24);
            }
        } else {
            if (gr + 0 < p.m) store_one_d<MODE_KIND>(Db, p.out_dtype, didx + 0, w0);
            if (gr + 1 < p.m) store_one_d<MODE_KIND>(Db, p.out_dtype, didx + 1, w1);
            if (gr + 2 < p.m) store_one_d<MODE_KIND>(Db, p.out_dtype, didx + 2, w2);
            if (gr + 3 < p.m) store_one_d<MODE_KIND>(Db, p.out_dtype, didx + 3, w3);
        }
    }
}

static __device__ __forceinline__ void resolve_ab_ptrs(
    const VfFusedArgs &p, int b, int mode_kind,
    const void *&Ab, const void *&Bb, const int *&eA_b, const int *&eB_b)
{
    const size_t es_in = (mode_kind == 2) ? 2 : 1;
    Ab = p.A_ptrs ? ldg_cptr(p.A_ptrs + b) : (reinterpret_cast<const char *>(p.A) + (long long)b * p.strideA * (long long)es_in);
    Bb = p.B_ptrs ? ldg_cptr(p.B_ptrs + b) : (reinterpret_cast<const char *>(p.B) + (long long)b * p.strideB * (long long)es_in);
    eA_b = p.eA ? (p.eA + (long long)b * p.stride_eA) : NULL;
    eB_b = p.eB ? (p.eB + (long long)b * p.stride_eB) : NULL;
}

static __device__ __forceinline__ void resolve_cd_ptrs(
    const VfFusedArgs &p, int b, int mode_kind,
    const void *&Cb, void *&Db, const void *&bias_b)
{
    const size_t es_d = (mode_kind == 0) ? (p.out_dtype <= 1 ? 4 : 2)
                                         : (p.out_dtype == 0 ? 4 : (p.out_dtype <= 2 ? 2 : 1));
    const size_t es_c = (mode_kind == 0) ? (p.c_dtype <= 1 ? 4 : 2)
                                         : (p.c_dtype == 0 ? 4 : (p.c_dtype <= 2 ? 2 : 1));
    Cb = p.C_ptrs ? ldg_cptr(p.C_ptrs + b) : (p.C ? reinterpret_cast<const char *>(p.C) + (long long)b * p.strideC * (long long)es_c : NULL);
    Db = p.D_ptrs ? ldg_mptr(p.D_ptrs + b) : (reinterpret_cast<char *>(p.D) + (long long)b * p.strideD * (long long)es_d);
    bias_b = p.bias;
    if (p.btype >= 0 && bias_b && p.bias_stride) {
        const size_t bes = p.btype == 0 ? 4 : (p.btype <= 2 ? 2 : 1);
        bias_b = reinterpret_cast<const char *>(bias_b) + (long long)b * p.bias_stride * (long long)bes;
    }
}

// Resolve batch pointers for blockIdx.z (supports strided batch, 0-stride broadcast, and device pointer arrays).
static __device__ __forceinline__ void resolve_batch_ptrs(
    const VfFusedArgs &p, int b, int mode_kind,
    const void *&Ab, const void *&Bb, const void *&Cb, void *&Db, const void *&bias_b,
    const int *&eA_b, const int *&eB_b)
{
    resolve_ab_ptrs(p, b, mode_kind, Ab, Bb, eA_b, eB_b);
    resolve_cd_ptrs(p, b, mode_kind, Cb, Db, bias_b);
}

extern __shared__ __align__(16) unsigned short vf_smem_u16[];

// ---- 1. Fused 128x128x32 TN HMMA.884 GEMM / BMM (32 KB SMEM -> 2 CTAs/SM, 0B Stack, 0 Bank Conflicts) ----
// FMT: 0=INT8, 1=E4M3, 2=E5M2, 3=BF16
template <int FMT_A, int FMT_B>
static __device__ __forceinline__ void fused_gemm_128_tn_body(const VfFusedArgs &p)
{
    unsigned short *const smem_raw = vf_smem_u16;
    constexpr int SLD = 32;  // Zero padding! 2 * (128*32 + 128*32) * 2B = 32,768 B (32 KB)
    constexpr int MODE_KIND = (FMT_A == 0) ? 0 : (FMT_A == 3 ? 2 : 1);
    const int b_idx = (int)blockIdx.z;
    if (b_idx >= (p.batch > 0 ? p.batch : 1)) return;
    if (p.k <= 0) return;

    const void *Ab_v, *Bb_v;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, MODE_KIND, Ab_v, Bb_v, eA_b, eB_b);

    unsigned short *As = smem_raw;
    unsigned short *Bs = smem_raw + 2 * 128 * SLD;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int bm, bn;
    swiz_cta_mn<128, 128>(p.m, p.n, bm, bn);
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 64;

    const int qp = (lane >> 2) & 3;
    const int qp_r = qp & 1, qp_c = qp >> 1;
    const int hw = lane >> 4, t4 = lane & 3;
    const int a_row_base = wm + qp_r * 8 + hw * 4 + t4;
    const int b_col_base = wn + qp_c * 8 + hw * 4 + t4;

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;

    auto mma_stage = [&](int stage) {
        const unsigned short *As_c = As + stage * 128 * SLD;
        const unsigned short *Bs_c = Bs + stage * 128 * SLD;
#pragma unroll 1
        for (int c4 = 0; c4 < 4; ++c4) {
            const uint4 af0 = *reinterpret_cast<const uint4 *>(As_c + a_row_base * SLD + (swiz_c4(a_row_base, c4) << 3));
            const uint4 af1 = *reinterpret_cast<const uint4 *>(As_c + (a_row_base + 16) * SLD + (swiz_c4(a_row_base + 16, c4) << 3));
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int b_row = b_col_base + ni * 16;
                const uint4 bf = *reinterpret_cast<const uint4 *>(Bs_c + b_row * SLD + (swiz_c4(b_row, c4) << 3));
                mma_m8n8k4_rc_f32(acc[0][ni], af0.x, af0.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.x, af1.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[0][ni], af0.z, af0.w, bf.z, bf.w);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.z, af1.w, bf.z, bf.w);
            }
        }
    };

    auto load_tn_stage = [&](int stage, int k0) {
        unsigned short *As_s = As + stage * 128 * SLD;
        unsigned short *Bs_s = Bs + stage * 128 * SLD;
        const int ld_r0 = tid >> 2, ld_c4 = tid & 3, ld_c = ld_c4 << 3;
        if constexpr (FMT_A == 3) {
            const unsigned short *A16 = reinterpret_cast<const unsigned short *>(Ab_v);
            const unsigned short *B16 = reinterpret_cast<const unsigned short *>(Bb_v);
            const bool fast_k = (k0 + 32 <= p.k) && (((unsigned long long)A16 & 15ull) == 0ull) && ((p.lda & 7) == 0) &&
                                (((unsigned long long)B16 & 15ull) == 0ull) && ((p.ldb & 7) == 0);
#pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                const int r = ld_r0 + it * 64;
                const int sw = swiz_c4(r, ld_c4) << 3;
                const int ea = (bm + r < p.m) ? eA_b[bm + r] : VF_BF16_SENT;
                uint4 ra = fast_k ? ((bm + r < p.m) ? __ldg(reinterpret_cast<const uint4 *>(A16 + (long long)(bm + r) * p.lda + k0 + ld_c)) : zero4())
                                  : load_bf16_tail_reg(A16, p.lda, bm + r, p.m, k0 + ld_c, p.k);
                *reinterpret_cast<uint4 *>(As_s + r * SLD + sw) = cvt_bf16_to_f16x8(ra, ea);
                const int eb = (bn + r < p.n) ? eB_b[bn + r] : VF_BF16_SENT;
                uint4 rb = fast_k ? ((bn + r < p.n) ? __ldg(reinterpret_cast<const uint4 *>(B16 + (long long)(bn + r) * p.ldb + k0 + ld_c)) : zero4())
                                  : load_bf16_tail_reg(B16, p.ldb, bn + r, p.n, k0 + ld_c, p.k);
                *reinterpret_cast<uint4 *>(Bs_s + r * SLD + sw) = cvt_bf16_to_f16x8(rb, eb);
            }
        } else {
            const unsigned char *A8 = reinterpret_cast<const unsigned char *>(Ab_v);
            const unsigned char *B8 = reinterpret_cast<const unsigned char *>(Bb_v);
            const bool fast_k = (k0 + 32 <= p.k) && (((unsigned long long)A8 & 7ull) == 0ull) && ((p.lda & 7) == 0) &&
                                (((unsigned long long)B8 & 7ull) == 0ull) && ((p.ldb & 7) == 0);
            const uint2 z2 = {0u, 0u};
#pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                const int r = ld_r0 + it * 64;
                const int sw = swiz_c4(r, ld_c4) << 3;
                const uint2 ra = fast_k ? ((bm + r < p.m) ? __ldg(reinterpret_cast<const uint2 *>(A8 + (long long)(bm + r) * p.lda + k0 + ld_c)) : z2)
                                        : load8_tail_reg(A8, p.lda, bm + r, p.m, k0 + ld_c, p.k);
                *reinterpret_cast<uint4 *>(As_s + r * SLD + sw) = cvt8_to_f16x8<FMT_A>(ra);
                const uint2 rb = fast_k ? ((bn + r < p.n) ? __ldg(reinterpret_cast<const uint2 *>(B8 + (long long)(bn + r) * p.ldb + k0 + ld_c)) : z2)
                                        : load8_tail_reg(B8, p.ldb, bn + r, p.n, k0 + ld_c, p.k);
                *reinterpret_cast<uint4 *>(Bs_s + r * SLD + sw) = cvt8_to_f16x8<FMT_B>(rb);
            }
        }
    };

    const int nsteps = (p.k + 31) >> 5;
    load_tn_stage(0, 0);
    __syncthreads();
    for (int step = 0; step < nsteps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < nsteps) load_tn_stage(nxt, (step + 1) << 5);
        mma_stage(cur);
        __syncthreads();
    }

    __syncthreads();
    const void *Cb, *bias_b;
    void *Db;
    resolve_cd_ptrs(p, b_idx, MODE_KIND, Cb, Db, bias_b);
    float *Cs = reinterpret_cast<float *>(smem_raw);
    unsigned amax_bits = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (wn == ((pass & 2) ? 64 : 0)) {
            if ((pass & 1) == 0)
                store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            else
                store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][2], acc[0][3], acc[1][2], acc[1][3]);
        }
        __syncthreads();
        flush_smem_cols_32<128, 256, MODE_KIND>(Cs, p, Cb, Db, bias_b, eA_b, eB_b, bm, bn + pass * 32, 0, 1, amax_bits);
        __syncthreads();
    }
    if constexpr (MODE_KIND == 1) {
        if (p.amax_d) {
            cta_reduce_amax<8>(amax_bits, reinterpret_cast<unsigned *>(smem_raw), p.amax_d);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_i8_gemm_tn(VfFusedArgs p)        { fused_gemm_128_tn_body<0, 0>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_e4m3_gemm_tn(VfFusedArgs p)      { fused_gemm_128_tn_body<1, 1>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_e5m2_gemm_tn(VfFusedArgs p)      { fused_gemm_128_tn_body<2, 2>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_e4m3_e5m2_gemm_tn(VfFusedArgs p) { fused_gemm_128_tn_body<1, 2>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_e5m2_e4m3_gemm_tn(VfFusedArgs p) { fused_gemm_128_tn_body<2, 1>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_bf16_gemm_tn(VfFusedArgs p)      { fused_gemm_128_tn_body<3, 3>(p); }

// ---- Helper: All-Layout (K-contiguous OR M/N-contiguous) SMEM Tile Loader (Zero-Spill Scalar Regs!) ----
// Loads ROWS x 32 tile into XOR-swizzled smem_dst[ROWS][32] using NTHREADS (128 or 256).
template <int ROWS, int NTHREADS, int MODE_KIND>
static __device__ __forceinline__ void load_tile_any_to_smem(
    unsigned short *smem_dst, const void *src_v, long long ld, const int *exp_arr,
    int base_r, int rmax, int k0, int kmax, int contig, bool is_e5m2)
{
    constexpr int SLD = 32;
    const int tid = threadIdx.x;
    if (contig) {
        // ROWS * 4 chunks of 8 elements; each thread loads (ROWS * 4) / NTHREADS chunks (1 or 2).
        constexpr int CHUNKS = ROWS * 4;
        constexpr int ITERS = CHUNKS / NTHREADS;
#pragma unroll 1
        for (int it = 0; it < ITERS; ++it) {
            const int cid = tid + it * NTHREADS;
            const int r = cid >> 2, c4 = cid & 3, c = c4 << 3;
            const int sw = swiz_c4(r, c4) << 3;
            if constexpr (MODE_KIND == 2) {
                const unsigned short *s16 = reinterpret_cast<const unsigned short *>(src_v);
                const int ev = (base_r + r < rmax) ? exp_arr[base_r + r] : VF_BF16_SENT;
                const uint4 raw = load_bf16_tail_reg(s16, ld, base_r + r, rmax, k0 + c, kmax);
                *reinterpret_cast<uint4 *>(smem_dst + r * SLD + sw) = cvt_bf16_to_f16x8(raw, ev);
            } else if constexpr (MODE_KIND == 0) {
                const unsigned char *s8 = reinterpret_cast<const unsigned char *>(src_v);
                const uint2 raw = load8_tail_reg(s8, ld, base_r + r, rmax, k0 + c, kmax);
                *reinterpret_cast<uint4 *>(smem_dst + r * SLD + sw) = cvt8_to_f16x8<0>(raw);
            } else {
                const unsigned char *s8 = reinterpret_cast<const unsigned char *>(src_v);
                const uint2 raw = load8_tail_reg(s8, ld, base_r + r, rmax, k0 + c, kmax);
                *reinterpret_cast<uint4 *>(smem_dst + r * SLD + sw) = cvt_fp8_flex_to_f16x8(raw, is_e5m2);
            }
        }
    } else {
        // Strided along K (contiguous along M/N): src[k * ld + r].
        // Each group of (ROWS / 4) threads covers ROWS rows (4 rows/thread), across 16 k-pairs (32 k's).
        // For ROWS=64, NTHREADS=128: lv = tid & 15 (16*4=64), lk_base = (tid >> 4) (8 threads -> 2 passes of 8 k-pairs = 16 k-pairs).
        // For ROWS=128, NTHREADS=256: lv = tid & 15 (16*4=64 -> 2 row halves), lk = tid >> 4 (0..15 -> 16 k-pairs).
        // For ROWS=32, NTHREADS=128: lv = tid & 7 (8*4=32), lk = tid >> 3 (0..15 -> 16 k-pairs).
        constexpr int LV_THREADS = ROWS >= 64 ? 16 : 8;
        constexpr int LK_PER_PASS = NTHREADS / LV_THREADS;  // 8 or 16
        constexpr int R_PASSES = ROWS / (LV_THREADS * 4);   // 1 or 2
        constexpr int K_PASSES = 16 / LK_PER_PASS;          // 1 or 2
        const int lv = tid & (LV_THREADS - 1);
        const int lk_sub = tid / LV_THREADS;
#pragma unroll 1
        for (int rp = 0; rp < R_PASSES; ++rp) {
            const int r_loc = rp * (LV_THREADS * 4) + lv * 4;
            const int gr = base_r + r_loc;
#pragma unroll 1
            for (int kp = 0; kp < K_PASSES; ++kp) {
                const int lk = kp * LK_PER_PASS + lk_sub;  // 0..15 -> k_even = 2*lk, k_odd = 2*lk + 1
                const int ke = k0 + 2 * lk, ko = ke + 1;
                unsigned h0e = 0, h1e = 0, h2e = 0, h3e = 0;
                unsigned h0o = 0, h1o = 0, h2o = 0, h3o = 0;
                if constexpr (MODE_KIND == 2) {
                    const unsigned short *s16 = reinterpret_cast<const unsigned short *>(src_v);
                    float s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b;
                    bf16_scale_pair(gr + 0 < rmax ? exp_arr[gr + 0] : VF_BF16_SENT, s0a, s0b);
                    bf16_scale_pair(gr + 1 < rmax ? exp_arr[gr + 1] : VF_BF16_SENT, s1a, s1b);
                    bf16_scale_pair(gr + 2 < rmax ? exp_arr[gr + 2] : VF_BF16_SENT, s2a, s2b);
                    bf16_scale_pair(gr + 3 < rmax ? exp_arr[gr + 3] : VF_BF16_SENT, s3a, s3b);
                    const bool al = (gr + 4 <= rmax) && (((unsigned long long)(s16 + gr) & 7ull) == 0ull) && ((ld & 3) == 0);
                    if (al) {
                        if (ke < kmax) {
                            const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s16 + (long long)ke * ld + gr));
                            h0e = bf16_cvt_one(w.x & 0xffffu, s0a, s0b);
                            h1e = bf16_cvt_one(w.x >> 16,     s1a, s1b);
                            h2e = bf16_cvt_one(w.y & 0xffffu, s2a, s2b);
                            h3e = bf16_cvt_one(w.y >> 16,     s3a, s3b);
                        }
                        if (ko < kmax) {
                            const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s16 + (long long)ko * ld + gr));
                            h0o = bf16_cvt_one(w.x & 0xffffu, s0a, s0b);
                            h1o = bf16_cvt_one(w.x >> 16,     s1a, s1b);
                            h2o = bf16_cvt_one(w.y & 0xffffu, s2a, s2b);
                            h3o = bf16_cvt_one(w.y >> 16,     s3a, s3b);
                        }
                    } else {
                        if (ke < kmax) {
                            const unsigned short *re = s16 + (long long)ke * ld;
                            if (gr + 0 < rmax) h0e = bf16_cvt_one(__ldg(re + gr + 0), s0a, s0b);
                            if (gr + 1 < rmax) h1e = bf16_cvt_one(__ldg(re + gr + 1), s1a, s1b);
                            if (gr + 2 < rmax) h2e = bf16_cvt_one(__ldg(re + gr + 2), s2a, s2b);
                            if (gr + 3 < rmax) h3e = bf16_cvt_one(__ldg(re + gr + 3), s3a, s3b);
                        }
                        if (ko < kmax) {
                            const unsigned short *ro = s16 + (long long)ko * ld;
                            if (gr + 0 < rmax) h0o = bf16_cvt_one(__ldg(ro + gr + 0), s0a, s0b);
                            if (gr + 1 < rmax) h1o = bf16_cvt_one(__ldg(ro + gr + 1), s1a, s1b);
                            if (gr + 2 < rmax) h2o = bf16_cvt_one(__ldg(ro + gr + 2), s2a, s2b);
                            if (gr + 3 < rmax) h3o = bf16_cvt_one(__ldg(ro + gr + 3), s3a, s3b);
                        }
                    }
                } else {
                    const unsigned char *s8 = reinterpret_cast<const unsigned char *>(src_v);
                    const bool al = (gr + 4 <= rmax) && (((unsigned long long)(s8 + gr) & 3ull) == 0ull) && ((ld & 3) == 0);
                    unsigned we = 0u, wo = 0u;
                    if (al) {
                        if (ke < kmax) we = __ldg(reinterpret_cast<const unsigned *>(s8 + (long long)ke * ld + gr));
                        if (ko < kmax) wo = __ldg(reinterpret_cast<const unsigned *>(s8 + (long long)ko * ld + gr));
                    } else {
                        if (ke < kmax) {
                            const unsigned char *re = s8 + (long long)ke * ld;
                            if (gr + 0 < rmax) we |= (unsigned)__ldg(re + gr + 0);
                            if (gr + 1 < rmax) we |= (unsigned)__ldg(re + gr + 1) << 8;
                            if (gr + 2 < rmax) we |= (unsigned)__ldg(re + gr + 2) << 16;
                            if (gr + 3 < rmax) we |= (unsigned)__ldg(re + gr + 3) << 24;
                        }
                        if (ko < kmax) {
                            const unsigned char *ro = s8 + (long long)ko * ld;
                            if (gr + 0 < rmax) wo |= (unsigned)__ldg(ro + gr + 0);
                            if (gr + 1 < rmax) wo |= (unsigned)__ldg(ro + gr + 1) << 8;
                            if (gr + 2 < rmax) wo |= (unsigned)__ldg(ro + gr + 2) << 16;
                            if (gr + 3 < rmax) wo |= (unsigned)__ldg(ro + gr + 3) << 24;
                        }
                    }
                    unsigned e01, e23, o01, o23;
                    if constexpr (MODE_KIND == 0) {
                        i8x4_to_f16x4(we, e01, e23);
                        i8x4_to_f16x4(wo, o01, o23);
                    } else {
                        if (is_e5m2) { e5m2x4_to_f16x4(we, e01, e23); e5m2x4_to_f16x4(wo, o01, o23); }
                        else         { e4m3x4_to_f16x4(we, e01, e23); e4m3x4_to_f16x4(wo, o01, o23); }
                    }
                    h0e = e01 & 0xffffu; h1e = e01 >> 16; h2e = e23 & 0xffffu; h3e = e23 >> 16;
                    h0o = o01 & 0xffffu; h1o = o01 >> 16; h2o = o23 & 0xffffu; h3o = o23 >> 16;
                }
                reinterpret_cast<unsigned *>(smem_dst + (r_loc + 0) * SLD)[(swiz_c4(r_loc + 0, lk >> 2) << 2) | (lk & 3)] = h0e | (h0o << 16);
                reinterpret_cast<unsigned *>(smem_dst + (r_loc + 1) * SLD)[(swiz_c4(r_loc + 1, lk >> 2) << 2) | (lk & 3)] = h1e | (h1o << 16);
                reinterpret_cast<unsigned *>(smem_dst + (r_loc + 2) * SLD)[(swiz_c4(r_loc + 2, lk >> 2) << 2) | (lk & 3)] = h2e | (h2o << 16);
                reinterpret_cast<unsigned *>(smem_dst + (r_loc + 3) * SLD)[(swiz_c4(r_loc + 3, lk >> 2) << 2) | (lk & 3)] = h3e | (h3o << 16);
            }
        }
    }
}

// ---- 2. All-Layout Fused 128x128x32 (NN/NT/TT/TN, 32 KB SMEM -> 2 CTAs/SM) ----
template <int MODE_KIND>
static __device__ __forceinline__ void fused_gemm_128_gen_body(const VfFusedArgs &p)
{
    unsigned short *const smem_raw = vf_smem_u16;
    constexpr int SLD = 32;
    const int b_idx = (int)blockIdx.z;
    if (b_idx >= (p.batch > 0 ? p.batch : 1) || p.k <= 0) return;

    const void *Ab, *Bb;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, MODE_KIND, Ab, Bb, eA_b, eB_b);

    unsigned short *As = smem_raw;
    unsigned short *Bs = smem_raw + 2 * 128 * SLD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int bm, bn;
    swiz_cta_mn<128, 128>(p.m, p.n, bm, bn);
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;
    const int qp = (lane >> 2) & 3, qp_r = qp & 1, qp_c = qp >> 1, hw = lane >> 4, t4 = lane & 3;
    const int a_row_base = wm + qp_r * 8 + hw * 4 + t4;
    const int b_col_base = wn + qp_c * 8 + hw * 4 + t4;
    const bool a_e5m2 = (p.mode == 2 || p.mode == 4);
    const bool b_e5m2 = (p.mode == 2 || p.mode == 3);

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;

    const int nsteps = (p.k + 31) >> 5;
    load_tile_any_to_smem<128, 256, MODE_KIND>(As, Ab, p.lda, eA_b, bm, p.m, 0, p.k, p.a_contig, a_e5m2);
    load_tile_any_to_smem<128, 256, MODE_KIND>(Bs, Bb, p.ldb, eB_b, bn, p.n, 0, p.k, p.b_contig, b_e5m2);
    __syncthreads();

    for (int step = 0; step < nsteps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < nsteps) {
            load_tile_any_to_smem<128, 256, MODE_KIND>(As + nxt * 128 * SLD, Ab, p.lda, eA_b, bm, p.m, (step + 1) << 5, p.k, p.a_contig, a_e5m2);
            load_tile_any_to_smem<128, 256, MODE_KIND>(Bs + nxt * 128 * SLD, Bb, p.ldb, eB_b, bn, p.n, (step + 1) << 5, p.k, p.b_contig, b_e5m2);
        }
        const unsigned short *As_c = As + cur * 128 * SLD;
        const unsigned short *Bs_c = Bs + cur * 128 * SLD;
#pragma unroll 1
        for (int c4 = 0; c4 < 4; ++c4) {
            const uint4 af0 = *reinterpret_cast<const uint4 *>(As_c + a_row_base * SLD + (swiz_c4(a_row_base, c4) << 3));
            const uint4 af1 = *reinterpret_cast<const uint4 *>(As_c + (a_row_base + 16) * SLD + (swiz_c4(a_row_base + 16, c4) << 3));
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int b_row = b_col_base + ni * 16;
                const uint4 bf = *reinterpret_cast<const uint4 *>(Bs_c + b_row * SLD + (swiz_c4(b_row, c4) << 3));
                mma_m8n8k4_rc_f32(acc[0][ni], af0.x, af0.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.x, af1.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[0][ni], af0.z, af0.w, bf.z, bf.w);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.z, af1.w, bf.z, bf.w);
            }
        }
        __syncthreads();
    }

    __syncthreads();
    const void *Cb, *bias_b;
    void *Db;
    resolve_cd_ptrs(p, b_idx, MODE_KIND, Cb, Db, bias_b);
    float *Cs = reinterpret_cast<float *>(smem_raw);
    unsigned amax_bits = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (wn == ((pass & 2) ? 64 : 0)) {
            if ((pass & 1) == 0)
                store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            else
                store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][2], acc[0][3], acc[1][2], acc[1][3]);
        }
        __syncthreads();
        flush_smem_cols_32<128, 256, MODE_KIND>(Cs, p, Cb, Db, bias_b, eA_b, eB_b, bm, bn + pass * 32, 0, 1, amax_bits);
        __syncthreads();
    }
    if constexpr (MODE_KIND == 1) {
        if (p.amax_d) {
            cta_reduce_amax<8>(amax_bits, reinterpret_cast<unsigned *>(smem_raw), p.amax_d);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_i8_gemm_128_gen(VfFusedArgs p)   { fused_gemm_128_gen_body<0>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_fp8_gemm_128_gen(VfFusedArgs p)  { fused_gemm_128_gen_body<1>(p); }
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_bf16_gemm_128_gen(VfFusedArgs p) { fused_gemm_128_gen_body<2>(p); }

// ---- 3. Fused 64x64x32 All-Layout HMMA.884 GEMM / BMM (128 threads = 4 warps, 16 KB SMEM -> 4 CTAs/SM) ----
template <int MODE_KIND>
static __device__ __forceinline__ void fused_gemm_64_body(const VfFusedArgs &p)
{
    unsigned short *const smem_raw = vf_smem_u16;
    constexpr int SLD = 32;  // 2 * (64*32 + 64*32) * 2B = 16,384 B (16 KB -> 4 CTAs/SM!)
    const int b_idx = (int)blockIdx.z;
    if (b_idx >= (p.batch > 0 ? p.batch : 1) || p.k <= 0) return;

    const void *Ab, *Bb;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, MODE_KIND, Ab, Bb, eA_b, eB_b);

    unsigned short *As = smem_raw;
    unsigned short *Bs = smem_raw + 2 * 64 * SLD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int bm, bn;
    swiz_cta_mn<64, 64>(p.m, p.n, bm, bn);
    const int wm = (warp >> 1) * 32;  // 2 warps along M -> 32 rows/warp
    const int wn = (warp & 1) * 32;   // 2 warps along N -> 32 cols/warp
    const int qp = (lane >> 2) & 3, qp_r = qp & 1, qp_c = qp >> 1, hw = lane >> 4, t4 = lane & 3;
    const int a_row_base = wm + qp_r * 8 + hw * 4 + t4;
    const int b_col_base = wn + qp_c * 8 + hw * 4 + t4;
    const bool a_e5m2 = (p.mode == 2 || p.mode == 4);
    const bool b_e5m2 = (p.mode == 2 || p.mode == 3);

    float acc[2][2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;

    const int nsteps = (p.k + 31) >> 5;
    load_tile_any_to_smem<64, 128, MODE_KIND>(As, Ab, p.lda, eA_b, bm, p.m, 0, p.k, p.a_contig, a_e5m2);
    load_tile_any_to_smem<64, 128, MODE_KIND>(Bs, Bb, p.ldb, eB_b, bn, p.n, 0, p.k, p.b_contig, b_e5m2);
    __syncthreads();

    for (int step = 0; step < nsteps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < nsteps) {
            load_tile_any_to_smem<64, 128, MODE_KIND>(As + nxt * 64 * SLD, Ab, p.lda, eA_b, bm, p.m, (step + 1) << 5, p.k, p.a_contig, a_e5m2);
            load_tile_any_to_smem<64, 128, MODE_KIND>(Bs + nxt * 64 * SLD, Bb, p.ldb, eB_b, bn, p.n, (step + 1) << 5, p.k, p.b_contig, b_e5m2);
        }
        const unsigned short *As_c = As + cur * 64 * SLD;
        const unsigned short *Bs_c = Bs + cur * 64 * SLD;
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const uint4 af0 = *reinterpret_cast<const uint4 *>(As_c + a_row_base * SLD + (swiz_c4(a_row_base, c4) << 3));
            const uint4 af1 = *reinterpret_cast<const uint4 *>(As_c + (a_row_base + 16) * SLD + (swiz_c4(a_row_base + 16, c4) << 3));
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int b_row = b_col_base + ni * 16;
                const uint4 bf = *reinterpret_cast<const uint4 *>(Bs_c + b_row * SLD + (swiz_c4(b_row, c4) << 3));
                mma_m8n8k4_rc_f32(acc[0][ni], af0.x, af0.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.x, af1.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[0][ni], af0.z, af0.w, bf.z, bf.w);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.z, af1.w, bf.z, bf.w);
            }
        }
        __syncthreads();
    }

    const void *Cb, *bias_b;
    void *Db;
    resolve_cd_ptrs(p, b_idx, MODE_KIND, Cb, Db, bias_b);
    float *Cs = reinterpret_cast<float *>(smem_raw);
    unsigned amax_bits = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (wn == pass * 32) {
            store_warp_pair_to_cs<68>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
        }
        __syncthreads();
        flush_smem_cols_32<64, 128, MODE_KIND>(Cs, p, Cb, Db, bias_b, eA_b, eB_b, bm, bn + pass * 32, 0, 1, amax_bits);
        __syncthreads();
    }
    if constexpr (MODE_KIND == 1) {
        if (p.amax_d) {
            cta_reduce_amax<4>(amax_bits, reinterpret_cast<unsigned *>(smem_raw), p.amax_d);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) vf_fused_i8_gemm_64(VfFusedArgs p)   { fused_gemm_64_body<0>(p); }
extern "C" __global__ void __launch_bounds__(128, 4) vf_fused_fp8_gemm_64(VfFusedArgs p)  { fused_gemm_64_body<1>(p); }
extern "C" __global__ void __launch_bounds__(128, 4) vf_fused_bf16_gemm_64(VfFusedArgs p) { fused_gemm_64_body<2>(p); }

// ---- 4. Blockwise FP8 (VEC128_32F & BLK128x128_32F) 128x64x32 All-Layout + Split-K HMMA.884 GEMM ----
// 256 threads (8 warps: 4x2), 24 KB SMEM (2 CTAs/SM), dual FP32 accumulators (32 + 32 = 64 regs, 0B stack!):
// Every 4 K-steps (128 K-elements) flushes blk_acc into tot_acc with exact FP32 blockwise scale_a * scale_b!
extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_fp8_blk_gemm(VfFusedArgs p)
{
    unsigned short *const smem_raw = vf_smem_u16;
    constexpr int SLD = 32;  // As[2][128][32] + Bs[2][64][32] * 2B = 24,576 B (24 KB)
    const int sk = p.split_k > 1 ? p.split_k : 1;
    const int z = (int)blockIdx.z;
    const int b_idx = z / sk, sk_idx = z % sk;
    if (b_idx >= (p.batch > 0 ? p.batch : 1) || p.k <= 0) return;

    const int total_kblks = (p.k + 127) >> 7;
    const int kblks_per_sk = (total_kblks + sk - 1) / sk;
    const int kb_start = sk_idx * kblks_per_sk;
    const int kb_end = imin32(total_kblks, kb_start + kblks_per_sk);
    const int step_start = kb_start << 2;
    const int step_end = imin32((p.k + 31) >> 5, kb_end << 2);

    const void *Ab, *Bb;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, 1, Ab, Bb, eA_b, eB_b);

    unsigned short *As = smem_raw;
    unsigned short *Bs = smem_raw + 2 * 128 * SLD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int bm, bn;
    if (sk == 1) {
        swiz_cta_mn<128, 64>(p.m, p.n, bm, bn);
    } else {
        bm = (int)blockIdx.x * 128;
        bn = (int)blockIdx.y * 64;
    }
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int qp = (lane >> 2) & 3, qp_r = qp & 1, qp_c = qp >> 1, hw = lane >> 4, t4 = lane & 3;
    const int a_row_base = wm + qp_r * 8 + hw * 4 + t4;
    const int b_col_base = wn + qp_c * 8 + hw * 4 + t4;
    const int odd = t4 & 1;
    const bool a_e5m2 = (p.mode == 2 || p.mode == 4);
    const bool b_e5m2 = (p.mode == 2 || p.mode == 3);

    float tot_acc[2][2][8];
    float blk_acc[2][2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                tot_acc[mi][ni][r] = 0.0f;
                blk_acc[mi][ni][r] = 0.0f;
            }

    if (step_start < step_end) {
        load_tile_any_to_smem<128, 256, 1>(As, Ab, p.lda, NULL, bm, p.m, step_start << 5, p.k, p.a_contig, a_e5m2);
        load_tile_any_to_smem<64,  256, 1>(Bs, Bb, p.ldb, NULL, bn, p.n, step_start << 5, p.k, p.b_contig, b_e5m2);
        __syncthreads();

        for (int step = step_start; step < step_end; ++step) {
            const int cur = (step - step_start) & 1, nxt = cur ^ 1;
            if (step + 1 < step_end) {
                load_tile_any_to_smem<128, 256, 1>(As + nxt * 128 * SLD, Ab, p.lda, NULL, bm, p.m, (step + 1) << 5, p.k, p.a_contig, a_e5m2);
                load_tile_any_to_smem<64,  256, 1>(Bs + nxt * 64  * SLD, Bb, p.ldb, NULL, bn, p.n, (step + 1) << 5, p.k, p.b_contig, b_e5m2);
            }
            const unsigned short *As_c = As + cur * 128 * SLD;
            const unsigned short *Bs_c = Bs + cur * 64  * SLD;
#pragma unroll 1
            for (int c4 = 0; c4 < 4; ++c4) {
                const uint4 af0 = *reinterpret_cast<const uint4 *>(As_c + a_row_base * SLD + (swiz_c4(a_row_base, c4) << 3));
                const uint4 af1 = *reinterpret_cast<const uint4 *>(As_c + (a_row_base + 16) * SLD + (swiz_c4(a_row_base + 16, c4) << 3));
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int b_row = b_col_base + ni * 16;
                    const uint4 bf = *reinterpret_cast<const uint4 *>(Bs_c + b_row * SLD + (swiz_c4(b_row, c4) << 3));
                    mma_m8n8k4_rc_f32(blk_acc[0][ni], af0.x, af0.y, bf.x, bf.y);
                    mma_m8n8k4_rc_f32(blk_acc[1][ni], af1.x, af1.y, bf.x, bf.y);
                    mma_m8n8k4_rc_f32(blk_acc[0][ni], af0.z, af0.w, bf.z, bf.w);
                    mma_m8n8k4_rc_f32(blk_acc[1][ni], af1.z, af1.w, bf.z, bf.w);
                }
            }
            if (((step & 3) == 3) || (step + 1 == step_end)) {
                const int k_blk = step >> 2;
#pragma unroll 1
                for (int mi = 0; mi < 2; ++mi) {
                    const int r0 = bm + wm + mi * 16 + qp_r * 8 + odd + 4 * hw;
                    const int r1 = r0 + 2;
                    const float sa0 = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, r0, k_blk, p.m, p.k);
                    const float sa1 = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, r1, k_blk, p.m, p.k);
                    if (mi == 0) {
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int c0 = bn + wn + ni * 16 + qp_c * 8 + (t4 & 2);
                            const float sb0 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 0, k_blk, p.n, p.k);
                            const float sb1 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 1, k_blk, p.n, p.k);
                            const float sb4 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 4, k_blk, p.n, p.k);
                            const float sb5 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 5, k_blk, p.n, p.k);
                            tot_acc[0][ni][0] = __fmaf_rn(__fmul_rn(sa0, sb0), blk_acc[0][ni][0], tot_acc[0][ni][0]);
                            tot_acc[0][ni][1] = __fmaf_rn(__fmul_rn(sa0, sb1), blk_acc[0][ni][1], tot_acc[0][ni][1]);
                            tot_acc[0][ni][2] = __fmaf_rn(__fmul_rn(sa1, sb0), blk_acc[0][ni][2], tot_acc[0][ni][2]);
                            tot_acc[0][ni][3] = __fmaf_rn(__fmul_rn(sa1, sb1), blk_acc[0][ni][3], tot_acc[0][ni][3]);
                            tot_acc[0][ni][4] = __fmaf_rn(__fmul_rn(sa0, sb4), blk_acc[0][ni][4], tot_acc[0][ni][4]);
                            tot_acc[0][ni][5] = __fmaf_rn(__fmul_rn(sa0, sb5), blk_acc[0][ni][5], tot_acc[0][ni][5]);
                            tot_acc[0][ni][6] = __fmaf_rn(__fmul_rn(sa1, sb4), blk_acc[0][ni][6], tot_acc[0][ni][6]);
                            tot_acc[0][ni][7] = __fmaf_rn(__fmul_rn(sa1, sb5), blk_acc[0][ni][7], tot_acc[0][ni][7]);
#pragma unroll
                            for (int r = 0; r < 8; ++r) blk_acc[0][ni][r] = 0.0f;
                        }
                    } else {
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int c0 = bn + wn + ni * 16 + qp_c * 8 + (t4 & 2);
                            const float sb0 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 0, k_blk, p.n, p.k);
                            const float sb1 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 1, k_blk, p.n, p.k);
                            const float sb4 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 4, k_blk, p.n, p.k);
                            const float sb5 = rd_fp8_scale_any(p.scale_b, p.b_scale_mode, c0 + 5, k_blk, p.n, p.k);
                            tot_acc[1][ni][0] = __fmaf_rn(__fmul_rn(sa0, sb0), blk_acc[1][ni][0], tot_acc[1][ni][0]);
                            tot_acc[1][ni][1] = __fmaf_rn(__fmul_rn(sa0, sb1), blk_acc[1][ni][1], tot_acc[1][ni][1]);
                            tot_acc[1][ni][2] = __fmaf_rn(__fmul_rn(sa1, sb0), blk_acc[1][ni][2], tot_acc[1][ni][2]);
                            tot_acc[1][ni][3] = __fmaf_rn(__fmul_rn(sa1, sb1), blk_acc[1][ni][3], tot_acc[1][ni][3]);
                            tot_acc[1][ni][4] = __fmaf_rn(__fmul_rn(sa0, sb4), blk_acc[1][ni][4], tot_acc[1][ni][4]);
                            tot_acc[1][ni][5] = __fmaf_rn(__fmul_rn(sa0, sb5), blk_acc[1][ni][5], tot_acc[1][ni][5]);
                            tot_acc[1][ni][6] = __fmaf_rn(__fmul_rn(sa1, sb4), blk_acc[1][ni][6], tot_acc[1][ni][6]);
                            tot_acc[1][ni][7] = __fmaf_rn(__fmul_rn(sa1, sb5), blk_acc[1][ni][7], tot_acc[1][ni][7]);
#pragma unroll
                            for (int r = 0; r < 8; ++r) blk_acc[1][ni][r] = 0.0f;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const void *Cb = NULL, *bias_b = NULL;
    void *Db = NULL;
    if (sk == 1) resolve_cd_ptrs(p, b_idx, 1, Cb, Db, bias_b);
    float *Cs = reinterpret_cast<float *>(smem_raw);
    unsigned amax_bits = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (wn == pass * 32) {
            store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, tot_acc[0][0], tot_acc[0][1], tot_acc[1][0], tot_acc[1][1]);
        }
        __syncthreads();
        flush_smem_cols_32<128, 256, 1>(Cs, p, Cb, Db, bias_b, NULL, NULL, bm, bn + pass * 32, z, sk, amax_bits);
        __syncthreads();
    }
    if (sk == 1 && p.amax_d) {
        cta_reduce_amax<8>(amax_bits, reinterpret_cast<unsigned *>(smem_raw), p.amax_d);
    }
}

// ---- 5. Tier 2 Split-K Skinny HMMA.884 (BM=128, BN=32/64, BK=32; 4 warps = 128 threads; TN/NN/BMM) ----
template <int BN, int MODE_KIND>
static __device__ __forceinline__ void skinny_tc_body(const VfFusedArgs &p)
{
    unsigned short *const smem_raw = vf_smem_u16;
    constexpr int SLD = 32;
    constexpr int NI = BN / 16;  // 2 for BN=32 (20 KB SMEM -> 3 CTAs/SM), 4 for BN=64 (24 KB SMEM -> 2-3 CTAs/SM)
    const int sk = p.split_k > 1 ? p.split_k : 1;
    const int z = (int)blockIdx.z;
    const int b_idx = z / sk, sk_idx = z % sk;
    if (b_idx >= (p.batch > 0 ? p.batch : 1) || p.k <= 0) return;

    const int total_kblks = (p.k + 127) >> 7;
    const int kblks_per_sk = (total_kblks + sk - 1) / sk;
    const int step_start = (sk_idx * kblks_per_sk) << 2;
    const int step_end = imin32((p.k + 31) >> 5, ((sk_idx + 1) * kblks_per_sk) << 2);

    const void *Ab, *Bb;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, MODE_KIND, Ab, Bb, eA_b, eB_b);

    unsigned short *As = smem_raw;
    unsigned short *Bs = smem_raw + 2 * 128 * SLD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bm = (int)blockIdx.x * 128;
    const int bn = (int)blockIdx.y * BN;
    const int wm = warp * 32;  // 4 warps along M, 1 warp along N!
    const int qp = (lane >> 2) & 3, qp_r = qp & 1, qp_c = qp >> 1, hw = lane >> 4, t4 = lane & 3;
    const int a_row_base = wm + qp_r * 8 + hw * 4 + t4;
    const int b_col_base = qp_c * 8 + hw * 4 + t4;
    const bool a_e5m2 = (p.mode == 2 || p.mode == 4);
    const bool b_e5m2 = (p.mode == 2 || p.mode == 3);

    float acc[2][NI][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;

    if (step_start < step_end) {
        load_tile_any_to_smem<128, 128, MODE_KIND>(As, Ab, p.lda, eA_b, bm, p.m, step_start << 5, p.k, p.a_contig, a_e5m2);
        load_tile_any_to_smem<BN,  128, MODE_KIND>(Bs, Bb, p.ldb, eB_b, bn, p.n, step_start << 5, p.k, p.b_contig, b_e5m2);
        __syncthreads();

        const int ld_r0 = tid >> 2, ld_c4 = tid & 3, ld_c = ld_c4 << 3;
        constexpr int B_ITERS = BN / 32;  // 1 for BN=32, 2 for BN=64
        const bool tn_aligned = p.a_contig && p.b_contig &&
            (MODE_KIND == 2
                ? ((((unsigned long long)Ab & 15ull) == 0ull) && ((p.lda & 7) == 0) &&
                   (((unsigned long long)Bb & 15ull) == 0ull) && ((p.ldb & 7) == 0))
                : ((((unsigned long long)Ab & 7ull) == 0ull) && ((p.lda & 7) == 0) &&
                   (((unsigned long long)Bb & 7ull) == 0ull) && ((p.ldb & 7) == 0)));

        for (int step = step_start; step < step_end; ++step) {
            const int cur = (step - step_start) & 1, nxt = cur ^ 1;
            const int nk0 = (step + 1) << 5;
            const bool has_next = (step + 1 < step_end);
            const bool pf_fast = has_next && tn_aligned && (nk0 + 32 <= p.k);

            using LoadWord = typename VfCond<MODE_KIND == 2, uint4, uint2>::type;
            LoadWord pf_a[4];
            LoadWord pf_b[B_ITERS];
            if (pf_fast) {
                if constexpr (MODE_KIND == 2) {
                    const unsigned short *A16 = reinterpret_cast<const unsigned short *>(Ab);
                    const unsigned short *B16 = reinterpret_cast<const unsigned short *>(Bb);
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = ld_r0 + it * 32;
                        pf_a[it] = (bm + r < p.m) ? __ldg(reinterpret_cast<const uint4 *>(A16 + (long long)(bm + r) * p.lda + nk0 + ld_c)) : zero4();
                    }
#pragma unroll
                    for (int it = 0; it < B_ITERS; ++it) {
                        const int r = ld_r0 + it * 32;
                        pf_b[it] = (bn + r < p.n) ? __ldg(reinterpret_cast<const uint4 *>(B16 + (long long)(bn + r) * p.ldb + nk0 + ld_c)) : zero4();
                    }
                } else {
                    const unsigned char *A8 = reinterpret_cast<const unsigned char *>(Ab);
                    const unsigned char *B8 = reinterpret_cast<const unsigned char *>(Bb);
                    const uint2 z2 = {0u, 0u};
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = ld_r0 + it * 32;
                        pf_a[it] = (bm + r < p.m) ? __ldg(reinterpret_cast<const uint2 *>(A8 + (long long)(bm + r) * p.lda + nk0 + ld_c)) : z2;
                    }
#pragma unroll
                    for (int it = 0; it < B_ITERS; ++it) {
                        const int r = ld_r0 + it * 32;
                        pf_b[it] = (bn + r < p.n) ? __ldg(reinterpret_cast<const uint2 *>(B8 + (long long)(bn + r) * p.ldb + nk0 + ld_c)) : z2;
                    }
                }
            } else if (has_next) {
                load_tile_any_to_smem<128, 128, MODE_KIND>(As + nxt * 128 * SLD, Ab, p.lda, eA_b, bm, p.m, nk0, p.k, p.a_contig, a_e5m2);
                load_tile_any_to_smem<BN,  128, MODE_KIND>(Bs + nxt * BN  * SLD, Bb, p.ldb, eB_b, bn, p.n, nk0, p.k, p.b_contig, b_e5m2);
            }

            const unsigned short *As_c = As + cur * 128 * SLD;
            const unsigned short *Bs_c = Bs + cur * BN  * SLD;
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const uint4 af0 = *reinterpret_cast<const uint4 *>(As_c + a_row_base * SLD + (swiz_c4(a_row_base, c4) << 3));
                const uint4 af1 = *reinterpret_cast<const uint4 *>(As_c + (a_row_base + 16) * SLD + (swiz_c4(a_row_base + 16, c4) << 3));
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    const int b_row = b_col_base + ni * 16;
                    const uint4 bf = *reinterpret_cast<const uint4 *>(Bs_c + b_row * SLD + (swiz_c4(b_row, c4) << 3));
                    mma_m8n8k4_rc_f32(acc[0][ni], af0.x, af0.y, bf.x, bf.y);
                    mma_m8n8k4_rc_f32(acc[1][ni], af1.x, af1.y, bf.x, bf.y);
                    mma_m8n8k4_rc_f32(acc[0][ni], af0.z, af0.w, bf.z, bf.w);
                    mma_m8n8k4_rc_f32(acc[1][ni], af1.z, af1.w, bf.z, bf.w);
                }
            }

            if (pf_fast) {
                unsigned short *As_n = As + nxt * 128 * SLD;
                unsigned short *Bs_n = Bs + nxt * BN  * SLD;
                if constexpr (MODE_KIND == 2) {
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = ld_r0 + it * 32;
                        const int ea = (bm + r < p.m) ? eA_b[bm + r] : VF_BF16_SENT;
                        *reinterpret_cast<uint4 *>(As_n + r * SLD + (swiz_c4(r, ld_c4) << 3)) = cvt_bf16_to_f16x8(pf_a[it], ea);
                    }
#pragma unroll
                    for (int it = 0; it < B_ITERS; ++it) {
                        const int r = ld_r0 + it * 32;
                        const int eb = (bn + r < p.n) ? eB_b[bn + r] : VF_BF16_SENT;
                        *reinterpret_cast<uint4 *>(Bs_n + r * SLD + (swiz_c4(r, ld_c4) << 3)) = cvt_bf16_to_f16x8(pf_b[it], eb);
                    }
                } else if constexpr (MODE_KIND == 0) {
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = ld_r0 + it * 32;
                        *reinterpret_cast<uint4 *>(As_n + r * SLD + (swiz_c4(r, ld_c4) << 3)) = cvt8_to_f16x8<0>(pf_a[it]);
                    }
#pragma unroll
                    for (int it = 0; it < B_ITERS; ++it) {
                        const int r = ld_r0 + it * 32;
                        *reinterpret_cast<uint4 *>(Bs_n + r * SLD + (swiz_c4(r, ld_c4) << 3)) = cvt8_to_f16x8<0>(pf_b[it]);
                    }
                } else {
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = ld_r0 + it * 32;
                        *reinterpret_cast<uint4 *>(As_n + r * SLD + (swiz_c4(r, ld_c4) << 3)) = cvt_fp8_flex_to_f16x8(pf_a[it], a_e5m2);
                    }
#pragma unroll
                    for (int it = 0; it < B_ITERS; ++it) {
                        const int r = ld_r0 + it * 32;
                        *reinterpret_cast<uint4 *>(Bs_n + r * SLD + (swiz_c4(r, ld_c4) << 3)) = cvt_fp8_flex_to_f16x8(pf_b[it], b_e5m2);
                    }
                }
            }
            __syncthreads();
        }
    }

    const void *Cb = NULL, *bias_b = NULL;
    void *Db = NULL;
    if (sk == 1) resolve_cd_ptrs(p, b_idx, MODE_KIND, Cb, Db, bias_b);
    float *Cs = reinterpret_cast<float *>(smem_raw);
    unsigned amax_bits = 0u;
    if constexpr (BN == 32) {
        store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
        __syncthreads();
        flush_smem_cols_32<128, 128, MODE_KIND>(Cs, p, Cb, Db, bias_b, eA_b, eB_b, bm, bn, z, sk, amax_bits);
        __syncthreads();
    } else {
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 0)
                store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            else
                store_warp_pair_to_cs<132>(Cs, wm, qp_r, qp_c, hw, t4, acc[0][2], acc[0][3], acc[1][2], acc[1][3]);
            __syncthreads();
            flush_smem_cols_32<128, 128, MODE_KIND>(Cs, p, Cb, Db, bias_b, eA_b, eB_b, bm, bn + pass * 32, z, sk, amax_bits);
            __syncthreads();
        }
    }
    if constexpr (MODE_KIND == 1) {
        if (sk == 1 && p.amax_d) {
            cta_reduce_amax<4>(amax_bits, reinterpret_cast<unsigned *>(smem_raw), p.amax_d);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) vf_skinny_tc_i8_32(VfFusedArgs p)   { skinny_tc_body<32, 0>(p); }
extern "C" __global__ void __launch_bounds__(128, 3) vf_skinny_tc_fp8_32(VfFusedArgs p)  { skinny_tc_body<32, 1>(p); }
extern "C" __global__ void __launch_bounds__(128, 3) vf_skinny_tc_bf16_32(VfFusedArgs p) { skinny_tc_body<32, 2>(p); }
extern "C" __global__ void __launch_bounds__(128, 2) vf_skinny_tc_i8_64(VfFusedArgs p)   { skinny_tc_body<64, 0>(p); }
extern "C" __global__ void __launch_bounds__(128, 2) vf_skinny_tc_fp8_64(VfFusedArgs p)  { skinny_tc_body<64, 1>(p); }
extern "C" __global__ void __launch_bounds__(128, 2) vf_skinny_tc_bf16_64(VfFusedArgs p) { skinny_tc_body<64, 2>(p); }

// ---- 6. Tier 1 Universal Decode GEMV (n_col = 1..8, Split-K + SMEM-Cached B + LDG.E.128, TN & NN) ----
// MODE_KIND: 0 = INT8, 1 = FP8 (E4M3/E5M2 + scalar/outer/blockwise scales!), 2 = BF16 (pure FP32, no exp prepass!)

template <int MODE_KIND>
static __device__ __forceinline__ float decode_elem_f32(const void *base, long long idx, bool is_e5m2)
{
    if constexpr (MODE_KIND == 2) {
        return bf2f(__ldg(reinterpret_cast<const unsigned short *>(base) + idx));
    } else if constexpr (MODE_KIND == 0) {
        return (float)(int)__ldg(reinterpret_cast<const signed char *>(base) + idx);
    } else {
        const unsigned char b = __ldg(reinterpret_cast<const unsigned char *>(base) + idx);
        return h2f(is_e5m2 ? e5m2_to_f16_scalar(b) : e4m3_to_f16_scalar(b));
    }
}

template <int MODE_KIND>
static __device__ __forceinline__ void gemv_epilogue_single(
    const VfFusedArgs &p, const void *Cb, void *Db, const void *bias_b,
    int i, int j, float sum_val, unsigned &amax_bits)
{
    if (i >= p.m || j >= p.n) return;
    const long long cidx = p.d_trans ? ((long long)i * p.ldc + j) : ((long long)j * p.ldc + i);
    const long long didx = p.d_trans ? ((long long)i * p.ldd + j) : ((long long)j * p.ldd + i);
    (void)cidx;
    if constexpr (MODE_KIND == 0) {
        const int iacc = f32_to_i32_exact(sum_val);
        if (p.scale_i32) {
            const int ai = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
            const int bi = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
            unsigned res = (unsigned)ai * (unsigned)iacc;
            if (bi != 0 && Cb) res += (unsigned)bi * (unsigned)reinterpret_cast<const int *>(Cb)[cidx];
            reinterpret_cast<int *>(Db)[didx] = (int)res;
            return;
        }
    }
    const float alpha_f = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
    const float beta_f = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
    const bool readc = (p.beta_mode == 2 ? (beta_f != 0.0f) : (p.beta_mode == 1)) && (Cb != NULL);
    const float sc_val = p.scale_c ? __ldg(p.scale_c) : 1.0f;
    const float sd_val = p.scale_d ? __ldg(p.scale_d) : 1.0f;

    float v = 0.0f;
    if constexpr (MODE_KIND == 2) {
        // Pure FP32 BF16 GEMV (exact FMA product sum, no exponent rescale needed!)
        v = __fmul_rn(alpha_f, sum_val);
        if (p.btype < 0) v = __fadd_rn(v, 0.0f);
        if (readc) {
            const float cv = p.c_dtype == 0 ? reinterpret_cast<const float *>(Cb)[cidx]
                             : p.c_dtype == 1 ? h2f(reinterpret_cast<const unsigned short *>(Cb)[cidx])
                                              : bf2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
            v = __fmaf_rn(beta_f, cv, v);
        }
        if (p.btype >= 0 && bias_b) v = __fadd_rn(v, rd_any_bias(bias_b, p.btype, p.bias_col ? j : i));
        if (p.act) v = apply_act(v, p.act);
    } else {
        // MODE_KIND 0 (float scale) or MODE_KIND 1 (FP8: blockwise folded in K-loop, scalar/outer applied here!)
        v = fused_epilogue_val<MODE_KIND, false>(p, Cb, bias_b, NULL, NULL, alpha_f, beta_f,
                                                 readc, sc_val, sd_val, i, j, sum_val, amax_bits);
    }
    store_one_d<MODE_KIND>(Db, p.out_dtype, didx, v);
}

template <bool COND, typename T, typename F>
struct VfCond { using type = T; };
template <typename T, typename F>
struct VfCond<false, T, F> { using type = F; };

// TN Universal GEMV: 256 threads = 8 warps (8 output rows/CTA sharing SMEM Bs[MAX_N][512]), MLP=4 + LDS.128!
template <int MODE_KIND, int MAX_N>
static __device__ __forceinline__ void univ_gemv_tn_body(const VfFusedArgs &p)
{
    __shared__ __align__(16) float Bs[MAX_N][512];
    const int sk = p.split_k > 1 ? p.split_k : 1;
    const int z = (int)blockIdx.z;
    const int b_idx = z / sk, sk_idx = z % sk;
    if (b_idx >= (p.batch > 0 ? p.batch : 1)) return;

    const void *Ab, *Bb;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, MODE_KIND, Ab, Bb, eA_b, eB_b);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int i = (int)blockIdx.x * 8 + warp;
    const int total_tiles = (p.k + 511) >> 9;
    const int tiles_per_sk = (total_tiles + sk - 1) / sk;
    const int k_start = (sk_idx * tiles_per_sk) << 9;
    const int k_end = imin32(p.k, ((sk_idx + 1) * tiles_per_sk) << 9);
    const bool a_e5m2 = (p.mode == 2 || p.mode == 4);
    const bool b_e5m2 = (p.mode == 2 || p.mode == 3);
    (void)a_e5m2;

    using AccT = typename VfCond<MODE_KIND == 0, int, float>::type;
    AccT acc[MAX_N];
#pragma unroll
    for (int j = 0; j < MAX_N; ++j) acc[j] = (AccT)0;

    for (int k0 = k_start; k0 < k_end; k0 += 512) {
        // Cooperatively load & dequantize 512 x MAX_N of B into SMEM Bs (2 elements per thread!).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int sm_k = half * 256 + tid;
            const int gk = k0 + sm_k;
#pragma unroll
            for (int j = 0; j < MAX_N; ++j) {
                float bv = 0.0f;
                if (j < p.n && gk < k_end) {
                    const long long b_off = p.b_contig ? ((long long)j * p.ldb + gk) : ((long long)gk * p.ldb + j);
                    bv = decode_elem_f32<MODE_KIND>(Bb, b_off, b_e5m2);
                    if constexpr (MODE_KIND == 1) {
                        bv = __fmul_rn(bv, rd_fp8_scale_any(p.scale_b, p.b_scale_mode, j, gk >> 7, p.n, p.k));
                    }
                }
                Bs[j][sm_k] = bv;
            }
        }
        __syncthreads();

        if (i < p.m) {
            // Issue ALL 4 sub-block (4 x 128 = 512 elements) global loads upfront for 4x HBM2 MLP,
            // then consume Bs via conflict-free float4 (LDS.128)!
            if constexpr (MODE_KIND == 2) {
                const unsigned short *row_a = reinterpret_cast<const unsigned short *>(Ab) + (long long)i * p.lda;
                const bool fast512 = (k0 + 512 <= k_end) && (((unsigned long long)(row_a + k0) & 7ull) == 0ull);
                uint2 rw[4];
                if (fast512) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        rw[sub] = __ldg(reinterpret_cast<const uint2 *>(row_a + k0 + sub * 128 + lane * 4));
                    }
                } else {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ks = k0 + sub * 128;
                        const unsigned short *pa = row_a + ks + lane * 4;
                        const int rem = k_end - (ks + lane * 4);
                        uint2 w = {0u, 0u};
                        if (rem >= 4 && (((unsigned long long)pa & 7ull) == 0ull)) {
                            w = __ldg(reinterpret_cast<const uint2 *>(pa));
                        } else if (rem > 0) {
                            w.x = (unsigned)__ldg(pa + 0);
                            if (rem > 1) w.x |= (unsigned)__ldg(pa + 1) << 16;
                            if (rem > 2) w.y = (unsigned)__ldg(pa + 2);
                            if (rem > 3) w.y |= (unsigned)__ldg(pa + 3) << 16;
                        }
                        rw[sub] = w;
                    }
                }
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (k0 + sub * 128 < k_end) {
                        const float a0 = bf2f(rw[sub].x & 0xffffu), a1 = bf2f(rw[sub].x >> 16);
                        const float a2 = bf2f(rw[sub].y & 0xffffu), a3 = bf2f(rw[sub].y >> 16);
                        const int boff = sub * 128 + lane * 4;
#pragma unroll
                        for (int j = 0; j < MAX_N; ++j) {
                            if (j < p.n) {
                                const float4 bv = *reinterpret_cast<const float4 *>(&Bs[j][boff]);
                                acc[j] = __fmaf_rn(a0, bv.x, acc[j]);
                                acc[j] = __fmaf_rn(a1, bv.y, acc[j]);
                                acc[j] = __fmaf_rn(a2, bv.z, acc[j]);
                                acc[j] = __fmaf_rn(a3, bv.w, acc[j]);
                            }
                        }
                    }
                }
            } else {
                const unsigned char *row_a = reinterpret_cast<const unsigned char *>(Ab) + (long long)i * p.lda;
                const bool fast512 = (k0 + 512 <= k_end) && (((unsigned long long)(row_a + k0) & 3ull) == 0ull);
                unsigned rw[4];
                if (fast512) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        rw[sub] = __ldg(reinterpret_cast<const unsigned *>(row_a + k0 + sub * 128 + lane * 4));
                    }
                } else {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ks = k0 + sub * 128;
                        const unsigned char *pa = row_a + ks + lane * 4;
                        const int rem = k_end - (ks + lane * 4);
                        unsigned w = 0u;
                        if (rem >= 4 && (((unsigned long long)pa & 3ull) == 0ull)) {
                            w = __ldg(reinterpret_cast<const unsigned *>(pa));
                        } else if (rem > 0) {
                            w = (unsigned)__ldg(pa + 0);
                            if (rem > 1) w |= (unsigned)__ldg(pa + 1) << 8;
                            if (rem > 2) w |= (unsigned)__ldg(pa + 2) << 16;
                            if (rem > 3) w |= (unsigned)__ldg(pa + 3) << 24;
                        }
                        rw[sub] = w;
                    }
                }
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int ks = k0 + sub * 128;
                    if (ks < k_end) {
                        unsigned h01, h23;
                        if constexpr (MODE_KIND == 0) {
                            i8x4_to_f16x4(rw[sub], h01, h23);
                        } else {
                            if (a_e5m2) e5m2x4_to_f16x4(rw[sub], h01, h23);
                            else        e4m3x4_to_f16x4(rw[sub], h01, h23);
                        }
                        float a0 = h2f((unsigned short)(h01 & 0xffffu));
                        float a1 = h2f((unsigned short)(h01 >> 16));
                        float a2 = h2f((unsigned short)(h23 & 0xffffu));
                        float a3 = h2f((unsigned short)(h23 >> 16));
                        if constexpr (MODE_KIND == 1) {
                            const float sa = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, i, ks >> 7, p.m, p.k);
                            a0 = __fmul_rn(a0, sa); a1 = __fmul_rn(a1, sa);
                            a2 = __fmul_rn(a2, sa); a3 = __fmul_rn(a3, sa);
                        }
                        const int boff = sub * 128 + lane * 4;
#pragma unroll
                        for (int j = 0; j < MAX_N; ++j) {
                            if (j < p.n) {
                                const float4 bv = *reinterpret_cast<const float4 *>(&Bs[j][boff]);
                                float psum = __fmaf_rn(a0, bv.x, 0.0f);
                                psum = __fmaf_rn(a1, bv.y, psum);
                                psum = __fmaf_rn(a2, bv.z, psum);
                                psum = __fmaf_rn(a3, bv.w, psum);
                                if constexpr (MODE_KIND == 0)
                                    acc[j] += f32_to_i32_exact(psum);
                                else
                                    acc[j] = __fadd_rn(acc[j], psum);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const void *Cb = NULL, *bias_b = NULL;
    void *Db = NULL;
    if (sk == 1) resolve_cd_ptrs(p, b_idx, MODE_KIND, Cb, Db, bias_b);
    unsigned amax_bits = 0u;
#pragma unroll
    for (int j = 0; j < MAX_N; ++j) {
        if (j < p.n) {
            if constexpr (MODE_KIND == 0) {
                int s_i = acc[j];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s_i += __shfl_xor_sync(0xffffffffu, s_i, o);
                if (lane == 0 && i < p.m) {
                    if (sk > 1)
                        reinterpret_cast<int *>(p.partial_d)[((long long)z * p.n + j) * p.m + i] = s_i;
                    else
                        gemv_epilogue_single<0>(p, Cb, Db, bias_b, i, j, (float)s_i, amax_bits);
                }
            } else {
                const float sum = warp_sum_f(acc[j]);
                if (lane == 0 && i < p.m) {
                    if (sk > 1)
                        reinterpret_cast<float *>(p.partial_d)[((long long)z * p.n + j) * p.m + i] = sum;
                    else
                        gemv_epilogue_single<MODE_KIND>(p, Cb, Db, bias_b, i, j, sum, amax_bits);
                }
            }
        }
    }
    if constexpr (MODE_KIND == 1) {
        if (sk == 1 && p.amax_d) cta_reduce_amax<8>(amax_bits, reinterpret_cast<unsigned *>(&Bs[0][0]), p.amax_d);
    }
}

// NN Universal GEMV: 128 threads x 4 contiguous rows/thread = 512 rows/CTA, coalesced weight loads along M!
template <int MODE_KIND, int MAX_N>
static __device__ __forceinline__ void univ_gemv_nn_body(const VfFusedArgs &p)
{
    __shared__ float Bs[128][MAX_N];
    const int sk = p.split_k > 1 ? p.split_k : 1;
    const int z = (int)blockIdx.z;
    const int b_idx = z / sk, sk_idx = z % sk;
    if (b_idx >= (p.batch > 0 ? p.batch : 1)) return;

    const void *Ab, *Bb;
    const int *eA_b, *eB_b;
    resolve_ab_ptrs(p, b_idx, MODE_KIND, Ab, Bb, eA_b, eB_b);

    const int tid = threadIdx.x;
    const int i0 = (int)blockIdx.x * 512 + tid * 4;
    const int total_kblks = (p.k + 127) >> 7;
    const int kblks_per_sk = (total_kblks + sk - 1) / sk;
    const int k_start = (sk_idx * kblks_per_sk) << 7;
    const int k_end = imin32(p.k, ((sk_idx + 1) * kblks_per_sk) << 7);
    const bool a_e5m2 = (p.mode == 2 || p.mode == 4);
    const bool b_e5m2 = (p.mode == 2 || p.mode == 3);
    (void)a_e5m2;

    using AccT = typename VfCond<MODE_KIND == 0, int, float>::type;
    AccT acc[4][MAX_N];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < MAX_N; ++j) acc[r][j] = (AccT)0;

    for (int k0 = k_start; k0 < k_end; k0 += 128) {
        const int gk = k0 + tid;
#pragma unroll
        for (int j = 0; j < MAX_N; ++j) {
            float bv = 0.0f;
            if (j < p.n && gk < k_end) {
                const long long b_off = p.b_contig ? ((long long)j * p.ldb + gk) : ((long long)gk * p.ldb + j);
                bv = decode_elem_f32<MODE_KIND>(Bb, b_off, b_e5m2);
                if constexpr (MODE_KIND == 1)
                    bv = __fmul_rn(bv, rd_fp8_scale_any(p.scale_b, p.b_scale_mode, j, gk >> 7, p.n, p.k));
            }
            Bs[tid][j] = bv;
        }
        __syncthreads();

        const int len = imin32(128, k_end - k0);
        if (i0 < p.m) {
            if constexpr (MODE_KIND == 2) {
                for (int l = 0; l < len; ++l) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    const unsigned short *row = reinterpret_cast<const unsigned short *>(Ab) + (long long)(k0 + l) * p.lda + i0;
                    if (i0 + 4 <= p.m && (((unsigned long long)row & 7ull) == 0ull)) {
                        const uint2 w = __ldg(reinterpret_cast<const uint2 *>(row));
                        a0 = bf2f(w.x & 0xffffu); a1 = bf2f(w.x >> 16);
                        a2 = bf2f(w.y & 0xffffu); a3 = bf2f(w.y >> 16);
                    } else {
                        if (i0 + 0 < p.m) a0 = bf2f(__ldg(row + 0));
                        if (i0 + 1 < p.m) a1 = bf2f(__ldg(row + 1));
                        if (i0 + 2 < p.m) a2 = bf2f(__ldg(row + 2));
                        if (i0 + 3 < p.m) a3 = bf2f(__ldg(row + 3));
                    }
#pragma unroll
                    for (int j = 0; j < MAX_N; ++j) {
                        if (j < p.n) {
                            const float bv = Bs[l][j];
                            acc[0][j] = __fmaf_rn(a0, bv, acc[0][j]);
                            acc[1][j] = __fmaf_rn(a1, bv, acc[1][j]);
                            acc[2][j] = __fmaf_rn(a2, bv, acc[2][j]);
                            acc[3][j] = __fmaf_rn(a3, bv, acc[3][j]);
                        }
                    }
                }
            } else {
                float sa0 = 1.0f, sa1 = 1.0f, sa2 = 1.0f, sa3 = 1.0f;
                if constexpr (MODE_KIND == 1) {
                    const int kb = k0 >> 7;
                    sa0 = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, i0 + 0, kb, p.m, p.k);
                    sa1 = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, i0 + 1, kb, p.m, p.k);
                    sa2 = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, i0 + 2, kb, p.m, p.k);
                    sa3 = rd_fp8_scale_any(p.scale_a, p.a_scale_mode, i0 + 3, kb, p.m, p.k);
                }
                for (int l = 0; l < len; ++l) {
                    const unsigned char *row = reinterpret_cast<const unsigned char *>(Ab) + (long long)(k0 + l) * p.lda + i0;
                    unsigned w = 0u;
                    if (i0 + 4 <= p.m && (((unsigned long long)row & 3ull) == 0ull)) {
                        w = __ldg(reinterpret_cast<const unsigned *>(row));
                    } else {
                        if (i0 + 0 < p.m) w |= (unsigned)__ldg(row + 0);
                        if (i0 + 1 < p.m) w |= (unsigned)__ldg(row + 1) << 8;
                        if (i0 + 2 < p.m) w |= (unsigned)__ldg(row + 2) << 16;
                        if (i0 + 3 < p.m) w |= (unsigned)__ldg(row + 3) << 24;
                    }
                    unsigned h01, h23;
                    if constexpr (MODE_KIND == 0) {
                        i8x4_to_f16x4(w, h01, h23);
                    } else {
                        if (a_e5m2) e5m2x4_to_f16x4(w, h01, h23);
                        else        e4m3x4_to_f16x4(w, h01, h23);
                    }
                    const float a0 = __fmul_rn(h2f((unsigned short)(h01 & 0xffffu)), sa0);
                    const float a1 = __fmul_rn(h2f((unsigned short)(h01 >> 16)),     sa1);
                    const float a2 = __fmul_rn(h2f((unsigned short)(h23 & 0xffffu)), sa2);
                    const float a3 = __fmul_rn(h2f((unsigned short)(h23 >> 16)),     sa3);
#pragma unroll
                    for (int j = 0; j < MAX_N; ++j) {
                        if (j < p.n) {
                            const float bv = Bs[l][j];
                            if constexpr (MODE_KIND == 0) {
                                acc[0][j] += f32_to_i32_exact(__fmul_rn(a0, bv));
                                acc[1][j] += f32_to_i32_exact(__fmul_rn(a1, bv));
                                acc[2][j] += f32_to_i32_exact(__fmul_rn(a2, bv));
                                acc[3][j] += f32_to_i32_exact(__fmul_rn(a3, bv));
                            } else {
                                acc[0][j] = __fmaf_rn(a0, bv, acc[0][j]);
                                acc[1][j] = __fmaf_rn(a1, bv, acc[1][j]);
                                acc[2][j] = __fmaf_rn(a2, bv, acc[2][j]);
                                acc[3][j] = __fmaf_rn(a3, bv, acc[3][j]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const void *Cb = NULL, *bias_b = NULL;
    void *Db = NULL;
    if (sk == 1) resolve_cd_ptrs(p, b_idx, MODE_KIND, Cb, Db, bias_b);
    unsigned amax_bits = 0u;
#pragma unroll
    for (int j = 0; j < MAX_N; ++j) {
        if (j < p.n) {
            if (sk > 1) {
                const long long base_p = ((long long)z * p.n + j) * p.m;
                if constexpr (MODE_KIND == 0) {
                    int *dp = reinterpret_cast<int *>(p.partial_d) + base_p;
                    if (i0 + 4 <= p.m && ((p.m & 3) == 0)) {
                        *reinterpret_cast<int4 *>(dp + i0) = make_int4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                    } else {
                        if (i0 + 0 < p.m) dp[i0 + 0] = acc[0][j];
                        if (i0 + 1 < p.m) dp[i0 + 1] = acc[1][j];
                        if (i0 + 2 < p.m) dp[i0 + 2] = acc[2][j];
                        if (i0 + 3 < p.m) dp[i0 + 3] = acc[3][j];
                    }
                } else {
                    float *dp = reinterpret_cast<float *>(p.partial_d) + base_p;
                    if (i0 + 4 <= p.m && ((p.m & 3) == 0)) {
                        *reinterpret_cast<float4 *>(dp + i0) = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                    } else {
                        if (i0 + 0 < p.m) dp[i0 + 0] = acc[0][j];
                        if (i0 + 1 < p.m) dp[i0 + 1] = acc[1][j];
                        if (i0 + 2 < p.m) dp[i0 + 2] = acc[2][j];
                        if (i0 + 3 < p.m) dp[i0 + 3] = acc[3][j];
                    }
                }
            } else {
                if constexpr (MODE_KIND == 0) {
                    gemv_epilogue_single<0>(p, Cb, Db, bias_b, i0 + 0, j, (float)acc[0][j], amax_bits);
                    gemv_epilogue_single<0>(p, Cb, Db, bias_b, i0 + 1, j, (float)acc[1][j], amax_bits);
                    gemv_epilogue_single<0>(p, Cb, Db, bias_b, i0 + 2, j, (float)acc[2][j], amax_bits);
                    gemv_epilogue_single<0>(p, Cb, Db, bias_b, i0 + 3, j, (float)acc[3][j], amax_bits);
                } else {
                    gemv_epilogue_single<MODE_KIND>(p, Cb, Db, bias_b, i0 + 0, j, acc[0][j], amax_bits);
                    gemv_epilogue_single<MODE_KIND>(p, Cb, Db, bias_b, i0 + 1, j, acc[1][j], amax_bits);
                    gemv_epilogue_single<MODE_KIND>(p, Cb, Db, bias_b, i0 + 2, j, acc[2][j], amax_bits);
                    gemv_epilogue_single<MODE_KIND>(p, Cb, Db, bias_b, i0 + 3, j, acc[3][j], amax_bits);
                }
            }
        }
    }
    if constexpr (MODE_KIND == 1) {
        if (sk == 1 && p.amax_d) cta_reduce_amax<4>(amax_bits, reinterpret_cast<unsigned *>(&Bs[0][0]), p.amax_d);
    }
}

#define VF_UNIV_GEMV(TAG, MK)                                                                             \
    extern "C" __global__ void __launch_bounds__(256, 4) vf_univ_gemv_##TAG##_1_tn(VfFusedArgs p) { univ_gemv_tn_body<MK, 1>(p); } \
    extern "C" __global__ void __launch_bounds__(256, 4) vf_univ_gemv_##TAG##_4_tn(VfFusedArgs p) { univ_gemv_tn_body<MK, 4>(p); } \
    extern "C" __global__ void __launch_bounds__(256, 4) vf_univ_gemv_##TAG##_8_tn(VfFusedArgs p) { univ_gemv_tn_body<MK, 8>(p); } \
    extern "C" __global__ void __launch_bounds__(128, 8) vf_univ_gemv_##TAG##_1_nn(VfFusedArgs p) { univ_gemv_nn_body<MK, 1>(p); } \
    extern "C" __global__ void __launch_bounds__(128, 8) vf_univ_gemv_##TAG##_4_nn(VfFusedArgs p) { univ_gemv_nn_body<MK, 4>(p); } \
    extern "C" __global__ void __launch_bounds__(128, 4) vf_univ_gemv_##TAG##_8_nn(VfFusedArgs p) { univ_gemv_nn_body<MK, 8>(p); }

VF_UNIV_GEMV(i8,   0)
VF_UNIV_GEMV(fp8,  1)
VF_UNIV_GEMV(bf16, 2)

// ---- 7. Universal Split-K Reduction Epilogue (reduces split_k partials + full fused epilogue) ------
// Supports INT8 (exact int32 partials), FP8 (float partials, scalar/outer/blockwise + amax_d), and
// BF16 (float partials, with optional eA/eB rescale when produced by Skinny-TC!).
extern "C" __global__ void __launch_bounds__(256, 4) vf_univ_splitk_reduce(VfFusedArgs p)
{
    __shared__ unsigned smax[8];
    const int b_idx = (int)blockIdx.z;
    if (b_idx >= (p.batch > 0 ? p.batch : 1)) return;
    const int mode_kind = p.mode == 0 ? 0 : (p.mode == 5 ? 2 : 1);

    const void *Ab, *Bb, *Cb, *bias_b;
    void *Db;
    const int *eA_b, *eB_b;
    resolve_batch_ptrs(p, b_idx, mode_kind, Ab, Bb, Cb, Db, bias_b, eA_b, eB_b);

    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int j0 = (int)blockIdx.y * 8;
    const int j1 = imin32(j0 + 8, p.n);
    const int sk = p.split_k;
    const long long sk_stride = (long long)p.n * p.m;
    const long long b_base = (long long)b_idx * sk * sk_stride;
    unsigned amax_bits = 0u;

    if (i < p.m) {
        const float alpha_f = (p.beta_mode == 2 && !p.scale_i32) ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
        const float beta_f = (p.beta_mode == 2 && !p.scale_i32) ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
        const int alpha_i = (p.beta_mode == 2 && p.scale_i32) ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
        const int beta_i = (p.beta_mode == 2 && p.scale_i32) ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
        const bool readc = (p.beta_mode == 2 ? (beta_f != 0.0f) : (p.beta_mode == 1)) && (Cb != NULL);
        const float sc_val = p.scale_c ? __ldg(p.scale_c) : 1.0f;
        const float sd_val = p.scale_d ? __ldg(p.scale_d) : 1.0f;

        for (int j = j0; j < j1; ++j) {
            const long long off = b_base + (long long)j * p.m + i;
            const long long cidx = p.d_trans ? ((long long)i * p.ldc + j) : ((long long)j * p.ldc + i);
            const long long didx = p.d_trans ? ((long long)i * p.ldd + j) : ((long long)j * p.ldd + i);
            if (mode_kind == 0) {
                unsigned s_u = 0u;
                const int *pi = reinterpret_cast<const int *>(p.partial_d) + off;
                for (int s = 0; s < sk; ++s) s_u += (unsigned)pi[(long long)s * sk_stride];
                const int s_i = (int)s_u;
                if (p.scale_i32) {
                    unsigned res = (unsigned)alpha_i * (unsigned)s_i;
                    if (beta_i != 0 && Cb) res += (unsigned)beta_i * (unsigned)reinterpret_cast<const int *>(Cb)[cidx];
                    reinterpret_cast<int *>(Db)[didx] = (int)res;
                } else {
                    const float v = fused_epilogue_val<0, false>(p, Cb, bias_b, NULL, NULL, alpha_f, beta_f, readc, sc_val, sd_val, i, j, (float)s_i, amax_bits);
                    store_one_d<0>(Db, p.out_dtype, didx, v);
                }
            } else if (mode_kind == 1) {
                float sum = 0.0f;
                const float *pf = reinterpret_cast<const float *>(p.partial_d) + off;
                for (int s = 0; s < sk; ++s) sum = __fadd_rn(sum, pf[(long long)s * sk_stride]);
                float v = fused_epilogue_val<1, false>(p, Cb, bias_b, NULL, NULL, alpha_f, beta_f, readc, sc_val, sd_val, i, j, sum, amax_bits);
                store_one_d<1>(Db, p.out_dtype, didx, v);
            } else {
                float sum = 0.0f;
                const float *pf = reinterpret_cast<const float *>(p.partial_d) + off;
                for (int s = 0; s < sk; ++s) sum = __fadd_rn(sum, pf[(long long)s * sk_stride]);
                float v;
                if (eA_b && eB_b) {
                    v = fused_epilogue_val<2, false>(p, Cb, bias_b, eA_b, eB_b, alpha_f, beta_f, readc, sc_val, sd_val, i, j, sum, amax_bits);
                } else {
                    v = __fmul_rn(alpha_f, sum);
                    if (p.btype < 0) v = __fadd_rn(v, 0.0f);
                    if (readc) {
                        const float cv = p.c_dtype == 0 ? reinterpret_cast<const float *>(Cb)[cidx]
                                         : p.c_dtype == 1 ? h2f(reinterpret_cast<const unsigned short *>(Cb)[cidx])
                                                          : bf2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
                        v = __fmaf_rn(beta_f, cv, v);
                    }
                    if (p.btype >= 0 && bias_b) v = __fadd_rn(v, rd_any_bias(bias_b, p.btype, p.bias_col ? j : i));
                    if (p.act) v = apply_act(v, p.act);
                }
                store_one_d<2>(Db, p.out_dtype, didx, v);
            }
        }
    }
    if (mode_kind == 1 && p.amax_d) {
        cta_reduce_amax<8>(amax_bits, smax, p.amax_d);
    }
}
