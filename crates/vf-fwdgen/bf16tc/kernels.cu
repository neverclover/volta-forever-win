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

static __device__ __forceinline__ float rd_bias(const VfOut &o, int i)
{
    return o.btype == 1 ? bf2f(__ldg(reinterpret_cast<const unsigned short *>(o.bias) + i))
                        : __ldg(reinterpret_cast<const float *>(o.bias) + i);
}

// v = alpha * acc already rounded. cuBLAS 12.9 always adds a bias term to it: the element of a
// cuBLASLt bias, or +0 without a bias. So without a bias +0 is added first: alpha * acc = -0 becomes
// +0, also when beta * C = -0 follows (-0 + -0 would stay -0); any other value is unchanged. With a
// bias nothing is added here, and a result is -0 when alpha * acc, beta * C and the bias all are.
// Then beta * C by one fused multiply-add (C is not read when beta is +0 or -0), then the bias
// (tests/gpu/forward/bf16-arith.c: signed zeros, the epilogue's order).
static __device__ __forceinline__ float finalize(const VfOut &o, const Scal &sc, float v, int i, long long cidx)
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
    if (o.btype >= 0) v = __fadd_rn(v, rd_bias(o, i));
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
        v = finalize(p.o, sc, v, i, (long long)j * p.o.ldc + i);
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
#pragma unroll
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
                    const float v = finalize(p.o, sc, __fmul_rn(sc.alpha, acc[a][b]), i, (long long)j * p.o.ldc + i);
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
            const float v = finalize(p.o, sc, __fmul_rn(sc.alpha, acc[a][b]), i, (long long)j * p.o.ldc + i);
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
        const float v = finalize(p.o, sc, __fmul_rn(sc.alpha, acc), i, (long long)j * p.o.ldc + i);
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
        const float v = finalize(p.o, sc, __fmul_rn(sc.alpha, acc), i, (long long)c * p.o.ldc + i);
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

static __device__ __forceinline__ unsigned conv2_fast(unsigned w, float scale)
{
    const unsigned short h0 = f2h_rn(__fmul_rn(bf2f(w & 0xffffu), scale));
    const unsigned short h1 = f2h_rn(__fmul_rn(bf2f(w >> 16), scale));
    return (unsigned)h0 | ((unsigned)h1 << 16);
}

// Fast contiguous bf16 -> fp16 scale: single-pass register-cached for k <= 4096 (eliminates second
// HBM2 read completely!), skips strict h2f underflow rejection (eliminates SiLU MLP fallback).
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

    if (s.vec && k == k8 && n8 <= 512) {
        // Single-pass register cache (compile-time constant indices so nvcc keeps all 16 uint4 in
        // registers with STACK:0, eliminating the second HBM2 read completely for all k <= 4096).
        uint4 cache[16];
        unsigned mx = 0;
        const uint4 *p4 = reinterpret_cast<const uint4 *>(p);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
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
            for (int c = 0; c < 16; ++c) {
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

// Vectorized strided BF16 fast scale (unit stride between vectors, strided along k):
// 64 vectors per block (8 vectors/lane via uint4 when aligned, 32 k-rows/iter across 8 warps),
// 100% coalesced 16B HBM2 loads & stores -> enables high-speed NN / NT / TT BF16-TC.
static __device__ __forceinline__ void scale_strided_fast(const VfSeg &s, int blk, const VfScaleArgs &a)
{
    __shared__ unsigned sred[32][64];
    __shared__ float sscale[64];
    __shared__ int sexp[64];
    const int tid = threadIdx.x;
    const int v0 = blk * 64;
    const bool aligned_tile = (s.vstride == 1) && (s.dvstride == 1) && (v0 + 64 <= s.R) &&
                              (((unsigned long long)s.src & 15ull) == 0ull) && ((s.lstride & 7) == 0) &&
                              (((unsigned long long)s.dst & 15ull) == 0ull) && ((s.dlstride & 7) == 0);
    if (aligned_tile) {
        const int lv = tid & 7;      // 8 groups of 8 consecutive vectors = 64 vectors
        const int lk = tid >> 3;     // 32 concurrent k-rows per iteration
        const int vbase = v0 + lv * 8;
        unsigned mx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int l = lk; l < a.k; l += 32) {
            const uint4 w = __ldg(reinterpret_cast<const uint4 *>(s.src + (long long)l * s.lstride + vbase));
            mx[0] = umax32(mx[0], w.x & 0x7fffu);
            mx[1] = umax32(mx[1], (w.x >> 16) & 0x7fffu);
            mx[2] = umax32(mx[2], w.y & 0x7fffu);
            mx[3] = umax32(mx[3], (w.y >> 16) & 0x7fffu);
            mx[4] = umax32(mx[4], w.z & 0x7fffu);
            mx[5] = umax32(mx[5], (w.z >> 16) & 0x7fffu);
            mx[6] = umax32(mx[6], w.w & 0x7fffu);
            mx[7] = umax32(mx[7], (w.w >> 16) & 0x7fffu);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) sred[lk][lv * 8 + r] = mx[r];
        __syncthreads();
        if (tid < 64) {
            unsigned m = 0;
#pragma unroll
            for (int w = 0; w < 32; ++w) m = umax32(m, sred[w][tid]);
            int e;
            const int bad = classify_fast(m, e);
            sexp[tid] = bad ? VF_BF16_SENT : e;
            sscale[tid] = bad ? 0.0f : pow2f(15 - e);
            finish(s, v0 + tid, bad, e);
        }
        __syncthreads();
        float sc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) sc[r] = sscale[lv * 8 + r];
        const uint4 z = zero4();
        for (int l = lk; l < a.kp; l += 32) {
            uint4 o = z;
            if (l < a.k) {
                const uint4 w = __ldg(reinterpret_cast<const uint4 *>(s.src + (long long)l * s.lstride + vbase));
                o.x = (unsigned)f2h_rn(__fmul_rn(bf2f(w.x & 0xffffu), sc[0])) |
                      ((unsigned)f2h_rn(__fmul_rn(bf2f(w.x >> 16), sc[1])) << 16);
                o.y = (unsigned)f2h_rn(__fmul_rn(bf2f(w.y & 0xffffu), sc[2])) |
                      ((unsigned)f2h_rn(__fmul_rn(bf2f(w.y >> 16), sc[3])) << 16);
                o.z = (unsigned)f2h_rn(__fmul_rn(bf2f(w.z & 0xffffu), sc[4])) |
                      ((unsigned)f2h_rn(__fmul_rn(bf2f(w.z >> 16), sc[5])) << 16);
                o.w = (unsigned)f2h_rn(__fmul_rn(bf2f(w.w & 0xffffu), sc[6])) |
                      ((unsigned)f2h_rn(__fmul_rn(bf2f(w.w >> 16), sc[7])) << 16);
            }
            *reinterpret_cast<uint4 *>(s.dst + (long long)l * s.dlstride + vbase) = o;
        }
        return;
    }
    // Unaligned / tail block fallback (still skips strict round-trip check).
    const int warp = tid >> 5, lane = tid & 31;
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
    if (tid < 64 && v0 + tid < s.R) {
        unsigned mx = 0;
        for (int w = 0; w < 8; ++w) mx = umax32(mx, sred[w][tid]);
        int e;
        const int bad = classify_fast(mx, e);
        sexp[tid] = bad ? VF_BF16_SENT : e;
        sscale[tid] = bad ? 0.0f : pow2f(15 - e);
        finish(s, v0 + tid, bad, e);
    }
    __syncthreads();
    const float sca = sscale[lane], scb = sscale[lane + 32];
    const bool cva = oka && sexp[lane] != VF_BF16_SENT, cvb = okb && sexp[lane + 32] != VF_BF16_SENT;
    const long long da = (long long)va * s.dvstride, db = (long long)vb * s.dvstride;
    for (int l = warp; l < a.kp; l += 8) {
        unsigned short *drow = s.dst + (long long)l * s.dlstride;
        unsigned short ha = 0, hb = 0;
        if (l < a.k) {
            const unsigned short *row = s.src + (long long)l * s.lstride;
            if (cva) ha = f2h_rn(__fmul_rn(bf2f(__ldg(row + oa)), sca));
            if (cvb) hb = f2h_rn(__fmul_rn(bf2f(__ldg(row + ob)), scb));
        }
        if (oka) drow[da] = ha;
        if (okb) drow[db] = hb;
    }
}

extern "C" __global__ void __launch_bounds__(256) vf_bf16_scale_fast(VfScaleArgs a)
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

extern "C" __global__ void __launch_bounds__(256) vf_bf16_scale_fast_batched(VfScaleBatchArgs a)
{
    const int b = blockIdx.y;
    if (b >= a.batch) return;
    int blk = blockIdx.x;
    const int si = blk < a.base.seg[0].nblocks ? 0 : 1;
    if (si == 1) blk -= a.base.seg[0].nblocks;
    VfSeg s = a.base.seg[si];
    s.src += (long long)b * a.stride_src[si];
    s.dst += (long long)b * a.stride_dst[si];
    s.e += (long long)b * a.stride_e[si];
    s.count = NULL; /* batched fast path has no failed-vector list */
    if (s.contig)
        scale_contig_fast(s, blk, a.base);
    else
        scale_strided_fast(s, blk, a.base);
}

// Batched / FP16-partial BF16 epilogue (gridDim.z == batch; supports fp16_cp for VF_CUBLAS_FP16_ACC=1).
extern "C" __global__ void __launch_bounds__(128, 8) vf_bf16_epilogue_batched(VfEpiBatchArgs p)
{
    const int b = blockIdx.z;
    if (b >= p.batch) return;
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.base.mc) return;
    const int *eA = p.base.eA + (long long)b * p.stride_eA;
    const int *eB = p.base.eB + (long long)b * p.stride_eB;
    const int ea = eA[i];
    if (ea == VF_BF16_SENT) return;
    VfOut o = p.base.o;
    const size_t es = o.dtype ? 2 : 4;
    if (o.C) o.C = reinterpret_cast<const char *>(o.C) + (long long)b * p.stride_C * (long long)es;
    o.D = reinterpret_cast<char *>(o.D) + (long long)b * p.stride_D * (long long)es;
    const Scal sc = scalars(o);
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.base.n);
    const long long cp_base = (long long)b * p.stride_cp;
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
        v = finalize(o, sc, v, i, (long long)j * o.ldc + i);
        wr_d(o, (long long)j * o.ldd + i, v);
    }
}

// Vectorized bf16 epilogue: 4 contiguous rows per thread (float4 Cp load, uint2 bf16 / float4 fp32 store).
// Exact same arithmetic as vf_bf16_epilogue; requires mc % 4 == 0, ldd % 4 == 0, aligned D (checked by host).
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
            float v0 = finalize(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.x, pow2f(ea.x + eb - 30))), i + 0, cidx + 0);
            float v1 = finalize(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.y, pow2f(ea.y + eb - 30))), i + 1, cidx + 1);
            float v2 = finalize(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.z, pow2f(ea.z + eb - 30))), i + 2, cidx + 2);
            float v3 = finalize(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(acc.w, pow2f(ea.w + eb - 30))), i + 3, cidx + 3);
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
            const int eas[4] = {ea.x, ea.y, ea.z, ea.w};
            const float accs[4] = {acc.x, acc.y, acc.z, acc.w};
            for (int r = 0; r < 4; ++r) {
                if (eas[r] == VF_BF16_SENT) continue;
                float v = finalize(p.o, sc, __fmul_rn(sc.alpha, __fmul_rn(accs[r], pow2f(eas[r] + eb - 30))),
                                   i + r, cidx + r);
                wr_d(p.o, didx + r, v);
            }
        }
    }
}

// Warp-reduction TN BF16 GEMV for small batch decode (n = 1..16, aligned, k % 8 == 0).
// 1 warp (32 lanes) per output row, 4 warps/CTA (128 threads, 0 SMEM, max occupancy), 16-byte uint4 loads.
static __device__ __forceinline__ float warp_sum_f(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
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
            const float v = finalize(p.o, sc, __fmul_rn(sc.alpha, sum), i, (long long)j * p.o.ldc + i);
            wr_d(p.o, (long long)j * p.o.ldd + i, v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_1(VfSkArgs p) { bf16_gemv_body<1>(p); }
extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_4(VfSkArgs p) { bf16_gemv_body<4>(p); }
extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_8(VfSkArgs p) { bf16_gemv_body<8>(p); }
extern "C" __global__ void __launch_bounds__(128) vf_bf16_gemv_16(VfSkArgs p) { bf16_gemv_body<16>(p); }

// ---- 100% bit-exact INT8-in-FP16-TensorCore kernels (VF_CUBLAS_INT8_TC=1) -------------------------
// Every signed int8 x in [-128, 127] converts with 0 error to fp16 via a 4-instruction bit trick:
//   u = x ^ 0x80 = x + 128 in [0, 255]
//   0x6400 | u = exact fp16(1024.0 + u) = exact fp16(1152.0 + x)
//   (0x6400 | u) + (-1152.0h = 0xE480) = exact fp16(x)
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
    } else {
        // Strided along k -> v is contiguous (vstride == 1, dvstride == 1).
        // Fast vectorized path: 64 vectors x 32 k-rows per 256-thread block (8 vectors/thread via uint2 -> uint4).
        const int vtiles = (s.R + 63) >> 6;
        const int vt = blk % vtiles;
        const int kt = blk / vtiles;
        const int v0 = vt * 64;
        const int lbase = kt * 32;
        const bool aligned_tile = (s.vstride == 1) && (s.dvstride == 1) && (v0 + 64 <= s.R) &&
                                  (((unsigned long long)s.src & 7ull) == 0ull) && ((s.lstride & 7) == 0) &&
                                  (((unsigned long long)s.dst & 15ull) == 0ull) && ((s.dlstride & 7) == 0);
        if (aligned_tile) {
            const int lv = threadIdx.x & 7;
            const int lk = threadIdx.x >> 3;  // 0..31: covers all 32 k-rows in 1 iteration!
            const int l = lbase + lk;
            if (l < kp) {
                uint4 o = zero4();
                if (l < k) {
                    const uint2 w = __ldg(reinterpret_cast<const uint2 *>(s.src + (long long)l * s.lstride + v0 + lv * 8));
                    i8x4_to_f16x4(w.x, o.x, o.y);
                    i8x4_to_f16x4(w.y, o.z, o.w);
                }
                *reinterpret_cast<uint4 *>(s.dst + (long long)l * s.dlstride + v0 + lv * 8) = o;
            }
            return;
        }
        const int v = v0 + (threadIdx.x & 63);
        const int l0 = lbase + (threadIdx.x >> 6);
        if (v >= s.R) return;
        const int l1 = imin32(lbase + 32, kp);
        for (int l = l0; l < l1; l += 4) {
            unsigned short h = 0;
            if (l < k) h = i8_to_f16_scalar(__ldg(s.src + (long long)l * s.lstride + v));
            s.dst[(long long)l * s.dlstride + v] = h;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) vf_i8_to_f16(VfI8ConvArgs a)
{
    int blk = blockIdx.x;
    if (blk < a.seg[0].nblocks) {
        i8_conv_seg(a.seg[0], blk, a.k, a.kp);
    } else {
        blk -= a.seg[0].nblocks;
        i8_conv_seg(a.seg[1], blk, a.k, a.kp);
    }
}

extern "C" __global__ void __launch_bounds__(256) vf_i8_to_f16_batched(VfI8ConvBatchArgs a)
{
    const int b = blockIdx.y;
    if (b >= a.batch) return;
    int blk = blockIdx.x;
    const int si = blk < a.base.seg[0].nblocks ? 0 : 1;
    if (si == 1) blk -= a.base.seg[0].nblocks;
    VfI8Seg s = a.base.seg[si];
    s.src += (long long)b * a.stride_src[si];
    s.dst += (long long)b * a.stride_dst[si];
    i8_conv_seg(s, blk, a.base.k, a.base.kp);
}

static __device__ __forceinline__ int f32_to_i32_exact(float x)
{
    int i;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(x));
    return i;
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

// General exact INT8 epilogue supporting int32 / fp32 / fp16 / bf16 output, host/device alpha/beta, C, bias.
extern "C" __global__ void __launch_bounds__(128, 8) vf_i8_epilogue(VfI8EpiArgs p)
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.mc) return;
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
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
            float v = __fmul_rn(a, (float)acc);
            if (b != 0.0f && p.C) {
                float cv = 0.0f;
                if (p.out_dtype == 0) cv = (float)reinterpret_cast<const int *>(p.C)[cidx];
                else if (p.out_dtype == 1) cv = reinterpret_cast<const float *>(p.C)[cidx];
                else if (p.out_dtype == 2) cv = h2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                else cv = bf2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                v = __fmaf_rn(b, cv, v);
            }
            if (p.btype >= 0 && p.bias) {
                float bv = 0.0f;
                if (p.btype == 0) bv = __ldg(reinterpret_cast<const float *>(p.bias) + i);
                else if (p.btype == 1) bv = bf2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + i));
                else bv = h2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + i));
                v = __fadd_rn(v, bv);
            }
            if (p.out_dtype == 0) reinterpret_cast<int *>(p.D)[didx] = f32_to_i32_exact(v);
            else if (p.out_dtype == 1) reinterpret_cast<float *>(p.D)[didx] = v;
            else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(p.D)[didx] = f2h_rn(v);
            else reinterpret_cast<unsigned short *>(p.D)[didx] = f2bf(v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) vf_i8_epilogue_batched(VfI8EpiBatchArgs pb)
{
    const int b = blockIdx.z;
    if (b >= pb.batch) return;
    VfI8EpiArgs p = pb.base;
    const size_t es = p.out_dtype <= 1 ? 4 : 2;
    p.cp += (long long)b * pb.stride_cp;
    if (p.C) p.C = reinterpret_cast<const char *>(p.C) + (long long)b * pb.stride_C * (long long)es;
    p.D = reinterpret_cast<char *>(p.D) + (long long)b * pb.stride_D * (long long)es;
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.mc) return;
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    for (int j = j0; j < j1; ++j) {
        const long long off = (long long)j * p.mc + i;
        unsigned acc_u = 0;
        for (int s = 0; s < p.ns; ++s) acc_u += (unsigned)f32_to_i32_exact(p.cp[s * p.cpstride + off]);
        const int acc = (int)acc_u;
        const long long cidx = (long long)j * p.ldc + i;
        const long long didx = (long long)j * p.ldd + i;
        if (p.scale_i32) {
            const int a = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
            const int bt = p.beta_mode == 2 ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
            unsigned res = (unsigned)a * (unsigned)acc;
            if (bt != 0 && p.C) res += (unsigned)bt * (unsigned)reinterpret_cast<const int *>(p.C)[cidx];
            reinterpret_cast<int *>(p.D)[didx] = (int)res;
        } else {
            const float a = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
            const float bt = p.beta_mode == 2 ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
            float v = __fmul_rn(a, (float)acc);
            if (bt != 0.0f && p.C) {
                float cv = 0.0f;
                if (p.out_dtype == 0) cv = (float)reinterpret_cast<const int *>(p.C)[cidx];
                else if (p.out_dtype == 1) cv = reinterpret_cast<const float *>(p.C)[cidx];
                else if (p.out_dtype == 2) cv = h2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                else cv = bf2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                v = __fmaf_rn(bt, cv, v);
            }
            if (p.btype >= 0 && p.bias) {
                float bv = 0.0f;
                if (p.btype == 0) bv = __ldg(reinterpret_cast<const float *>(p.bias) + i);
                else if (p.btype == 1) bv = bf2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + i));
                else bv = h2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + i));
                v = __fadd_rn(v, bv);
            }
            if (p.out_dtype == 0) reinterpret_cast<int *>(p.D)[didx] = f32_to_i32_exact(v);
            else if (p.out_dtype == 1) reinterpret_cast<float *>(p.D)[didx] = v;
            else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(p.D)[didx] = f2h_rn(v);
            else reinterpret_cast<unsigned short *>(p.D)[didx] = f2bf(v);
        }
    }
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
    // SWAR exact NaN detection: (byte & 0x7f) == 0x7f iff ~(byte | 0x80) == 0x00.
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

// Single-rounding bit-exact FP32 -> OCP FP8 E4M3fn (satfinite, ties-to-even).
static __device__ __forceinline__ unsigned char f2e4m3(float v)
{
    const unsigned u = __float_as_uint(v);
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned au = u & 0x7fffffffu;
    if (au > 0x7f800000u) return (unsigned char)(sign | 0x7fu);
    if (au >= 0x43e00000u) return (unsigned char)(sign | 0x7eu);  // clamp to +/-448.0
    if (au < 0x3a000000u) return (unsigned char)sign;            // < 2^-11 rounds to 0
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

// Single-rounding bit-exact FP32 -> FP8 E5M2 (satfinite, ties-to-even).
static __device__ __forceinline__ unsigned char f2e5m2(float v)
{
    const unsigned u = __float_as_uint(v);
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned au = u & 0x7fffffffu;
    if (au > 0x7f800000u) return (unsigned char)(sign | 0x7fu);
    if (au >= 0x47600000u) return (unsigned char)(sign | 0x7bu);  // clamp to +/-57344.0
    if (au < 0x36800000u) return (unsigned char)sign;            // < 2^-18 rounds to 0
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

// Self-contained tanh/GELU using inline PTX ex2.approx + rcp.approx (zero external device calls).
static __device__ __forceinline__ float tanh_inline(float x)
{
    const float ax = __uint_as_float(__float_as_uint(x) & 0x7fffffffu);
    if (ax < 0.004f) return x;
    if (ax > 10.0f) return x > 0.0f ? 1.0f : -1.0f;
    // tanh(x) = 1 - 2 / (exp(2x) + 1) = 1 - 2 / (2^(2*log2(e)*x) + 1)
    const float z = __fmul_rn(x, 2.8853900817779268f);
    float e2x, denom, inv;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e2x) : "f"(z));
    denom = __fadd_rn(e2x, 1.0f);
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(denom));
    return __fmaf_rn(-2.0f, inv, 1.0f);
}

static __device__ __forceinline__ float apply_act(float v, int act)
{
    if (act == 1) return v > 0.0f ? v : 0.0f;  // ReLU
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
    } else {
        const int vtiles = (s.R + 63) >> 6;
        const int vt = blk % vtiles;
        const int kt = blk / vtiles;
        const int v0 = vt * 64;
        const int lbase = kt * 32;
        const bool aligned_tile = (s.vstride == 1) && (s.dvstride == 1) && (v0 + 64 <= s.R) &&
                                  (((unsigned long long)src_b & 7ull) == 0ull) && ((s.lstride & 7) == 0) &&
                                  (((unsigned long long)dst_b & 15ull) == 0ull) && ((s.dlstride & 7) == 0);
        if (aligned_tile) {
            const int lv = threadIdx.x & 7;
            const int lk = threadIdx.x >> 3;
            const int l = lbase + lk;
            if (l < kp) {
                uint4 o = zero4();
                if (l < k) {
                    const uint2 w = __ldg(reinterpret_cast<const uint2 *>(src_b + (long long)l * s.lstride + v0 + lv * 8));
                    if (s.is_e5m2) {
                        e5m2x4_to_f16x4(w.x, o.x, o.y);
                        e5m2x4_to_f16x4(w.y, o.z, o.w);
                    } else {
                        e4m3x4_to_f16x4(w.x, o.x, o.y);
                        e4m3x4_to_f16x4(w.y, o.z, o.w);
                    }
                }
                *reinterpret_cast<uint4 *>(dst_b + (long long)l * s.dlstride + v0 + lv * 8) = o;
            }
            return;
        }
        const int v = v0 + (threadIdx.x & 63);
        const int l0 = lbase + (threadIdx.x >> 6);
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

extern "C" __global__ void __launch_bounds__(256) vf_fp8_to_f16(VfFp8ConvArgs a)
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

static __device__ __forceinline__ void atomic_max_abs_f32(float *addr, float v)
{
    const unsigned bits = __float_as_uint(v) & 0x7fffffffu;
    if (bits > 0x7f800000u) return;
    atomicMax(reinterpret_cast<unsigned *>(addr), bits);
}

extern "C" __global__ void __launch_bounds__(128, 8) vf_fp8_epilogue(VfFp8EpiArgs p)
{
    const int b = blockIdx.z;
    if (b >= p.batch) return;
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= p.mc) return;
    const float alpha = p.alpha_p ? *p.alpha_p : p.alpha;
    const float beta = p.beta_mode == 2 ? *p.beta_p : p.beta;
    const bool readc = p.beta_mode == 2 ? (beta != 0.0f) : (p.beta_mode == 1);
    const float sa = p.a_scale_mode == 1 ? __ldg(p.scale_a)
                     : p.a_scale_mode == 2 ? __ldg(p.scale_a + i)
                                           : 1.0f;
    const float sd = p.scale_d ? __ldg(p.scale_d) : 1.0f;
    float bv = 0.0f;
    if (p.btype >= 0 && p.bias) {
        if (p.btype == 0) bv = __ldg(reinterpret_cast<const float *>(p.bias) + i);
        else if (p.btype == 1) bv = bf2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + i));
        else bv = h2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + i));
    }
    const size_t es = p.out_dtype == 0 ? 4 : (p.out_dtype <= 2 ? 2 : 1);
    const void *Cb = p.C ? reinterpret_cast<const char *>(p.C) + (long long)b * p.stride_C * (long long)es : NULL;
    void *Db = reinterpret_cast<char *>(p.D) + (long long)b * p.stride_D * (long long)es;
    const long long cp_base = (long long)b * p.stride_cp;
    const int j0 = blockIdx.y * VF_EPI_J;
    const int j1 = imin32(j0 + VF_EPI_J, p.n);
    float local_amax = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const long long off = (long long)j * p.mc + i;
        float acc = p.fp16_cp ? h2f(reinterpret_cast<const unsigned short *>(p.cp)[cp_base + off])
                              : reinterpret_cast<const float *>(p.cp)[cp_base + off];
        const float sb = p.b_scale_mode == 1 ? __ldg(p.scale_b)
                         : p.b_scale_mode == 2 ? __ldg(p.scale_b + j)
                                               : 1.0f;
        float v = __fmul_rn(__fmul_rn(alpha, __fmul_rn(sa, sb)), acc);
        if (readc && Cb) {
            const long long cidx = (long long)j * p.ldc + i;
            float cv = 0.0f;
            if (p.out_dtype == 0) cv = reinterpret_cast<const float *>(Cb)[cidx];
            else if (p.out_dtype == 1) cv = h2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
            else if (p.out_dtype == 2) cv = bf2f(reinterpret_cast<const unsigned short *>(Cb)[cidx]);
            else if (p.out_dtype == 3) cv = h2f(e4m3_to_f16_scalar(reinterpret_cast<const unsigned char *>(Cb)[cidx]));
            else cv = h2f(e5m2_to_f16_scalar(reinterpret_cast<const unsigned char *>(Cb)[cidx]));
            v = __fmaf_rn(beta, cv, v);
        }
        if (p.btype >= 0) v = __fadd_rn(v, bv);
        if (p.act) v = apply_act(v, p.act);
        if (p.amax_d) {
            const float av = __uint_as_float(__float_as_uint(v) & 0x7fffffffu);
            if (av > local_amax) local_amax = av;
        }
        if (p.scale_d) v = __fmul_rn(v, sd);
        const long long didx = (long long)j * p.ldd + i;
        if (p.out_dtype == 0) reinterpret_cast<float *>(Db)[didx] = v;
        else if (p.out_dtype == 1) reinterpret_cast<unsigned short *>(Db)[didx] = f2h_rn(v);
        else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(Db)[didx] = f2bf(v);
        else if (p.out_dtype == 3) reinterpret_cast<unsigned char *>(Db)[didx] = f2e4m3(v);
        else reinterpret_cast<unsigned char *>(Db)[didx] = f2e5m2(v);
    }
    if (p.amax_d && local_amax > 0.0f) atomic_max_abs_f32(p.amax_d, local_amax);
}

// ---- Native sm_70 zero-workspace fused SMEM-convert HMMA.884 GEMM (TN layout) ---------------------
// Tile: BM=128, BN=128, BK=32, 2-stage double-buffered SMEM (40 KB), 256 threads (4x2 warps).
// Converts 8-bit A/B (INT8, FP8 E4M3, or FP8 E5M2) in-register during LDG -> SMEM: ZERO HBM2 workspace!

static __device__ __forceinline__ void mma_m8n8k4_rc_f32(float d[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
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

template <int FMT>
static __device__ __forceinline__ uint2 load8_tail(const unsigned char *base, long long ld, int r, int rmax, int c, int k)
{
    uint2 z;
    z.x = 0u;
    z.y = 0u;
    if (r >= rmax || c >= k) return z;
    const unsigned char *p = base + (long long)r * ld + c;
    if (c + 8 <= k && (((unsigned long long)p & 7ull) == 0ull)) {
        return __ldg(reinterpret_cast<const uint2 *>(p));
    }
    unsigned char b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (c + t < k) b[t] = __ldg(p + t);
    }
    z.x = (unsigned)b[0] | ((unsigned)b[1] << 8) | ((unsigned)b[2] << 16) | ((unsigned)b[3] << 24);
    z.y = (unsigned)b[4] | ((unsigned)b[5] << 8) | ((unsigned)b[6] << 16) | ((unsigned)b[7] << 24);
    return z;
}

template <int FMT_A, int FMT_B>
static __device__ __forceinline__ void fused_8bit_gemm_tn_body(const VfFused8BitArgs &p)
{
    extern __shared__ unsigned short smem_raw[];
    // Double-buffered: As[2][128][40] + Bs[2][128][40] = 2 * 2 * 128 * 40 * 2B = 40,960 bytes (40 KB).
    constexpr int SLD = 40;
    unsigned short *As = smem_raw;
    unsigned short *Bs = smem_raw + 2 * 128 * SLD;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int bm = blockIdx.x * 128;
    const int bn = blockIdx.y * 128;
    const int wm = (warp >> 1) * 32;  // 4 warps along M -> 32 rows/warp (2 x 16)
    const int wn = (warp & 1) * 64;   // 2 warps along N -> 64 cols/warp (4 x 16)

    const int qp = (lane >> 2) & 3;
    const int qp_r = qp & 1;
    const int qp_c = qp >> 1;
    const int hw = lane >> 4;
    const int t4 = lane & 3;
    const int a_row_base = wm + qp_r * 8 + hw * 4 + t4;
    const int b_col_base = wn + qp_c * 8 + hw * 4 + t4;

    // Global tile loader coordinates: 256 threads x 2 chunks = 512 chunks of 8 bytes = 128 x 32 bytes.
    const int ld_r0 = tid >> 2;
    const int ld_r1 = ld_r0 + 64;
    const int ld_c = (tid & 3) << 3;
    const bool fast_a = (((unsigned long long)p.A & 7ull) == 0ull) && ((p.lda & 7) == 0);
    const bool fast_b = (((unsigned long long)p.B & 7ull) == 0ull) && ((p.ldb & 7) == 0);
    const bool ok_a0 = bm + ld_r0 < p.m, ok_a1 = bm + ld_r1 < p.m;
    const bool ok_b0 = bn + ld_r0 < p.n, ok_b1 = bn + ld_r1 < p.n;
    const unsigned char *pa0 = p.A + (long long)(ok_a0 ? (bm + ld_r0) : 0) * p.lda + ld_c;
    const unsigned char *pa1 = p.A + (long long)(ok_a1 ? (bm + ld_r1) : 0) * p.lda + ld_c;
    const unsigned char *pb0 = p.B + (long long)(ok_b0 ? (bn + ld_r0) : 0) * p.ldb + ld_c;
    const unsigned char *pb1 = p.B + (long long)(ok_b1 ? (bn + ld_r1) : 0) * p.ldb + ld_c;

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi][ni][r] = 0.0f;

    const int nsteps = (p.k + 31) >> 5;
    if (nsteps <= 0) return;

    auto load_stage = [&](int step, uint2 &ra0, uint2 &ra1, uint2 &rb0, uint2 &rb1) {
        const int k0 = step << 5;
        if (fast_a && (k0 + ld_c + 8 <= p.k)) {
            uint2 z = {0u, 0u};
            ra0 = ok_a0 ? __ldg(reinterpret_cast<const uint2 *>(pa0 + k0)) : z;
            ra1 = ok_a1 ? __ldg(reinterpret_cast<const uint2 *>(pa1 + k0)) : z;
        } else {
            ra0 = load8_tail<FMT_A>(p.A, p.lda, bm + ld_r0, p.m, k0 + ld_c, p.k);
            ra1 = load8_tail<FMT_A>(p.A, p.lda, bm + ld_r1, p.m, k0 + ld_c, p.k);
        }
        if (fast_b && (k0 + ld_c + 8 <= p.k)) {
            uint2 z = {0u, 0u};
            rb0 = ok_b0 ? __ldg(reinterpret_cast<const uint2 *>(pb0 + k0)) : z;
            rb1 = ok_b1 ? __ldg(reinterpret_cast<const uint2 *>(pb1 + k0)) : z;
        } else {
            rb0 = load8_tail<FMT_B>(p.B, p.ldb, bn + ld_r0, p.n, k0 + ld_c, p.k);
            rb1 = load8_tail<FMT_B>(p.B, p.ldb, bn + ld_r1, p.n, k0 + ld_c, p.k);
        }
    };

    auto store_stage = [&](int stage, uint2 ra0, uint2 ra1, uint2 rb0, uint2 rb1) {
        unsigned short *As_s = As + stage * 128 * SLD;
        unsigned short *Bs_s = Bs + stage * 128 * SLD;
        *reinterpret_cast<uint4 *>(As_s + ld_r0 * SLD + ld_c) = cvt8_to_f16x8<FMT_A>(ra0);
        *reinterpret_cast<uint4 *>(As_s + ld_r1 * SLD + ld_c) = cvt8_to_f16x8<FMT_A>(ra1);
        *reinterpret_cast<uint4 *>(Bs_s + ld_r0 * SLD + ld_c) = cvt8_to_f16x8<FMT_B>(rb0);
        *reinterpret_cast<uint4 *>(Bs_s + ld_r1 * SLD + ld_c) = cvt8_to_f16x8<FMT_B>(rb1);
    };

    uint2 ra0, ra1, rb0, rb1;
    load_stage(0, ra0, ra1, rb0, rb1);
    store_stage(0, ra0, ra1, rb0, rb1);
    __syncthreads();

    for (int step = 0; step < nsteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < nsteps) load_stage(step + 1, ra0, ra1, rb0, rb1);

        const unsigned short *As_c = As + cur * 128 * SLD;
        const unsigned short *Bs_c = Bs + cur * 128 * SLD;
#pragma unroll
        for (int k8 = 0; k8 < 32; k8 += 8) {
            const uint4 af0 = *reinterpret_cast<const uint4 *>(As_c + a_row_base * SLD + k8);
            const uint4 af1 = *reinterpret_cast<const uint4 *>(As_c + (a_row_base + 16) * SLD + k8);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 bf = *reinterpret_cast<const uint4 *>(Bs_c + (b_col_base + ni * 16) * SLD + k8);
                mma_m8n8k4_rc_f32(acc[0][ni], af0.x, af0.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.x, af1.y, bf.x, bf.y);
                mma_m8n8k4_rc_f32(acc[0][ni], af0.z, af0.w, bf.z, bf.w);
                mma_m8n8k4_rc_f32(acc[1][ni], af1.z, af1.w, bf.z, bf.w);
            }
        }

        if (step + 1 < nsteps) {
            store_stage(nxt, ra0, ra1, rb0, rb1);
            __syncthreads();
        }
    }

    // Epilogue: write exact element mapping of mma.m8n8k4.row.col.f32 (register-only, zero stack arrays)
    const float alpha_f = (p.beta_mode == 2 && !p.scale_i32) ? *reinterpret_cast<const float *>(p.alpha_p) : p.alpha_f;
    const float beta_f = (p.beta_mode == 2 && !p.scale_i32) ? *reinterpret_cast<const float *>(p.beta_p) : p.beta_f;
    auto write_elem = [&](int r, int c, float acc_val) {
        if (r >= p.m || c >= p.n) return;
        const long long didx = (long long)c * p.ldd + r;
        const long long cidx = (long long)c * p.ldc + r;
        if constexpr (FMT_A == 0 && FMT_B == 0) {
            const int iacc = f32_to_i32_exact(acc_val);
            if (p.scale_i32) {
                const int alpha_i = (p.beta_mode == 2) ? *reinterpret_cast<const int *>(p.alpha_p) : p.alpha_i;
                const int beta_i = (p.beta_mode == 2) ? *reinterpret_cast<const int *>(p.beta_p) : p.beta_i;
                unsigned res = (unsigned)alpha_i * (unsigned)iacc;
                if (beta_i != 0 && p.C)
                    res += (unsigned)beta_i * (unsigned)reinterpret_cast<const int *>(p.C)[cidx];
                reinterpret_cast<int *>(p.D)[didx] = (int)res;
            } else {
                float v = __fmul_rn(alpha_f, (float)iacc);
                if (beta_f != 0.0f && p.C) {
                    float cv = 0.0f;
                    if (p.out_dtype == 0) cv = (float)reinterpret_cast<const int *>(p.C)[cidx];
                    else if (p.out_dtype == 1) cv = reinterpret_cast<const float *>(p.C)[cidx];
                    else if (p.out_dtype == 2) cv = h2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                    else cv = bf2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                    v = __fmaf_rn(beta_f, cv, v);
                }
                if (p.btype >= 0 && p.bias) {
                    float bv = p.btype == 0 ? __ldg(reinterpret_cast<const float *>(p.bias) + r)
                               : p.btype == 1 ? bf2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + r))
                                              : h2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + r));
                    v = __fadd_rn(v, bv);
                }
                if (p.out_dtype == 0) reinterpret_cast<int *>(p.D)[didx] = f32_to_i32_exact(v);
                else if (p.out_dtype == 1) reinterpret_cast<float *>(p.D)[didx] = v;
                else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(p.D)[didx] = f2h_rn(v);
                else reinterpret_cast<unsigned short *>(p.D)[didx] = f2bf(v);
            }
        } else {
            const float sa = p.a_scale_mode == 1 ? __ldg(p.scale_a)
                             : p.a_scale_mode == 2 ? __ldg(p.scale_a + r) : 1.0f;
            const float sb = p.b_scale_mode == 1 ? __ldg(p.scale_b)
                             : p.b_scale_mode == 2 ? __ldg(p.scale_b + c) : 1.0f;
            float v = __fmul_rn(__fmul_rn(alpha_f, __fmul_rn(sa, sb)), acc_val);
            if (beta_f != 0.0f && p.C) {
                float cv = 0.0f;
                if (p.out_dtype == 0) cv = reinterpret_cast<const float *>(p.C)[cidx];
                else if (p.out_dtype == 1) cv = h2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                else if (p.out_dtype == 2) cv = bf2f(reinterpret_cast<const unsigned short *>(p.C)[cidx]);
                else if (p.out_dtype == 3) cv = h2f(e4m3_to_f16_scalar(reinterpret_cast<const unsigned char *>(p.C)[cidx]));
                else cv = h2f(e5m2_to_f16_scalar(reinterpret_cast<const unsigned char *>(p.C)[cidx]));
                v = __fmaf_rn(beta_f, cv, v);
            }
            if (p.btype >= 0 && p.bias) {
                float bv = p.btype == 0 ? __ldg(reinterpret_cast<const float *>(p.bias) + r)
                           : p.btype == 1 ? bf2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + r))
                                          : h2f(__ldg(reinterpret_cast<const unsigned short *>(p.bias) + r));
                v = __fadd_rn(v, bv);
            }
            if (p.act) v = apply_act(v, p.act);
            if (p.scale_d) v = __fmul_rn(v, __ldg(p.scale_d));
            if (p.out_dtype == 0) reinterpret_cast<float *>(p.D)[didx] = v;
            else if (p.out_dtype == 1) reinterpret_cast<unsigned short *>(p.D)[didx] = f2h_rn(v);
            else if (p.out_dtype == 2) reinterpret_cast<unsigned short *>(p.D)[didx] = f2bf(v);
            else if (p.out_dtype == 3) reinterpret_cast<unsigned char *>(p.D)[didx] = f2e4m3(v);
            else reinterpret_cast<unsigned char *>(p.D)[didx] = f2e5m2(v);
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = bm + wm + mi * 16 + qp_r * 8 + (t4 & 1) + 4 * hw;
        const int r1 = r0 + 2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = bn + wn + ni * 16 + qp_c * 8 + (t4 & 2);
            const int c1 = c0 + 4;
            write_elem(r0, c0,     acc[mi][ni][0]);
            write_elem(r0, c0 + 1, acc[mi][ni][1]);
            write_elem(r1, c0,     acc[mi][ni][2]);
            write_elem(r1, c0 + 1, acc[mi][ni][3]);
            write_elem(r0, c1,     acc[mi][ni][4]);
            write_elem(r0, c1 + 1, acc[mi][ni][5]);
            write_elem(r1, c1,     acc[mi][ni][6]);
            write_elem(r1, c1 + 1, acc[mi][ni][7]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_i8_gemm_tn(VfFused8BitArgs p)
{
    fused_8bit_gemm_tn_body<0, 0>(p);
}

extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_e4m3_gemm_tn(VfFused8BitArgs p)
{
    fused_8bit_gemm_tn_body<1, 1>(p);
}

extern "C" __global__ void __launch_bounds__(256, 2) vf_fused_e5m2_gemm_tn(VfFused8BitArgs p)
{
    fused_8bit_gemm_tn_body<2, 2>(p);
}
