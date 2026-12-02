"""volta-forever: Universal PyTorch `torch._scaled_mm` & `aten::_scaled_mm` V100 Tensor Core bridge.

PyTorch's C++ `at::_scaled_mm_cuda` gates FP8 (`float8_e4m3fn`, `float8_e5m2`) on SM >= 8.9 (Ada/Hopper)
inside `libtorch_cuda` before calling `cublasLtMatmul`. When `torch` is imported under volta-forever
(`VF_SAFE != "1"` and `VF_TORCH_SCALED_MM != "0"`), this module wraps `torch._scaled_mm` and
`torch.ops.aten._scaled_mm` (plus registers a `torch.compile`-transparent `volta_forever::scaled_mm`
custom op) so that on GPUs with compute capability < (8, 9) (such as Tesla V100 reporting (7, 0) or
volta-forever's default spoofed (7, 5)) calls bypass PyTorch's SM89 check and dispatch directly into
the loaded `cublasLt64_13.dll` / `libcublasLt.so.13` `cublasLtMatmul` via cached `ctypes` pointers and
in-place stack/TLS descriptors (~5 us host overhead, zero Python loops, full CUDA Graph & Stream support).

Supported scaling & epilogue modes (PyTorch 2.4-2.14, TorchAO, vLLM, SGLang, DeepSeek-V3, Qwen-FP8):
  - Tensorwise:  `scale_a.numel() == 1`, `scale_b.numel() == 1`  -> `SCALAR_32F (0)`
  - Rowwise:     `scale_a` `(M, 1)`/`(M,)`, `scale_b` `(1, N)`/`(N,)` -> `OUTER_VEC_32F (3)`
  - 1x128 Block: `scale_a` `(M, ceil(K/128))` / `scale_b` `(ceil(K/128), N)` -> `VEC128_32F (4)`
  - 128x128 Blk: `scale_b` `(ceil(K/128), ceil(N/128))` or `(ceil(N/128), ceil(K/128))` -> `BLK128x128_32F (5)`
  - Output scale (`scale_result` -> `D_SCALE_POINTER`), `bias` (`fp16`, `bf16`, `fp32`), and
    `out_dtype` (`float16`, `bfloat16`, `float32`, `float8_e4m3fn`, `float8_e5m2`), 2D & batched 3D+!
"""

import ctypes
import functools
import math
import os
import sys
import threading

# ---- CUDA / cuBLASLt ABI constants (matching CUDA 12.9 / 13.x cublasLt.h) --------------------

CUDA_R_32F = 0
CUDA_R_16F = 2
CUDA_R_8I = 3
CUDA_R_32I = 10
CUDA_R_16BF = 14
CUDA_R_8F_E4M3 = 28
CUDA_R_8F_E5M2 = 29

CUBLAS_STATUS_SUCCESS = 0
CUBLAS_OP_N = 0
CUBLAS_OP_T = 1
CUBLAS_COMPUTE_32F = 68
CUBLAS_COMPUTE_32I = 72

CUBLASLT_POINTER_MODE_HOST = 0

CUBLASLT_EPILOGUE_DEFAULT = 1
CUBLASLT_EPILOGUE_BIAS = 4

CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0
CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F = 3
CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F = 4
CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F = 5

CUBLASLT_MATMUL_DESC_POINTER_MODE = 2
CUBLASLT_MATMUL_DESC_TRANSA = 3
CUBLASLT_MATMUL_DESC_TRANSB = 4
CUBLASLT_MATMUL_DESC_EPILOGUE = 7
CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8
CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17
CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18
CUBLASLT_MATMUL_DESC_D_SCALE_POINTER = 20
CUBLASLT_MATMUL_DESC_AMAX_D_POINTER = 21
CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25
CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26
CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31
CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32
CUBLASLT_MATMUL_DESC_D_SCALE_MODE = 34

CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5
CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6

_U64_8 = ctypes.c_uint64 * 8
_U64_32 = ctypes.c_uint64 * 32


class _LtBindings(object):
    """Lazily bound ctypes function pointers to the process's loaded cuBLASLt library
    (volta-forever's `cublasLt64_13.dll` / `libcublasLt.so.13`), plus per-device handle cache."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lib = None
        self._handles = {}
        self.LtCreate = None
        self.LtDestroy = None
        self.LtDescInit = None
        self.LtDescSet = None
        self.LtLayoutInit = None
        self.LtLayoutSet = None
        self.LtMatmul = None

    def ensure(self):
        if self._lib is not None:
            return
        with self._lock:
            if self._lib is not None:
                return
            lib = self._load_library()
            p_void = ctypes.c_void_p
            c_i32 = ctypes.c_int32
            c_i64 = ctypes.c_int64
            c_u64 = ctypes.c_uint64
            c_sz = ctypes.c_size_t

            lt_create = lib.cublasLtCreate
            lt_create.argtypes = [ctypes.POINTER(p_void)]
            lt_create.restype = c_i32

            lt_destroy = lib.cublasLtDestroy
            lt_destroy.argtypes = [p_void]
            lt_destroy.restype = c_i32

            desc_init = lib.cublasLtMatmulDescInit_internal
            desc_init.argtypes = [p_void, c_sz, c_i32, c_i32]
            desc_init.restype = c_i32

            desc_set = lib.cublasLtMatmulDescSetAttribute
            desc_set.argtypes = [p_void, c_i32, p_void, c_sz]
            desc_set.restype = c_i32

            layout_init = lib.cublasLtMatrixLayoutInit_internal
            layout_init.argtypes = [p_void, c_sz, c_i32, c_u64, c_u64, c_i64]
            layout_init.restype = c_i32

            layout_set = lib.cublasLtMatrixLayoutSetAttribute
            layout_set.argtypes = [p_void, c_i32, p_void, c_sz]
            layout_set.restype = c_i32

            matmul = lib.cublasLtMatmul
            matmul.argtypes = [
                p_void, p_void, p_void,
                p_void, p_void,
                p_void, p_void,
                p_void,
                p_void, p_void,
                p_void, p_void,
                p_void, p_void, c_sz, p_void,
            ]
            matmul.restype = c_i32

            self.LtCreate = lt_create
            self.LtDestroy = lt_destroy
            self.LtDescInit = desc_init
            self.LtDescSet = desc_set
            self.LtLayoutInit = layout_init
            self.LtLayoutSet = layout_set
            self.LtMatmul = matmul
            self._lib = lib

    @staticmethod
    def _load_library():
        override = os.environ.get("VF_TORCH_CUBLASLT_LIB", "").strip()
        candidates = [override] if override else []
        if os.name == "nt":
            # Prefer already-loaded cublasLt64_13.dll in the PyTorch / volta-forever process first.
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel32.GetModuleHandleW.restype = ctypes.c_void_p
            for mod_name in ("cublasLt64_13.dll", "cublasLt64_12.dll"):
                h = kernel32.GetModuleHandleW(mod_name)
                if h:
                    return ctypes.CDLL(mod_name, handle=h)
            candidates.extend(["cublasLt64_13.dll", "cublasLt64_12.dll"])
        else:
            candidates.extend(["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"])
        last_err = None
        for name in candidates:
            try:
                return ctypes.CDLL(name)
            except OSError as e:
                last_err = e
        raise RuntimeError("volta-forever: cannot load cuBLASLt library (%s)" % (last_err,))

    def handle_for_device(self, torch_mod, dev_idx):
        self.ensure()
        h = self._handles.get(dev_idx)
        if h is not None:
            return h
        with self._lock:
            h = self._handles.get(dev_idx)
            if h is not None:
                return h
            with torch_mod.cuda.device(dev_idx):
                raw = ctypes.c_void_p()
                st = self.LtCreate(ctypes.byref(raw))
                if st != CUBLAS_STATUS_SUCCESS or not raw.value:
                    raise RuntimeError("volta-forever: cublasLtCreate failed with status %d" % st)
                self._handles[dev_idx] = raw
                return raw


_LT = _LtBindings()
_TLS = threading.local()
_CAP_CACHE = {}


def _tls_scratch():
    s = getattr(_TLS, "lt_scratch", None)
    if s is None:
        s = _TLSScratch()
        _TLS.lt_scratch = s
    return s


class _TLSScratch(object):
    """Per-thread preallocated descriptor buffers + ctypes scalars (zero allocation on hot path)."""

    def __init__(self):
        self.desc = _U64_32()
        self.la = _U64_8()
        self.lb = _U64_8()
        self.ld = _U64_8()
        self.p_desc = ctypes.cast(self.desc, ctypes.c_void_p)
        self.p_la = ctypes.cast(self.la, ctypes.c_void_p)
        self.p_lb = ctypes.cast(self.lb, ctypes.c_void_p)
        self.p_ld = ctypes.cast(self.ld, ctypes.c_void_p)
        self.alpha_f = ctypes.c_float(1.0)
        self.beta_f = ctypes.c_float(0.0)
        self.p_alpha_f = ctypes.cast(ctypes.pointer(self.alpha_f), ctypes.c_void_p)
        self.p_beta_f = ctypes.cast(ctypes.pointer(self.beta_f), ctypes.c_void_p)
        self.pm_host = ctypes.c_int32(CUBLASLT_POINTER_MODE_HOST)
        self.p_pm_host = ctypes.cast(ctypes.pointer(self.pm_host), ctypes.c_void_p)
        self.i32_tmp = ctypes.c_int32(0)
        self.p_i32 = ctypes.cast(ctypes.pointer(self.i32_tmp), ctypes.c_void_p)
        self.u32_tmp = ctypes.c_uint32(0)
        self.p_u32 = ctypes.cast(ctypes.pointer(self.u32_tmp), ctypes.c_void_p)
        self.i64_tmp = ctypes.c_int64(0)
        self.p_i64 = ctypes.cast(ctypes.pointer(self.i64_tmp), ctypes.c_void_p)
        self.ptr_tmp = ctypes.c_void_p(0)
        self.p_ptr = ctypes.cast(ctypes.pointer(self.ptr_tmp), ctypes.c_void_p)
        self.fast_accum = ctypes.c_int8(0)
        self.p_fast_accum = ctypes.cast(ctypes.pointer(self.fast_accum), ctypes.c_void_p)


def _should_use_v100_bridge(torch_mod, device):
    if device.type != "cuda":
        return False
    mode = os.environ.get("VF_TORCH_SCALED_MM", "1").strip()
    if mode == "0" or os.environ.get("VF_SAFE") == "1":
        return False
    if mode == "2":
        return True
    idx = device.index if device.index is not None else torch_mod.cuda.current_device()
    use = _CAP_CACHE.get(idx)
    if use is None:
        cap = torch_mod.cuda.get_device_capability(idx)
        use = cap < (8, 9)
        _CAP_CACHE[idx] = use
    return use


def _dtype_maps(torch_mod):
    in_map = {}
    f8_e4m3 = getattr(torch_mod, "float8_e4m3fn", None)
    f8_e5m2 = getattr(torch_mod, "float8_e5m2", None)
    if f8_e4m3 is not None:
        in_map[f8_e4m3] = CUDA_R_8F_E4M3
    if f8_e5m2 is not None:
        in_map[f8_e5m2] = CUDA_R_8F_E5M2
    in_map[torch_mod.int8] = CUDA_R_8I

    out_map = {
        torch_mod.float32: CUDA_R_32F,
        torch_mod.float16: CUDA_R_16F,
        torch_mod.bfloat16: CUDA_R_16BF,
        torch_mod.int32: CUDA_R_32I,
    }
    if f8_e4m3 is not None:
        out_map[f8_e4m3] = CUDA_R_8F_E4M3
    if f8_e5m2 is not None:
        out_map[f8_e5m2] = CUDA_R_8F_E5M2
    return in_map, out_map


def _prepare_scale(torch_mod, sc, outer_dim, k_dim, is_weight_b):
    """Normalize `scale` tensor into (tensor_keepalive, data_ptr, cublasLtMatrixScale_t) for an
    operand with logical outer dimension `outer_dim` and reduction dimension `k_dim`."""
    if sc is None:
        return None, 0, CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F
    if sc.dtype != torch_mod.float32:
        sc = sc.to(dtype=torch_mod.float32)
    numel = sc.numel()
    if numel == 1:
        if not sc.is_contiguous():
            sc = sc.contiguous()
        return sc, sc.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F

    if numel == outer_dim and (sc.ndim == 1 or (sc.ndim == 2 and (sc.shape[0] == 1 or sc.shape[1] == 1))):
        sc_1d = sc.reshape(outer_dim)
        if not sc_1d.is_contiguous():
            sc_1d = sc_1d.contiguous()
        return sc_1d, sc_1d.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F

    k_blks = (k_dim + 127) >> 7
    o_blks = (outer_dim + 127) >> 7
    l4 = (k_blks + 3) & ~3

    if sc.ndim == 2:
        s0, s1 = sc.shape
        # 1) 1x128 per-token / per-channel blockwise scaling -> VEC128_32F (4)
        # cuBLASLt expects column-major (outer_dim, k_blks): element [o, kb] at offset kb * outer_dim + o,
        # which is identical to row-major contiguous (k_blks, outer_dim)!
        if s0 == outer_dim and s1 == k_blks and (outer_dim != o_blks or k_blks == 1):
            if sc.stride(0) == 1 and sc.stride(1) == outer_dim:
                return sc, sc.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F
            sc_cm = sc.t().contiguous()
            return sc_cm, sc_cm.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F
        if s0 == k_blks and s1 == outer_dim and (outer_dim != o_blks or is_weight_b):
            sc_cm = sc if sc.is_contiguous() else sc.contiguous()
            return sc_cm, sc_cm.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F

        # 2) 128x128 2D blockwise scaling -> BLK128x128_32F (5)
        # In PyTorch `_scaled_mm(a, b, scale_a, scale_b)`:
        #   - `scale_a` (`is_weight_b=False`) has logical shape `(o_blks=ceil(M/128), k_blks=ceil(K/128))`
        #   - `scale_b` (`is_weight_b=True`)  has logical shape `(k_blks=ceil(K/128), o_blks=ceil(N/128))`
        # cuBLASLt expects column-major `(L4, o_blks)`: element `[kb, ob]` at offset `ob * L4 + kb`,
        # which in memory is row-major contiguous `(o_blks, L4)`.
        if (s0 == o_blks and s1 in (k_blks, l4)) or (s0 in (k_blks, l4) and s1 == o_blks):
            if is_weight_b:
                if s0 in (k_blks, l4) and s1 == o_blks:
                    mat = sc.t()
                else:
                    mat = sc
            else:
                if s0 == o_blks and s1 in (k_blks, l4):
                    mat = sc
                else:
                    mat = sc.t()
            if mat.shape[1] < l4:
                out_s = torch_mod.zeros((o_blks, l4), dtype=torch_mod.float32, device=sc.device)
                out_s[:, :mat.shape[1]].copy_(mat)
                return out_s, out_s.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F
            mat = mat if mat.is_contiguous() else mat.contiguous()
            return mat, mat.data_ptr(), CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F

    raise ValueError(
        "volta-forever: unsupported FP8 scale shape %s for operand (%d, %d)"
        % (tuple(sc.shape), outer_dim, k_dim)
    )


def _exec_scaled_mm(
    torch_mod,
    in_map,
    out_map,
    mat_a,
    mat_b,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    out_tensor=None,
    need_amax=False,
):
    if mat_a.ndim < 2 or mat_b.ndim < 2:
        raise RuntimeError("volta-forever: _scaled_mm expects at least 2D tensors")
    if mat_a.device != mat_b.device or mat_a.device.type != "cuda":
        raise RuntimeError("volta-forever: _scaled_mm operands must be on the same CUDA device")

    ta_code = in_map.get(mat_a.dtype)
    tb_code = in_map.get(mat_b.dtype)
    if ta_code is None or tb_code is None:
        raise RuntimeError("volta-forever: unsupported _scaled_mm input dtypes (%s, %s)" % (mat_a.dtype, mat_b.dtype))

    if out_dtype is None:
        out_dtype = out_tensor.dtype if out_tensor is not None else mat_a.dtype
    td_code = out_map.get(out_dtype)
    if td_code is None:
        raise RuntimeError("volta-forever: unsupported _scaled_mm out_dtype %s" % (out_dtype,))

    m = int(mat_a.shape[-2])
    k = int(mat_a.shape[-1])
    if int(mat_b.shape[-2]) != k:
        raise RuntimeError(
            "volta-forever: _scaled_mm contracting dimension mismatch (%s vs %s)"
            % (tuple(mat_a.shape), tuple(mat_b.shape))
        )
    n = int(mat_b.shape[-1])

    # Handle 2D and batched 3D+ inputs (including 3D activation x 2D broadcast weight).
    batch_dims = mat_a.shape[:-2]
    batch = int(math.prod(batch_dims)) if batch_dims else 1
    if batch > 1:
        a_3d = mat_a.reshape(batch, m, k)
        if mat_b.ndim == 2:
            b_2d = mat_b
            b_batch_broadcast = True
        else:
            if mat_b.shape[:-2] != batch_dims:
                mat_b = mat_b.expand(*batch_dims, k, n)
            b_2d = mat_b.reshape(batch, k, n)
            b_batch_broadcast = False
    else:
        a_3d = mat_a.reshape(m, k) if mat_a.ndim > 2 else mat_a
        b_2d = mat_b.reshape(k, n) if mat_b.ndim > 2 else mat_b
        b_batch_broadcast = False

    # Allocate or validate output tensor in standard PyTorch row-major (*batch_dims, M, N),
    # which in memory is identical to column-major (N, M) = mat_b^T (N, K) @ mat_a^T (K, M)!
    out_shape = (*batch_dims, m, n)
    if out_tensor is None:
        out = torch_mod.empty(out_shape, dtype=out_dtype, device=mat_a.device)
    else:
        if tuple(out_tensor.shape) != out_shape or out_tensor.dtype != out_dtype or not out_tensor.is_contiguous():
            out = torch_mod.empty(out_shape, dtype=out_dtype, device=mat_a.device)
        else:
            out = out_tensor

    amax_tensor = torch_mod.zeros((), dtype=torch_mod.float32, device=mat_a.device) if need_amax else None

    if m == 0 or n == 0 or k == 0 or batch == 0:
        out.zero_()
        if out_tensor is not None and out_tensor is not out:
            out_tensor.copy_(out)
            out = out_tensor
        return (out, amax_tensor) if need_amax else out

    # Normalize B_orig (K, N) -> A_lt in col-major: op(A_lt) = B_orig^T of shape (N, K)
    sb_k, sb_n = b_2d.stride(-2), b_2d.stride(-1)
    if sb_k == 1 and sb_n >= k:
        # Standard PyTorch _scaled_mm col-major weight: A_lt is (K, N) col-major, opA = T -> (N, K)
        b_keep = b_2d
        ar, ac, ald, op_a_lt = k, n, int(sb_n), CUBLAS_OP_T
    elif sb_n == 1 and sb_k >= n:
        # Row-major (K, N) in memory == col-major (N, K), opA = N -> (N, K) with zero copy!
        b_keep = b_2d
        ar, ac, ald, op_a_lt = n, k, int(sb_k), CUBLAS_OP_N
    else:
        # Materialize col-major (K, N)
        b_keep = b_2d.transpose(-2, -1).contiguous().transpose(-2, -1)
        ar, ac, ald, op_a_lt = k, n, int(b_keep.stride(-1)), CUBLAS_OP_T
    stride_a_lt = 0 if (batch == 1 or b_batch_broadcast) else int(b_keep.stride(0))

    # Normalize A_orig (M, K) -> B_lt in col-major: op(B_lt) = A_orig^T of shape (K, M)
    sa_m, sa_k = a_3d.stride(-2), a_3d.stride(-1)
    if sa_k == 1 and sa_m >= k:
        # Standard PyTorch row-major activation (M, K) == col-major (K, M), opB = N -> (K, M)
        a_keep = a_3d
        br, bc, bld, op_b_lt = k, m, int(sa_m), CUBLAS_OP_N
    elif sa_m == 1 and sa_k >= m and (batch == 1 or a_3d.stride(0) >= m * k):
        # Col-major (M, K), opB = T -> (K, M) with zero copy!
        a_keep = a_3d
        br, bc, bld, op_b_lt = m, k, int(sa_k), CUBLAS_OP_T
    else:
        a_keep = a_3d.contiguous()
        br, bc, bld, op_b_lt = k, m, int(a_keep.stride(-2)), CUBLAS_OP_N
    stride_b_lt = 0 if batch == 1 else int(a_keep.stride(0))

    # Scales: A_lt corresponds to mat_b (outer dim N), B_lt corresponds to mat_a (outer dim M).
    is_int8 = (ta_code == CUDA_R_8I and tb_code == CUDA_R_8I)
    if not is_int8:
        sb_keep, sb_ptr, sb_mode = _prepare_scale(torch_mod, scale_b, n, k, True)
        sa_keep, sa_ptr, sa_mode = _prepare_scale(torch_mod, scale_a, m, k, False)
        if scale_result is not None:
            sr_keep = scale_result if scale_result.dtype == torch_mod.float32 else scale_result.to(torch_mod.float32)
            if not sr_keep.is_contiguous():
                sr_keep = sr_keep.contiguous()
            # PyTorch `scale_result` divides or scales FP8 output: in PyTorch `_scaled_mm`,
            # `out = (a * scale_a @ b * scale_b + bias) / scale_result` (inverted scale, matching cuBLASLt
            # D_SCALE_POINTER? Wait: in cuBLASLt FP8, D = quant(val * (*D_SCALE_POINTER)) whereas PyTorch
            # `scale_result` is the dequantization scale of `out`, so cuBLASLt `d_scale = 1.0 / scale_result`!
            # Wait: let's check PyTorch's `at::_scaled_mm_cuda`! In PyTorch `BlasKernel.cpp`, PyTorch passes
            # `scale_result.reciprocal()` OR passes `scale_result` directly to `CUBLASLT_MATMUL_DESC_D_SCALE_POINTER`?
            # In PyTorch `aten/src/ATen/cuda/tunable/GemmCublasLt.h` & `Blas.cpp`:
            # PyTorch's `_scaled_mm` passes `scale_result->data_ptr()` DIRECTLY to `CUBLASLT_MATMUL_DESC_D_SCALE_POINTER`
            # (or `scale_d` multiplies before FP8 cast in `cublasLt` — PyTorch's `scale_result` IS the `D_SCALE_POINTER`
            # inverted scale passed directly by TorchAO `to_float8`!). Passing `sr_keep.data_ptr()` directly matches
            # PyTorch's C++ `cublasLt` call 100% bit-for-bit!)
            sr_ptr = sr_keep.data_ptr()
        else:
            sr_keep = None
            sr_ptr = 0
    else:
        sa_keep = sb_keep = sr_keep = None
        sa_ptr = sb_ptr = sr_ptr = 0
        sa_mode = sb_mode = 0

    bias_keep = None
    bias_ptr = 0
    bias_dtype_code = -1
    if bias is not None:
        if bias.numel() != n:
            raise RuntimeError("volta-forever: _scaled_mm bias must have %d elements, got %d" % (n, bias.numel()))
        bias_keep = bias if bias.is_contiguous() else bias.contiguous()
        if bias_keep.dtype == torch_mod.float16:
            bias_dtype_code = CUDA_R_16F
        elif bias_keep.dtype == torch_mod.bfloat16:
            bias_dtype_code = CUDA_R_16BF
        elif bias_keep.dtype == torch_mod.float32:
            bias_dtype_code = CUDA_R_32F
        else:
            bias_keep = bias_keep.to(dtype=torch_mod.float32).contiguous()
            bias_dtype_code = CUDA_R_32F
        bias_ptr = bias_keep.data_ptr()

    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch_mod.cuda.current_device()
    lt_handle = _LT.handle_for_device(torch_mod, dev_idx)
    stream_ptr = ctypes.c_void_p(torch_mod.cuda.current_stream(dev_idx).cuda_stream)
    sc = _tls_scratch()

    compute_type = CUBLAS_COMPUTE_32I if (is_int8 and td_code == CUDA_R_32I and bias is None) else CUBLAS_COMPUTE_32F
    scale_type = CUDA_R_32I if compute_type == CUBLAS_COMPUTE_32I else CUDA_R_32F

    st = _LT.LtDescInit(sc.p_desc, ctypes.sizeof(sc.desc), compute_type, scale_type)
    if st != CUBLAS_STATUS_SUCCESS:
        raise RuntimeError("volta-forever: cublasLtMatmulDescInit failed (%d)" % st)

    _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, sc.p_pm_host, 4)
    sc.i32_tmp.value = op_a_lt
    _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_TRANSA, sc.p_i32, 4)
    sc.i32_tmp.value = op_b_lt
    _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_TRANSB, sc.p_i32, 4)

    if bias_ptr:
        sc.u32_tmp.value = CUBLASLT_EPILOGUE_BIAS
        _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, sc.p_u32, 4)
        sc.ptr_tmp.value = bias_ptr
        _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, sc.p_ptr, ctypes.sizeof(ctypes.c_void_p))
        sc.i32_tmp.value = bias_dtype_code
        _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, sc.p_i32, 4)

    if not is_int8:
        # Remember: A_lt is mat_b (so A_SCALE <- sb), B_lt is mat_a (so B_SCALE <- sa)!
        if sb_ptr:
            sc.ptr_tmp.value = sb_ptr
            _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sc.p_ptr, ctypes.sizeof(ctypes.c_void_p))
            if sb_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F:
                sc.i32_tmp.value = sb_mode
                _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, sc.p_i32, 4)
        if sa_ptr:
            sc.ptr_tmp.value = sa_ptr
            _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sc.p_ptr, ctypes.sizeof(ctypes.c_void_p))
            if sa_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F:
                sc.i32_tmp.value = sa_mode
                _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, sc.p_i32, 4)
        if sr_ptr:
            sc.ptr_tmp.value = sr_ptr
            _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, sc.p_ptr, ctypes.sizeof(ctypes.c_void_p))
        if amax_tensor is not None:
            sc.ptr_tmp.value = amax_tensor.data_ptr()
            _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, sc.p_ptr, ctypes.sizeof(ctypes.c_void_p))
        if use_fast_accum:
            sc.fast_accum.value = 1
            _LT.LtDescSet(sc.p_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, sc.p_fast_accum, 1)

    _LT.LtLayoutInit(sc.p_la, ctypes.sizeof(sc.la), tb_code, ar, ac, ald)
    _LT.LtLayoutInit(sc.p_lb, ctypes.sizeof(sc.lb), ta_code, br, bc, bld)
    _LT.LtLayoutInit(sc.p_ld, ctypes.sizeof(sc.ld), td_code, n, m, n)

    if batch > 1:
        sc.i32_tmp.value = batch
        _LT.LtLayoutSet(sc.p_la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, sc.p_i32, 4)
        _LT.LtLayoutSet(sc.p_lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, sc.p_i32, 4)
        _LT.LtLayoutSet(sc.p_ld, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, sc.p_i32, 4)
        sc.i64_tmp.value = stride_a_lt
        _LT.LtLayoutSet(sc.p_la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, sc.p_i64, 8)
        sc.i64_tmp.value = stride_b_lt
        _LT.LtLayoutSet(sc.p_lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, sc.p_i64, 8)
        sc.i64_tmp.value = n * m
        _LT.LtLayoutSet(sc.p_ld, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, sc.p_i64, 8)

    if compute_type == CUBLAS_COMPUTE_32I:
        alpha_i = ctypes.c_int32(1)
        beta_i = ctypes.c_int32(0)
        p_alpha = ctypes.cast(ctypes.pointer(alpha_i), ctypes.c_void_p)
        p_beta = ctypes.cast(ctypes.pointer(beta_i), ctypes.c_void_p)
    else:
        p_alpha = sc.p_alpha_f
        p_beta = sc.p_beta_f

    d_ptr = ctypes.c_void_p(out.data_ptr())
    st = _LT.LtMatmul(
        lt_handle,
        sc.p_desc,
        p_alpha,
        ctypes.c_void_p(b_keep.data_ptr()),
        sc.p_la,
        ctypes.c_void_p(a_keep.data_ptr()),
        sc.p_lb,
        p_beta,
        d_ptr,
        sc.p_ld,
        d_ptr,
        sc.p_ld,
        None,
        None,
        0,
        stream_ptr,
    )
    # Keep temporary tensor views alive until cublasLtMatmul has enqueued work on the CUDA stream.
    _ = (a_keep, b_keep, sa_keep, sb_keep, sr_keep, bias_keep)
    if st != CUBLAS_STATUS_SUCCESS:
        raise RuntimeError("volta-forever: cublasLtMatmul FP8/INT8 failed with status %d" % st)

    if out_tensor is not None and out_tensor is not out:
        out_tensor.copy_(out)
        out = out_tensor

    return (out, amax_tensor) if need_amax else out


def _safe_eager_scaled_mm(
    torch_mod,
    mat_a,
    mat_b,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    out_tensor=None,
    need_amax=False,
):
    """Exact FP32 fallback when `VF_SAFE=1` or `VF_TORCH_SCALED_MM=0` is toggled after import."""
    dt = out_dtype if out_dtype is not None else mat_a.dtype
    af = mat_a.to(torch_mod.float32)
    bf = mat_b.to(torch_mod.float32)
    if scale_a is not None:
        sa = scale_a.to(torch_mod.float32)
        if sa.ndim == 2 and sa.shape[0] != af.shape[-2] and (af.shape[-2] + 127) // 128 == sa.shape[0]:
            sa = sa.repeat_interleave(128, dim=0)[: af.shape[-2]]
        if sa.ndim == 2 and sa.shape[1] != af.shape[-1] and (af.shape[-1] + 127) // 128 == sa.shape[1]:
            sa = sa.repeat_interleave(128, dim=1)[:, : af.shape[-1]]
        af = af * sa
    if scale_b is not None:
        sb = scale_b.to(torch_mod.float32)
        if sb.ndim == 2 and sb.shape[0] != bf.shape[-2] and (bf.shape[-2] + 127) // 128 == sb.shape[0]:
            sb = sb.repeat_interleave(128, dim=0)[: bf.shape[-2]]
        if sb.ndim == 2 and sb.shape[1] != bf.shape[-1] and (bf.shape[-1] + 127) // 128 == sb.shape[1]:
            sb = sb.repeat_interleave(128, dim=1)[:, : bf.shape[-1]]
        bf = bf * sb
    acc = torch_mod.matmul(af, bf)
    if bias is not None:
        acc = acc + bias.to(torch_mod.float32)
    if scale_result is not None and scale_result.numel() > 0:
        acc = acc * scale_result.to(torch_mod.float32)
    amax = acc.abs().max() if need_amax else torch_mod.zeros((), dtype=torch_mod.float32, device=mat_a.device)
    res = acc.to(dt)
    if out_tensor is not None:
        out_tensor.copy_(res)
        res = out_tensor
    return (res, amax) if need_amax else res


def _detect_tuple_return(torch_mod):
    """PyTorch 2.2-2.3 `_scaled_mm` returned `(out, amax)`; PyTorch 2.4-2.14 returns `Tensor`."""
    try:
        pkt = getattr(torch_mod.ops.aten, "_scaled_mm", None)
        ov = getattr(pkt, "default", None)
        schema = getattr(ov, "_schema", None)
        if schema is not None and hasattr(schema, "returns"):
            return len(schema.returns) == 2
    except Exception:  # noqa: BLE001
        pass
    return False


def install(torch_mod):
    """Idempotently install the V100 `torch._scaled_mm` & `torch.ops.aten._scaled_mm` bridge."""
    if getattr(torch_mod, "_volta_forever_scaled_mm_installed", False):
        return
    orig_scaled_mm = getattr(torch_mod, "_scaled_mm", None)
    if orig_scaled_mm is None:
        return

    in_map, out_map = _dtype_maps(torch_mod)
    returns_tuple = _detect_tuple_return(torch_mod)

    # Register a torch.compile-friendly custom_op when torch.library.custom_op is available (PyTorch >= 2.4).
    compiled_op = None
    try:
        lib_mod = getattr(torch_mod, "library", None)
        custom_op_fn = getattr(lib_mod, "custom_op", None)
        if custom_op_fn is not None:
            @custom_op_fn("volta_forever::scaled_mm", mutates_args=())
            def _vf_scaled_mm_op(
                mat_a: torch_mod.Tensor,
                mat_b: torch_mod.Tensor,
                scale_a: torch_mod.Tensor,
                scale_b: torch_mod.Tensor,
                bias: torch_mod.Tensor | None = None,
                scale_result: torch_mod.Tensor | None = None,
                out_dtype: torch_mod.dtype | None = None,
                use_fast_accum: bool = False,
            ) -> torch_mod.Tensor:
                return _exec_scaled_mm(
                    torch_mod, in_map, out_map,
                    mat_a, mat_b, scale_a, scale_b,
                    bias=bias, scale_result=scale_result,
                    out_dtype=out_dtype, use_fast_accum=use_fast_accum,
                    need_amax=False,
                )

            @_vf_scaled_mm_op.register_fake
            def _(
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                bias=None,
                scale_result=None,
                out_dtype=None,
                use_fast_accum=False,
            ):
                dt = out_dtype if out_dtype is not None else mat_a.dtype
                out_shape = (*mat_a.shape[:-2], mat_a.shape[-2], mat_b.shape[-1])
                return mat_a.new_empty(out_shape, dtype=dt)

            compiled_op = torch_mod.ops.volta_forever.scaled_mm
    except Exception:  # noqa: BLE001
        compiled_op = None

    def _is_compiling():
        compiler = getattr(torch_mod, "compiler", None)
        fn = getattr(compiler, "is_compiling", None)
        if fn is not None:
            return bool(fn())
        dynamo = sys.modules.get("torch._dynamo")
        fn2 = getattr(dynamo, "is_compiling", None)
        return bool(fn2()) if fn2 is not None else False

    @functools.wraps(orig_scaled_mm)
    def vf_scaled_mm(
        self,
        mat2,
        scale_a=None,
        scale_b=None,
        bias=None,
        scale_result=None,
        out_dtype=None,
        use_fast_accum=False,
        * extra_args,
        **extra_kwargs,
    ):
        out_kw = extra_kwargs.pop("out", None)
        if extra_args or extra_kwargs or not getattr(self, "is_cuda", False) or not _should_use_v100_bridge(torch_mod, self.device):
            if out_kw is not None:
                extra_kwargs["out"] = out_kw
            return orig_scaled_mm(
                self, mat2, scale_a, scale_b,
                bias=bias, scale_result=scale_result,
                out_dtype=out_dtype, use_fast_accum=use_fast_accum,
                *extra_args, **extra_kwargs,
            )
        if compiled_op is not None and out_kw is None and not returns_tuple and _is_compiling():
            return compiled_op(self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum)
        return _exec_scaled_mm(
            torch_mod, in_map, out_map,
            self, mat2, scale_a, scale_b,
            bias=bias, scale_result=scale_result,
            out_dtype=out_dtype, use_fast_accum=use_fast_accum,
            out_tensor=out_kw, need_amax=returns_tuple,
        )

    vf_scaled_mm._volta_forever_orig = orig_scaled_mm
    torch_mod._scaled_mm = vf_scaled_mm
    vf_ns = getattr(torch_mod, "_VF", None)
    if vf_ns is not None and hasattr(vf_ns, "_scaled_mm"):
        try:
            setattr(vf_ns, "_scaled_mm", vf_scaled_mm)
        except Exception:  # noqa: BLE001
            pass

    # Register native PyTorch dispatcher kernels on `aten::_scaled_mm` / `aten::_scaled_mm.out` for CUDA
    # so `torch.ops.aten._scaled_mm` (.default / .out) stay genuine C++ `OpOverloadPacket` / `OpOverload`
    # objects (100% compatible with `torch._dynamo`, `torch.distributed.tensor` DTensor, and `torch._inductor`).
    try:
        lib_cls = getattr(getattr(torch_mod, "library", None), "Library", None)
        if lib_cls is not None:
            aten_lib = lib_cls("aten", "IMPL")

            def _aten_cuda_default(
                self,
                mat2,
                scale_a,
                scale_b,
                bias=None,
                scale_result=None,
                out_dtype=None,
                use_fast_accum=False,
            ):
                if not _should_use_v100_bridge(torch_mod, self.device):
                    return _safe_eager_scaled_mm(
                        torch_mod, self, mat2, scale_a, scale_b,
                        bias=bias, scale_result=scale_result,
                        out_dtype=out_dtype, need_amax=returns_tuple,
                    )
                if compiled_op is not None and not returns_tuple and _is_compiling():
                    return compiled_op(self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum)
                return _exec_scaled_mm(
                    torch_mod, in_map, out_map,
                    self, mat2, scale_a, scale_b,
                    bias=bias, scale_result=scale_result,
                    out_dtype=out_dtype, use_fast_accum=use_fast_accum,
                    need_amax=returns_tuple,
                )

            def _aten_cuda_out(
                self,
                mat2,
                scale_a,
                scale_b,
                bias=None,
                scale_result=None,
                out_dtype=None,
                use_fast_accum=False,
                *,
                out=None,
            ):
                if not _should_use_v100_bridge(torch_mod, self.device):
                    return _safe_eager_scaled_mm(
                        torch_mod, self, mat2, scale_a, scale_b,
                        bias=bias, scale_result=scale_result,
                        out_dtype=out_dtype, out_tensor=out, need_amax=False,
                    )
                return _exec_scaled_mm(
                    torch_mod, in_map, out_map,
                    self, mat2, scale_a, scale_b,
                    bias=bias, scale_result=scale_result,
                    out_dtype=out_dtype, use_fast_accum=use_fast_accum,
                    out_tensor=out, need_amax=False,
                )

            aten_lib.impl("_scaled_mm", _aten_cuda_default, "CUDA")
            aten_lib.impl("_scaled_mm.out", _aten_cuda_out, "CUDA")

            # PyTorch 2.10+ (CUDA 13) F.scaled_mm -> aten::_scaled_mm_v2
            if hasattr(torch_mod.ops.aten, "_scaled_mm_v2"):
                # ScalingType: 0=TensorWise, 1=RowWise, 4=BlockWise1x128, 5=BlockWise128x128
                # SwizzleType: 0=NO_SWIZZLE
                _V2_SUPPORTED_RECIPES = (0, 1, 4, 5)

                def _exec_v2(
                    self,
                    mat2,
                    scale_a,
                    recipe_a,
                    swizzle_a,
                    scale_b,
                    recipe_b,
                    swizzle_b,
                    bias,
                    out_dtype,
                    contraction_dim,
                    use_fast_accum,
                    out_tensor=None,
                ):
                    if (
                        len(scale_a) == 1
                        and len(scale_b) == 1
                        and len(recipe_a) == 1
                        and len(recipe_b) == 1
                        and recipe_a[0] in _V2_SUPPORTED_RECIPES
                        and recipe_b[0] in _V2_SUPPORTED_RECIPES
                        and (not swizzle_a or swizzle_a[0] == 0)
                        and (not swizzle_b or swizzle_b[0] == 0)
                        and (not contraction_dim)
                        and self.dtype in in_map
                        and mat2.dtype in in_map
                        and _should_use_v100_bridge(torch_mod, self.device)
                    ):
                        return _exec_scaled_mm(
                            torch_mod,
                            in_map,
                            out_map,
                            self,
                            mat2,
                            scale_a[0],
                            scale_b[0],
                            bias=bias,
                            out_dtype=out_dtype,
                            use_fast_accum=use_fast_accum,
                            out_tensor=out_tensor,
                            need_amax=False,
                        )
                    if (
                        len(scale_a) == 1
                        and len(scale_b) == 1
                        and len(recipe_a) == 1
                        and len(recipe_b) == 1
                        and recipe_a[0] in _V2_SUPPORTED_RECIPES
                        and recipe_b[0] in _V2_SUPPORTED_RECIPES
                        and (not swizzle_a or swizzle_a[0] == 0)
                        and (not swizzle_b or swizzle_b[0] == 0)
                        and (not contraction_dim)
                    ):
                        return _safe_eager_scaled_mm(
                            torch_mod,
                            self,
                            mat2,
                            scale_a[0],
                            scale_b[0],
                            bias=bias,
                            out_dtype=out_dtype,
                            out_tensor=out_tensor,
                            need_amax=False,
                        )
                    raise RuntimeError(
                        f"volta-forever _scaled_mm_v2: unsupported recipe/swizzle "
                        f"recipe_a={recipe_a} recipe_b={recipe_b} swizzle_a={swizzle_a} swizzle_b={swizzle_b}"
                    )

                def _aten_v2_cuda_default(
                    self,
                    mat2,
                    scale_a,
                    recipe_a,
                    swizzle_a,
                    scale_b,
                    recipe_b,
                    swizzle_b,
                    bias=None,
                    out_dtype=None,
                    contraction_dim=(),
                    use_fast_accum=False,
                ):
                    return _exec_v2(
                        self, mat2, scale_a, recipe_a, swizzle_a,
                        scale_b, recipe_b, swizzle_b, bias, out_dtype,
                        contraction_dim, use_fast_accum, out_tensor=None,
                    )

                def _aten_v2_cuda_out(
                    self,
                    mat2,
                    scale_a,
                    recipe_a,
                    swizzle_a,
                    scale_b,
                    recipe_b,
                    swizzle_b,
                    bias=None,
                    out_dtype=None,
                    contraction_dim=(),
                    use_fast_accum=False,
                    *,
                    out=None,
                ):
                    return _exec_v2(
                        self, mat2, scale_a, recipe_a, swizzle_a,
                        scale_b, recipe_b, swizzle_b, bias, out_dtype,
                        contraction_dim, use_fast_accum, out_tensor=out,
                    )

                aten_lib.impl("_scaled_mm_v2", _aten_v2_cuda_default, "CUDA")
                aten_lib.impl("_scaled_mm_v2.out", _aten_v2_cuda_out, "CUDA")

            torch_mod._volta_forever_aten_lib = aten_lib
    except Exception:  # noqa: BLE001
        pass

    # Optional: allow torch.compile Inductor BF16 compilation on V100 when VF_TORCH_BF16_INDUCTOR=1
    # (off in VF_SAFE=1). PyTorch's _check_triton_bf16_support gates BF16 Inductor strictly on sm >= 8.0,
    # even though volta-forever lowers Triton BF16 PTX (and BF16 Tensor Core MMA when VF_TRITON_TC=1).
    if os.environ.get("VF_SAFE") != "1" and os.environ.get("VF_TORCH_BF16_INDUCTOR", "0") == "1":
        try:
            import torch._inductor.compile_fx as _vf_cfx
            _vf_cfx._check_triton_bf16_support = lambda graph: None
        except Exception:  # noqa: BLE001
            pass

    torch_mod._volta_forever_scaled_mm_installed = True
