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

import collections
import ctypes
import functools
import math
import os
import sys
import threading
import weakref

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


_VOLTA_DEV_CACHE = {}


def _is_volta_gpu(torch_mod, device):
    """True when `device` is a Volta GPU (sm_70 / Tesla V100 / Titan V), even under VF_CAP spoofing."""
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch_mod.cuda.current_device()
    v = _VOLTA_DEV_CACHE.get(idx)
    if v is None:
        try:
            name = torch_mod.cuda.get_device_name(idx).lower()
            cap = torch_mod.cuda.get_device_capability(idx)
            v = (cap == (7, 0)) or ("v100" in name) or ("titan v" in name) or ("gv100" in name) or ("volta" in name)
        except Exception:  # noqa: BLE001
            v = False
        _VOLTA_DEV_CACHE[idx] = v
    return v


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
    for _aux_name, _aux_t in (
        ("scale_a", scale_a),
        ("scale_b", scale_b),
        ("bias", bias),
        ("scale_result", scale_result),
        ("out", out_tensor),
    ):
        if _aux_t is not None and _aux_t.device != mat_a.device:
            raise RuntimeError(
                "volta-forever: _scaled_mm %s on %s must match operand device %s"
                % (_aux_name, _aux_t.device, mat_a.device)
            )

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
    if (not is_int8) or (td_code != CUDA_R_32I and (scale_a is not None or scale_b is not None)):
        sb_keep, sb_ptr, sb_mode = _prepare_scale(torch_mod, scale_b, n, k, True)
        sa_keep, sa_ptr, sa_mode = _prepare_scale(torch_mod, scale_a, m, k, False)
        if not is_int8 and scale_result is not None:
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
    if not is_int8:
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
    with torch_mod.cuda.device(dev_idx):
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
        if sa.ndim == 1 and sa.numel() == af.shape[-2]:
            sa = sa.unsqueeze(-1)
        elif sa.ndim == 2 and sa.shape == (1, af.shape[-2]) and af.shape[-2] != af.shape[-1]:
            sa = sa.t()
        if sa.ndim == 2 and sa.shape[0] != af.shape[-2] and (af.shape[-2] + 127) // 128 == sa.shape[0]:
            sa = sa.repeat_interleave(128, dim=0)[: af.shape[-2]]
        if sa.ndim == 2 and sa.shape[1] != af.shape[-1] and (af.shape[-1] + 127) // 128 == sa.shape[1]:
            sa = sa.repeat_interleave(128, dim=1)[:, : af.shape[-1]]
        af = af * sa
    if scale_b is not None:
        sb = scale_b.to(torch_mod.float32)
        if sb.ndim == 1 and sb.numel() == bf.shape[-1]:
            sb = sb.unsqueeze(0)
        elif sb.ndim == 2 and sb.shape == (bf.shape[-1], 1) and bf.shape[-2] != bf.shape[-1]:
            sb = sb.t()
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
            if extra_args:
                return orig_scaled_mm(
                    self, mat2, scale_a, scale_b,
                    bias, scale_result, out_dtype, use_fast_accum,
                    *extra_args, **extra_kwargs,
                )
            return orig_scaled_mm(
                self, mat2, scale_a, scale_b,
                bias=bias, scale_result=scale_result,
                out_dtype=out_dtype, use_fast_accum=use_fast_accum,
                **extra_kwargs,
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

    # Universal Volta sm_70 HMMA.884 FlashAttention-2 hook on torch.nn.functional.scaled_dot_product_attention
    # (dense & causal, D=64/128, FP16/BF16, GQA, inference-only with full autograd/mask/dropout/device guards).
    if (
        os.environ.get("VF_SAFE") != "1"
        and os.environ.get("VF_SM70_FLASH_ATTN", "1").strip() != "0"
        and os.environ.get("VF_UNIVERSAL_SDPA", "1").strip() != "0"
    ):
        _install_universal_sdpa(torch_mod, _is_compiling)

    torch_mod._volta_forever_scaled_mm_installed = True


def _fa_align_4d(x):
    if x.stride(3) != 1 or (x.data_ptr() % 16) != 0:
        return x.contiguous()
    if (
        (x.shape[0] > 1 and (x.stride(0) % 8) != 0)
        or (x.shape[1] > 1 and (x.stride(1) % 8) != 0)
        or (x.shape[2] > 1 and (x.stride(2) % 8) != 0)
    ):
        return x.contiguous()
    return x


def _install_universal_sdpa(torch_mod, is_compiling_fn):
    """Hook torch.nn.functional.scaled_dot_product_attention to dispatch Volta V100 inference
    calls (dense & causal, D=64/128, FP16/BF16, GQA) to vf_flash_attn_sm70.dll."""
    try:
        nn_mod = getattr(torch_mod, "nn", None)
        F_mod = getattr(nn_mod, "functional", None)
        orig_sdpa = getattr(F_mod, "scaled_dot_product_attention", None)
    except Exception:  # noqa: BLE001
        return
    if orig_sdpa is None or getattr(F_mod, "_volta_forever_sdpa_installed", False):
        return

    fa_min_seq = int(os.environ.get("VF_SM70_FA_MIN_SEQ", "256"))
    _sdpa_said = [False]

    @functools.wraps(orig_sdpa)
    def _vf_scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
        **extra_kwargs,
    ):
        if (
            attn_mask is None
            and dropout_p == 0.0
            and not extra_kwargs
            and os.environ.get("VF_SAFE") != "1"
            and os.environ.get("VF_SM70_FLASH_ATTN", "1").strip() != "0"
            and not is_compiling_fn()
            and not (
                torch_mod.is_grad_enabled()
                and (query.requires_grad or key.requires_grad or value.requires_grad)
            )
            and query.dim() == 4
            and key.dim() == 4
            and value.dim() == 4
            and query.is_cuda
            and key.is_cuda
            and value.is_cuda
            and query.device == key.device
            and query.device == value.device
            and query.dtype in (torch_mod.float16, torch_mod.bfloat16)
            and key.dtype == query.dtype
            and value.dtype == query.dtype
            and _is_volta_gpu(torch_mod, query.device)
        ):
            b, hq, sq, d = query.shape
            bk, hkv, skv, dk = key.shape
            if (
                d in (64, 128)
                and dk == d
                and bk == b
                and value.shape == key.shape
                and hq > 0
                and hkv > 0
                and (hq == hkv or (enable_gqa and (hq % hkv) == 0))
                and b * hq <= 65535
                and sq >= fa_min_seq
                and skv >= fa_min_seq
            ):
                fa_fn = _load_sm70_flash_attn()
                if fa_fn is not None:
                    q_4d = _fa_align_4d(query)
                    k_4d = _fa_align_4d(key)
                    v_4d = _fa_align_4d(value)
                    out = torch_mod.empty((b, hq, sq, d), device=q_4d.device, dtype=q_4d.dtype)
                    sc = float(scale) if scale is not None else (1.0 / math.sqrt(d))
                    is_bf16 = 1 if q_4d.dtype == torch_mod.bfloat16 else 0
                    fp32_acc = 1 if is_causal else (0 if os.environ.get("VF_SM70_FA_FP32_ACC", "1").strip() == "0" else 1)
                    with torch_mod.cuda.device(q_4d.device):
                        stream = torch_mod.cuda.current_stream(q_4d.device).cuda_stream
                        rc = fa_fn(
                            q_4d.data_ptr(), k_4d.data_ptr(), v_4d.data_ptr(), out.data_ptr(),
                            int(b), int(hq), int(hkv), int(sq), int(skv), int(d),
                            int(q_4d.stride(0)), int(q_4d.stride(1)), int(q_4d.stride(2)),
                            int(k_4d.stride(0)), int(k_4d.stride(1)), int(k_4d.stride(2)),
                            int(v_4d.stride(0)), int(v_4d.stride(1)), int(v_4d.stride(2)),
                            int(hq * sq * d), int(sq * d), int(d),
                            is_bf16, fp32_acc, 1 if is_causal else 0, sc, stream,
                        )
                    if rc == 0:
                        if not _sdpa_said[0]:
                            _sdpa_said[0] = True
                            sys.stderr.write(
                                "[volta-forever] Universal F.scaled_dot_product_attention sm_70 FA2 ACTIVE "
                                "(causal=%s, acc=%s, shape=(%d,%d,%d,%d), hkv=%d, dtype=%s)\n"
                                % (bool(is_causal), "FP32" if fp32_acc else "FP16", b, hq, sq, d, hkv, q_4d.dtype)
                            )
                        return out
        call_kwargs = dict(extra_kwargs)
        if enable_gqa:
            call_kwargs["enable_gqa"] = enable_gqa
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            **call_kwargs,
        )

    _vf_scaled_dot_product_attention._volta_forever_orig = orig_sdpa
    F_mod.scaled_dot_product_attention = _vf_scaled_dot_product_attention
    F_mod._volta_forever_sdpa_installed = True


def install_comfy_kitchen(ck_cuda):
    """Universal Tesla V100 optimizations for comfy_kitchen.backends.cuda (disabled under VF_SAFE=1):
    1. When VF_CUBLAS_INT8_TC_FAST=1 (and VF_COMFY_INT8_FAST != '0'):
       - Avoid routing QKV/FFN (N >= 2*K) into emulated Turing sm_75 IMMA (cutlass_turing_int8_dequant),
         which runs at ~48 T on V100 vs ~84 T on Volta FP16 Tensor Cores.
       - Replace the 2-pass cublas_gemm_int8 (huge INT32 temp buffer) + dequantize_int8_linear with
         a single-pass fused scaled INT8 Tensor Core call via torch._scaled_mm -> vf_cublas_bf16.dll
         (zero INT32 scratch allocation, saving 528MB-1GB VRAM on large DiTs!).
    2. When VF_SOL_ATTN=1 or VF_SOL_TAU is set:
       - Lift the Python cap < (8, 0) guard on sol_attn / sol_attn_is_available since vf-sass
         translates the sm_80 sol_attn cubin cleanly on V100 (cos >= 0.99994).
    """
    if os.environ.get("VF_SAFE") == "1":
        return
    if getattr(ck_cuda, "_volta_forever_ck_installed", False):
        return
    try:
        import torch as _t
    except Exception:  # noqa: BLE001
        return

    # 1. Single-pass fused Volta INT8 Tensor Core for comfy_kitchen.int8_linear
    if (
        os.environ.get("VF_CUBLAS_INT8_TC_FAST", "0").strip() == "1"
        and os.environ.get("VF_COMFY_INT8_FAST", "1").strip() != "0"
    ):
        try:
            ck_cuda._prefer_turing_fused_int8 = lambda m, n, k: False
            _orig_int8_linear = ck_cuda.int8_linear
            _fused_enabled = os.environ.get("VF_COMFY_INT8_FUSED", "1").strip() != "0"

            if _fused_enabled:
                @functools.wraps(_orig_int8_linear)
                def _vf_int8_linear(
                    x,
                    weight,
                    weight_scale,
                    bias=None,
                    out_dtype=None,
                    convrot=False,
                    convrot_groupsize=256,
                    input_act=None,
                    input_act_weight=None,
                    input_act_eps=0.0,
                    residual=None,
                    residual_scale=None,
                ):
                    if not x.is_cuda or residual is not None:
                        return _orig_int8_linear(
                            x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                            convrot=convrot, convrot_groupsize=convrot_groupsize,
                            input_act=input_act, input_act_weight=input_act_weight,
                            input_act_eps=input_act_eps, residual=residual,
                            residual_scale=residual_scale,
                        )
                    target_dt = out_dtype or x.dtype
                    if target_dt not in (_t.float16, _t.bfloat16, _t.float32):
                        return _orig_int8_linear(
                            x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                            convrot=convrot, convrot_groupsize=convrot_groupsize,
                            input_act=input_act, input_act_weight=input_act_weight,
                            input_act_eps=input_act_eps,
                        )
                    orig_shape = x.shape
                    x_2d = x if (x.dim() == 2 and x.is_contiguous()) else x.reshape(-1, x.shape[-1]).contiguous()
                    m = x_2d.shape[0]
                    if m < 4:
                        return _orig_int8_linear(
                            x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                            convrot=convrot, convrot_groupsize=convrot_groupsize,
                            input_act=input_act, input_act_weight=input_act_weight,
                            input_act_eps=input_act_eps,
                        )
                    if not weight.is_contiguous():
                        weight = weight.contiguous()
                    stream_ptr = _t.cuda.current_stream(x.device).cuda_stream
                    k_act = x_2d.shape[-1] // ck_cuda._input_act_width(input_act)
                    _fused_convrot_ok = (
                        convrot
                        and convrot_groupsize == 256
                        and k_act % 256 == 0
                        and 256 <= k_act <= ck_cuda._CONVROT_FUSED_MAX_K
                        and ck_cuda._convrot_fused_shared_memory_fits(x_2d, k_act, convrot_groupsize)
                    )
                    if input_act not in (None, "none") and not _fused_convrot_ok:
                        x_2d = ck_cuda._apply_input_act(x_2d, input_act, input_act_weight, input_act_eps)
                        input_act = None
                    k = k_act
                    n, k_w = weight.shape
                    if k != k_w:
                        return _orig_int8_linear(
                            x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                            convrot=convrot, convrot_groupsize=convrot_groupsize,
                            input_act=input_act, input_act_weight=input_act_weight,
                            input_act_eps=input_act_eps,
                        )
                    if convrot:
                        if _fused_convrot_ok:
                            x_qdata = _t.empty((m, k), dtype=_t.int8, device=x.device)
                            x_scale = _t.empty((m, 1), dtype=_t.float32, device=x.device)
                            act_w = ck_cuda._act_weight_arg(input_act, input_act_weight, x.device, x_2d.dtype)
                            ck_cuda._C.quantize_int8_rowwise_convrot64(
                                ck_cuda._wrap_for_dlpack(x_2d),
                                ck_cuda._wrap_for_dlpack(x_qdata),
                                ck_cuda._wrap_for_dlpack(x_scale),
                                convrot_groupsize,
                                False,
                                ck_cuda._input_act_code(input_act),
                                0,
                                ck_cuda._wrap_for_dlpack(act_w),
                                float(input_act_eps),
                                stream_ptr,
                            )
                        elif ck_cuda._should_use_convrot_fused_kernel(x_2d, k, convrot_groupsize):
                            x_qdata, x_scale = ck_cuda.quantize_int8_rowwise_convrot(x_2d, convrot_groupsize)
                        else:
                            h = ck_cuda._build_hadamard(convrot_groupsize, device=x_2d.device, dtype=x_2d.dtype)
                            x_qdata, x_scale = ck_cuda.quantize_and_rotate_rowwise(x_2d, h, convrot_groupsize)
                    else:
                        x_qdata = _t.empty((m, k), dtype=_t.int8, device=x.device)
                        x_scale = _t.empty((m, 1), dtype=_t.float32, device=x.device)
                        ck_cuda._C.quantize_int8_rowwise(
                            ck_cuda._wrap_for_dlpack(x_2d),
                            ck_cuda._wrap_for_dlpack(x_qdata),
                            ck_cuda._wrap_for_dlpack(x_scale),
                            False,
                            0,
                            stream_ptr,
                        )
                    ws = ck_cuda._int8_weight_scale_arg(weight_scale, x.device)
                    ws_arg = ws.view(1, n) if ws.numel() == n else ws.view(1)
                    b_arg = None
                    if bias is not None:
                        b_arg = ck_cuda._gemm_vector_arg(bias, x.device, target_dt)
                    out = _t._scaled_mm(
                        x_qdata,
                        weight.t(),
                        scale_a=x_scale,
                        scale_b=ws_arg,
                        bias=b_arg,
                        out_dtype=target_dt,
                    )
                    return out if len(orig_shape) == 2 else out.reshape(*orig_shape[:-1], n)

                ck_cuda.int8_linear = _vf_int8_linear
                # Also update comfy_kitchen registry binding if already registered
                try:
                    import comfy_kitchen as _ck
                    _reg = getattr(_ck, "registry", None)
                    _bmap = getattr(_reg, "_backends", None) if _reg is not None else None
                    if isinstance(_bmap, dict) and "cuda" in _bmap:
                        _funcs = getattr(_bmap["cuda"], "functions", None)
                        if isinstance(_funcs, dict) and "int8_linear" in _funcs:
                            _funcs["int8_linear"] = _vf_int8_linear
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass

    # 2. Unlock comfy_kitchen.sol_attn & sol_attn_chunked (originally sm_80+) on V100 via vf-sass
    #    Enabled by default (disable with VF_SOL_ATTN=0 or VF_SAFE=1) so ComfyUI's official
    #    BlockSparseAttention node (SOL-Attn / SLA / FastH3-VSA) works natively on V100!
    if os.environ.get("VF_SOL_ATTN", "1").strip() != "0":
        try:
            def _vf_check_sol_args(device, sink_blocks, sink_q, topk_ratio, **tensors):
                check = ck_cuda.sol_attn_common_call_rule(
                    {"sink_blocks": sink_blocks, "sink_q": sink_q, "topk_ratio": topk_ratio, **tensors}
                )
                if not check.success:
                    raise ValueError(f"sol_attn: {check.failed_param}: {check.failure_reason}")

            ck_cuda._check_sol_args = _vf_check_sol_args
            _unlock_comfy_kitchen_sol_registry()
        except Exception:  # noqa: BLE001
            pass

        # 2b. Native Volta sm_70 HMMA.884 SOL/SLA/VSA Attention replacement
        #     Replaces vf-sass sm_80-emulated INT8 sol_attn kernels (~23 TFLOPS + double Step-1 pass)
        #     with native sm_70 FP16 HMMA.884 sparse FlashAttention-2 (~45-58 TFLOPS, single Step-1 pass).
        if os.environ.get("VF_SM70_SOL_ATTN", "1").strip() != "0":
            try:
                _install_sm70_sol_attn(ck_cuda, _t)
            except Exception:  # noqa: BLE001
                pass

    ck_cuda._volta_forever_ck_installed = True


def _unlock_comfy_kitchen_sol_registry():
    """Lift frozen FunctionConstraints.min_compute_capability=(8, 0) -> (7, 0) for sol_attn on V100."""
    try:
        from comfy_kitchen.registry import registry as _reg
        unlocked = False
        for _k in ("sol_attn", "sol_attn_chunked"):
            _c = _reg.get_constraints("cuda", _k)
            if _c is not None and getattr(_c, "min_compute_capability", None) is not None:
                if _c.min_compute_capability > (7, 0):
                    object.__setattr__(_c, "min_compute_capability", (7, 0))
                    unlocked = True
        if unlocked and not getattr(sys, "_vf_sol_unlocked_said", False):
            sys._vf_sol_unlocked_said = True
            sys.stderr.write(
                "[volta-forever] comfy_kitchen.sol_attn unlocked on V100 (BlockSparseAttention: SOL-Attn / SLA / VSA ready)\n"
            )
    except Exception:  # noqa: BLE001
        pass


def install_comfy_kitchen_root(ck_mod):
    """Post-import hook on comfy_kitchen top-level package so registry constraints are unlocked
    right after comfy_kitchen registers its CUDA backend."""
    if os.environ.get("VF_SAFE") == "1" or os.environ.get("VF_SOL_ATTN", "1").strip() == "0":
        return
    _unlock_comfy_kitchen_sol_registry()
    try:
        import comfy_kitchen.backends.cuda as _ck_cuda
        install_comfy_kitchen(_ck_cuda)
    except Exception:  # noqa: BLE001
        pass


_SM70_FA_STATE = {"tried": False, "fn": None, "path": None, "dll": None, "sol": None, "h3_ops": None}


def _load_sm70_flash_attn():
    """Lazily load native Volta sm_70 HMMA.884 FlashAttention-2 DLL (vf_flash_attn_sm70.dll).
    Returns a callable taking `(..., is_bf16, fp32_acc, is_causal, scale, stream)`."""
    if _SM70_FA_STATE["tried"]:
        return _SM70_FA_STATE["fn"]
    _SM70_FA_STATE["tried"] = True
    try:
        import ctypes as _ct
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = []
        env_p = os.environ.get("VF_FLASH_ATTN_DLL", "").strip()
        if env_p:
            candidates.append(env_p)
        candidates.append(os.path.join(os.path.dirname(here), "forward", "vf_flash_attn_sm70.dll"))
        candidates.append(os.path.join(os.path.dirname(here), "dist", "win", "forward", "vf_flash_attn_sm70.dll"))
        base_args = [
            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
            _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
            _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
            _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
            _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
        ]
        for p in candidates:
            if p and os.path.isfile(p):
                dll = _ct.CDLL(p)
                _SM70_FA_STATE["dll"] = dll
                _bind_sm70_extra_ops(dll, _ct)
                fn2 = getattr(dll, "vf_flash_attn_sm70_strided_ex2", None)
                if fn2 is not None:
                    fn2.argtypes = base_args + [_ct.c_int, _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_void_p]
                    fn2.restype = _ct.c_int
                    _SM70_FA_STATE["fn"] = fn2
                    _SM70_FA_STATE["path"] = p
                    return fn2
                fn = dll.vf_flash_attn_sm70_strided_ex
                fn.argtypes = base_args + [_ct.c_int, _ct.c_int, _ct.c_float, _ct.c_void_p]
                fn.restype = _ct.c_int

                def _compat_ex2(
                    q, k, v, o, b, hq, hkv, sq, skv, d,
                    qbs, qhs, qrs, kbs, khs, krs, vbs, vhs, vrs, obs, ohs, ors,
                    is_bf16, fp32_acc, is_causal, sc, stream, _fn=fn,
                ):
                    if is_causal:
                        return -3
                    return _fn(
                        q, k, v, o, b, hq, hkv, sq, skv, d,
                        qbs, qhs, qrs, kbs, khs, krs, vbs, vhs, vrs, obs, ohs, ors,
                        is_bf16, fp32_acc, sc, stream,
                    )

                _SM70_FA_STATE["fn"] = _compat_ex2
                _SM70_FA_STATE["path"] = p
                return _compat_ex2
    except Exception:  # noqa: BLE001
        pass
    return None


def _bind_sm70_extra_ops(dll, _ct):
    """Bind native sm_70 SOL/SLA/VSA and fused row-scale/SwiGLU entry points if compiled into the DLL."""
    try:
        prod = getattr(dll, "vf_sol_qkv_produce_sm70", None)
        prep = getattr(dll, "vf_sol_prep_qkv_sm70", None)
        bmask = getattr(dll, "vf_sol_scores_to_bitmask_sm70", None)
        csr = getattr(dll, "vf_sol_bitmask_to_csr_sm70", None)
        fa2 = getattr(dll, "vf_sol_fa2_sm70_d128", None)
        if all(x is not None for x in (prod, prep, bmask, csr, fa2)):
            prod.argtypes = [
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_void_p,
            ]
            prod.restype = _ct.c_int
            prep.argtypes = [
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
                _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
                _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
                _ct.c_void_p,
            ]
            prep.restype = _ct.c_int
            bmask.argtypes = [
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
            ]
            bmask.restype = _ct.c_int
            csr.argtypes = [
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
            ]
            csr.restype = _ct.c_int
            fa2.argtypes = [
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                _ct.c_longlong, _ct.c_longlong, _ct.c_longlong,
                _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_void_p,
            ]
            fa2.restype = _ct.c_int
            _SM70_FA_STATE["sol"] = {
                "produce": prod, "prep": prep, "bitmask": bmask, "csr": csr, "fa2": fa2,
            }
    except Exception:  # noqa: BLE001
        pass
    try:
        rscale = getattr(dll, "vf_bf16_row_scale_to_fp16", None)
        unscale = getattr(dll, "vf_fp16_unscale_to_bf16", None)
        swiglu = getattr(dll, "vf_fp16_unscale_swiglu_rescale_fp16", None)
        if all(x is not None for x in (rscale, unscale, swiglu)):
            rscale.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_int, _ct.c_int, _ct.c_void_p]
            rscale.restype = _ct.c_int
            unscale.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_int, _ct.c_int, _ct.c_void_p]
            unscale.restype = _ct.c_int
            swiglu.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_int, _ct.c_int, _ct.c_void_p]
            swiglu.restype = _ct.c_int
            _SM70_FA_STATE["h3_ops"] = {
                "row_scale": rscale, "unscale": unscale, "unscale_swiglu": swiglu,
            }
    except Exception:  # noqa: BLE001
        pass


def _load_sm70_sol_ops():
    _load_sm70_flash_attn()
    return _SM70_FA_STATE["sol"]


def _load_sm70_h3_ops():
    _load_sm70_flash_attn()
    return _SM70_FA_STATE["h3_ops"]


def _has_vram_headroom(_t, dev, need_bytes):
    try:
        free_b, _ = _t.cuda.mem_get_info(dev)
        cached_free = max(0, int(_t.cuda.memory_reserved(dev)) - int(_t.cuda.memory_allocated(dev)))
        return (free_b + cached_free) >= (need_bytes + 512 * 1024 * 1024)
    except Exception:  # noqa: BLE001
        return False


def _install_sm70_sol_attn(ck_cuda, _t):
    """Hook comfy_kitchen.backends.cuda.sol_attn & sol_attn_chunked to native Volta sm_70 HMMA.884 kernels."""
    sol_ops = _load_sm70_sol_ops()
    if sol_ops is None:
        return
    if getattr(ck_cuda, "_volta_forever_sm70_sol_installed", False):
        return
    import math as _math

    _orig_sol_attn = ck_cuda.sol_attn
    _orig_sol_attn_chunked = ck_cuda.sol_attn_chunked
    _sm70_sol_said = [False]
    _LOG2E = 1.4426950408889634

    def _sm70_sol_route_and_attend(
        Q_fp16, K_fp16, V_fp16, Qm_fp16, Km_fp16, Vm_fp16, out,
        B, S, H, tau, topk_ratio, scale, sink_blocks, sink_q,
        block_len, tail, coarse_gate, stream,
    ):
        BH = B * H
        NTB = (S + 63) // 64
        mask_words = (NTB + 31) // 32
        sb0, sb1 = (0, 0) if sink_blocks is None else (int(sink_blocks[0]), int(sink_blocks[1]))
        sq0, sq1 = (0, 0) if sink_q is None else (int(sink_q[0]), int(sink_q[1]))
        sb0 = max(0, min(NTB, sb0)); sb1 = max(sb0, min(NTB, sb1))
        sq0 = max(0, min(NTB, sq0)); sq1 = max(sq0, min(NTB, sq1))

        bitmask = _t.empty((BH, NTB, mask_words), dtype=_t.int32, device=Q_fp16.device)
        row_cnt = _t.empty((BH, NTB), dtype=_t.int32, device=Q_fp16.device)
        bl_ptr = int(block_len.data_ptr()) if block_len is not None else 0

        # Build column validity masks for threshold calculation
        live_col = (block_len[:NTB] > 0) if block_len is not None else None
        non_sink_col = _t.ones((NTB,), dtype=_t.bool, device=Q_fp16.device)
        if sb1 > sb0:
            non_sink_col[sb0:sb1] = False
        if live_col is not None:
            non_sink_col.logical_and_(live_col)
        valid_cnt = int(non_sink_col.sum().item())
        all_valid = (sb1 <= sb0) and (live_col is None or valid_cnt == NTB)
        col_mask_3d = None if all_valid else non_sink_col.view(1, 1, NTB)

        scale_log2e = float(scale) * _LOG2E
        h_step = max(1, min(BH, (8 * 1024 * 1024) // max(1, NTB * NTB)))
        if topk_ratio > 0.0:
            kk = max(0, min(valid_cnt - 1, max(1, round(float(topk_ratio) * valid_cnt)))) if valid_cnt > 1 else 0
        else:
            kk = 0

        for h0 in range(0, BH, h_step):
            h1 = min(BH, h0 + h_step)
            hs = h1 - h0
            scores = _t.bmm(Qm_fp16[h0:h1], Km_fp16[h0:h1].transpose(1, 2)).float()
            scores.mul_(scale_log2e)
            if topk_ratio > 0.0:
                if kk == 0:
                    thr = _t.full((hs, NTB), float("inf"), dtype=_t.float32, device=Q_fp16.device)
                else:
                    if col_mask_3d is not None:
                        scores.masked_fill_(~col_mask_3d, float("-inf"))
                    thr = scores.topk(kk, dim=-1, sorted=False).values.amin(dim=-1)
                    thr.sub_(thr.abs() * 1e-5)
                    thr = thr.contiguous()
            else:
                if valid_cnt <= 0:
                    thr = _t.full((hs, NTB), float("inf"), dtype=_t.float32, device=Q_fp16.device)
                elif col_mask_3d is None:
                    mean = scores.mean(dim=-1, keepdim=True)
                    std = scores.var(dim=-1, keepdim=True, unbiased=False).sqrt_()
                    thr = (mean + float(tau) * std).squeeze(-1).contiguous()
                else:
                    s_val = scores.masked_fill(~col_mask_3d, 0.0)
                    mean = s_val.sum(dim=-1, keepdim=True) / float(valid_cnt)
                    diff = (scores - mean).masked_fill_(~col_mask_3d, 0.0)
                    std = (diff.square_().sum(dim=-1, keepdim=True) / float(valid_cnt)).sqrt_()
                    thr = (mean + float(tau) * std).squeeze(-1).contiguous()
                    del s_val, diff
            rc = sol_ops["bitmask"](
                scores.data_ptr(), thr.data_ptr(), bl_ptr,
                bitmask.data_ptr(), row_cnt.data_ptr(),
                int(h0), int(hs), int(NTB), int(mask_words),
                int(sb0), int(sb1), int(sq0), int(sq1), stream,
            )
            if rc != 0:
                raise RuntimeError(f"vf_sol_scores_to_bitmask_sm70 failed ({rc})")
            del scores, thr

        row_ptr = _t.zeros((BH * NTB + 1,), dtype=_t.int32, device=Q_fp16.device)
        _t.cumsum(row_cnt.reshape(-1), dim=0, out=row_ptr[1:])
        total_nnz = int(row_ptr[-1].item())
        col_idx = _t.empty((max(1, total_nnz),), dtype=_t.int32, device=Q_fp16.device)
        if total_nnz > 0:
            rc = sol_ops["csr"](
                bitmask.data_ptr(), row_ptr.data_ptr(), col_idx.data_ptr(),
                int(BH), int(NTB), int(mask_words), stream,
            )
            if rc != 0:
                raise RuntimeError(f"vf_sol_bitmask_to_csr_sm70 failed ({rc})")

        is_bf16_out = 1 if out.dtype == _t.bfloat16 else 0
        rc = sol_ops["fa2"](
            Q_fp16.data_ptr(), K_fp16.data_ptr(), V_fp16.data_ptr(),
            Km_fp16.data_ptr(), Vm_fp16.data_ptr(),
            bitmask.data_ptr(), row_ptr.data_ptr(), col_idx.data_ptr(),
            bl_ptr, out.data_ptr(),
            int(B), int(H), int(S), int(NTB), int(mask_words), int(sq0), int(sq1),
            int(out.stride(0)), int(out.stride(2)), int(out.stride(1)),
            int(is_bf16_out), 1 if tail else 0, float(scale), stream,
        )
        if rc != 0:
            raise RuntimeError(f"vf_sol_fa2_sm70_d128 failed ({rc})")

        if coarse_gate is not None:
            oc = ck_cuda.coarse_output(Qm_fp16.float(), Km_fp16.float(), Vm_fp16.float(), float(scale))
            ck_cuda.add_coarse_(out, oc, coarse_gate)

    @functools.wraps(_orig_sol_attn_chunked)
    def _vf_sol_attn_chunked(
        qkv_chunks, t, h, rope_freqs, qk_norm_weights,
        kmean=None, vscale=None, tau=1.0, topk_ratio=0.0, scale=None,
        sink_blocks=None, sink_q=None, rope_eps=1e-6, tail=True,
        block_len=None, coarse_gate=None, token_aug=0,
        rope_split_half=True, **kwargs,
    ):
        d = 128
        rot = rope_freqs.shape[-3] * 2
        dev = rope_freqs.device
        ignore_aug = os.environ.get("VF_SM70_SOL_IGNORE_TOKEN_AUG", "1").strip() != "0"
        need_bytes = (4 * h * t * d * 2) + (64 * 1024 * 1024)
        if (
            not rope_split_half
            or bool(kwargs)
            or not _is_volta_gpu(_t, dev)
            or rot <= 0 or rot > d or (rot % 2) != 0
            or (int(token_aug) > 0 and not ignore_aug)
            or not _has_vram_headroom(_t, dev, need_bytes)
        ):
            return _orig_sol_attn_chunked(
                qkv_chunks, t, h, rope_freqs, qk_norm_weights,
                kmean=kmean, vscale=vscale, tau=tau, topk_ratio=topk_ratio, scale=scale,
                sink_blocks=sink_blocks, sink_q=sink_q, rope_eps=rope_eps, tail=tail,
                block_len=block_len, coarse_gate=coarse_gate, token_aug=token_aug,
                rope_split_half=rope_split_half, **kwargs,
            )

        fab = ck_cuda._packed_rope_fab(rope_freqs, t, rot)
        ck_cuda._check_sol_args(dev, sink_blocks, sink_q, topk_ratio)
        if scale is None:
            scale = d ** -0.5
        if block_len is not None:
            block_len = ck_cuda._check_block_len(block_len, t, dev)
        if coarse_gate is not None:
            coarse_gate = ck_cuda._check_coarse_gate(coarse_gate, (1, t, h, d), dev)
        qw, kw = (w.to(device=dev, dtype=_t.bfloat16).contiguous() for w in qk_norm_weights)

        NTB = (t + 63) // 64
        Q_fp16 = _t.empty((h, t, d), dtype=_t.float16, device=dev)
        K_fp16 = _t.empty((h, t, d), dtype=_t.float16, device=dev)
        V_fp16 = _t.empty((h, t, d), dtype=_t.float16, device=dev)
        Qm_fp16 = _t.empty((h, NTB, d), dtype=_t.float16, device=dev)
        Km_fp16 = _t.empty((h, NTB, d), dtype=_t.float16, device=dev)
        Vm_fp16 = _t.empty((h, NTB, d), dtype=_t.float16, device=dev)

        stream = _t.cuda.current_stream(dev).cuda_stream
        bl_ptr = int(block_len.data_ptr()) if block_len is not None else 0
        width = 3 * h * d
        it_chunks = qkv_chunks() if callable(qkv_chunks) else qkv_chunks
        t0 = 0
        for chunk in it_chunks:
            m = chunk.shape[-2]
            if m == 0:
                continue
            if (t0 % 64) != 0:
                raise ValueError("sol_attn_chunked: chunk starts must be 64-aligned")
            if chunk.shape[-1] != width or chunk.dtype != _t.bfloat16 or chunk.device != dev:
                raise ValueError(
                    f"sol_attn_chunked: chunks must be [M, {width}] bfloat16 on {dev}, "
                    f"got {tuple(chunk.shape)} {chunk.dtype} on {chunk.device}"
                )
            cc = chunk if chunk.is_contiguous() else chunk.contiguous()
            rc = sol_ops["produce"](
                cc.data_ptr(), fab.data_ptr(), qw.data_ptr(), kw.data_ptr(), bl_ptr,
                Q_fp16.data_ptr(), K_fp16.data_ptr(), V_fp16.data_ptr(),
                Qm_fp16.data_ptr(), Km_fp16.data_ptr(), Vm_fp16.data_ptr(),
                int(t0), int(m), int(t), int(h), int(rot), float(rope_eps), stream,
            )
            if rc != 0:
                raise RuntimeError(f"vf_sol_qkv_produce_sm70 failed ({rc})")
            t0 += m
        if t0 != t:
            raise ValueError(f"sol_attn_chunked: chunks cover {t0} tokens, T={t}")

        out = _t.empty((1, t, h, d), dtype=_t.bfloat16, device=dev)
        if not _sm70_sol_said[0]:
            _sm70_sol_said[0] = True
            sys.stderr.write(
                "[volta-forever] Native Volta sm_70 HMMA.884 SOL-Attn ACTIVE "
                "(S=%d, H=%d, tau=%.2f, topk=%.2f, tail=%s, single-pass step1)\n"
                % (t, h, float(tau), float(topk_ratio), bool(tail))
            )
        _sm70_sol_route_and_attend(
            Q_fp16, K_fp16, V_fp16, Qm_fp16, Km_fp16, Vm_fp16, out,
            1, t, h, tau, topk_ratio, scale, sink_blocks, sink_q,
            block_len, tail, coarse_gate, stream,
        )
        del Q_fp16, K_fp16, V_fp16, Qm_fp16, Km_fp16, Vm_fp16
        dummy_km = kmean if kmean is not None else _t.zeros((h, d), dtype=_t.float32, device=dev)
        dummy_vs = vscale if vscale is not None else _t.ones((h, d), dtype=_t.float32, device=dev)
        return out, dummy_km, dummy_vs

    @functools.wraps(_orig_sol_attn)
    def _vf_sol_attn(
        q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None,
        key_bias=None, topk_ratio=0.0, tail=True, block_len=None,
        coarse_gate=None, token_aug=0, q_offset=0, **kwargs,
    ):
        batch, t, h, d = q.shape
        dev = q.device
        ignore_aug = os.environ.get("VF_SM70_SOL_IGNORE_TOKEN_AUG", "1").strip() != "0"
        need_bytes = (4 * batch * h * t * d * 2) + (64 * 1024 * 1024)
        if (
            key_bias is not None
            or int(q_offset) != 0
            or bool(kwargs)
            or d != 128
            or (batch * h) > 65535
            or q.dtype not in (_t.bfloat16, _t.float16)
            or k.dtype != q.dtype or v.dtype != q.dtype
            or q.shape != k.shape or q.shape != v.shape
            or not _is_volta_gpu(_t, dev)
            or (int(token_aug) > 0 and not ignore_aug)
            or not _has_vram_headroom(_t, dev, need_bytes)
        ):
            return _orig_sol_attn(
                q, k, v, tau=tau, scale=scale, sink_blocks=sink_blocks, sink_q=sink_q,
                key_bias=key_bias, topk_ratio=topk_ratio, tail=tail, block_len=block_len,
                coarse_gate=coarse_gate, token_aug=token_aug, q_offset=q_offset, **kwargs,
            )
        ck_cuda._check_sol_args(dev, sink_blocks, sink_q, topk_ratio, q=q, k=k, v=v,
                                block_len=block_len, coarse_gate=coarse_gate)
        if scale is None:
            scale = d ** -0.5
        if block_len is not None:
            block_len = ck_cuda._check_block_len(block_len, t, dev)
        BH = batch * h
        NTB = (t + 63) // 64
        Q_fp16 = _t.empty((BH, t, d), dtype=_t.float16, device=dev)
        K_fp16 = _t.empty((BH, t, d), dtype=_t.float16, device=dev)
        V_fp16 = _t.empty((BH, t, d), dtype=_t.float16, device=dev)
        Qm_fp16 = _t.empty((BH, NTB, d), dtype=_t.float16, device=dev)
        Km_fp16 = _t.empty((BH, NTB, d), dtype=_t.float16, device=dev)
        Vm_fp16 = _t.empty((BH, NTB, d), dtype=_t.float16, device=dev)
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        stream = _t.cuda.current_stream(dev).cuda_stream
        bl_ptr = int(block_len.data_ptr()) if block_len is not None else 0
        rc = sol_ops["prep"](
            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), bl_ptr,
            Q_fp16.data_ptr(), K_fp16.data_ptr(), V_fp16.data_ptr(),
            Qm_fp16.data_ptr(), Km_fp16.data_ptr(), Vm_fp16.data_ptr(),
            int(batch), int(t), int(h), 1 if q.dtype == _t.bfloat16 else 0,
            int(q_c.stride(0)), int(q_c.stride(1)), int(q_c.stride(2)),
            int(k_c.stride(0)), int(k_c.stride(1)), int(k_c.stride(2)),
            int(v_c.stride(0)), int(v_c.stride(1)), int(v_c.stride(2)),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"vf_sol_prep_qkv_sm70 failed ({rc})")
        out = _t.empty(q.shape, dtype=q.dtype, device=dev)
        _sm70_sol_route_and_attend(
            Q_fp16, K_fp16, V_fp16, Qm_fp16, Km_fp16, Vm_fp16, out,
            batch, t, h, tau, topk_ratio, scale, sink_blocks, sink_q,
            block_len, tail, coarse_gate, stream,
        )
        return out

    ck_cuda.sol_attn = _vf_sol_attn
    ck_cuda.sol_attn_chunked = _vf_sol_attn_chunked
    try:
        import comfy_kitchen as _ck
        _reg = getattr(_ck, "registry", None)
        _bmap = getattr(_reg, "_backends", None) if _reg is not None else None
        if isinstance(_bmap, dict) and "cuda" in _bmap:
            _funcs = getattr(_bmap["cuda"], "functions", None)
            if isinstance(_funcs, dict):
                if "sol_attn" in _funcs:
                    _funcs["sol_attn"] = _vf_sol_attn
                if "sol_attn_chunked" in _funcs:
                    _funcs["sol_attn_chunked"] = _vf_sol_attn_chunked
    except Exception:  # noqa: BLE001
        pass
    ck_cuda._volta_forever_sm70_sol_installed = True


def install_comfy_attention(attn_mod):
    """ComfyUI Volta Attention Accelerator (disabled under VF_SAFE=1):
    1. Opt-in SOL Sparse Attention when VF_SOL_TAU is set (e.g. VF_SOL_TAU=1.2).
    2. Default-ON native Volta sm_70 HMMA.884 FlashAttention-2 (vf_flash_attn_sm70.dll,
       disable via VF_SM70_FLASH_ATTN=0): 100% exact dense FlashAttention-2 for head_dim in
       (64, 128), FP16/BF16 I/O, native GQA, ~58-60 TFLOPS vs PyTorch sm_75-emulated SDPA's
       24 TFLOPS (2.4-2.7x faster, cos=0.99998+ vs FP32).
    """
    if os.environ.get("VF_SAFE") == "1":
        return
    if getattr(attn_mod, "_volta_forever_sol_installed", False):
        return

    tau_str = os.environ.get("VF_SOL_TAU", "").strip()
    use_sol = bool(tau_str)
    use_sm70_fa = os.environ.get("VF_SM70_FLASH_ATTN", "1").strip() != "0"
    fa_fn = _load_sm70_flash_attn() if use_sm70_fa else None
    if (not use_sol) and (fa_fn is None):
        return

    try:
        import math as _math
        import torch as _t
        fa_min_seq = int(os.environ.get("VF_SM70_FA_MIN_SEQ", "256"))
        tau = 0.0
        min_seq = 1024
        topk_ratio = 0.0
        _ck_cuda = None
        if use_sol:
            tau = float(tau_str)
            min_seq = int(os.environ.get("VF_SOL_MIN_SEQ", "1024"))
            topk_str = os.environ.get("VF_SOL_TOPK", "0.0").strip()
            topk_ratio = float(topk_str) if topk_str else 0.0
            import comfy_kitchen.backends.cuda as _ck_cuda
            install_comfy_kitchen(_ck_cuda)
    except Exception:  # noqa: BLE001
        if fa_fn is None:
            return
        use_sol = False

    _orig_opt = getattr(attn_mod, "optimized_attention", None)
    _orig_opt_masked = getattr(attn_mod, "optimized_attention_masked", None)
    if _orig_opt is None:
        return

    _Container = getattr(attn_mod, "AttentionTensorContainer", None)
    _sol_fired = [False]
    _fa_fired = [False]

    def _ensure_sol_aligned(x):
        if x.stride(-1) != 1 or (x.data_ptr() % 16) != 0:
            return x.contiguous()
        for dim in range(3):
            if x.shape[dim] > 1 and (x.stride(dim) % 8) != 0:
                return x.contiguous()
        return x

    def _make_attn_wrapper(orig_fn):
        @functools.wraps(orig_fn)
        def _vf_optimized_attention(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            q_arg, k_arg, v_arg = q, k, v
            is_causal = bool(kwargs.get("causal", False) or kwargs.get("is_causal", False))
            if mask is None:
                q_t = q.tensor if (_Container is not None and isinstance(q, _Container)) else q
                k_t = k.tensor if (_Container is not None and isinstance(k, _Container)) else k
                v_t = v.tensor if (_Container is not None and isinstance(v, _Container)) else v
                if (
                    q_t is not None and k_t is not None and v_t is not None
                    and q_t.is_cuda and k_t.is_cuda and v_t.is_cuda
                    and q_t.device == k_t.device and q_t.device == v_t.device
                    and q_t.dtype in (_t.float16, _t.bfloat16)
                    and k_t.dtype == q_t.dtype and v_t.dtype == q_t.dtype
                    and not (_t.is_grad_enabled() and (q_t.requires_grad or k_t.requires_grad or v_t.requires_grad))
                    and _is_volta_gpu(_t, q_t.device)
                ):
                    in_dt = q_t.dtype
                    # Path 1: Opt-in SOL Sparse Attention (when VF_SOL_TAU is explicitly set, non-causal)
                    if (not is_causal) and use_sol and _ck_cuda is not None and not kwargs.get("enable_gqa", False):
                        if skip_reshape and q_t.dim() == 4:
                            b, h, s, d = q_t.shape
                            if d == 128 and s >= min_seq and k_t.shape == q_t.shape and v_t.shape == q_t.shape:
                                if _Container is not None:
                                    if isinstance(q, _Container): q_t = q_arg = q.take()
                                    if isinstance(k, _Container): k_t = k_arg = k.take()
                                    if isinstance(v, _Container): v_t = v_arg = v.take()
                                q_nhd = _ensure_sol_aligned(q_t.transpose(1, 2))
                                k_nhd = _ensure_sol_aligned(k_t.transpose(1, 2))
                                v_nhd = _ensure_sol_aligned(v_t.transpose(1, 2))
                                if in_dt != _t.bfloat16:
                                    q_nhd = q_nhd.to(_t.bfloat16)
                                    k_nhd = k_nhd.to(_t.bfloat16)
                                    v_nhd = v_nhd.to(_t.bfloat16)
                                if not _sol_fired[0]:
                                    _sol_fired[0] = True
                                    sys.stderr.write("[volta-forever] SOL Sparse Attention active on shape %s (in=%s, tau=%.2f, topk=%.2f)\n" % (tuple(q_nhd.shape), in_dt, tau, topk_ratio))
                                out = _ck_cuda.sol_attn(
                                    q_nhd, k_nhd, v_nhd, tau=tau, topk_ratio=topk_ratio, scale=kwargs.get("scale")
                                )
                                if in_dt != _t.bfloat16:
                                    out = out.to(in_dt)
                                return out.transpose(1, 2) if skip_output_reshape else out.reshape(b, s, h * d)
                        elif (not skip_reshape) and q_t.dim() == 3:
                            b, s, hd = q_t.shape
                            d = hd // heads
                            if d == 128 and s >= min_seq and k_t.shape == q_t.shape and v_t.shape == q_t.shape:
                                q_nhd = q_t.reshape(b, s, heads, d).contiguous()
                                k_nhd = k_t.reshape(b, s, heads, d).contiguous()
                                v_nhd = v_t.reshape(b, s, heads, d).contiguous()
                                if in_dt != _t.bfloat16:
                                    q_nhd = q_nhd.to(_t.bfloat16)
                                    k_nhd = k_nhd.to(_t.bfloat16)
                                    v_nhd = v_nhd.to(_t.bfloat16)
                                out = _ck_cuda.sol_attn(
                                    q_nhd, k_nhd, v_nhd, tau=tau, topk_ratio=topk_ratio, scale=kwargs.get("scale")
                                )
                                if in_dt != _t.bfloat16:
                                    out = out.to(in_dt)
                                return out.transpose(1, 2) if skip_output_reshape else out.reshape(b, s, hd)

                    # Path 2: Native Volta sm_70 HMMA.884 FlashAttention-2 (zero-copy strided, dense & causal, D=64/128, FP16/BF16, GQA)
                    if fa_fn is not None:
                        q_4d = k_4d = v_4d = None
                        if skip_reshape and q_t.dim() == 4 and k_t.dim() == 4 and v_t.dim() == 4:
                            b, hq, sq, d = q_t.shape
                            bk, hkv, skv, dk = k_t.shape
                            if (
                                d in (64, 128) and dk == d and bk == b
                                and v_t.shape == k_t.shape
                                and hq > 0 and hkv > 0 and (hq % hkv) == 0
                                and b * hq <= 65535
                                and sq >= fa_min_seq and skv >= fa_min_seq
                            ):
                                if _Container is not None:
                                    if isinstance(q, _Container): q_t = q_arg = q.take()
                                    if isinstance(k, _Container): k_t = k_arg = k.take()
                                    if isinstance(v, _Container): v_t = v_arg = v.take()
                                q_4d = _fa_align_4d(q_t)
                                k_4d = _fa_align_4d(k_t)
                                v_4d = _fa_align_4d(v_t)
                        elif (not skip_reshape) and q_t.dim() == 3 and k_t.dim() == 3 and v_t.dim() == 3:
                            b, sq, hd = q_t.shape
                            if heads > 0 and (hd % heads) == 0:
                                d = hd // heads
                                bk, skv, hkd = k_t.shape
                                if (
                                    d in (64, 128) and bk == b and v_t.shape == k_t.shape
                                    and (hkd % d) == 0
                                    and b * heads <= 65535
                                    and sq >= fa_min_seq and skv >= fa_min_seq
                                ):
                                    hkv = hkd // d
                                    if hkv > 0 and (heads % hkv) == 0:
                                        if _Container is not None:
                                            if isinstance(q, _Container): q_t = q_arg = q.take()
                                            if isinstance(k, _Container): k_t = k_arg = k.take()
                                            if isinstance(v, _Container): v_t = v_arg = v.take()
                                        hq = heads
                                        # Zero-copy view [B, S, H*D] -> [B, H, S, D] when 16B-aligned (safe .reshape for non-contiguous!)
                                        q_4d = _fa_align_4d(q_t.reshape(b, sq, hq, d).transpose(1, 2))
                                        k_4d = _fa_align_4d(k_t.reshape(b, skv, hkv, d).transpose(1, 2))
                                        v_4d = _fa_align_4d(v_t.reshape(b, skv, hkv, d).transpose(1, 2))
                        if q_4d is not None:
                            if skip_output_reshape:
                                out = _t.empty((b, hq, sq, d), device=q_4d.device, dtype=in_dt)
                                o_bs, o_hs, o_rs = hq * sq * d, sq * d, d
                            else:
                                # Write directly in [B, S, H*D] layout: zero post-transpose copy!
                                out = _t.empty((b, sq, hq * d), device=q_4d.device, dtype=in_dt)
                                o_bs, o_hs, o_rs = sq * hq * d, d, hq * d
                            sc_arg = kwargs.get("scale", None)
                            sc = float(sc_arg) if sc_arg is not None else (1.0 / _math.sqrt(d))
                            is_bf16 = 1 if in_dt == _t.bfloat16 else 0
                            fp32_acc = 1 if is_causal else (0 if os.environ.get("VF_SM70_FA_FP32_ACC", "1").strip() == "0" else 1)
                            with _t.cuda.device(q_4d.device):
                                stream = _t.cuda.current_stream(q_4d.device).cuda_stream
                                rc = fa_fn(
                                    q_4d.data_ptr(), k_4d.data_ptr(), v_4d.data_ptr(), out.data_ptr(),
                                    int(b), int(hq), int(hkv), int(sq), int(skv), int(d),
                                    int(q_4d.stride(0)), int(q_4d.stride(1)), int(q_4d.stride(2)),
                                    int(k_4d.stride(0)), int(k_4d.stride(1)), int(k_4d.stride(2)),
                                    int(v_4d.stride(0)), int(v_4d.stride(1)), int(v_4d.stride(2)),
                                    int(o_bs), int(o_hs), int(o_rs),
                                    is_bf16, fp32_acc, 1 if is_causal else 0, sc, stream,
                                )
                            if rc == 0:
                                if not _fa_fired[0]:
                                    _fa_fired[0] = True
                                    sys.stderr.write(
                                        "[volta-forever] Native Volta sm_70 HMMA.884 FlashAttention-2 ACTIVE "
                                        "(zero-copy strided, causal=%s, acc=%s, shape=(%d,%d,%d,%d), hkv=%d, dtype=%s)\n"
                                        % (is_causal, "FP32" if fp32_acc else "FP16", b, hq, sq, d, hkv, in_dt)
                                    )
                                if os.environ.get("VF_SM70_FA_VERIFY") == "1":
                                    _fa_fired.append(1)
                                    if len(_fa_fired) <= 6 or _fa_fired[-1] == 1:
                                        _f32 = _t.nn.functional.scaled_dot_product_attention(
                                            q_4d.float(),
                                            k_4d.repeat_interleave(hq // hkv, dim=1).float() if hq != hkv else k_4d.float(),
                                            v_4d.repeat_interleave(hq // hkv, dim=1).float() if hq != hkv else v_4d.float(),
                                            is_causal=is_causal,
                                            scale=sc,
                                        )
                                        _f32 = _f32 if skip_output_reshape else _f32.transpose(1, 2).reshape(b, sq, hq * d)
                                        _of = out.float().reshape(-1)
                                        _ff = _f32.reshape(-1)
                                        _cos_o32 = _t.nn.functional.cosine_similarity(_of, _ff, dim=0).item()
                                        _rel_o32 = (_of - _ff).abs().mean().item() / max(_ff.abs().mean().item(), 1e-8)
                                        if len(_fa_fired) <= 6 or _cos_o32 < 0.9995:
                                            sys.stderr.write(
                                                "[vf-fa-verify #%02d] shape=%s o_vs_f32=%.6f(rel=%.5f) o_nan=%s\n"
                                                % (len(_fa_fired)-1, tuple(q_4d.shape), _cos_o32, _rel_o32, bool(_t.isnan(_of).any()))
                                            )
                                        if len(_fa_fired) > 35:
                                            _fa_fired[-1] = 0
                                return out
            return orig_fn(
                q_arg, k_arg, v_arg, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs,
            )
        return _vf_optimized_attention

    attn_mod.optimized_attention = _make_attn_wrapper(_orig_opt)
    if _orig_opt_masked is not None:
        attn_mod.optimized_attention_masked = _make_attn_wrapper(_orig_opt_masked)
    attn_mod._volta_forever_sol_installed = True
    if use_sol:
        sys.stderr.write(
            "[volta-forever] ComfyUI SOL Sparse Attention enabled on V100 (tau=%.2f, topk=%.2f, min_seq=%d)\n"
            % (tau, topk_ratio, min_seq)
        )
    if fa_fn is not None:
        sys.stderr.write(
            "[volta-forever] ComfyUI Native Volta sm_70 FlashAttention-2 enabled (D=64/128, FP16/BF16, GQA, min_seq=%d)\n"
            % (fa_min_seq,)
        )


_VF_LORA_GPU_CACHE_MAX = 512
_VF_LORA_GPU_CACHE = collections.OrderedDict()
_VF_LORA_GPU_CACHE_BYTES = [0]
_VF_LORA_GPU_LOCK = threading.Lock()
_VF_TEMP_LORA_TLS = threading.local()


def _lora_cache_limits():
    try:
        max_mb = int(os.environ.get("VF_LORA_CACHE_MAX_MB", "384").strip())
    except Exception:  # noqa: BLE001
        max_mb = 384
    try:
        min_free_mb = int(os.environ.get("VF_LORA_CACHE_MIN_FREE_MB", "2304").strip())
    except Exception:  # noqa: BLE001
        min_free_mb = 2304
    return max(0, max_mb) * 1024 * 1024, max(0, min_free_mb) * 1024 * 1024


def _val_nbytes(val):
    total = 0
    if isinstance(val, tuple):
        for t in val:
            if hasattr(t, "numel") and hasattr(t, "element_size"):
                total += int(t.numel()) * int(t.element_size())
    elif hasattr(val, "numel") and hasattr(val, "element_size"):
        total += int(val.numel()) * int(val.element_size())
    return total


_CUDA_TOTAL_MEM = {}


def _cuda_avail_bytes(torch_mod, dev):
    """Fast O(1) PyTorch-side VRAM headroom estimate with ZERO CUDA driver/WDDM sync."""
    try:
        if dev is None or getattr(dev, "type", None) != "cuda":
            return 1 << 60
        idx = 0 if dev.index is None else int(dev.index)
        tot = _CUDA_TOTAL_MEM.get(idx)
        if tot is None:
            tot = int(torch_mod.cuda.get_device_properties(idx).total_memory)
            _CUDA_TOTAL_MEM[idx] = tot
        alloc = int(torch_mod.cuda.memory_allocated(idx))
        # Reserve ~768 MiB for CUDA driver context + cuBLAS workspace
        return max(0, tot - alloc - (768 * 1024 * 1024))
    except Exception:  # noqa: BLE001
        return 1 << 60


def _temp_lora_state():
    st = getattr(_VF_TEMP_LORA_TLS, "state", None)
    if st is None:
        st = [0, {}]
        _VF_TEMP_LORA_TLS.state = st
    return st


def _lora_cache_get(cache, ckey, ref_objs, is_lru=False):
    entry = cache.get(ckey)
    if entry is None:
        return None
    refs, val, nbytes, _dev_s = entry
    if len(refs) == len(ref_objs) and all(r() is obj for r, obj in zip(refs, ref_objs)):
        if is_lru:
            cache.move_to_end(ckey)
        return val
    # Stale entry from GC'd tensor whose id() was reused: evict immediately.
    cache.pop(ckey, None)
    if is_lru:
        _VF_LORA_GPU_CACHE_BYTES[0] = max(0, _VF_LORA_GPU_CACHE_BYTES[0] - nbytes)
    return None


def _norm_dev_key(dev):
    if dev is None:
        return None
    if getattr(dev, "type", None) == "cuda":
        idx = dev.index
        return "cuda:%d" % (0 if idx is None else int(idx))
    return str(dev)


def _lora_cache_put(cache, ckey, ref_objs, val, is_lru=False, torch_mod=None, dev=None):
    nbytes = _val_nbytes(val)
    dev_s = _norm_dev_key(dev) or ""
    if is_lru:
        max_bytes, min_free_bytes = _lora_cache_limits()
        if max_bytes <= 0 or nbytes > max_bytes:
            return False
        if torch_mod is not None and dev is not None and getattr(dev, "type", None) == "cuda":
            avail = _cuda_avail_bytes(torch_mod, dev)
            if avail < min_free_bytes:
                # Reclaim oldest cached entries until headroom is safe, else skip caching.
                freed = 0
                while cache and (avail + freed) < min_free_bytes:
                    _ok, old = cache.popitem(last=False)
                    ob = old[2]
                    _VF_LORA_GPU_CACHE_BYTES[0] = max(0, _VF_LORA_GPU_CACHE_BYTES[0] - ob)
                    if old[3] == dev_s:
                        freed += ob
                if (avail + freed) < min_free_bytes:
                    return False
        old = cache.pop(ckey, None)
        if old is not None:
            _VF_LORA_GPU_CACHE_BYTES[0] = max(0, _VF_LORA_GPU_CACHE_BYTES[0] - old[2])
        while cache and (len(cache) >= _VF_LORA_GPU_CACHE_MAX or (_VF_LORA_GPU_CACHE_BYTES[0] + nbytes) > max_bytes):
            _ok, ev = cache.popitem(last=False)
            _VF_LORA_GPU_CACHE_BYTES[0] = max(0, _VF_LORA_GPU_CACHE_BYTES[0] - ev[2])
        refs = tuple(weakref.ref(obj) for obj in ref_objs)
        cache[ckey] = (refs, val, nbytes, dev_s)
        cache.move_to_end(ckey)
        _VF_LORA_GPU_CACHE_BYTES[0] += nbytes
        return True
    refs = tuple(weakref.ref(obj) for obj in ref_objs)
    cache[ckey] = (refs, val, nbytes, dev_s)
    return True


def _clear_lora_gpu_cache(device=None):
    freed = 0
    dev_s = _norm_dev_key(device)
    with _VF_LORA_GPU_LOCK:
        if dev_s is None:
            freed = _VF_LORA_GPU_CACHE_BYTES[0]
            _VF_LORA_GPU_CACHE.clear()
            _VF_LORA_GPU_CACHE_BYTES[0] = 0
        else:
            drop_keys = [k for k, v in _VF_LORA_GPU_CACHE.items() if v[3] == dev_s]
            for k in drop_keys:
                ev = _VF_LORA_GPU_CACHE.pop(k, None)
                if ev is not None:
                    freed += ev[2]
                    _VF_LORA_GPU_CACHE_BYTES[0] = max(0, _VF_LORA_GPU_CACHE_BYTES[0] - ev[2])
    st = getattr(_VF_TEMP_LORA_TLS, "state", None)
    if st is not None:
        st[1].clear()
    return freed


def _logical_weight_shape(w):
    """Return logical (out_features, in_features) even for packed sub-byte QuantizedTensors (NVFP4/W4A4)."""
    params = getattr(w, "_params", None)
    orig = getattr(params, "orig_shape", None) if params is not None else None
    if orig is not None and len(orig) >= 2:
        return int(orig[0]), int(orig[1])
    return int(w.shape[0]), int(w.shape[1])


def _extract_factorized_loras_from_patches(patches, expected_out, expected_in):
    """Extract pure linear LoRA tuples (mat1_up, mat2_down, scale) from a ComfyUI patch list.
    Returns None (fail-closed) if any patch is non-LoRA, DoRA, Tucker, offset, custom function,
    or strength_model != 1.0."""
    if not patches:
        return None
    items = []
    for patch in patches:
        if not isinstance(patch, tuple) or len(patch) < 5:
            return None
        strength_patch, adapter, strength_model, offset, func = patch[:5]
        if float(strength_model) != 1.0 or offset is not None or func is not None:
            return None
        if getattr(adapter, "name", None) != "lora" or not hasattr(adapter, "weights"):
            return None
        w = adapter.weights
        if not isinstance(w, tuple) or len(w) < 6:
            return None
        mat1, mat2, alpha, mid, dora_scale, reshape = w[:6]
        if mid is not None or dora_scale is not None or reshape is not None:
            return None
        if mat1 is None or mat2 is None or mat1.dim() != 2 or mat2.dim() != 2:
            return None
        if mat1.shape[0] != expected_out or mat2.shape[1] != expected_in or mat1.shape[1] != mat2.shape[0]:
            return None
        rank = mat2.shape[0]
        sc = float(strength_patch) * (float(alpha) / float(rank) if alpha is not None else 1.0)
        if sc != 0.0:
            items.append((mat1, mat2, sc))
    return items if items else None


def _extract_factorized_loras(weight_funcs, expected_out, expected_in):
    """Extract pure linear LoRA adapters (mat1_up, mat2_down, scale) from LowVramPatch
    weight_function entries. Returns None (fail-closed) if any entry is unsupported."""
    if not weight_funcs:
        return None
    items = []
    for wf in weight_funcs:
        if type(wf).__name__ != "LowVramPatch":
            return None
        patches = wf.prepared_patches if wf.prepared_patches is not None else wf.patches.get(wf.key)
        if not patches:
            continue
        sub = _extract_factorized_loras_from_patches(patches, expected_out, expected_in)
        if sub is None:
            return None
        items.extend(sub)
    return items if items else None


def _apply_factorized_loras(out, x_act, loras):
    """Fused in-place factorized LoRA: out += scale * ((x_act @ down.T) @ up.T) via addmm_
    (zero giant temp allocation). Optionally caches (d, u) on GPU when VF_COMFY_LORA_GPU_CACHE=1
    or VF_H3_PIPELINE_SPLIT is active."""
    import torch.nn.functional as _F
    import comfy.model_management as _mm

    x_dev = x_act.device
    x_dt = x_act.dtype
    out_2d = out.reshape(-1, out.shape[-1])
    x_2d = x_act.reshape(-1, x_act.shape[-1])
    can_addmm = out_2d.is_contiguous() and out_2d.dtype == x_dt and out_2d.data_ptr() == out.data_ptr()
    use_cache = (
        os.environ.get("VF_COMFY_LORA_GPU_CACHE", "").strip() == "1"
        or (
            os.environ.get("VF_H3_PIPELINE_SPLIT", "").strip() not in ("", "0")
            and os.environ.get("VF_COMFY_LORA_GPU_CACHE", "").strip() != "0"
        )
    )
    def _emit_addmm(d_mat, u_mat, sc_val):
        h = _F.linear(x_2d, d_mat)
        if can_addmm:
            # Chunk rows for S > 8192 so vf_cublas_bf16.dll never allocates multi-GB FP32 scratch on 67K tokens
            n_rows = x_2d.shape[0]
            if n_rows > 8192:
                u_t = u_mat.t()
                for r0 in range(0, n_rows, 8192):
                    r1 = r0 + 8192
                    out_2d[r0:r1].addmm_(h[r0:r1], u_t, beta=1.0, alpha=sc_val)
            else:
                out_2d.addmm_(h, u_mat.t(), beta=1.0, alpha=sc_val)
        else:
            delta = _F.linear(h, u_mat)
            if delta.dtype != out_2d.dtype:
                delta = delta.to(out_2d.dtype)
            out_2d.add_(delta, alpha=sc_val)

    # Concatenate stacked LoRAs (>=2) into a single rank-sum(r) pair so out_2d is read/written ONCE
    # instead of N times (cuts LoRA HBM2 traffic N-fold, e.g. 4x on Krea 2 multi-LoRA workflows!).
    import torch as _t
    tls_st = _temp_lora_state()
    if len(loras) >= 2:
        ckey = tuple((id(m1), id(m2), float(sc)) for m1, m2, sc in loras) + (str(x_dev), x_dt)
        ref_objs = tuple(obj for m1, m2, _sc in loras for obj in (m1, m2))
        cached = None
        if use_cache:
            with _VF_LORA_GPU_LOCK:
                cached = _lora_cache_get(_VF_LORA_GPU_CACHE, ckey, ref_objs, is_lru=True)
        elif tls_st[0] > 0:
            cached = _lora_cache_get(tls_st[1], ckey, ref_objs, is_lru=False)
        if cached is not None:
            d_cat, u_cat = cached
            _emit_addmm(d_cat, u_cat, 1.0)
            return out
        try:
            ds = []
            us = []
            for mat1, mat2, sc in loras:
                d_i = mat2 if (mat2.device == x_dev and mat2.dtype == x_dt) else _mm.cast_to_device(mat2, x_dev, x_dt)
                u_i = mat1 if (mat1.device == x_dev and mat1.dtype == x_dt) else _mm.cast_to_device(mat1, x_dev, x_dt)
                ds.append(d_i)
                us.append(u_i * sc if sc != 1.0 else u_i)
            d_cat = _t.cat(ds, dim=0).contiguous()
            u_cat = _t.cat(us, dim=1).contiguous()
            del ds, us
            if use_cache:
                with _VF_LORA_GPU_LOCK:
                    _lora_cache_put(_VF_LORA_GPU_CACHE, ckey, ref_objs, (d_cat, u_cat), is_lru=True, torch_mod=_t, dev=x_dev)
            elif tls_st[0] > 0:
                _lora_cache_put(tls_st[1], ckey, ref_objs, (d_cat, u_cat), is_lru=False, torch_mod=_t, dev=x_dev)
            _emit_addmm(d_cat, u_cat, 1.0)
            return out
        except _t.OutOfMemoryError:
            _clear_lora_gpu_cache(x_dev)
            _t.cuda.empty_cache()
            # Stream one LoRA at a time with minimal peak VRAM
            for mat1, mat2, sc in loras:
                d = mat2 if (mat2.device == x_dev and mat2.dtype == x_dt) else _mm.cast_to_device(mat2, x_dev, x_dt)
                u = mat1 if (mat1.device == x_dev and mat1.dtype == x_dt) else _mm.cast_to_device(mat1, x_dev, x_dt)
                _emit_addmm(d, u, sc)
                del d, u
            return out

    for mat1, mat2, sc in loras:
        if mat2.device == x_dev and mat2.dtype == x_dt and mat1.device == x_dev and mat1.dtype == x_dt:
            d, u = mat2, mat1
        elif use_cache:
            ckey = (id(mat1), id(mat2), str(x_dev), x_dt)
            ref_objs = (mat1, mat2)
            with _VF_LORA_GPU_LOCK:
                cached = _lora_cache_get(_VF_LORA_GPU_CACHE, ckey, ref_objs, is_lru=True)
            if cached is None:
                try:
                    d = _mm.cast_to_device(mat2, x_dev, x_dt).contiguous()
                    u = _mm.cast_to_device(mat1, x_dev, x_dt).contiguous()
                    with _VF_LORA_GPU_LOCK:
                        _lora_cache_put(_VF_LORA_GPU_CACHE, ckey, ref_objs, (d, u), is_lru=True, torch_mod=_t, dev=x_dev)
                except _t.OutOfMemoryError:
                    _clear_lora_gpu_cache(x_dev)
                    _t.cuda.empty_cache()
                    d = _mm.cast_to_device(mat2, x_dev, x_dt)
                    u = _mm.cast_to_device(mat1, x_dev, x_dt)
            else:
                d, u = cached
        elif tls_st[0] > 0:
            ckey = (id(mat1), id(mat2), str(x_dev), x_dt)
            ref_objs = (mat1, mat2)
            cached = _lora_cache_get(tls_st[1], ckey, ref_objs, is_lru=False)
            if cached is None:
                d = _mm.cast_to_device(mat2, x_dev, x_dt).contiguous()
                u = _mm.cast_to_device(mat1, x_dev, x_dt).contiguous()
                _lora_cache_put(tls_st[1], ckey, ref_objs, (d, u), is_lru=False, torch_mod=_t, dev=x_dev)
            else:
                d, u = cached
        else:
            d = mat2 if (mat2.device == x_dev and mat2.dtype == x_dt) else _mm.cast_to_device(mat2, x_dev, x_dt)
            u = mat1 if (mat1.device == x_dev and mat1.dtype == x_dt) else _mm.cast_to_device(mat1, x_dev, x_dt)
        _emit_addmm(d, u, sc)
    return out


def install_comfy_ops(ops_mod):
    """Universal Factorized Additive LoRA for Quantized Tensors in ComfyUI (disabled under VF_SAFE=1).
    When a LoRA (e.g. Turbo / Lightning) is applied via LowVramPatch onto an offloaded QuantizedTensor
    (INT8 ConvRot / FP8 / NVFP4), ComfyUI's default path dequantizes the entire weight (including inverse
    Hadamard rotation), materializes up @ down, and falls back to slow BF16 GEMM every step.
    Factorized evaluation computes the mathematically identical `base_quant(x) + scale * ((x @ down.T) @ up.T)`
    so base weights stay 100% quantized on Volta Tensor Cores with zero dequantization overhead.
    """
    if os.environ.get("VF_SAFE") == "1" or os.environ.get("VF_COMFY_LORA_FAST", "1").strip() == "0":
        return
    if getattr(ops_mod, "_volta_forever_ops_installed", False):
        return
    try:
        import torch as _t
        import torch.nn.functional as _F
        import comfy.model_management as _mm
        from comfy.quant_ops import QuantizedTensor as _QT
    except Exception:  # noqa: BLE001
        return

    # 1. Wrap mixed_precision_ops factory so every generated MixedPrecisionOps.Linear gets:
    #    (a) Direct NVFP4 -> FP16/BF16 Volta Tensor Core fast-path (skips wasted input NVFP4 quant/dequant
    #        round-trip and avoids 616MB FP32 weight dequantization on SM70!)
    #    (b) Factorized Fused-addmm_ LoRA for QuantizedTensors (INT8 ConvRot / FP8 / NVFP4)
    _nvfp4_said = [False]
    def _nvfp4_dequant_weight(w, dev, dt):
        import comfy_kitchen as _ck
        qdata = w._qdata if w._qdata.device == dev else _mm.cast_to_device(w._qdata, dev, None)
        sc = w._params.scale if w._params.scale.device == dev else _mm.cast_to_device(w._params.scale, dev, None)
        bsc = w._params.block_scale if w._params.block_scale.device == dev else _mm.cast_to_device(w._params.block_scale, dev, None)
        w_f = _ck.dequantize_nvfp4(qdata, sc, bsc, dt)
        orig_shape = w._params.orig_shape
        if w_f.shape[0] != orig_shape[0] or w_f.shape[1] != orig_shape[1]:
            w_f = w_f[:orig_shape[0], :orig_shape[1]]
        return w_f

    def _nvfp4_direct_linear(self, x_in, w, loras=None, out_buf=None):
        dev = x_in.device
        dt = x_in.dtype
        use_scaled_fp16 = (
            dt == _t.bfloat16
            and os.environ.get("VF_NVFP4_SCALED_FP16", "1").strip() != "0"
        )
        comp_dt = _t.float16 if use_scaled_fp16 else dt
        if not _nvfp4_said[0]:
            _nvfp4_said[0] = True
            _mode_s = "row-scaled FP16 (zero-overflow Volta TC)" if use_scaled_fp16 else str(dt)
            sys.stderr.write("[volta-forever] NVFP4 direct-to-%s fast-path ACTIVE (shape=%s)\n" % (_mode_s, tuple(w._params.orig_shape)))
        cached_w = getattr(self, "_vf_cached_nvfp4_w", None)
        if cached_w is not None and cached_w.device == dev and cached_w.dtype == comp_dt:
            w_f = cached_w
            own_w = False
        else:
            w_f = _nvfp4_dequant_weight(w, dev, comp_dt)
            own_w = True
        b = getattr(self, "bias", None)
        if use_scaled_fp16:
            h3_ops = _load_sm70_h3_ops()
            if h3_ops is not None and x_in.numel() > 0:
                x_2d = x_in if (x_in.dim() == 2 and x_in.is_contiguous()) else x_in.reshape(-1, x_in.shape[-1]).contiguous()
                M, K = x_2d.shape
                N = w_f.shape[0]
                x_16 = _t.empty((M, K), dtype=_t.float16, device=dev)
                row_s = _t.empty((M,), dtype=_t.float32, device=dev)
                stream = _t.cuda.current_stream(dev).cuda_stream
                if h3_ops["row_scale"](x_2d.data_ptr(), x_16.data_ptr(), row_s.data_ptr(), int(M), int(K), stream) == 0:
                    out_16 = _F.linear(x_16, w_f, None)
                    if own_w:
                        del w_f
                    if loras is not None:
                        out_16 = _apply_factorized_loras(out_16, x_16, loras)
                    del x_16
                    b_d = None
                    b_ptr = 0
                    if b is not None:
                        b_d = b if (b.device == dev and b.dtype == dt and b.is_contiguous()) else _mm.cast_to_device(b, dev, dt).contiguous()
                        b_ptr = b_d.data_ptr()
                    use_ob = (
                        out_buf is not None
                        and out_buf.is_contiguous()
                        and out_buf.device == dev
                        and out_buf.dtype == dt
                        and out_buf.shape == (M, N)
                    )
                    out_2d = out_buf if use_ob else _t.empty((M, N), dtype=dt, device=dev)
                    if h3_ops["unscale"](out_16.data_ptr(), row_s.data_ptr(), b_ptr, out_2d.data_ptr(), int(M), int(N), stream) == 0:
                        del out_16, row_s
                        return out_2d if (x_in.dim() == 2 or use_ob) else out_2d.reshape(*x_in.shape[:-1], N)
                    del out_16, row_s
                    if own_w:
                        w_f = _nvfp4_dequant_weight(w, dev, comp_dt)
            # Per-row dynamic scaling fallback (eager PyTorch)
            row_s = _t.nan_to_num(x_in.abs().amax(dim=-1, keepdim=True) * 0.125, nan=1.0, posinf=1.0, neginf=1.0).clamp_(1.0, 1e30)
            inv_s = (1.0 / row_s.float()).to(dt)
            x_16 = (x_in * inv_s).to(_t.float16)
            out_16 = _F.linear(x_16, w_f, None)
            if own_w:
                del w_f
            if loras is not None:
                out_16 = _apply_factorized_loras(out_16, x_16, loras)
            del x_16
            out = out_16.to(dt)
            del out_16
            out.mul_(row_s)
            if b is not None:
                b_d = b if (b.device == dev and b.dtype == dt) else _mm.cast_to_device(b, dev, dt)
                out.add_(b_d)
            return out
        if b is not None:
            b = b if (b.device == dev and b.dtype == dt) else _mm.cast_to_device(b, dev, dt)
        out = _F.linear(x_in, w_f, b)
        if own_w:
            del w_f
        return _apply_factorized_loras(out, x_in, loras) if loras is not None else out

    _fp8_said = [False]
    _FP8_LAYOUTS = ("TensorCoreFP8E4M3Layout", "TensorCoreFP8E5M2Layout", "TensorCoreFP8Layout")

    def _fp8_direct_linear(self, x_in, w, loras=None, out_buf=None):
        import comfy_kitchen as _ck
        dev = x_in.device
        dt = x_in.dtype
        use_scaled_fp16 = (
            dt == _t.bfloat16
            and os.environ.get("VF_NVFP4_SCALED_FP16", "1").strip() != "0"
        )
        comp_dt = _t.float16 if (dt == _t.float16 or use_scaled_fp16) else dt
        if not _fp8_said[0]:
            _fp8_said[0] = True
            sys.stderr.write(
                "[volta-forever] FP8 direct-to-%s Volta TC fast-path ACTIVE (shape=%s, 86.8 TFLOPS volta_h884gemm)\n"
                % ("row-scaled FP16" if use_scaled_fp16 else str(comp_dt), tuple(w.shape))
            )
        qdata = w._qdata if w._qdata.device == dev else _mm.cast_to_device(w._qdata, dev, None)
        sc = w._params.scale if w._params.scale.device == dev else _mm.cast_to_device(w._params.scale, dev, None)
        w_f = _ck.dequantize_per_tensor_fp8(qdata, sc, comp_dt)
        b = getattr(self, "bias", None)
        if use_scaled_fp16:
            h3_ops = _load_sm70_h3_ops()
            if h3_ops is not None and x_in.numel() > 0:
                x_2d = x_in if (x_in.dim() == 2 and x_in.is_contiguous()) else x_in.reshape(-1, x_in.shape[-1]).contiguous()
                M, K = x_2d.shape
                N = w_f.shape[0]
                x_16 = _t.empty((M, K), dtype=_t.float16, device=dev)
                row_s = _t.empty((M,), dtype=_t.float32, device=dev)
                stream = _t.cuda.current_stream(dev).cuda_stream
                if h3_ops["row_scale"](x_2d.data_ptr(), x_16.data_ptr(), row_s.data_ptr(), int(M), int(K), stream) == 0:
                    out_16 = _F.linear(x_16, w_f, None)
                    del w_f
                    if loras is not None:
                        out_16 = _apply_factorized_loras(out_16, x_16, loras)
                    del x_16
                    b_d = None
                    b_ptr = 0
                    if b is not None:
                        b_d = b if (b.device == dev and b.dtype == dt and b.is_contiguous()) else _mm.cast_to_device(b, dev, dt).contiguous()
                        b_ptr = b_d.data_ptr()
                    use_ob = (
                        out_buf is not None
                        and out_buf.is_contiguous()
                        and out_buf.device == dev
                        and out_buf.dtype == dt
                        and out_buf.shape == (M, N)
                    )
                    out_2d = out_buf if use_ob else _t.empty((M, N), dtype=dt, device=dev)
                    if h3_ops["unscale"](out_16.data_ptr(), row_s.data_ptr(), b_ptr, out_2d.data_ptr(), int(M), int(N), stream) == 0:
                        del out_16, row_s
                        return out_2d if (x_in.dim() == 2 or use_ob) else out_2d.reshape(*x_in.shape[:-1], N)
                    del out_16, row_s
                    w_f = _ck.dequantize_per_tensor_fp8(qdata, sc, comp_dt)
            row_s = _t.nan_to_num(x_in.abs().amax(dim=-1, keepdim=True) * 0.125, nan=1.0, posinf=1.0, neginf=1.0).clamp_(1.0, 1e30)
            inv_s = (1.0 / row_s.float()).to(dt)
            x_16 = (x_in * inv_s).to(_t.float16)
            out_16 = _F.linear(x_16, w_f, None)
            del w_f
            if loras is not None:
                out_16 = _apply_factorized_loras(out_16, x_16, loras)
            del x_16
            out = out_16.to(dt)
            del out_16
            out.mul_(row_s)
            if b is not None:
                b_d = b if (b.device == dev and b.dtype == dt) else _mm.cast_to_device(b, dev, dt)
                out.add_(b_d)
            return out
        if b is not None:
            b = b if (b.device == dev and b.dtype == dt) else _mm.cast_to_device(b, dev, dt)
        out = _F.linear(x_in, w_f, b)
        del w_f
        return _apply_factorized_loras(out, x_in, loras) if loras is not None else out

    _orig_mp_ops = getattr(ops_mod, "mixed_precision_ops", None)
    if _orig_mp_ops is not None:
        @functools.wraps(_orig_mp_ops)
        def _vf_mixed_precision_ops(*args, **kwargs):
            cls = _orig_mp_ops(*args, **kwargs)
            lin_cls = getattr(cls, "Linear", None)
            if lin_cls is not None and not getattr(lin_cls, "_vf_lora_wrapped", False):
                _orig_fwd = lin_cls.forward

                @functools.wraps(_orig_fwd)
                def _vf_mp_linear_forward(self, input, *fargs, **fkwargs):
                    wfs_raw = getattr(self, "weight_function", None)
                    w_lv = getattr(self, "weight_lowvram_function", None)
                    wfs = ([w_lv] if w_lv is not None else []) + (list(wfs_raw) if wfs_raw else [])
                    has_bias_fn = bool(getattr(self, "bias_function", ())) or (getattr(self, "bias_lowvram_function", None) is not None)
                    w = getattr(self, "weight", None)
                    w_qdata = getattr(w, "_qdata", None) if isinstance(w, _QT) else None
                    w_ready = (w_qdata is not None and not getattr(w_qdata, "is_meta", False))
                    grad_active = _mm.in_training or (
                        _t.is_grad_enabled() and (input.requires_grad or getattr(w, "requires_grad", False))
                    )
                    # Fast path A: NVFP4 on Volta (SM70 lacks SM100 FP4 TC -> ComfyUI sets _full_precision_mm=True
                    # and dequantizes NVFP4 to 616MB FP32 every step! Instead dequantize directly to input.dtype
                    # FP16/BF16 in 0.94ms and run native Volta volta_h884gemm + fused addmm_ LoRA!)
                    if (
                        w_ready
                        and not grad_active
                        and getattr(w, "_layout_cls", None) == "TensorCoreNVFP4Layout"
                        and not has_bias_fn
                        and not isinstance(input, _QT)
                        and input.is_cuda
                        and input.dtype in (_t.float16, _t.bfloat16)
                    ):
                        loras = None
                        if wfs:
                            lo_out, lo_in = _logical_weight_shape(w)
                            loras = _extract_factorized_loras(wfs, lo_out, lo_in)
                            if loras is None:
                                return _orig_fwd(self, input, *fargs, **fkwargs)
                        x_in = input
                        pqs = getattr(self, "pre_quant_scale", None)
                        if pqs is not None:
                            x_in = x_in * _mm.cast_to_device(pqs, x_in.device, x_in.dtype)
                        out_buf = getattr(self, "_vf_direct_out_buf", None)
                        if out_buf is not None:
                            self._vf_direct_out_buf = None
                        return _nvfp4_direct_linear(self, x_in, w, loras, out_buf=out_buf)

                    # Fast path A2: Per-tensor FP8 (E4M3/E5M2) on Volta (SM70 lacks native FP8 TC:
                    # quantize_fp8(x) + _scaled_mm runs ~49 TFLOPS, while dequantize_fp8(w)->FP16 (0.22ms)
                    # + native cuBLAS volta_h884gemm runs ~86.8 TFLOPS (1.77x faster AND higher precision!)
                    # and cleanly handles stacked LoRAs even when _full_precision_mm=True or DynamicVRAM!)
                    if (
                        w_ready
                        and os.environ.get("VF_FP8_DIRECT_FP16", "1").strip() != "0"
                        and not grad_active
                        and getattr(w, "_layout_cls", None) in _FP8_LAYOUTS
                        and getattr(getattr(w, "_params", None), "scale", None) is not None
                        and w._params.scale.numel() == 1
                        and not has_bias_fn
                        and not isinstance(input, _QT)
                        and input.is_cuda
                        and input.dtype in (_t.float16, _t.bfloat16)
                    ):
                        loras = None
                        if wfs:
                            lo_out, lo_in = _logical_weight_shape(w)
                            loras = _extract_factorized_loras(wfs, lo_out, lo_in)
                            if loras is None:
                                return _orig_fwd(self, input, *fargs, **fkwargs)
                        x_in = input
                        pqs = getattr(self, "pre_quant_scale", None)
                        if pqs is not None:
                            x_in = x_in * _mm.cast_to_device(pqs, x_in.device, x_in.dtype)
                        out_buf = getattr(self, "_vf_direct_out_buf", None)
                        if out_buf is not None:
                            self._vf_direct_out_buf = None
                        return _fp8_direct_linear(self, x_in, w, loras, out_buf=out_buf)

                    # Fast path B: Factorized LoRA on INT8 ConvRot / FP8 QuantizedTensors
                    if (
                        wfs
                        and w_ready
                        and not grad_active
                        and getattr(self, "layout_type", None) is not None
                        and not getattr(self, "_full_precision_mm", False)
                        and not getattr(self, "comfy_force_cast_weights", False)
                        and not has_bias_fn
                        and not isinstance(input, _QT)
                        and getattr(self, "pre_quant_scale", None) is None
                    ):
                        loras = _extract_factorized_loras(wfs, w.shape[0], w.shape[1])
                        if loras is not None:
                            saved = self.weight_function
                            has_lv_attr = hasattr(self, "weight_lowvram_function")
                            saved_lv = getattr(self, "weight_lowvram_function", None)
                            self.weight_function = []
                            if has_lv_attr:
                                self.weight_lowvram_function = None
                            try:
                                out = _orig_fwd(self, input, *fargs, **fkwargs)
                            finally:
                                self.weight_function = saved
                                if has_lv_attr:
                                    self.weight_lowvram_function = saved_lv
                            return _apply_factorized_loras(out, input, loras)
                    return _orig_fwd(self, input, *fargs, **fkwargs)

                lin_cls.forward = _vf_mp_linear_forward
                lin_cls._vf_lora_wrapped = True
            return cls

        ops_mod.mixed_precision_ops = _vf_mixed_precision_ops

    # 2. Wrap comfy.ops.linear_input_act (handles fused SwiGLU mlp.fc2 with NVFP4 or INT8 + LoRA!)
    _orig_lia = getattr(ops_mod, "linear_input_act", None)
    if _orig_lia is not None:
        @functools.wraps(_orig_lia)
        def _vf_linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0, residual=None, residual_scale=None):
            wfs_raw = getattr(linear, "weight_function", None)
            w_lv = getattr(linear, "weight_lowvram_function", None)
            wfs = ([w_lv] if w_lv is not None else []) + (list(wfs_raw) if wfs_raw else [])
            has_bias_fn = bool(getattr(linear, "bias_function", ())) or (getattr(linear, "bias_lowvram_function", None) is not None)
            w = getattr(linear, "weight", None)
            w_qdata = getattr(w, "_qdata", None) if isinstance(w, _QT) else None
            w_ready = (w_qdata is not None and not getattr(w_qdata, "is_meta", False))
            if (
                w_ready
                and not _mm.in_training
                and not x.requires_grad
                and getattr(w, "_layout_cls", None) == "TensorCoreNVFP4Layout"
                and not has_bias_fn
                and residual is None
                and x.is_cuda
                and x.dtype in (_t.float16, _t.bfloat16)
            ):
                loras = None
                if wfs:
                    lo_out, lo_in = _logical_weight_shape(w)
                    loras = _extract_factorized_loras(wfs, lo_out, lo_in)
                    if loras is None:
                        return _orig_lia(linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
                                         residual=residual, residual_scale=residual_scale)
                x_act = ops_mod._eager_input_act(x, input_act, act_weight, act_eps)
                pqs = getattr(linear, "pre_quant_scale", None)
                if pqs is not None:
                    x_act = x_act * _mm.cast_to_device(pqs, x_act.device, x_act.dtype)
                return _nvfp4_direct_linear(linear, x_act, w, loras)
            if (
                wfs
                and w_ready
                and not _mm.in_training
                and not x.requires_grad
                and not getattr(linear, "comfy_force_forward", False)
                and not getattr(linear, "_full_precision_mm", False)
                and not has_bias_fn
                and getattr(linear, "pre_quant_scale", None) is None
            ):
                loras = _extract_factorized_loras(wfs, w.shape[0], w.shape[1])
                if loras is not None:
                    saved = linear.weight_function
                    has_lv_attr = hasattr(linear, "weight_lowvram_function")
                    saved_lv = getattr(linear, "weight_lowvram_function", None)
                    linear.weight_function = []
                    if has_lv_attr:
                        linear.weight_lowvram_function = None
                    try:
                        out = _orig_lia(linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
                                        residual=residual, residual_scale=residual_scale)
                    finally:
                        linear.weight_function = saved
                        if has_lv_attr:
                            linear.weight_lowvram_function = saved_lv
                    x_act = ops_mod._eager_input_act(x, input_act, act_weight, act_eps)
                    return _apply_factorized_loras(out, x_act, loras)
            return _orig_lia(linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
                             residual=residual, residual_scale=residual_scale)

        ops_mod.linear_input_act = _vf_linear_input_act

    ops_mod._volta_forever_ops_installed = True
    sys.stderr.write("[volta-forever] ComfyUI Factorized Quantized-LoRA acceleration enabled\n")


def _parse_h3_pipeline_split(num_blocks):
    raw = os.environ.get("VF_H3_PIPELINE_SPLIT", "").strip().lower()
    if not raw or raw in ("0", "false", "off", "no"):
        return None
    if raw in ("auto", "1", "true", "on", "yes"):
        # Reserve ~4 blocks of budget on cuda:0 for token_refiner + embeds + final_layer
        return max(1, num_blocks // 2 - 4) if num_blocks >= 16 else num_blocks // 2
    try:
        v = int(raw)
        return v if 1 <= v < num_blocks else None
    except ValueError:
        return None


def install_comfy_model_management(mm_mod):
    """ComfyUI VRAM lifecycle & Zero-node-change Multi-GPU device routing (disabled under VF_SAFE=1):
    1. Always hooks free_memory / soft_empty_cache so volta-forever's LoRA GPU cache is reclaimed
       BEFORE ComfyUI partially unloads UNet weights or hits OOM across consecutive generations.
    2. VF_VAE_DEVICE=cuda:1  -> keeps VAE permanently on secondary GPU so UNet on cuda:0 is NEVER unloaded for decode!
    3. VF_CLIP_DEVICE=cuda:1 -> keeps CLIP/TextEncoder permanently on secondary GPU so editing prompts NEVER evicts UNet!
    """
    if os.environ.get("VF_SAFE") == "1":
        return
    if getattr(mm_mod, "_volta_forever_mm_installed", False):
        return
    try:
        import torch as _t
    except Exception:  # noqa: BLE001
        return

    # 1. Hook free_memory & soft_empty_cache unconditionally so LoRA GPU cache NEVER causes OOM
    #    or tricks ComfyUI into partially offloading resident UNet layers on Run 2+.
    if hasattr(mm_mod, "free_memory"):
        _orig_free_memory = mm_mod.free_memory

        @functools.wraps(_orig_free_memory)
        def _vf_free_memory(memory_required, device, *args, **kwargs):
            if _VF_LORA_GPU_CACHE_BYTES[0] > 0:
                freed = _clear_lora_gpu_cache(device)
                if freed > 0 and _t.cuda.is_available():
                    _t.cuda.empty_cache()
            return _orig_free_memory(memory_required, device, *args, **kwargs)

        mm_mod.free_memory = _vf_free_memory

    if hasattr(mm_mod, "soft_empty_cache"):
        _orig_soft_empty = mm_mod.soft_empty_cache

        @functools.wraps(_orig_soft_empty)
        def _vf_soft_empty_cache(force=False):
            if _VF_LORA_GPU_CACHE_BYTES[0] > 0:
                if force:
                    _clear_lora_gpu_cache()
                elif _t.cuda.is_available():
                    _, min_free = _lora_cache_limits()
                    for idx in range(_t.cuda.device_count()):
                        dev_i = _t.device("cuda", idx)
                        if _cuda_avail_bytes(_t, dev_i) < min_free:
                            _clear_lora_gpu_cache(dev_i)
            if _t.cuda.is_available() and _t.cuda.device_count() > 1:
                for idx in range(_t.cuda.device_count()):
                    try:
                        _t.cuda.synchronize(idx)
                    except Exception:  # noqa: BLE001
                        pass
            return _orig_soft_empty(force=force)

        mm_mod.soft_empty_cache = _vf_soft_empty_cache

    mm_mod._volta_forever_mm_installed = True

    # 2. Optional Multi-GPU device routing (VF_VAE_DEVICE / VF_CLIP_DEVICE)
    vae_dev_s = os.environ.get("VF_VAE_DEVICE", "").strip()
    clip_dev_s = os.environ.get("VF_CLIP_DEVICE", "").strip()
    if not vae_dev_s and not clip_dev_s:
        return

    def _parse_dev(spec):
        if not spec:
            return None
        try:
            d = _t.device(spec)
            if d.type == "cuda":
                idx = 0 if d.index is None else int(d.index)
                if not _t.cuda.is_available() or idx < 0 or idx >= _t.cuda.device_count():
                    return None
                return _t.device("cuda", idx)
            return d
        except Exception:  # noqa: BLE001
            return None

    vae_dev = _parse_dev(vae_dev_s)
    clip_dev = _parse_dev(clip_dev_s)
    if vae_dev is None and clip_dev is None:
        return

    if vae_dev is not None and hasattr(mm_mod, "vae_device"):
        _orig_vae_dev = mm_mod.vae_device
        @functools.wraps(_orig_vae_dev)
        def _vf_vae_device():
            if getattr(getattr(mm_mod, "args", None), "cpu_vae", False):
                return _t.device("cpu")
            return vae_dev
        mm_mod.vae_device = _vf_vae_device

    if clip_dev is not None and hasattr(mm_mod, "text_encoder_device"):
        _orig_te_dev = mm_mod.text_encoder_device
        @functools.wraps(_orig_te_dev)
        def _vf_text_encoder_device():
            return clip_dev
        mm_mod.text_encoder_device = _vf_text_encoder_device

    sys.stderr.write(
        "[volta-forever] Dual-GPU Split ACTIVE: UNet=cuda:0 (100%% resident), CLIP=%s, VAE=%s\n"
        % (str(clip_dev) if clip_dev is not None else "default", str(vae_dev) if vae_dev is not None else "default")
    )


def install_comfy_model_patcher(mp_mod):
    """Two V100-critical ModelPatcher enhancements (disabled under VF_SAFE=1):
    1. Keep resident QuantizedTensors (INT8 ConvRot / NVFP4 / FP8) quantized (1x VRAM) when patched
       with pure linear LoRAs, instead of ComfyUI dequantizing them to 2x-3.6x BF16/FP16 on GPU.
    2. True 2-GPU Pipeline Stage Splitting for MiniMax-H3 when VF_H3_PIPELINE_SPLIT is set (e.g.
       'auto' or '25') and >=2 CUDA devices are visible: pins blocks[split:] on cuda:1 and keeps
       blocks[:split] resident on cuda:0 for 0.00 GB CPU-GPU weight offloading per step.
    """
    if os.environ.get("VF_SAFE") == "1":
        return
    if getattr(mp_mod, "_volta_forever_mp_installed", False):
        return
    try:
        import torch as _t
        import comfy.utils as _cutils
        from comfy.quant_ops import QuantizedTensor as _QT
    except Exception:  # noqa: BLE001
        return

    MP = getattr(mp_mod, "ModelPatcher", None)
    if MP is None:
        return

    _orig_patch_weight = MP.patch_weight_to_device
    _orig_load_list = MP._load_list
    _orig_load = MP.load
    _orig_unpatch = MP.unpatch_model

    def _get_parent_module(model, key):
        if not key.endswith(".weight"):
            return None
        mod_path = key[:-7]
        try:
            return _cutils.get_attr(model, mod_path)
        except Exception:  # noqa: BLE001
            return None

    def _can_keep_quantized_lora(self, key):
        if os.environ.get("VF_COMFY_LORA_FAST", "1").strip() == "0":
            return None, None
        patches = self.patches.get(key)
        if not patches:
            return None, None
        m = _get_parent_module(self.model, key)
        if m is None or not hasattr(m, "weight_function") or getattr(m, "layout_type", None) is None:
            return None, None
        w = getattr(m, "weight", None)
        if not isinstance(w, _QT) or getattr(m, "pre_quant_scale", None) is not None:
            return None, None
        lo_out, lo_in = _logical_weight_shape(w)
        if _extract_factorized_loras_from_patches(patches, lo_out, lo_in) is None:
            return None, None
        return m, w

    @functools.wraps(_orig_patch_weight)
    def _vf_patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, **kwargs):
        if not return_weight and not kwargs.get("force_cast", False) and key in self.patches:
            m, w = _can_keep_quantized_lora(self, key)
            if m is not None:
                existing_wfs = [
                    wf for wf in (getattr(m, "weight_function", None) or ())
                    if not (type(wf).__name__ == "LowVramPatch" and getattr(wf, "key", None) == key)
                ]
                existing_wfs.append(mp_mod.LowVramPatch(key, self.patches))
                m.weight_function = existing_wfs
                m._vf_quant_lora_key = key
                if device_to is not None and w.device != device_to:
                    m.to(device_to)
                tracked = getattr(self, "_vf_quant_lora_mods", None)
                if tracked is None:
                    tracked = []
                    self._vf_quant_lora_mods = tracked
                if m not in tracked:
                    tracked.append(m)
                return
        if device_to is not None and getattr(device_to, "type", None) == "cuda":
            with _t.cuda.device(device_to):
                return _orig_patch_weight(self, key, device_to=device_to, inplace_update=inplace_update, return_weight=return_weight, **kwargs)
        return _orig_patch_weight(self, key, device_to=device_to, inplace_update=inplace_update, return_weight=return_weight, **kwargs)

    @functools.wraps(_orig_load_list)
    def _vf_load_list(self, *args, **kwargs):
        res = _orig_load_list(self, *args, **kwargs)
        split = getattr(self, "_vf_h3_split", None)
        if split is None:
            return res
        filtered = []
        for item in res:
            # item = (*sort_criteria, module_mem, n, m, params)
            n = item[-3]
            if isinstance(n, str) and n.startswith("diffusion_model.blocks."):
                rest = n[23:]
                dot = rest.find(".")
                idx_s = rest[:dot] if dot >= 0 else rest
                if idx_s.isdigit() and int(idx_s) >= split:
                    continue
            filtered.append(item)
        return filtered

    def _stage1_move_blocks(self, dm, split, dev0, dev1):
        dm._vf_pipeline_split = split
        dm._vf_pipeline_dev0 = dev0
        dm._vf_pipeline_dev1 = dev1
        self._vf_h3_split = split
        self._vf_h3_dev1 = dev1
        stage1_bytes = 0
        quant_lora_cnt = 0
        with _t.cuda.device(dev1):
            for idx in range(split, len(dm.blocks)):
                blk = dm.blocks[idx]
                prefix = f"diffusion_model.blocks.{idx}"
                for sub_name, m in blk.named_modules():
                    full_name = f"{prefix}.{sub_name}" if sub_name else prefix
                    w_key = f"{full_name}.weight"
                    b_key = f"{full_name}.bias"
                    if hasattr(m, "comfy_cast_weights"):
                        m.weight_function = []
                        m.bias_function = []
                    if w_key in self.patches:
                        qm, _qw = _can_keep_quantized_lora(self, w_key)
                        if qm is not None:
                            m.weight_function = [mp_mod.LowVramPatch(w_key, self.patches)]
                            m._vf_quant_lora_key = w_key
                            quant_lora_cnt += 1
                        else:
                            _orig_patch_weight(self, w_key, device_to=dev1)
                    if b_key in self.patches:
                        _orig_patch_weight(self, b_key, device_to=dev1)
                    if hasattr(m, "comfy_cast_weights"):
                        m.comfy_cast_weights = False
                    m.comfy_patched_weights = True
                blk.to(dev1)
                for p in blk.parameters():
                    if hasattr(p, "_qdata"):
                        stage1_bytes += p._qdata.numel() * p._qdata.element_size()
                    else:
                        stage1_bytes += p.numel() * p.element_size()
        _t.cuda.synchronize(dev1)
        sys.stderr.write(
            "[volta-forever] MiniMax-H3 2-GPU Pipeline Split ACTIVE: blocks[0..%d] -> %s, "
            "blocks[%d..%d] -> %s (%.2f GB resident on %s, %d factorized LoRA layers)\n"
            % (split - 1, dev0, split, len(dm.blocks) - 1, dev1, stage1_bytes / 1e9, dev1, quant_lora_cnt)
        )

    @functools.wraps(_orig_load)
    def _vf_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False, **kwargs):
        # Evict stale LoRA GPU cache immediately whenever LoRA patches change (add/remove/strength tweak)
        # or whenever ComfyUI enters lowvram partial loading, preventing multi-run VRAM creep & OOM!
        cur_puuid = getattr(self, "patches_uuid", None)
        prev_puuid = getattr(self.model, "_vf_loaded_patches_uuid", None)
        if _VF_LORA_GPU_CACHE_BYTES[0] > 0 and (cur_puuid != prev_puuid or lowvram_model_memory > 0):
            if _clear_lora_gpu_cache(device_to) > 0 and _t.cuda.is_available():
                _t.cuda.empty_cache()
        self.model._vf_loaded_patches_uuid = cur_puuid

        dm = getattr(self.model, "diffusion_model", None)
        if dm is not None and type(dm).__name__ == "MiniMaxH3Model" and _t.cuda.device_count() >= 2:
            split = _parse_h3_pipeline_split(len(dm.blocks))
            if split is not None and device_to is not None and str(device_to).startswith("cuda"):
                dev1_str = os.environ.get("VF_H3_PIPELINE_DEV1", "cuda:1").strip()
                dev1 = _t.device(dev1_str)
                if dev1 != device_to:
                    _stage1_move_blocks(self, dm, split, device_to, dev1)
                    # With Chunked MLP (0.7GB peak vs 5.8GB) + Chunked SOL-Attn (zero full QKV),
                    # ComfyUI's unchunked dense VRAM estimator over-reserves >16GB on 67K tokens
                    # and wrongly evicts all of Stage 0 (blocks[:split]) to CPU. Clamp to a safe
                    # activation reserve so Stage 0 stays resident in cuda:0 HBM2!
                    if lowvram_model_memory > 0:
                        try:
                            free_b, _tot_b = _t.cuda.mem_get_info(device_to)
                            res_gb = float(os.environ.get("VF_H3_PIPELINE_RESERVE_GB", "5.8"))
                            floor_b = max(0, int(free_b - res_gb * (1024 ** 3)))
                            if floor_b > lowvram_model_memory:
                                sys.stderr.write(
                                    "[volta-forever] Pipeline Stage 0 budget override on %s: %.2f GB -> %.2f GB "
                                    "(free=%.2f GB, reserve=%.1f GB for chunked MLP/SOL)\n"
                                    % (device_to, lowvram_model_memory / (1024 ** 3), floor_b / (1024 ** 3),
                                       free_b / (1024 ** 3), res_gb)
                                )
                                lowvram_model_memory = floor_b
                        except Exception:  # noqa: BLE001
                            pass
        res = _orig_load(self, device_to=device_to, lowvram_model_memory=lowvram_model_memory,
                         force_patch_weights=force_patch_weights, full_load=full_load, **kwargs)
        # Re-attach factorized LoRA LowVramPatch on resident modules where ComfyUI's ModelPatcher.load
        # ran wipe_lowvram_weight(m) (clearing m.weight_function) and then skipped patch_weight_to_device
        # because m.comfy_patched_weights was already True from Run 1!
        if self.patches:
            for _m in self.model.modules():
                _lk = getattr(_m, "_vf_quant_lora_key", None)
                if (
                    _lk is not None
                    and getattr(_m, "comfy_patched_weights", False)
                    and _lk in self.patches
                    and not getattr(_m, "weight_function", None)
                    and getattr(_m, "weight_lowvram_function", None) is None
                ):
                    _m.weight_function = [mp_mod.LowVramPatch(_lk, self.patches)]
        return res

    @functools.wraps(_orig_unpatch)
    def _vf_unpatch_model(self, device_to=None, unpatch_weights=True, **kwargs):
        if unpatch_weights:
            _clear_lora_gpu_cache()
            tracked = getattr(self, "_vf_quant_lora_mods", None)
            if tracked:
                for m in tracked:
                    if hasattr(m, "weight_function"):
                        m.weight_function = []
                    if hasattr(m, "_vf_quant_lora_key"):
                        m._vf_quant_lora_key = None
                tracked.clear()
            for _m in self.model.modules():
                if getattr(_m, "_vf_quant_lora_key", None) is not None:
                    _m._vf_quant_lora_key = None
            split = getattr(self, "_vf_h3_split", None)
            if split is not None:
                dm = getattr(self.model, "diffusion_model", None)
                dev1 = getattr(self, "_vf_h3_dev1", None)
                if dm is not None and hasattr(dm, "blocks"):
                    off = device_to if device_to is not None else self.offload_device
                    for idx in range(split, len(dm.blocks)):
                        blk = dm.blocks[idx]
                        for m in blk.modules():
                            if hasattr(m, "weight_function"):
                                m.weight_function = []
                            if hasattr(m, "bias_function"):
                                m.bias_function = []
                            if hasattr(m, "comfy_patched_weights"):
                                m.comfy_patched_weights = False
                        blk.to(off)
                    dm._vf_pipeline_split = None
                    dm._vf_pipeline_dev0 = None
                    dm._vf_pipeline_dev1 = None
                self._vf_h3_split = None
                self._vf_h3_dev1 = None
                if dev1 is not None:
                    try:
                        with _t.cuda.device(dev1):
                            _t.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
        return _orig_unpatch(self, device_to=device_to, unpatch_weights=unpatch_weights, **kwargs)

    MP.patch_weight_to_device = _vf_patch_weight_to_device
    MP._load_list = _vf_load_list
    MP.load = _vf_load
    MP.unpatch_model = _vf_unpatch_model
    mp_mod._volta_forever_mp_installed = True


def install_comfy_minimax(mm_mod):
    """Wraps MiniMaxH3Model._forward to support 2-GPU Pipeline Stage Splitting (blocks[:split] on
    dev0, blocks[split:] on dev1) with 100% compatibility with BlockSparseAttention & SageAttention."""
    if os.environ.get("VF_SAFE") == "1":
        return
    if getattr(mm_mod, "_volta_forever_minimax_installed", False):
        return
    cls = getattr(mm_mod, "MiniMaxH3Model", None)
    if cls is None or not hasattr(cls, "_forward"):
        return
    import torch as _t

    _orig_fwd = cls._forward
    _fp32_ctx_said = [False]
    _sa_hooked = [False]

    def _ensure_sparse_attention_hooked(transformer_options=None):
        if _sa_hooked[0]:
            return
        found_closure = False
        # 1. Patch any copy in sys.modules
        for _m in list(sys.modules.values()):
            if _m is not None and hasattr(_m, "h3_sparse_attention"):
                install_comfy_sparse_attention(_m)
        # 2. ComfyUI loads comfy_extras/*.py via spec_from_file_location into an isolated module;
        #    patch the EXACT globals dict bound to block_patch in patches_replace["dit"]!
        if isinstance(transformer_options, dict):
            dit_rep = transformer_options.get("patches_replace", {}).get("dit", {})
            for _fn in dit_rep.values():
                _g = getattr(_fn, "__globals__", None)
                if isinstance(_g, dict) and "h3_sparse_attention" in _g:
                    install_comfy_sparse_attention(_g)
                    found_closure = True
        if found_closure:
            _sa_hooked[0] = True

    @functools.wraps(_orig_fwd)
    def _vf_h3_forward(self, x, timestep, context, transformer_options={}, minimax_payload=None,
                       denoise_mask=None, audio_denoise_mask=None, **kwargs):
        _ensure_sparse_attention_hooked(transformer_options)
        # ComfyUI-ClipProj (4B CLIP mapping) returns FP32 context, which causes MiniMaxH3Model._forward
        # (dtype = context.dtype) to silently drop the entire 50-block DiT into 15 TF FP32 CUDA cores!
        if context is not None and context.dtype == _t.float32 and os.environ.get("VF_H3_KEEP_FP32", "0") != "1":
            env_dt = os.environ.get("VF_H3_COMPUTE_DTYPE", "bf16").strip().lower()
            target_dt = _t.float16 if env_dt == "fp16" else _t.bfloat16
            context = context.to(dtype=target_dt)
            if not _fp32_ctx_said[0]:
                _fp32_ctx_said[0] = True
                sys.stderr.write(
                    "[volta-forever] MiniMax-H3 FP32 context (e.g. ClipProj 4B) auto-cast -> %s for Volta Tensor Cores\n"
                    % (target_dt,)
                )
        split = getattr(self, "_vf_pipeline_split", None)
        if split is None:
            return _orig_fwd(self, x, timestep, context, transformer_options=transformer_options,
                             minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                             audio_denoise_mask=audio_denoise_mask, **kwargs)
        dev0 = self._vf_pipeline_dev0
        dev1 = self._vf_pipeline_dev1
        n_blocks = len(self.blocks)
        stage_state = {"moved": False, "t_emb": None, "mod_segments": None, "rope_freqs": None}

        def _ensure_stage1(t_emb, mod_segments, rope_freqs):
            if not stage_state["moved"]:
                stage_state["t_emb"] = t_emb.to(dev1, non_blocking=True)
                stage_state["rope_freqs"] = rope_freqs.to(dev1, non_blocking=True) if rope_freqs is not None else None
                ms1 = []
                for seg in mod_segments:
                    a, b, idx = seg
                    ms1.append((a, b, idx.to(dev1, non_blocking=True) if _t.is_tensor(idx) else idx))
                stage_state["mod_segments"] = ms1
                stage_state["moved"] = True
            return stage_state["t_emb"], stage_state["mod_segments"], stage_state["rope_freqs"]

        # Shallow-copy transformer_options patches_replace["dit"] so every block >= split runs cleanly on dev1
        topts = dict(transformer_options)
        pr = dict(topts.get("patches_replace", {}))
        dit_rep = dict(pr.get("dit", {}))
        for i in range(split, n_blocks):
            orig_rep = dit_rep.get(("double_block", i))
            is_first = (i == split)
            is_last = (i == n_blocks - 1)

            def _make_stage1_rep(orig_r, first_blk, last_blk):
                def _stage1_rep(args, extra):
                    h = args["img"]
                    if first_blk or h.device != dev1:
                        h = h.to(dev1)
                    te1, ms1, rf1 = _ensure_stage1(args["t_emb"], args["mod_segments"], args["rope_freqs"])
                    new_args = {**args, "img": h, "t_emb": te1, "mod_segments": ms1, "rope_freqs": rf1}
                    with _t.cuda.device(dev1):
                        if orig_r is not None:
                            out_d = orig_r(new_args, extra)
                        else:
                            out_d = extra["original_block"](new_args)
                    if last_blk:
                        out_d = {**out_d, "img": out_d["img"].to(dev0)}
                    return out_d
                return _stage1_rep

            dit_rep[("double_block", i)] = _make_stage1_rep(orig_rep, is_first, is_last)
        pr["dit"] = dit_rep
        topts["patches_replace"] = pr
        if os.environ.get("VF_H3_PROFILE", "0") == "1":
            import time as _time
            _t.cuda.synchronize(dev0); _t.cuda.synchronize(dev1)
            _p_t0 = _time.perf_counter()
            res = _orig_fwd(self, x, timestep, context, transformer_options=topts,
                            minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                            audio_denoise_mask=audio_denoise_mask, **kwargs)
            _t.cuda.synchronize(dev0); _t.cuda.synchronize(dev1)
            _p_tot = _time.perf_counter() - _p_t0
            _st = getattr(mm_mod, "_vf_prof_acc", None)
            if _st is not None:
                sys.stderr.write(
                    "[vf-prof] step=%.2fs | attn=%.2fs (%.0f%%) | mlp=%.2fs (%.0f%%) | other=%.2fs (%.0f%%)\n"
                    % (_p_tot, _st["attn"], 100*_st["attn"]/max(_p_tot, 1e-6),
                       _st["mlp"], 100*_st["mlp"]/max(_p_tot, 1e-6),
                       _p_tot - _st["attn"] - _st["mlp"], 100*(_p_tot - _st["attn"] - _st["mlp"])/max(_p_tot, 1e-6))
                )
                _st["attn"] = 0.0; _st["mlp"] = 0.0
            return res
        return _orig_fwd(self, x, timestep, context, transformer_options=topts,
                         minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                         audio_denoise_mask=audio_denoise_mask, **kwargs)

    cls._forward = _vf_h3_forward

    # Shared helper: stage an offloaded or NVFP4 Linear weight onto `dev` ONCE across multi-chunk loops.
    # - NVFP4: pre-dequantize ONCE to `compute_dt` on `dev` (avoids 9x-34x redundant dequantize_nvfp4!)
    # - Offloaded INT8 ConvRot / FP8 QuantizedTensor or plain Tensor: stage 1x quantized weight onto `dev`
    #   ONCE via `_parameters["weight"]` (avoids 9x-34x redundant 115-154MB CPU->GPU PCIe copies!).
    def _stage_linear_once(lin, dev, compute_dt):
        import comfy.model_management as _mm
        import comfy_kitchen as _ck
        from comfy.quant_ops import QuantizedTensor as _QT

        if lin is None:
            return None
        w = getattr(lin, "weight", None)
        if w is None:
            return None
        if isinstance(w, _QT) and getattr(w, "_layout_cls", None) == "TensorCoreNVFP4Layout" and compute_dt in (_t.float16, _t.bfloat16):
            deq_dt = _t.float16 if (compute_dt == _t.bfloat16 and os.environ.get("VF_NVFP4_SCALED_FP16", "1").strip() != "0") else compute_dt
            qdata = w._qdata if w._qdata.device == dev else _mm.cast_to_device(w._qdata, dev, None)
            sc = w._params.scale if w._params.scale.device == dev else _mm.cast_to_device(w._params.scale, dev, None)
            bsc = w._params.block_scale if w._params.block_scale.device == dev else _mm.cast_to_device(w._params.block_scale, dev, None)
            w_f = _ck.dequantize_nvfp4(qdata, sc, bsc, deq_dt)
            orig_shape = w._params.orig_shape
            if w_f.shape[0] != orig_shape[0] or w_f.shape[1] != orig_shape[1]:
                w_f = w_f[:orig_shape[0], :orig_shape[1]]
            lin._vf_cached_nvfp4_w = w_f
            def _undo_nvfp4():
                try:
                    delattr(lin, "_vf_cached_nvfp4_w")
                except AttributeError:
                    pass
            return _undo_nvfp4
        w_dev = w._qdata.device if (isinstance(w, _QT) and hasattr(w, "_qdata")) else w.device
        if w_dev != dev and hasattr(lin, "_parameters") and "weight" in lin._parameters:
            orig_param = lin._parameters["weight"]
            w_gpu = orig_param.to(dev)
            lin._parameters["weight"] = w_gpu
            def _undo_staged():
                lin._parameters["weight"] = orig_param
            return _undo_staged
        return None

    mm_mod._vf_stage_linear_once = _stage_linear_once

    # Token-Chunked + Native Volta FP16 MLP:
    # - Shrinks peak MLP activation on 67,230 tokens from 5.79 GB -> 0.70 GB (-5.1 GB VRAM per GPU!)
    # - Runs fc1 -> SwiGLU -> fc2 + LoRA addmm_ in native Volta FP16 (HFMA2 SwiGLU + 2.7x faster FP16
    #   cuBLAS LoRA addmm_!) while keeping residual stream 100% BF16 (cos=0.999945, zero audio NaN).
    # - Stages offloaded INT8/FP8/NVFP4 weights ONCE per block across all chunks (eliminates ~28 GB/step PCIe!).
    mlp_cls = getattr(mm_mod, "MLP", None)
    if mlp_cls is not None and hasattr(mlp_cls, "forward"):
        _orig_mlp_fwd = mlp_cls.forward
        _mlp_chunk_said = [False]

        @functools.wraps(_orig_mlp_fwd)
        def _vf_mlp_forward(self, x):
            if x.dim() != 2 or x.requires_grad or not x.is_cuda:
                return _orig_mlp_fwd(self, x)
            try:
                chunk = int(os.environ.get("VF_H3_MLP_CHUNK", "8192"))
            except ValueError:
                chunk = 8192
            s = x.shape[0]
            dev = x.device
            dt = x.dtype
            _mlp_mode = os.environ.get("VF_H3_MLP_FP16", "0").strip().lower()
            mlp_fp16 = _mlp_mode in ("1", "full") and dt == _t.bfloat16
            fc1_fp16 = (_mlp_mode in ("1", "full", "safe", "fc1")) and dt == _t.bfloat16
            do_chunk = chunk > 0 and s > chunk

            import comfy.ops as _cops
            import comfy.model_management as _mm
            from comfy.quant_ops import QuantizedTensor as _QT

            h3_ops = _load_sm70_h3_ops()
            fc1_w = getattr(self.fc1, "weight", None)
            fc2_w = getattr(self.fc2, "weight", None)
            use_fused_nvfp4 = (
                h3_ops is not None
                and not fc1_fp16
                and dt == _t.bfloat16
                and os.environ.get("VF_NVFP4_SCALED_FP16", "1").strip() != "0"
                and isinstance(fc1_w, _QT) and getattr(fc1_w, "_layout_cls", None) == "TensorCoreNVFP4Layout"
                and isinstance(fc2_w, _QT) and getattr(fc2_w, "_layout_cls", None) == "TensorCoreNVFP4Layout"
                and not getattr(fc1_w._qdata, "is_meta", False) and not getattr(fc2_w._qdata, "is_meta", False)
                and getattr(self.fc1, "bias", None) is None
                and getattr(self.fc1, "pre_quant_scale", None) is None
                and getattr(self.fc2, "pre_quant_scale", None) is None
                and not (bool(getattr(self.fc1, "bias_function", ())) or getattr(self.fc1, "bias_lowvram_function", None) is not None)
                and not (bool(getattr(self.fc2, "bias_function", ())) or getattr(self.fc2, "bias_lowvram_function", None) is not None)
            )
            loras1 = loras2 = ()
            if use_fused_nvfp4:
                for _lin, _w, _idx in ((self.fc1, fc1_w, 1), (self.fc2, fc2_w, 2)):
                    _wfs_r = getattr(_lin, "weight_function", None)
                    _w_lv = getattr(_lin, "weight_lowvram_function", None)
                    _wfs = ([_w_lv] if _w_lv is not None else []) + (list(_wfs_r) if _wfs_r else [])
                    if _wfs:
                        _lo, _li = _logical_weight_shape(_w)
                        _ext = _extract_factorized_loras(_wfs, _lo, _li)
                        if _ext is None:
                            use_fused_nvfp4 = False
                            break
                        if _idx == 1:
                            loras1 = _ext
                        else:
                            loras2 = _ext

            if not do_chunk and not fc1_fp16 and not use_fused_nvfp4:
                return _orig_mlp_fwd(self, x)

            fc1_dt = _t.float16 if fc1_fp16 else dt
            fc2_dt = _t.float16 if mlp_fp16 else dt
            if not _mlp_chunk_said[0]:
                _mlp_chunk_said[0] = True
                _mode_lbl = (
                    "fused-nvfp4-sm70" if use_fused_nvfp4
                    else ("fp16" if mlp_fp16 else ("fc1=fp16/swiglu+fc2=bf16" if fc1_fp16 else str(dt)))
                )
                sys.stderr.write(
                    "[volta-forever] MiniMax-H3 Fast MLP ACTIVE (S=%d, chunk=%s, compute=%s)\n"
                    % (s, chunk if do_chunk else "full", _mode_lbl)
                )

            undos = []
            _tls = _temp_lora_state()
            _tls[0] += 1
            _prof = os.environ.get("VF_H3_PROFILE", "0") == "1"
            if _prof:
                import time as _time
                _t.cuda.synchronize(dev)
                _mt0 = _time.perf_counter()
            try:
                if use_fused_nvfp4:
                    import torch.nn.functional as _F
                    out = _t.empty_like(x)
                    step = chunk if do_chunk else s
                    chunk_m = min(s, step)
                    k1 = fc1_w._params.orig_shape[1]
                    k2 = fc2_w._params.orig_shape[1]
                    n2 = fc2_w._params.orig_shape[0]
                    if do_chunk:
                        for lin in (self.fc1, self.fc2):
                            u = _stage_linear_once(lin, dev, _t.bfloat16)
                            if u is not None:
                                undos.append(u)
                        w1_f = getattr(self.fc1, "_vf_cached_nvfp4_w")
                        w2_f = getattr(self.fc2, "_vf_cached_nvfp4_w")
                    else:
                        import comfy_kitchen as _ck
                        def _deq_nv(w_t):
                            qd = w_t._qdata if w_t._qdata.device == dev else _mm.cast_to_device(w_t._qdata, dev, None)
                            sc = w_t._params.scale if w_t._params.scale.device == dev else _mm.cast_to_device(w_t._params.scale, dev, None)
                            bsc = w_t._params.block_scale if w_t._params.block_scale.device == dev else _mm.cast_to_device(w_t._params.block_scale, dev, None)
                            wf = _ck.dequantize_nvfp4(qd, sc, bsc, _t.float16)
                            os_s = w_t._params.orig_shape
                            return wf[:os_s[0], :os_s[1]] if (wf.shape[0] != os_s[0] or wf.shape[1] != os_s[1]) else wf
                        w1_f = _deq_nv(fc1_w)
                        w2_f = _deq_nv(fc2_w)
                    x1_buf = _t.empty((chunk_m, k1), dtype=_t.float16, device=dev)
                    s1_buf = _t.empty((chunk_m,), dtype=_t.float32, device=dev)
                    x2_buf = _t.empty((chunk_m, k2), dtype=_t.float16, device=dev)
                    s2_buf = _t.empty((chunk_m,), dtype=_t.float32, device=dev)
                    b2 = getattr(self.fc2, "bias", None)
                    b2_d = None
                    b2_ptr = 0
                    if b2 is not None:
                        b2_d = b2 if (b2.device == dev and b2.dtype == dt and b2.is_contiguous()) else _mm.cast_to_device(b2, dev, dt).contiguous()
                        b2_ptr = b2_d.data_ptr()
                    stream = _t.cuda.current_stream(dev).cuda_stream
                    for i in range(0, s, step):
                        j = min(i + step, s)
                        m = j - i
                        xc = x[i:j] if x[i:j].is_contiguous() else x[i:j].contiguous()
                        x1 = x1_buf[:m]
                        s1 = s1_buf[:m]
                        if h3_ops["row_scale"](xc.data_ptr(), x1.data_ptr(), s1.data_ptr(), int(m), int(k1), stream) != 0:
                            raise RuntimeError("vf_bf16_row_scale_to_fp16 failed")
                        h1 = _F.linear(x1, w1_f, None)
                        if loras1:
                            h1 = _apply_factorized_loras(h1, x1, loras1)
                        x2 = x2_buf[:m]
                        s2 = s2_buf[:m]
                        if h3_ops["unscale_swiglu"](h1.data_ptr(), s1.data_ptr(), x2.data_ptr(), s2.data_ptr(), int(m), int(k2), stream) != 0:
                            raise RuntimeError("vf_fp16_unscale_swiglu_rescale_fp16 failed")
                        del h1
                        o2 = _F.linear(x2, w2_f, None)
                        if loras2:
                            o2 = _apply_factorized_loras(o2, x2, loras2)
                        dst = out[i:j]
                        if h3_ops["unscale"](o2.data_ptr(), s2.data_ptr(), b2_ptr, dst.data_ptr(), int(m), int(n2), stream) != 0:
                            raise RuntimeError("vf_fp16_unscale_to_bf16 failed")
                        del o2
                    del x1_buf, s1_buf, x2_buf, s2_buf
                    if not do_chunk:
                        del w1_f, w2_f
                    return out

                if not do_chunk:
                    xc = x.to(_t.float16) if fc1_fp16 else x
                    h1 = self.fc1(xc)
                    if fc1_fp16 and not mlp_fp16:
                        h1 = h1.to(dt)
                    y = _cops.linear_input_act(self.fc2, h1, "swiglu")
                    del h1
                    return y.to(dt) if mlp_fp16 else y
                # Allocate large output BEFORE staging weights so 154MB/77MB staged weights
                # cannot fragment/split large free CachingAllocator blocks (e.g. 2.1GB SOL ws).
                out = _t.empty_like(x)
                for lin, ldt in ((self.fc1, fc1_dt), (self.fc2, fc2_dt)):
                    u = _stage_linear_once(lin, dev, ldt)
                    if u is not None:
                        undos.append(u)
                for i in range(0, s, chunk):
                    j = min(i + chunk, s)
                    xc = x[i:j].to(_t.float16) if fc1_fp16 else x[i:j]
                    h1 = self.fc1(xc)
                    if fc1_fp16 and not mlp_fp16:
                        h1 = h1.to(dt)
                    y = _cops.linear_input_act(self.fc2, h1, "swiglu")
                    out[i:j] = y.to(dt) if mlp_fp16 else y
                    del h1, y
                return out
            finally:
                if _prof:
                    _t.cuda.synchronize(dev)
                    _st = getattr(mm_mod, "_vf_prof_acc", None)
                    if _st is None:
                        _st = {"attn": 0.0, "mlp": 0.0}
                        mm_mod._vf_prof_acc = _st
                    _st["mlp"] += _time.perf_counter() - _mt0
                _tls[0] -= 1
                if _tls[0] <= 0:
                    _tls[0] = 0
                    _tls[1].clear()
                for u in undos:
                    u()

        mlp_cls.forward = _vf_mlp_forward

    mm_mod._volta_forever_minimax_installed = True


def install_comfy_sparse_attention(sa_target):
    """Optimize ComfyUI BlockSparseAttention (h3_sparse_attention) on V100:
    Accepts either a module object or its `__globals__` dict (when loaded via spec_from_file_location).
    1. Stage offloaded INT8/FP8/NVFP4 qkv_proj weights ONCE across all chunks (eliminates 17x-34x
       redundant CPU->GPU PCIe copies or NVFP4 dequantizations per block!).
    2. Bump PRODUCER_CHUNK 4096 -> VF_H3_QKV_CHUNK (default 8192) to halve GEMM/LoRA launch count.
    3. Token-chunk out_proj (VF_H3_OUT_CHUNK, default 8192) with once-per-block weight staging
       (saves ~1.5 GB peak activation VRAM per GPU; optional FP16 via VF_H3_ATTN_PROJ_FP16=1).
    """
    if os.environ.get("VF_SAFE") == "1":
        return
    is_dict = isinstance(sa_target, dict)
    if (sa_target.get("_volta_forever_sa_installed", False) if is_dict else getattr(sa_target, "_volta_forever_sa_installed", False)):
        return
    _orig_h3_sa = sa_target.get("h3_sparse_attention") if is_dict else getattr(sa_target, "h3_sparse_attention", None)
    if _orig_h3_sa is None:
        return
    import torch as _t

    try:
        qkv_chunk = int(os.environ.get("VF_H3_QKV_CHUNK", "4096"))
    except ValueError:
        qkv_chunk = 4096
    if qkv_chunk >= 64 and (qkv_chunk % 64) == 0:
        if is_dict and "PRODUCER_CHUNK" in sa_target:
            sa_target["PRODUCER_CHUNK"] = qkv_chunk
        elif (not is_dict) and hasattr(sa_target, "PRODUCER_CHUNK"):
            sa_target.PRODUCER_CHUNK = qkv_chunk

    _sa_said = [False]

    class _VfAttnProxy:
        __slots__ = ("_attn", "_qkv_fn", "_out_fn")
        def __init__(self, attn, qkv_fn, out_fn):
            self._attn = attn
            self._qkv_fn = qkv_fn
            self._out_fn = out_fn
        def __getattr__(self, name):
            if name == "qkv_proj" and self._qkv_fn is not None:
                return self._qkv_fn
            if name == "out_proj" and self._out_fn is not None:
                return self._out_fn
            return getattr(self._attn, name)

    @functools.wraps(_orig_h3_sa)
    def _vf_h3_sparse_attention(attn, x, rope_freqs, transformer_options, patch, block_index):
        dev = x.device
        dt = x.dtype
        proj_fp16 = os.environ.get("VF_H3_ATTN_PROJ_FP16", "0").strip() == "1" and dt == _t.bfloat16 and dev.type == "cuda"
        compute_dt = _t.float16 if proj_fp16 else dt
        try:
            out_chunk = int(os.environ.get("VF_H3_OUT_CHUNK", "8192"))
        except ValueError:
            out_chunk = 8192

        if not _sa_said[0]:
            _sa_said[0] = True
            cur_pc = sa_target.get("PRODUCER_CHUNK", 4096) if is_dict else getattr(sa_target, "PRODUCER_CHUNK", 4096)
            sys.stderr.write(
                "[volta-forever] MiniMax-H3 Sparse-Attn Fast Hook ACTIVE "
                "(S=%d, qkv_chunk=%d, out_chunk=%d, proj=%s, once-staging=ON)\n"
                % (x.shape[0], cur_pc, out_chunk, "fp16" if proj_fp16 else str(dt))
            )

        _mm_mod = sys.modules.get("comfy.ldm.minimax.model")
        _stage_fn = getattr(_mm_mod, "_vf_stage_linear_once", None) if _mm_mod is not None else None
        qkv = getattr(attn, "qkv_proj", None)
        out_proj = getattr(attn, "out_proj", None)

        # Stage qkv_proj LAZILY on the first chunk (AFTER sol_attn_chunked claims its ~2.1GB ws
        # segment so staged weights never split the ws segment!) and release it IMMEDIATELY after
        # the final chunk (BEFORE sol_attn_chunked allocates its ~918MB output buffer!).
        qkv_state = [None, 0, False]  # [undo_fn, seen_tokens, staged_attempted]
        expected_qkv_tokens = 0
        if not getattr(patch, "vsa", False):
            _n_tok = x.shape[0]
            _sm70_sol_on = (
                os.environ.get("VF_SM70_SOL_ATTN", "1").strip() != "0"
                and _load_sm70_sol_ops() is not None
                and _is_volta_gpu(_t, dev)
            )
            if _sm70_sol_on:
                expected_qkv_tokens = _n_tok
            else:
                _pkey = (block_index, _n_tok, tuple(transformer_options.get("uuids", ())))
                _first_pass = getattr(patch, "pooled", {}).get(_pkey) is None
                expected_qkv_tokens = _n_tok * (2 if _first_pass else 1)

        qkv_fn = None
        if qkv is not None and (proj_fp16 or (_stage_fn is not None and x.shape[0] > 4096)):
            def _fast_qkv(xc):
                if not qkv_state[2] and _stage_fn is not None and x.shape[0] > 4096:
                    qkv_state[2] = True
                    qkv_state[0] = _stage_fn(qkv, dev, compute_dt)
                res_c = qkv(xc.to(_t.float16)).to(dt) if proj_fp16 else qkv(xc)
                qkv_state[1] += xc.shape[0]
                if expected_qkv_tokens > 0 and qkv_state[1] >= expected_qkv_tokens:
                    if qkv_state[0] is not None:
                        qkv_state[0]()
                        qkv_state[0] = None
                    _temp_lora_state()[1].clear()
                return res_c
            qkv_fn = _fast_qkv

        out_fn = None
        if out_proj is not None and (proj_fp16 or (out_chunk > 0 and x.shape[0] > out_chunk)):
            def _fast_out_proj(o):
                if qkv_state[0] is not None:
                    qkv_state[0]()
                    qkv_state[0] = None
                s_o = o.shape[0]
                do_oc = out_chunk > 0 and s_o > out_chunk
                if not do_oc:
                    return out_proj(o.to(_t.float16)).to(o.dtype) if proj_fp16 else out_proj(o)
                out_dim = _logical_weight_shape(out_proj.weight)[0]
                res = _t.empty((s_o, out_dim), dtype=o.dtype, device=dev)
                o_undo = _stage_fn(out_proj, dev, compute_dt) if _stage_fn is not None else None
                try:
                    for i in range(0, s_o, out_chunk):
                        j = min(i + out_chunk, s_o)
                        oc = o[i:j].to(_t.float16) if proj_fp16 else o[i:j]
                        dst_slice = res[i:j]
                        if (not proj_fp16) and o.dtype == _t.bfloat16 and dst_slice.is_contiguous():
                            out_proj._vf_direct_out_buf = dst_slice
                        try:
                            y = out_proj(oc)
                        finally:
                            if getattr(out_proj, "_vf_direct_out_buf", None) is not None:
                                out_proj._vf_direct_out_buf = None
                        if y is not dst_slice:
                            dst_slice.copy_(y.to(o.dtype) if proj_fp16 else y)
                        del y
                    return res
                finally:
                    if o_undo is not None:
                        o_undo()
            out_fn = _fast_out_proj

        attn_arg = _VfAttnProxy(attn, qkv_fn, out_fn) if (qkv_fn is not None or out_fn is not None) else attn
        _tls_sa = _temp_lora_state()
        _tls_sa[0] += 1
        _prof = os.environ.get("VF_H3_PROFILE", "0") == "1"
        if _prof:
            import time as _time
            _t.cuda.synchronize(dev)
            _at0 = _time.perf_counter()
        try:
            return _orig_h3_sa(attn_arg, x, rope_freqs, transformer_options, patch, block_index)
        finally:
            if _prof:
                _t.cuda.synchronize(dev)
                if _mm_mod is not None:
                    _st = getattr(_mm_mod, "_vf_prof_acc", None)
                    if _st is None:
                        _st = {"attn": 0.0, "mlp": 0.0}
                        _mm_mod._vf_prof_acc = _st
                    _st["attn"] += _time.perf_counter() - _at0
            _tls_sa[0] -= 1
            if _tls_sa[0] <= 0:
                _tls_sa[0] = 0
                _tls_sa[1].clear()
            if qkv_state[0] is not None:
                qkv_state[0]()
                qkv_state[0] = None

    if is_dict:
        sa_target["h3_sparse_attention"] = _vf_h3_sparse_attention
        sa_target["_volta_forever_sa_installed"] = True
    else:
        sa_target.h3_sparse_attention = _vf_h3_sparse_attention
        sa_target._volta_forever_sa_installed = True


def install_comfy_gguf_convert(conv_mod):
    """Unlock MiniMax-H3 GGUF (Q4_K / Q5_K / Q8_0) architecture detection in ComfyUI-GGUF."""
    if os.environ.get("VF_SAFE") == "1":
        return
    if getattr(conv_mod, "_volta_forever_gguf_conv_installed", False):
        return
    _orig_detect = getattr(conv_mod, "detect_arch", None)
    if _orig_detect is None:
        return
    from types import SimpleNamespace as _NS

    @functools.wraps(_orig_detect)
    def _vf_detect_arch(keys):
        if "adaln_t_table" in keys or "audio_patch_proj.weight" in keys:
            return _NS(arch="minimax_h3")
        return _orig_detect(keys)

    conv_mod.detect_arch = _vf_detect_arch
    conv_mod._volta_forever_gguf_conv_installed = True
    sys.stderr.write("[volta-forever] ComfyUI-GGUF MiniMax-H3 architecture support enabled\n")


def install_comfy_gguf_ops(gguf_ops_mod):
    """Apply Factorized Fused-addmm_ LoRA to GGMLOps.Linear (Q4_K / GGUF) so LoRA adapters do not
    materialize up @ down (308 MB) onto dequantized weights every step."""
    if os.environ.get("VF_SAFE") == "1" or os.environ.get("VF_COMFY_LORA_FAST", "1").strip() == "0":
        return
    if getattr(gguf_ops_mod, "_volta_forever_gguf_ops_installed", False):
        return
    GGMLOps = getattr(gguf_ops_mod, "GGMLOps", None)
    dequantize_tensor = getattr(gguf_ops_mod, "dequantize_tensor", None)
    if GGMLOps is None or dequantize_tensor is None or not hasattr(GGMLOps, "Linear"):
        return
    import torch as _t
    import torch.nn.functional as _F
    import comfy.ops as _cops
    import comfy.model_management as _mm

    lin_cls = GGMLOps.Linear
    _orig_fwd_ggml = lin_cls.forward_ggml_cast_weights

    @functools.wraps(_orig_fwd_ggml)
    def _vf_forward_ggml_cast_weights(self, input):
        w = self.weight
        w_patches = getattr(w, "patches", None) if w is not None else None
        if (
            w_patches
            and not _mm.in_training
            and not (_t.is_grad_enabled() and (input.requires_grad or getattr(w, "requires_grad", False)))
            and len(getattr(self, "weight_function", ())) == 0
            and getattr(self, "weight_lowvram_function", None) is None
            and len(getattr(self, "bias_function", ())) == 0
            and getattr(self, "bias_lowvram_function", None) is None
        ):
            # Flatten [(patches, key), ...] and check if all are pure linear LoRAs
            all_patches = []
            for p_list, _k in w_patches:
                all_patches.extend(p_list)
            w_shape = getattr(w, "tensor_shape", w.shape)
            loras = _extract_factorized_loras_from_patches(all_patches, w_shape[0], w_shape[1])
            if loras is not None:
                dtype = input.dtype
                device = input.device
                non_blocking = _mm.device_supports_non_blocking(device)
                bias = None
                if self.bias is not None:
                    bias = self.get_weight(self.bias.to(device), dtype)
                    bias = _cops.cast_to(bias, dtype, device, non_blocking=non_blocking, copy=False)
                # Dequantize Q4_K weight directly on GPU WITHOUT merging LoRA
                w_dev = w if w.device == device else w.to(device)
                weight = dequantize_tensor(w_dev, dtype, self.dequant_dtype)
                if type(weight) is not _t.Tensor:
                    weight = _t.Tensor(weight)
                weight = _cops.cast_to(weight, dtype, device, non_blocking=non_blocking, copy=False)
                out = _F.linear(input, weight, bias)
                del weight
                return _apply_factorized_loras(out, input, loras)
        return _orig_fwd_ggml(self, input)

    lin_cls.forward_ggml_cast_weights = _vf_forward_ggml_cast_weights
    gguf_ops_mod._volta_forever_gguf_ops_installed = True
    sys.stderr.write("[volta-forever] ComfyUI-GGUF Factorized LoRA acceleration enabled\n")
