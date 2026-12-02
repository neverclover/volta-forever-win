//! Windows PE64 + MASM (ml64) + MSVC (cl/link) forwarding DLL generator.
//!
//! Usage:
//!   vf-fwdgen win --old <CUDA_12_9_BIN> [--new <CUDA_13_BIN>] --out <OUT_DIR> [--only key,key]
//!
//! For each CUDA 13 Windows math library (e.g. `cublas64_13.dll` -> `cublas64_12.dll`):
//! - Reads PE64 export tables of the CUDA 12.9 DLL (and optionally the CUDA 13 DLL).
//! - Emits a MASM x64 assembly file (`fwd.asm`) with a Win64-ABI-preserving lazy-binding trampoline
//!   (`vf_fwd_slow`) and one 16-byte jump entry (`vf_fn_N`) per forwarded symbol.
//! - Emits a Win32 C runtime (`fwd.c`) using `InitOnceExecuteOnce` + `LoadLibraryExW` +
//!   `vf_inject_bypass_enter/leave` (prevents recursion for same-name DLLs like `cusparse64_12.dll`).
//! - Emits a `.def` file mapping exact PE export names (`export_name=vf_fn_N`) so C++ mangled
//!   symbols and MASM reserved words work cleanly without collisions.
//! - Compiles and links with MSVC (`ml64.exe`, `cl.exe`, `link.exe`).

use crate::bf16;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct WinLibSpec {
    pub key: &'static str,
    pub new_name: &'static str,
    pub old_name: &'static str,
    pub not_supported: i32,
    pub rename_prefix: Option<(&'static str, &'static str)>,
}

macro_rules! win_npp {
    ($key:expr, $new:expr, $old:expr) => {
        WinLibSpec {
            key: $key,
            new_name: $new,
            old_name: $old,
            not_supported: -9999, // NPP_NOT_SUPPORTED_MODE_ERROR
            rename_prefix: None,
        }
    };
}

pub const WIN_LIBS: &[WinLibSpec] = &[
    WinLibSpec {
        key: "cublas",
        new_name: "cublas64_13.dll",
        old_name: "cublas64_12.dll",
        not_supported: 15, // CUBLAS_STATUS_NOT_SUPPORTED
        rename_prefix: None,
    },
    WinLibSpec {
        key: "cublasLt",
        new_name: "cublasLt64_13.dll",
        old_name: "cublasLt64_12.dll",
        not_supported: 15,
        rename_prefix: None,
    },
    WinLibSpec {
        key: "cufft",
        new_name: "cufft64_12.dll",
        old_name: "cufft64_11.dll",
        not_supported: 14, // CUFFT_NOT_SUPPORTED
        rename_prefix: None,
    },
    WinLibSpec {
        key: "cufftw",
        new_name: "cufftw64_12.dll",
        old_name: "cufftw64_11.dll",
        not_supported: 0,
        rename_prefix: None,
    },
    WinLibSpec {
        key: "cusolver",
        new_name: "cusolver64_12.dll",
        old_name: "cusolver64_11.dll",
        not_supported: 11, // CUSOLVER_STATUS_NOT_SUPPORTED
        rename_prefix: None,
    },
    WinLibSpec {
        key: "cusolverMg",
        new_name: "cusolverMg64_12.dll",
        old_name: "cusolverMg64_11.dll",
        not_supported: 11,
        rename_prefix: None,
    },
    WinLibSpec {
        key: "cusparse",
        new_name: "cusparse64_12.dll",
        old_name: "cusparse64_12.dll",
        not_supported: 9, // CUSPARSE_STATUS_NOT_SUPPORTED
        rename_prefix: None,
    },
    WinLibSpec {
        key: "curand",
        new_name: "curand64_10.dll",
        old_name: "curand64_10.dll",
        not_supported: 999, // CURAND_STATUS_INTERNAL_ERROR
        rename_prefix: None,
    },
    win_npp!("nppc", "nppc64_13.dll", "nppc64_12.dll"),
    win_npp!("nppial", "nppial64_13.dll", "nppial64_12.dll"),
    win_npp!("nppicc", "nppicc64_13.dll", "nppicc64_12.dll"),
    win_npp!("nppidei", "nppidei64_13.dll", "nppidei64_12.dll"),
    win_npp!("nppif", "nppif64_13.dll", "nppif64_12.dll"),
    win_npp!("nppig", "nppig64_13.dll", "nppig64_12.dll"),
    win_npp!("nppim", "nppim64_13.dll", "nppim64_12.dll"),
    win_npp!("nppist", "nppist64_13.dll", "nppist64_12.dll"),
    win_npp!("nppisu", "nppisu64_13.dll", "nppisu64_12.dll"),
    win_npp!("nppitc", "nppitc64_13.dll", "nppitc64_12.dll"),
    win_npp!("npps", "npps64_13.dll", "npps64_12.dll"),
    WinLibSpec {
        key: "nvjpeg",
        new_name: "nvjpeg64_13.dll",
        old_name: "nvjpeg64_12.dll",
        not_supported: 8, // NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED
        rename_prefix: None,
    },
    WinLibSpec {
        key: "nvrtc",
        new_name: "nvrtc64_130_0.dll",
        old_name: "nvrtc64_120_0.dll",
        not_supported: 11, // NVRTC_ERROR_INTERNAL_ERROR
        rename_prefix: None,
    },
    WinLibSpec {
        key: "nvrtc-builtins",
        new_name: "nvrtc-builtins64_135.dll",
        old_name: "nvrtc-builtins64_129.dll",
        not_supported: 0,
        rename_prefix: Some(("__nvrtc_builtins__13_5_", "__nvrtc_builtins__12_9_")),
    },
];

/// Parse all named exports of a 64-bit PE DLL directly from disk.
pub fn parse_pe_exports(path: &Path) -> Result<Vec<String>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let u16_at = |o: usize| -> Result<u16, String> {
        Ok(u16::from_le_bytes(
            b.get(o..o + 2).ok_or("truncated PE")?.try_into().unwrap(),
        ))
    };
    let u32_at = |o: usize| -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            b.get(o..o + 4).ok_or("truncated PE")?.try_into().unwrap(),
        ))
    };
    if b.get(..2) != Some(b"MZ") {
        return Err(format!("{}: not a PE file", path.display()));
    }
    let pe = u32_at(0x3c)? as usize;
    if b.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Err(format!("{}: missing PE signature", path.display()));
    }
    let num_sections = u16_at(pe + 6)? as usize;
    let opt_size = u16_at(pe + 20)? as usize;
    let opt = pe + 24;
    if u16_at(opt)? != 0x20b {
        return Err(format!("{}: not PE32+ (x86_64)", path.display()));
    }
    // Export directory is data directory entry 0 (offset 112 in PE32+ optional header).
    let export_rva = u32_at(opt + 112)? as usize;
    let export_size = u32_at(opt + 116)? as usize;
    if export_rva == 0 || export_size == 0 {
        return Ok(Vec::new());
    }
    let sec_table = opt + opt_size;
    let mut sections = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let s = sec_table + i * 40;
        let vsize = u32_at(s + 8)? as usize;
        let va = u32_at(s + 12)? as usize;
        let raw_size = u32_at(s + 16)? as usize;
        let raw_ptr = u32_at(s + 20)? as usize;
        sections.push((va, vsize.max(raw_size), raw_ptr, raw_size));
    }
    let rva_to_off = |rva: usize| -> Result<usize, String> {
        sections
            .iter()
            .find_map(|&(va, span, raw_ptr, raw_size)| {
                if rva >= va && rva < va.saturating_add(span) {
                    let delta = rva - va;
                    (delta < raw_size).then_some(raw_ptr + delta)
                } else {
                    None
                }
            })
            .ok_or_else(|| format!("{}: RVA {rva:#x} outside sections", path.display()))
    };
    let exp_off = rva_to_off(export_rva)?;
    let num_names = u32_at(exp_off + 24)? as usize;
    let names_rva = u32_at(exp_off + 32)? as usize;
    if num_names == 0 || names_rva == 0 {
        return Ok(Vec::new());
    }
    let names_off = rva_to_off(names_rva)?;
    let mut out = Vec::with_capacity(num_names);
    for i in 0..num_names {
        let name_rva = u32_at(names_off + i * 4)? as usize;
        let name_off = rva_to_off(name_rva)?;
        let rest = b.get(name_off..).ok_or("export name out of bounds")?;
        let end = rest.iter().position(|&c| c == 0).ok_or("unterminated export name")?;
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if !name.is_empty() {
            out.push(name);
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

struct MsvcEnv {
    bin_dir: PathBuf,
    include: String,
    lib: String,
}

fn latest_subdir(parent: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(parent)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn find_msvc_env() -> Result<MsvcEnv, String> {
    let vs_roots = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
    ];
    let mut vs_root = vs_roots.iter().map(PathBuf::from).find(|p| p.is_dir());
    if vs_root.is_none() {
        let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
        if vswhere.is_file() {
            if let Ok(out) = Command::new(vswhere)
                .args(["-latest", "-products", "*", "-property", "installationPath"])
                .output()
            {
                if out.status.success() {
                    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !s.is_empty() {
                        vs_root = Some(PathBuf::from(s));
                    }
                }
            }
        }
    }
    let vs_root = vs_root.ok_or("cannot locate Visual Studio 2022 installation")?;
    let msvc = latest_subdir(&vs_root.join("VC").join("Tools").join("MSVC"))
        .ok_or("cannot locate VC\\Tools\\MSVC version directory")?;
    let bin_dir = msvc.join("bin").join("Hostx64").join("x64");
    if !bin_dir.join("ml64.exe").is_file() || !bin_dir.join("cl.exe").is_file() {
        return Err(format!("missing ml64.exe/cl.exe in {}", bin_dir.display()));
    }
    let sdk_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10");
    let sdk_inc = latest_subdir(&sdk_root.join("Include"))
        .ok_or("cannot locate Windows Kits 10 Include directory")?;
    let sdk_lib = latest_subdir(&sdk_root.join("Lib"))
        .ok_or("cannot locate Windows Kits 10 Lib directory")?;

    let include = [
        msvc.join("include"),
        sdk_inc.join("ucrt"),
        sdk_inc.join("um"),
        sdk_inc.join("shared"),
    ]
    .iter()
    .map(|p| p.display().to_string())
    .collect::<Vec<_>>()
    .join(";");

    let lib = [
        msvc.join("lib").join("x64"),
        sdk_lib.join("ucrt").join("x64"),
        sdk_lib.join("um").join("x64"),
    ]
    .iter()
    .map(|p| p.display().to_string())
    .collect::<Vec<_>>()
    .join(";");

    Ok(MsvcEnv { bin_dir, include, lib })
}

const RUNTIME_WIN_C: &str = r#"#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>

extern const char *const vf_targets[];
void *vf_slots[VF_NSLOTS + 1];

static INIT_ONCE g_once = INIT_ONCE_STATIC_INIT;
static HMODULE g_real = NULL;
static volatile LONG g_shutdown_reg = 0;

#if VF_NICPT > 0
void *vf_icpt[VF_NICPT + 1];
extern const char *const vf_icpt_names[];
extern const unsigned int vf_icpt_slots[];
static INIT_ONCE g_rt_once = INIT_ONCE_STATIC_INIT;
static HMODULE g_rt = NULL;
static int g_rt_ok = 0;
#endif

typedef void (*vf_bypass_fn)(void);
typedef void (*vf_on_shutdown_reg_fn)(void (*cb)(void));

static int vf_not_supported_stub(void) {
    return VF_STATUS_NS;
}

static int vf_shutdown_noop_stub(void) {
    return 0;
}

static void vf_on_process_shutdown(void) {
    for (unsigned int i = 0; i < VF_NSLOTS; ++i) {
        InterlockedExchangePointer(&vf_slots[i], (void *)vf_shutdown_noop_stub);
    }
#if VF_NICPT > 0
    for (unsigned int j = 0; j < VF_NICPT; ++j) {
        InterlockedExchangePointer(&vf_icpt[j], (void *)vf_shutdown_noop_stub);
    }
#endif
}

static HMODULE load_with_bypass(const wchar_t *path) {
    HMODULE inj = GetModuleHandleW(L"vf_inject.dll");
    vf_bypass_fn enter = inj ? (vf_bypass_fn)GetProcAddress(inj, "vf_inject_bypass_enter") : NULL;
    vf_bypass_fn leave = inj ? (vf_bypass_fn)GetProcAddress(inj, "vf_inject_bypass_leave") : NULL;
    if (enter) enter();
    HMODULE h = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (leave) leave();
    return h;
}

static void register_shutdown_guard(void) {
    if (InterlockedCompareExchange(&g_shutdown_reg, 1, 0) != 0) return;
    HMODULE inj = GetModuleHandleW(L"vf_inject.dll");
    if (!inj) return;
    vf_on_shutdown_reg_fn reg = (vf_on_shutdown_reg_fn)GetProcAddress(inj, "vf_inject_on_shutdown");
    if (reg) reg(vf_on_process_shutdown);
}

static BOOL CALLBACK init_real_lib(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    wchar_t buf[4096];
    DWORD n = GetEnvironmentVariableW(VF_ENV_W, buf, 4096);
    if (n > 0 && n < 4096) {
        g_real = load_with_bypass(buf);
        if (g_real) { register_shutdown_guard(); return TRUE; }
    }
    n = GetEnvironmentVariableW(L"VF_CUDA12", buf, 4096);
    if (n > 0 && n + 128 < 4096) {
        wchar_t full[4096];
        _snwprintf_s(full, 4096, _TRUNCATE, L"%s\\%s", buf, VF_TARGET_W);
        g_real = load_with_bypass(full);
        if (g_real) { register_shutdown_guard(); return TRUE; }
    }
    g_real = load_with_bypass(L"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.9\\bin\\" VF_TARGET_W);
    if (g_real) { register_shutdown_guard(); return TRUE; }
    g_real = load_with_bypass(VF_TARGET_W);
    if (g_real) {
        register_shutdown_guard();
    } else {
        fprintf(stderr, "[volta-forever] %s: cannot load CUDA 12.9 library %s (set VF_CUDA12 or run `vf fetch --all`)\n",
                VF_LIB, VF_TARGET);
    }
    return TRUE;
}

void *vf_fwd_resolve(unsigned int idx) {
    InitOnceExecuteOnce(&g_once, init_real_lib, NULL, NULL);
    if (!g_real || idx >= VF_NSLOTS) {
        vf_slots[idx < VF_NSLOTS ? idx : VF_NSLOTS] = (void *)vf_not_supported_stub;
        return (void *)vf_not_supported_stub;
    }
    FARPROC p = GetProcAddress(g_real, vf_targets[idx]);
    if (!p) {
        fprintf(stderr, "[volta-forever] %s: symbol `%s` not found in %s\n", VF_LIB, vf_targets[idx], VF_TARGET);
        vf_slots[idx] = (void *)vf_not_supported_stub;
        return (void *)vf_not_supported_stub;
    }
    InterlockedExchangePointer(&vf_slots[idx], (void *)p);
    return (void *)p;
}

#if VF_NICPT > 0
static int env_switch_on(const wchar_t *name) {
    wchar_t buf[32];
    DWORD n = GetEnvironmentVariableW(name, buf, 32);
    return n > 0 && n < 32 && !(n == 1 && buf[0] == L'0');
}

static int env_eq_w(const wchar_t *name, const wchar_t *val) {
    wchar_t buf[32];
    DWORD n = GetEnvironmentVariableW(name, buf, 32);
    return n > 0 && n < 32 && wcscmp(buf, val) == 0;
}

static BOOL CALLBACK init_bf16_runtime(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    int is_safe = env_eq_w(L"VF_SAFE", L"1");
    int fp8_on = !is_safe && !env_eq_w(L"VF_CUBLAS_FP8", L"0");
    int tcf_on = !is_safe && !env_eq_w(L"VF_CUBLAS_BF16_TC_FAST", L"0");
    int i8_on = !is_safe && !env_eq_w(L"VF_CUBLAS_INT8_TC", L"0");
    if (!env_switch_on(L"VF_CUBLAS_BF16_TC") && !tcf_on &&
        !env_switch_on(L"VF_CUBLAS_BF16_SKINNY") &&
        !i8_on && !env_switch_on(L"VF_CUBLAS_INT8_TC_FAST") &&
        !env_switch_on(L"VF_CUBLAS_FP16_ACC") && !fp8_on) {
        return TRUE;
    }
    HMODULE self = NULL;
    wchar_t path[4096];
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)(void *)init_bf16_runtime, &self) ||
        !self) {
        return TRUE;
    }
    DWORD n = GetModuleFileNameW(self, path, 4096);
    if (n == 0 || n >= 4096) return TRUE;
    wchar_t *slash = wcsrchr(path, L'\\');
    wchar_t *fslash = wcsrchr(path, L'/');
    if (fslash && (!slash || fslash > slash)) slash = fslash;
    if (!slash) return TRUE;
    slash[1] = L'\0';
    if ((size_t)(slash - path) + 32 >= 4096) return TRUE;
    wcscat_s(path, 4096, L"vf_cublas_bf16.dll");
    HMODULE h = load_with_bypass(path);
    if (!h) {
        fprintf(stderr, "[volta-forever] %s: cannot load sibling vf_cublas_bf16.dll (error %lu); forwarding to %s\n",
                VF_LIB, (unsigned long)GetLastError(), VF_TARGET);
        return TRUE;
    }
    typedef int (*init_fn_t)(void);
    init_fn_t init_fn = (init_fn_t)GetProcAddress(h, "vf_bf16_init");
    if (init_fn && init_fn()) {
        g_rt = h;
        g_rt_ok = 1;
        register_shutdown_guard();
    }
    return TRUE;
}

void *vf_icpt_resolve(unsigned int j) {
    InitOnceExecuteOnce(&g_rt_once, init_bf16_runtime, NULL, NULL);
    void *p = NULL;
    if (g_rt_ok && j < VF_NICPT) {
        p = (void *)GetProcAddress(g_rt, vf_icpt_names[j]);
    }
    if (!p && j < VF_NICPT) {
        p = vf_fwd_resolve(vf_icpt_slots[j]);
    }
    if (!p) {
        p = (void *)vf_not_supported_stub;
    }
    if (j < VF_NICPT) {
        InterlockedExchangePointer(&vf_icpt[j], p);
    }
    return p;
}
#endif

void vf_unsupported(volatile LONG *said, const char *name) {
    if (InterlockedCompareExchange(said, 1, 0) == 0) {
        fprintf(stderr, "[volta-forever] %s: `%s` is not available in CUDA 12.9 (%s); returning not-supported (%d)\n",
                VF_LIB, name, VF_TARGET, VF_STATUS_NS);
    }
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
    }
    return TRUE;
}
"#;

fn c_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn build_one(
    spec: &WinLibSpec,
    old_dir: &Path,
    new_dir: Option<&Path>,
    out_dir: &Path,
    gen_root: &Path,
    msvc: &MsvcEnv,
) -> Result<(usize, usize), String> {
    let old_dll = old_dir.join(spec.old_name);
    if !old_dll.is_file() {
        return Err(format!("missing CUDA 12.9 DLL: {}", old_dll.display()));
    }
    let old_exports = parse_pe_exports(&old_dll)?;
    let old_set: BTreeSet<String> = old_exports.iter().cloned().collect();

    let mut forwards: Vec<(String, String)> = Vec::new(); // (export_name, target_12_name)
    let mut stubs: Vec<String> = Vec::new();

    if let Some(ndir) = new_dir
        && ndir.join(spec.new_name).is_file()
    {
        let new_exports = parse_pe_exports(&ndir.join(spec.new_name))?;
        for name in new_exports {
            if old_set.contains(&name) {
                forwards.push((name.clone(), name));
            } else if let Some((new_pfx, old_pfx)) = spec.rename_prefix
                && let Some(rest) = name.strip_prefix(new_pfx)
            {
                let old_name = format!("{old_pfx}{rest}");
                if old_set.contains(&old_name) {
                    forwards.push((name, old_name));
                } else {
                    stubs.push(name);
                }
            } else {
                stubs.push(name);
            }
        }
    } else {
        // Fast mode from CUDA 12.9 DLL alone: forward all 12.9 exports (with rename_prefix applied if any).
        for old_name in old_exports {
            let export_name = if let Some((new_pfx, old_pfx)) = spec.rename_prefix
                && let Some(rest) = old_name.strip_prefix(old_pfx)
            {
                format!("{new_pfx}{rest}")
            } else {
                old_name.clone()
            };
            forwards.push((export_name, old_name));
        }
    }

    // Check if this library has bf16tc / int8tc inline intercept slots (cublas, cublasLt).
    let mut icpt_of: BTreeMap<usize, usize> = BTreeMap::new(); // forward_slot_idx -> icpt_idx
    let mut icpt_names: Vec<String> = Vec::new();
    let mut icpt_slots: Vec<usize> = Vec::new();
    if let Some(variant) = bf16::variant_of(spec.key) {
        for &icpt_export in variant.intercepts {
            if let Some(slot_idx) = forwards
                .iter()
                .position(|(exp, tgt)| exp == icpt_export && tgt == icpt_export)
            {
                let j = icpt_names.len();
                icpt_of.insert(slot_idx, j);
                icpt_names.push(bf16::runtime_symbol(icpt_export));
                icpt_slots.push(slot_idx);
            }
        }
    }

    let work = gen_root.join(spec.key);
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    // 1. Emit MASM x64 assembly (`fwd.asm`)
    let mut asm = String::new();
    asm.push_str("; Generated by vf-fwdgen win\n");
    asm.push_str("EXTERN vf_fwd_resolve:PROC\n");
    asm.push_str("EXTERN vf_slots:QWORD\n");
    if !icpt_names.is_empty() {
        asm.push_str("EXTERN vf_icpt_resolve:PROC\n");
        asm.push_str("EXTERN vf_icpt:QWORD\n");
    }
    asm.push_str("\n.code\n\n");
    asm.push_str(
        "vf_fwd_slow PROC FRAME\n\
         \tsub rsp, 152\n\
         \t.allocstack 152\n\
         \t.endprolog\n\
         \tmov qword ptr [rsp + 32], rcx\n\
         \tmov qword ptr [rsp + 40], rdx\n\
         \tmov qword ptr [rsp + 48], r8\n\
         \tmov qword ptr [rsp + 56], r9\n\
         \tmov qword ptr [rsp + 64], r10\n\
         \tmovaps xmmword ptr [rsp + 80], xmm0\n\
         \tmovaps xmmword ptr [rsp + 96], xmm1\n\
         \tmovaps xmmword ptr [rsp + 112], xmm2\n\
         \tmovaps xmmword ptr [rsp + 128], xmm3\n\
         \tmov ecx, r11d\n\
         \tcall vf_fwd_resolve\n\
         \tmov rcx, qword ptr [rsp + 32]\n\
         \tmov rdx, qword ptr [rsp + 40]\n\
         \tmov r8, qword ptr [rsp + 48]\n\
         \tmov r9, qword ptr [rsp + 56]\n\
         \tmov r10, qword ptr [rsp + 64]\n\
         \tmovaps xmm0, xmmword ptr [rsp + 80]\n\
         \tmovaps xmm1, xmmword ptr [rsp + 96]\n\
         \tmovaps xmm2, xmmword ptr [rsp + 112]\n\
         \tmovaps xmm3, xmmword ptr [rsp + 128]\n\
         \tadd rsp, 152\n\
         \tjmp rax\n\
         vf_fwd_slow ENDP\n\n",
    );
    if !icpt_names.is_empty() {
        asm.push_str(
            "vf_icpt_slow PROC FRAME\n\
             \tsub rsp, 152\n\
             \t.allocstack 152\n\
             \t.endprolog\n\
             \tmov qword ptr [rsp + 32], rcx\n\
             \tmov qword ptr [rsp + 40], rdx\n\
             \tmov qword ptr [rsp + 48], r8\n\
             \tmov qword ptr [rsp + 56], r9\n\
             \tmov qword ptr [rsp + 64], r10\n\
             \tmovaps xmmword ptr [rsp + 80], xmm0\n\
             \tmovaps xmmword ptr [rsp + 96], xmm1\n\
             \tmovaps xmmword ptr [rsp + 112], xmm2\n\
             \tmovaps xmmword ptr [rsp + 128], xmm3\n\
             \tmov ecx, r11d\n\
             \tcall vf_icpt_resolve\n\
             \tmov rcx, qword ptr [rsp + 32]\n\
             \tmov rdx, qword ptr [rsp + 40]\n\
             \tmov r8, qword ptr [rsp + 48]\n\
             \tmov r9, qword ptr [rsp + 56]\n\
             \tmov r10, qword ptr [rsp + 64]\n\
             \tmovaps xmm0, xmmword ptr [rsp + 80]\n\
             \tmovaps xmm1, xmmword ptr [rsp + 96]\n\
             \tmovaps xmm2, xmmword ptr [rsp + 112]\n\
             \tmovaps xmm3, xmmword ptr [rsp + 128]\n\
             \tadd rsp, 152\n\
             \tjmp rax\n\
             vf_icpt_slow ENDP\n\n",
        );
    }

    for i in 0..forwards.len() {
        if let Some(&j) = icpt_of.get(&i) {
            let off = 8 * j;
            writeln!(
                asm,
                "PUBLIC vf_fn_{i}\n\
                 vf_fn_{i} PROC\n\
                 \tmov rax, qword ptr [vf_icpt + {off}]\n\
                 \ttest rax, rax\n\
                 \tjz L_s_{i}\n\
                 \tjmp rax\n\
                 L_s_{i}:\n\
                 \tmov r11d, {j}\n\
                 \tjmp vf_icpt_slow\n\
                 vf_fn_{i} ENDP"
            )
            .unwrap();
        } else {
            let off = 8 * i;
            writeln!(
                asm,
                "PUBLIC vf_fn_{i}\n\
                 vf_fn_{i} PROC\n\
                 \tmov rax, qword ptr [vf_slots + {off}]\n\
                 \ttest rax, rax\n\
                 \tjz L_s_{i}\n\
                 \tjmp rax\n\
                 L_s_{i}:\n\
                 \tmov r11d, {i}\n\
                 \tjmp vf_fwd_slow\n\
                 vf_fn_{i} ENDP"
            )
            .unwrap();
        }
    }
    asm.push_str("\nEND\n");
    std::fs::write(work.join("fwd.asm"), &asm).map_err(|e| e.to_string())?;

    // 2. Emit C runtime (`fwd.c`)
    let mut c = String::new();
    let env_name = format!("VF_FWD_{}", spec.key.to_uppercase().replace('-', "_"));
    writeln!(c, "#define VF_LIB {}", c_escape(spec.new_name)).unwrap();
    writeln!(c, "#define VF_TARGET {}", c_escape(spec.old_name)).unwrap();
    writeln!(c, "#define VF_TARGET_W L{}", c_escape(spec.old_name)).unwrap();
    writeln!(c, "#define VF_ENV_W L{}", c_escape(&env_name)).unwrap();
    writeln!(c, "#define VF_NSLOTS {}", forwards.len()).unwrap();
    writeln!(c, "#define VF_NICPT {}", icpt_names.len()).unwrap();
    writeln!(c, "#define VF_STATUS_NS {}", spec.not_supported).unwrap();
    c.push_str(RUNTIME_WIN_C);
    c.push_str("\nconst char *const vf_targets[VF_NSLOTS + 1] = {\n");
    for (_, target) in &forwards {
        writeln!(c, "    {},", c_escape(target)).unwrap();
    }
    c.push_str("    NULL\n};\n");
    if !icpt_names.is_empty() {
        c.push_str("const char *const vf_icpt_names[VF_NICPT + 1] = {\n");
        for name in &icpt_names {
            writeln!(c, "    {},", c_escape(name)).unwrap();
        }
        c.push_str("    NULL\n};\nconst unsigned int vf_icpt_slots[VF_NICPT + 1] = {\n");
        for &slot in &icpt_slots {
            writeln!(c, "    {slot},").unwrap();
        }
        c.push_str("    0\n};\n");
    }
    for (j, name) in stubs.iter().enumerate() {
        writeln!(
            c,
            "int vf_stub_{j}(void) {{ static volatile LONG said = 0; vf_unsupported(&said, {}); return VF_STATUS_NS; }}",
            c_escape(name)
        )
        .unwrap();
    }
    std::fs::write(work.join("fwd.c"), &c).map_err(|e| e.to_string())?;

    // 3. Emit `.def` file mapping exact export names to internal symbols
    let mut def = format!("LIBRARY {}\nEXPORTS\n", spec.new_name);
    for (i, (export_name, _)) in forwards.iter().enumerate() {
        writeln!(def, "    {export_name}=vf_fn_{i}").unwrap();
    }
    for (j, name) in stubs.iter().enumerate() {
        writeln!(def, "    {name}=vf_stub_{j}").unwrap();
    }
    std::fs::write(work.join("fwd.def"), &def).map_err(|e| e.to_string())?;

    // 4. Assemble, compile, and link directly via MSVC tools (no cmd.exe needed)
    let out_dll = out_dir.join(spec.new_name);
    let obj_asm = work.join("fwd_asm.obj");
    let obj_c = work.join("fwd_c.obj");
    let src_asm = work.join("fwd.asm");
    let src_c = work.join("fwd.c");
    let def_path = work.join("fwd.def");

    let run_tool = |exe: &str, args: &[String]| -> Result<(), String> {
        let out = Command::new(msvc.bin_dir.join(exe))
            .args(args)
            .env("INCLUDE", &msvc.include)
            .env("LIB", &msvc.lib)
            .output()
            .map_err(|e| format!("{exe}: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "{exe} failed for {}:\n{}\n{}",
                spec.new_name,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    };

    run_tool(
        "ml64.exe",
        &[
            "/nologo".into(),
            "/c".into(),
            format!("/Fo{}", obj_asm.display()),
            src_asm.display().to_string(),
        ],
    )?;
    run_tool(
        "cl.exe",
        &[
            "/nologo".into(),
            "/O2".into(),
            "/MT".into(),
            "/W3".into(),
            "/c".into(),
            format!("/Fo{}", obj_c.display()),
            src_c.display().to_string(),
        ],
    )?;
    run_tool(
        "link.exe",
        &[
            "/nologo".into(),
            "/DLL".into(),
            format!("/DEF:{}", def_path.display()),
            format!("/OUT:{}", out_dll.display()),
            obj_asm.display().to_string(),
            obj_c.display().to_string(),
            "kernel32.lib".into(),
        ],
    )?;
    Ok((forwards.len(), stubs.len()))
}

/// Emit a minimal x86_64 COFF `.obj` holding `data` verbatim in a 64-byte-aligned `.rdata`
/// section under external symbol `sym_name`. Because the bytes sit verbatim in `.rdata`,
/// `vf-proxy`'s PE scanner (`callers.rs`) discovers `vf_fatbin::MAGIC` and classifies the DLL
/// as `Caller::Native` (compute capability 7.0).
fn write_fatbin_coff_obj(path: &Path, sym_name: &str, data: &[u8]) -> Result<(), String> {
    let mut obj = Vec::with_capacity(60 + data.len() + 64);
    let sym_table_off = (20 + 40 + data.len()) as u32;
    // COFF File Header (20 bytes)
    obj.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine: AMD64
    obj.extend_from_slice(&1u16.to_le_bytes()); // NumberOfSections
    obj.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    obj.extend_from_slice(&sym_table_off.to_le_bytes()); // PointerToSymbolTable
    obj.extend_from_slice(&1u32.to_le_bytes()); // NumberOfSymbols
    obj.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
    obj.extend_from_slice(&0u16.to_le_bytes()); // Characteristics
    // Section Header: .rdata (40 bytes)
    obj.extend_from_slice(b".rdata\0\0");
    obj.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
    obj.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
    obj.extend_from_slice(&(data.len() as u32).to_le_bytes()); // SizeOfRawData
    obj.extend_from_slice(&60u32.to_le_bytes()); // PointerToRawData
    obj.extend_from_slice(&0u32.to_le_bytes()); // PointerToRelocations
    obj.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
    obj.extend_from_slice(&0u16.to_le_bytes()); // NumberOfRelocations
    obj.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
    // IMAGE_SCN_CNT_INITIALIZED_DATA (0x40) | IMAGE_SCN_MEM_READ (0x40000000) | IMAGE_SCN_ALIGN_64BYTES (0x00700000)
    obj.extend_from_slice(&0x4070_0040u32.to_le_bytes());
    // Raw section data
    obj.extend_from_slice(data);
    // Symbol Table (18 bytes) - external symbol at offset 0 of section 1
    obj.extend_from_slice(&0u32.to_le_bytes()); // Zeroes -> long name in string table
    obj.extend_from_slice(&4u32.to_le_bytes()); // Offset in string table (right after 4-byte size)
    obj.extend_from_slice(&0u32.to_le_bytes()); // Value
    obj.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber (1-based)
    obj.extend_from_slice(&0u16.to_le_bytes()); // Type
    obj.push(2u8); // StorageClass: IMAGE_SYM_CLASS_EXTERNAL
    obj.push(0u8); // NumberOfAuxSymbols
    // String Table
    let str_len = (4 + sym_name.len() + 1) as u32;
    obj.extend_from_slice(&str_len.to_le_bytes());
    obj.extend_from_slice(sym_name.as_bytes());
    obj.push(0u8);
    std::fs::write(path, &obj).map_err(|e| format!("{}: {e}", path.display()))
}

fn build_bf16_runtime_win(out_dir: &Path, gen_root: &Path, msvc: &MsvcEnv) -> Result<PathBuf, String> {
    let problems = bf16::check_kernels();
    if !problems.is_empty() {
        return Err(format!("bf16 kernels check failed: {}", problems.join("; ")));
    }
    let work = gen_root.join("bf16tc-runtime");
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    std::fs::write(work.join("runtime.c"), bf16::RT_C).map_err(|e| e.to_string())?;
    std::fs::write(work.join("decls.h"), bf16::RT_DECLS).map_err(|e| e.to_string())?;
    std::fs::write(work.join("abi.h"), bf16::RT_ABI).map_err(|e| e.to_string())?;

    let obj_fatbin = work.join("kernels_fatbin.obj");
    write_fatbin_coff_obj(&obj_fatbin, "vf_bf16_fatbin", bf16::FATBIN)?;

    let mut def = String::from("LIBRARY vf_cublas_bf16.dll\nEXPORTS\n    vf_bf16_init\n");
    for v in bf16::VARIANTS {
        for &name in v.intercepts {
            writeln!(def, "    {}", bf16::runtime_symbol(name)).unwrap();
        }
    }
    let def_path = work.join("vf_cublas_bf16.def");
    std::fs::write(&def_path, &def).map_err(|e| e.to_string())?;

    let obj_rt = work.join("runtime.obj");
    let src_rt = work.join("runtime.c");
    let out_dll = out_dir.join("vf_cublas_bf16.dll");

    let run_tool = |exe: &str, args: &[String]| -> Result<(), String> {
        let out = Command::new(msvc.bin_dir.join(exe))
            .args(args)
            .env("INCLUDE", &msvc.include)
            .env("LIB", &msvc.lib)
            .output()
            .map_err(|e| format!("{exe}: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "{exe} failed for vf_cublas_bf16.dll:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    };

    run_tool(
        "cl.exe",
        &[
            "/nologo".into(),
            "/O2".into(),
            "/MT".into(),
            "/W3".into(),
            "/std:c11".into(),
            "/D_CRT_SECURE_NO_WARNINGS".into(),
            "/wd4200".into(),
            "/c".into(),
            format!("/I{}", work.display()),
            format!("/Fo{}", obj_rt.display()),
            src_rt.display().to_string(),
        ],
    )?;
    run_tool(
        "link.exe",
        &[
            "/nologo".into(),
            "/DLL".into(),
            format!("/DEF:{}", def_path.display()),
            format!("/OUT:{}", out_dll.display()),
            obj_rt.display().to_string(),
            obj_fatbin.display().to_string(),
            "kernel32.lib".into(),
        ],
    )?;

    // Self-verify exports and embedded sm_70 fatbin bytes.
    let exports = parse_pe_exports(&out_dll)?;
    let exp_set: BTreeSet<String> = exports.into_iter().collect();
    let mut want: BTreeSet<String> = BTreeSet::new();
    want.insert("vf_bf16_init".into());
    for v in bf16::VARIANTS {
        for &n in v.intercepts {
            want.insert(bf16::runtime_symbol(n));
        }
    }
    if exp_set != want {
        return Err(format!(
            "vf_cublas_bf16.dll exports mismatch: got {:?}, want {:?}",
            exp_set, want
        ));
    }
    let dll_bytes = std::fs::read(&out_dll).map_err(|e| e.to_string())?;
    if !dll_bytes.windows(bf16::FATBIN.len()).any(|w| w == bf16::FATBIN) {
        return Err("vf_cublas_bf16.dll is missing embedded sm_70 kernels.fatbin".into());
    }
    Ok(out_dll)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let (mut old, mut new, mut out, mut only) = (None, None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--old" => old = Some(PathBuf::from(val()?)),
            "--new" => new = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--only" => only = Some(val()?.split(',').map(str::to_string).collect::<Vec<_>>()),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let old = old.ok_or("--old <CUDA_12_9_BIN> is required")?;
    let out = out.ok_or("--out <OUT_DIR> is required")?;
    let msvc = find_msvc_env()?;
    let gen_root = out.join(".gen");

    let selected: Vec<&WinLibSpec> = match &only {
        None => WIN_LIBS.iter().collect(),
        Some(keys) => keys
            .iter()
            .map(|k| {
                WIN_LIBS
                    .iter()
                    .find(|l| l.key.eq_ignore_ascii_case(k))
                    .ok_or_else(|| format!("no Windows library `{k}`"))
            })
            .collect::<Result<_, _>>()?,
    };

    let mut total_fwd = 0usize;
    let mut total_stub = 0usize;
    let mut need_bf16_rt = false;
    for spec in selected {
        if bf16::variant_of(spec.key).is_some() {
            need_bf16_rt = true;
        }
        let (nf, ns) = build_one(spec, &old, new.as_deref(), &out, &gen_root, &msvc)?;
        total_fwd += nf;
        total_stub += ns;
        println!(
            "built {:<26} ({nf} forwards, {ns} stubs) -> {}",
            spec.new_name, spec.old_name
        );
    }
    if need_bf16_rt {
        let rt = build_bf16_runtime_win(&out, &gen_root, &msvc)?;
        let n_exports = 1 + bf16::VARIANTS.iter().map(|v| v.intercepts.len()).sum::<usize>();
        println!(
            "built {:<26} ({n_exports} exports, embedded sm_70 fatbin {} B)",
            rt.file_name().unwrap().to_string_lossy(),
            bf16::FATBIN.len()
        );
    }
    println!(
        "done: {} libraries ({total_fwd} forwarded exports, {total_stub} stubs) -> {}",
        only.as_ref().map_or(WIN_LIBS.len(), Vec::len),
        out.display()
    );
    Ok(())
}
