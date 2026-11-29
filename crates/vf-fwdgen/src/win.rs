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

use std::collections::BTreeSet;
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

    let work = gen_root.join(spec.key);
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    // 1. Emit MASM x64 assembly (`fwd.asm`)
    let mut asm = String::new();
    asm.push_str("; Generated by vf-fwdgen win\n");
    asm.push_str("EXTERN vf_fwd_resolve:PROC\n");
    asm.push_str("EXTERN vf_slots:QWORD\n\n");
    asm.push_str(".code\n\n");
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

    for i in 0..forwards.len() {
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
    writeln!(c, "#define VF_STATUS_NS {}", spec.not_supported).unwrap();
    c.push_str(RUNTIME_WIN_C);
    c.push_str("\nconst char *const vf_targets[VF_NSLOTS + 1] = {\n");
    for (_, target) in &forwards {
        writeln!(c, "    {},", c_escape(target)).unwrap();
    }
    c.push_str("    NULL\n};\n");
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
    for spec in selected {
        let (nf, ns) = build_one(spec, &old, new.as_deref(), &out, &gen_root, &msvc)?;
        total_fwd += nf;
        total_stub += ns;
        println!(
            "built {:<26} ({nf} forwards, {ns} stubs) -> {}",
            spec.new_name, spec.old_name
        );
    }
    println!(
        "done: {} libraries ({total_fwd} forwarded exports, {total_stub} stubs) -> {}",
        only.as_ref().map_or(WIN_LIBS.len(), Vec::len),
        out.display()
    );
    Ok(())
}
