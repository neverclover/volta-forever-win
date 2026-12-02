//! Native Windows launcher and environment manager (`vf.exe`) for volta-forever.
//!
//! Commands:
//! - `vf <program> [args...]`  Run an unmodified CUDA 13 program on Volta via early DLL injection
//! - `vf shell [pwsh|cmd]`     Start an interactive shell whose entire child-process tree uses VF
//! - `vf venv <DIR> [--off]`   Enable/disable zero-prefix VF inside a Python virtual environment
//! - `vf doctor`               Inspect GPUs, driver branch, TCC/WDDM mode, CUDA 12.9 libs, and VF files
//! - `vf fetch [--only REGEX]` Download NVIDIA CUDA 12.9.2 Windows x86_64 runtime DLLs
//! - `vf deploy <DIR> [--off]` Drop-in (no-injection) deployment of proxy + forwarder DLLs into an app dir
//! - `vf version`              Print version

#[cfg(not(windows))]
fn main() {
    eprintln!("vf-launcher is for Windows; use scripts/vf on Linux.");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::run());
}

#[cfg(windows)]
mod win {
    use std::collections::BTreeMap;
    use std::ffi::{OsStr, OsString};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use windows_sys::Win32::Foundation::{CloseHandle, FALSE, HANDLE, TRUE};
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAllocEx, VirtualFreeEx,
    };
    use windows_sys::Win32::System::Threading::{
        CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, CreateRemoteThread,
        GetExitCodeProcess, INFINITE, IsWow64Process, PROCESS_INFORMATION, ResumeThread,
        STARTUPINFOW, WaitForSingleObject,
    };

    const VERSION: &str = env!("CARGO_PKG_VERSION");
    const REDIST_BASE: &str = "https://developer.download.nvidia.com/compute/cuda/redist";
    const REDIST_MANIFEST: &str =
        "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.2.json";

    struct Layout {
        home: PathBuf,
        nvcuda_dll: PathBuf,
        inject_dll: PathBuf,
        jitlink_dll: Option<PathBuf>,
        forward_dir: Option<PathBuf>,
        cuda12_bin: Option<PathBuf>,
        python_dir: Option<PathBuf>,
    }

    fn locate_layout() -> Result<Layout, String> {
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let exe_dir = exe.parent().ok_or("cannot determine executable directory")?;

        // Support both installed layout (`dist/win/{vf.exe,nvcuda.dll,vf_inject.dll,forward/}`)
        // and cargo target layout (`target/release/vf.exe` with sibling DLLs or `../../dist/win/`).
        let candidates = [
            exe_dir.to_path_buf(),
            exe_dir.join("..").join("..").join("dist").join("win"),
        ];

        let home = candidates
            .iter()
            .find(|d| d.join("nvcuda.dll").exists() && d.join("vf_inject.dll").exists())
            .cloned()
            .unwrap_or_else(|| exe_dir.to_path_buf());

        let nvcuda_dll = home.join("nvcuda.dll");
        let inject_dll = home.join("vf_inject.dll");
        let jitlink_dll = [
            home.join("nvJitLink_130_0.dll"),
            home.join("forward").join("nvJitLink_130_0.dll"),
        ]
        .into_iter()
        .find(|p| p.exists());
        let forward_dir = [home.join("forward"), home.clone()]
            .into_iter()
            .find(|d| d.is_dir() && has_forwarders(d));
        let cuda12_bin = find_cuda12_bin(&home);
        let python_dir = [
            home.join("python"),
            home.join("..").join("..").join("python"),
        ]
        .into_iter()
        .find(|d| d.join("sitecustomize.py").is_file() && d.join("volta_forever_triton.py").is_file());

        Ok(Layout {
            home,
            nvcuda_dll,
            inject_dll,
            jitlink_dll,
            forward_dir,
            cuda12_bin,
            python_dir,
        })
    }

    fn has_forwarders(dir: &Path) -> bool {
        dir.join("cublas64_13.dll").exists() || dir.join("cufft64_12.dll").exists()
    }

    fn default_cuda12_dir() -> Option<PathBuf> {
        std::env::var_os("LOCALAPPDATA")
            .map(|l| PathBuf::from(l).join("volta-forever").join("cuda12"))
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .map(|u| PathBuf::from(u).join(".local").join("share").join("volta-forever").join("cuda12"))
            })
    }

    fn find_cuda12_bin(home: &Path) -> Option<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(v) = std::env::var("VF_CUDA12")
            && !v.is_empty()
        {
            let p = PathBuf::from(v);
            dirs.push(p.join("bin"));
            dirs.push(p);
        }
        if let Some(d) = default_cuda12_dir() {
            dirs.push(d.join("bin"));
            dirs.push(d);
        }
        dirs.push(home.join("cuda12").join("bin"));
        // System-installed NVIDIA CUDA 12.9 toolkit (zero-download out-of-the-box experience!)
        for ver in ["v12.9", "v12.8", "v12.6"] {
            dirs.push(
                PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
                    .join(ver)
                    .join("bin"),
            );
        }
        if let Ok(cp) = std::env::var("CUDA_PATH_V12_9") {
            dirs.push(PathBuf::from(cp).join("bin"));
        }
        dirs.into_iter().find(|d| d.join("cublas64_12.dll").exists())
    }

    fn build_audit_map(layout: &Layout) -> String {
        let mut pairs: Vec<String> = Vec::new();
        // Prepend user's VF_AUDIT_MAP so user overrides take priority (first-match wins).
        if let Ok(existing) = std::env::var("VF_AUDIT_MAP") {
            for item in existing.split(';').filter(|s| !s.trim().is_empty()) {
                pairs.push(item.to_string());
            }
        }
        pairs.push(format!("nvcuda.dll={}", layout.nvcuda_dll.display()));
        if let Some(ref jl) = layout.jitlink_dll {
            // Map both CUDA 13.0 and 13.x nvJitLink DLL names.
            pairs.push(format!("nvJitLink_130_0.dll={}", jl.display()));
        }
        if let Some(ref fdir) = layout.forward_dir {
            if let Ok(rd) = std::fs::read_dir(fdir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("dll")) {
                        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                            let lower = name.to_ascii_lowercase();
                            if lower == "nvcuda.dll" || lower == "vf_inject.dll" || lower.starts_with("vf_") {
                                continue;
                            }
                            pairs.push(format!("{name}={}", path.display()));
                        }
                    }
                }
            }
        }
        pairs.join(";")
    }

    fn build_child_env(layout: &Layout, auto_inject: bool) -> BTreeMap<String, String> {
        let mut env: BTreeMap<String, String> = std::env::vars().collect();
        env.insert("VOLTA_FOREVER".into(), VERSION.into());
        env.insert("VOLTA_FOREVER_HOME".into(), layout.home.display().to_string());
        env.insert("VF_AUDIT_MAP".into(), build_audit_map(layout));
        if auto_inject {
            env.insert("VF_INJECT_AUTO".into(), "1".into());
        }
        if let Some(ref cuda12) = layout.cuda12_bin {
            env.insert("VF_CUDA12".into(), cuda12.display().to_string());
            env.insert("VF_JITLINK_REAL_DIR".into(), cuda12.display().to_string());
            // Prepend cuda12\bin to PATH so forwarded CUDA 12.9 DLLs resolve their companions.
            let path_key = env
                .keys()
                .find(|k| k.eq_ignore_ascii_case("PATH"))
                .cloned()
                .unwrap_or_else(|| "PATH".into());
            let cur = env.get(&path_key).cloned().unwrap_or_default();
            let prefix = cuda12.display().to_string();
            if !cur.to_ascii_lowercase().contains(&prefix.to_ascii_lowercase()) {
                env.insert(path_key, format!("{prefix};{cur}"));
            }
        }
        // Prepend python/ to PYTHONPATH when VF_TRITON_TC or VF_TORCH_SCALED_MM (default on) is active
        // and not VF_SAFE=1 (sitecustomize.py itself keeps Triton hooks gated on VF_TRITON_TC).
        let triton_on = env
            .get("VF_TRITON_TC")
            .is_some_and(|v| !v.trim().is_empty() && v.trim() != "0");
        let scaled_mm_on = env
            .get("VF_TORCH_SCALED_MM")
            .is_none_or(|v| !v.trim().is_empty() && v.trim() != "0");
        let safe_on = env.get("VF_SAFE").is_some_and(|v| v == "1");
        if (triton_on || scaled_mm_on) && !safe_on {
            if let Some(ref pdir) = layout.python_dir {
                let pkey = env
                    .keys()
                    .find(|k| k.eq_ignore_ascii_case("PYTHONPATH"))
                    .cloned()
                    .unwrap_or_else(|| "PYTHONPATH".into());
                let cur = env.get(&pkey).cloned().unwrap_or_default();
                let prefix = pdir.display().to_string();
                if cur.is_empty() {
                    env.insert(pkey, prefix);
                } else if !cur.to_ascii_lowercase().contains(&prefix.to_ascii_lowercase()) {
                    env.insert(pkey, format!("{prefix};{cur}"));
                }
            }
        }
        env
    }

    fn encode_env_block(env: &BTreeMap<String, String>) -> Vec<u16> {
        // Windows requires Unicode environment blocks to be sorted case-insensitively and free of
        // duplicate keys that differ only in case (e.g. `Path` vs `PATH`).
        let mut dedup: BTreeMap<String, (String, String)> = BTreeMap::new();
        for (k, v) in env {
            dedup.insert(k.to_ascii_uppercase(), (k.clone(), v.clone()));
        }
        let mut block = Vec::new();
        for (_upper, (k, v)) in dedup {
            block.extend(OsStr::new(&k).encode_wide());
            block.push(b'=' as u16);
            block.extend(OsStr::new(&v).encode_wide());
            block.push(0);
        }
        block.push(0);
        block
    }

    fn quote_win_arg(arg: &str) -> String {
        if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
            return arg.to_string();
        }
        let mut out = String::from("\"");
        let mut slashes = 0usize;
        for ch in arg.chars() {
            match ch {
                '\\' => slashes += 1,
                '"' => {
                    out.extend(std::iter::repeat_n('\\', slashes * 2 + 1));
                    out.push('"');
                    slashes = 0;
                }
                c => {
                    out.extend(std::iter::repeat_n('\\', slashes));
                    slashes = 0;
                    out.push(c);
                }
            }
        }
        out.extend(std::iter::repeat_n('\\', slashes * 2));
        out.push('"');
        out
    }

    fn resolve_program(prog: &str) -> PathBuf {
        let p = Path::new(prog);
        if p.components().count() > 1 {
            return p.to_path_buf();
        }
        let exts = if p.extension().is_some() {
            vec![""]
        } else {
            vec![".exe", ".com", ".bat", ".cmd", ""]
        };
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Ok(path_var) = std::env::var("PATH") {
            search_dirs.extend(std::env::split_paths(&path_var));
        }
        if let Ok(sysroot) = std::env::var("SystemRoot") {
            search_dirs.push(PathBuf::from(&sysroot).join("System32"));
            search_dirs.push(PathBuf::from(&sysroot));
        }
        for dir in search_dirs {
            for ext in &exts {
                let candidate = dir.join(format!("{prog}{ext}"));
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
        p.to_path_buf()
    }

    fn inject_dll(hprocess: HANDLE, dll_path: &Path) -> Result<(), String> {
        let mut is_wow64: i32 = 0;
        if unsafe { IsWow64Process(hprocess, &mut is_wow64) } != 0 && is_wow64 != 0 {
            return Err("target process is 32-bit (WoW64); volta-forever requires 64-bit x86_64".into());
        }
        let wide: Vec<u16> = dll_path.as_os_str().encode_wide().chain(Some(0)).collect();
        let byte_len = wide.len() * 2;
        let remote = unsafe {
            VirtualAllocEx(
                hprocess,
                std::ptr::null(),
                byte_len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if remote.is_null() {
            return Err(format!("VirtualAllocEx failed: {}", std::io::Error::last_os_error()));
        }
        let ok = unsafe {
            WriteProcessMemory(
                hprocess,
                remote,
                wide.as_ptr().cast(),
                byte_len,
                std::ptr::null_mut(),
            )
        };
        if ok == FALSE {
            unsafe { VirtualFreeEx(hprocess, remote, 0, MEM_RELEASE) };
            return Err(format!(
                "WriteProcessMemory failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let k32_w: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
        let k32 = unsafe { GetModuleHandleW(k32_w.as_ptr()) };
        let load_lib = unsafe { GetProcAddress(k32, c"LoadLibraryW".as_ptr().cast()) }
            .ok_or("GetProcAddress(LoadLibraryW) failed")?;
        let thread = unsafe {
            CreateRemoteThread(
                hprocess,
                std::ptr::null(),
                0,
                Some(std::mem::transmute(load_lib)),
                remote,
                0,
                std::ptr::null_mut(),
            )
        };
        if thread.is_null() {
            unsafe { VirtualFreeEx(hprocess, remote, 0, MEM_RELEASE) };
            return Err(format!(
                "CreateRemoteThread failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe {
            WaitForSingleObject(thread, 15_000);
            CloseHandle(thread);
            VirtualFreeEx(hprocess, remote, 0, MEM_RELEASE);
        }
        Ok(())
    }

    fn launch_injected(layout: &Layout, program: &str, args: &[String], extra_env: &[(&str, &str)]) -> i32 {
        if !layout.nvcuda_dll.exists() {
            eprintln!("[vf] missing proxy DLL: {}", layout.nvcuda_dll.display());
            return 1;
        }
        if !layout.inject_dll.exists() {
            eprintln!("[vf] missing injector DLL: {}", layout.inject_dll.display());
            return 1;
        }

        let resolved = resolve_program(program);
        let mut cmdline = quote_win_arg(&resolved.display().to_string());
        for a in args {
            cmdline.push(' ');
            cmdline.push_str(&quote_win_arg(a));
        }
        let mut cmdline_w: Vec<u16> = OsStr::new(&cmdline).encode_wide().chain(Some(0)).collect();

        let mut env = build_child_env(layout, true);
        for &(k, v) in extra_env {
            env.insert(k.to_string(), v.to_string());
        }
        let env_block = encode_env_block(&env);

        let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };

        let ok = unsafe {
            CreateProcessW(
                std::ptr::null(),
                cmdline_w.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                TRUE,
                CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT,
                env_block.as_ptr().cast(),
                std::ptr::null(),
                &si,
                &mut pi,
            )
        };
        if ok == FALSE {
            eprintln!(
                "[vf] cannot start `{program}`: {}",
                std::io::Error::last_os_error()
            );
            return 127;
        }

        if let Err(e) = inject_dll(pi.hProcess, &layout.inject_dll) {
            eprintln!("[vf] warning: DLL injection failed ({e}); resuming without injection");
        }
        unsafe { ResumeThread(pi.hThread) };
        unsafe { WaitForSingleObject(pi.hProcess, INFINITE) };
        let mut exit_code: u32 = 1;
        unsafe {
            GetExitCodeProcess(pi.hProcess, &mut exit_code);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
        exit_code as i32
    }

    fn cmd_shell(layout: &Layout, args: &[String]) -> i32 {
        let shell = args.first().map(String::as_str).unwrap_or("powershell");
        let (prog, sargs): (&str, Vec<String>) = match shell.to_ascii_lowercase().as_str() {
            "cmd" | "cmd.exe" => (
                "cmd.exe",
                vec!["/K".into(), "prompt [vf] $P$G".into()],
            ),
            "pwsh" | "pwsh.exe" => (
                "pwsh.exe",
                vec![
                    "-NoExit".into(),
                    "-Command".into(),
                    "function prompt { \"[vf] PS $($executionContext.SessionState.Path.CurrentLocation)$('>' * ($nestedPromptLevel + 1)) \" }".into(),
                ],
            ),
            _ => (
                "powershell.exe",
                vec![
                    "-NoExit".into(),
                    "-Command".into(),
                    "function prompt { \"[vf] PS $($executionContext.SessionState.Path.CurrentLocation)$('>' * ($nestedPromptLevel + 1)) \" }".into(),
                ],
            ),
        };
        eprintln!("[vf] entering volta-forever {VERSION} shell (child processes inherit CUDA 13 Volta compatibility)");
        launch_injected(layout, prog, &sargs, &[])
    }

    fn cmd_venv(layout: &Layout, args: &[String]) -> i32 {
        let mut off = false;
        let mut dir: Option<PathBuf> = None;
        for a in args {
            if a == "--off" {
                off = true;
            } else if dir.is_none() {
                dir = Some(PathBuf::from(a));
            }
        }
        let Some(dir) = dir else {
            eprintln!("usage: vf venv [--off] <DIR>");
            return 2;
        };

        if !off && !dir.exists() {
            eprintln!("[vf] creating Python virtual environment at {}", dir.display());
            let st = Command::new("python").args(["-m", "venv"]).arg(&dir).status();
            if !st.is_ok_and(|s| s.success()) {
                eprintln!("[vf] failed to run `python -m venv`");
                return 1;
            }
        }

        let site = dir.join("Lib").join("site-packages");
        if !site.is_dir() {
            eprintln!("[vf] not a Windows Python venv (missing {})", site.display());
            return 1;
        }
        let pth = site.join("volta_forever_venv.pth");
        let py = site.join("volta_forever_bootstrap.py");

        if off {
            let _ = std::fs::remove_file(&pth);
            let _ = std::fs::remove_file(&py);
            println!("[vf] disabled volta-forever in {}", dir.display());
            return 0;
        }

        let map_str = build_audit_map(layout);
        let cuda12_str = layout
            .cuda12_bin
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let py_dir_str = layout
            .python_dir
            .as_ref()
            .and_then(|p| std::fs::canonicalize(p).ok().or_else(|| Some(p.clone())))
            .map(|p| {
                let s = p.display().to_string();
                s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
            })
            .unwrap_or_default();
        let bootstrap = format!(
            r#"# Auto-generated by volta-forever {VERSION} (`vf venv`).
# Activates in-process CUDA 13 -> Volta DLL redirection before PyTorch/CUDA imports.
import ctypes, os, sys

def _activate():
    if os.environ.get("VF_VENV") == "0":
        return
    if os.environ.get("_VF_WIN_ACTIVE") == str(os.getpid()):
        return
    os.environ["_VF_WIN_ACTIVE"] = str(os.getpid())
    os.environ.setdefault("VOLTA_FOREVER", {VERSION:?})
    os.environ.setdefault("VOLTA_FOREVER_HOME", {home:?})
    py_dir = {py_dir:?}
    if py_dir and os.path.isdir(py_dir) and os.environ.get("VF_SAFE") != "1":
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        cur_pp = os.environ.get("PYTHONPATH", "")
        if not cur_pp:
            os.environ["PYTHONPATH"] = py_dir
        elif py_dir.lower() not in cur_pp.lower():
            os.environ["PYTHONPATH"] = py_dir + ";" + cur_pp
    cuda12 = {cuda12:?}
    if cuda12 and os.path.isdir(cuda12):
        os.environ.setdefault("VF_CUDA12", cuda12)
        os.environ.setdefault("VF_JITLINK_REAL_DIR", cuda12)
        try:
            os.add_dll_directory(cuda12)
        except Exception:
            pass
        if cuda12.lower() not in os.environ.get("PATH", "").lower():
            os.environ["PATH"] = cuda12 + ";" + os.environ.get("PATH", "")
    default_map = {map_str:?}
    cur_map = os.environ.get("VF_AUDIT_MAP", "")
    os.environ["VF_AUDIT_MAP"] = (cur_map + ";" + default_map) if cur_map else default_map
    os.environ["VF_INJECT_AUTO"] = "1"
    inject_dll = {inject:?}
    if os.path.isfile(inject_dll):
        try:
            h = ctypes.WinDLL(inject_dll)
            h.vf_inject_init()
        except Exception as e:
            print(f"[vf-venv] warning: failed to activate {{inject_dll}}: {{e}}", file=sys.stderr)

_activate()
"#,
            home = layout.home.display().to_string(),
            py_dir = py_dir_str,
            cuda12 = cuda12_str,
            map_str = map_str,
            inject = layout.inject_dll.display().to_string(),
        );

        if let Err(e) = std::fs::write(&py, bootstrap) {
            eprintln!("[vf] cannot write {}: {e}", py.display());
            return 1;
        }
        if let Err(e) = std::fs::write(&pth, "import volta_forever_bootstrap\n") {
            eprintln!("[vf] cannot write {}: {e}", pth.display());
            return 1;
        }
        println!("[vf] enabled zero-prefix CUDA 13 compatibility in {}", dir.display());
        println!("     Activate and run `python` / `pip` / VS Code / Jupyter directly without the `vf` prefix.");
        0
    }

    fn cmd_deploy(layout: &Layout, args: &[String]) -> i32 {
        let mut off = false;
        let mut dir: Option<PathBuf> = None;
        for a in args {
            if a == "--off" || a == "--remove" {
                off = true;
            } else if dir.is_none() {
                dir = Some(PathBuf::from(a));
            }
        }
        let Some(dir) = dir else {
            eprintln!("usage: vf deploy [--off] <APP_DIR>");
            return 2;
        };
        if !dir.is_dir() {
            eprintln!("[vf] not a directory: {}", dir.display());
            return 1;
        }
        let mut files = vec![("nvcuda.dll".to_string(), layout.nvcuda_dll.clone())];
        if let Some(ref jl) = layout.jitlink_dll {
            files.push(("nvJitLink_130_0.dll".into(), jl.clone()));
        }
        if let Some(ref fdir) = layout.forward_dir {
            if let Ok(rd) = std::fs::read_dir(fdir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("dll")) {
                        if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                            let l = n.to_ascii_lowercase();
                            if l != "nvcuda.dll" && l != "vf_inject.dll" {
                                files.push((n.to_string(), p));
                            }
                        }
                    }
                }
            }
        }
        for (name, src) in files {
            let dst = dir.join(&name);
            if off {
                if dst.exists() {
                    let _ = std::fs::remove_file(&dst);
                    println!("removed {}", dst.display());
                }
            } else if src.exists() {
                if let Err(e) = std::fs::copy(&src, &dst) {
                    eprintln!("[vf] failed to copy {name}: {e}");
                    return 1;
                }
                println!("deployed {}", dst.display());
            }
        }
        if !off {
            println!("[vf] drop-in deployment complete. Set VOLTA_FOREVER={VERSION} in env if the app uses direct driver calls.");
        }
        0
    }

    fn cmd_fetch(args: &[String]) -> i32 {
        let Some(dest) = default_cuda12_dir() else {
            eprintln!("[vf] cannot determine LOCALAPPDATA directory");
            return 1;
        };
        let mut only = String::from("libcublas|libnvjitlink");
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--all" {
                only = "libcublas|libcufft|libcurand|libcusolver|libcusparse|libnpp|libnvjitlink|libnvjpeg|cuda_nvrtc"
                    .to_string();
            } else if args[i] == "--only" && i + 1 < args.len() {
                i += 1;
                only = args[i].clone();
            }
            i += 1;
        }
        println!("[vf] fetching CUDA 12.9.2 Windows x86_64 runtime DLLs ({only}) -> {}", dest.display());
        let ps = format!(
            r#"$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = '{REDIST_BASE}'
$dest = '{dest}'
$bin = Join-Path $dest 'bin'
New-Item -ItemType Directory -Force -Path $bin | Out-Null
$tmp = Join-Path $dest '.dl'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$manifest = (curl.exe -sSL '{REDIST_MANIFEST}') | ConvertFrom-Json
$pattern = '{only}'
foreach ($p in $manifest.PSObject.Properties) {{
  if ($p.Name -notmatch $pattern) {{ continue }}
  if (-not ($p.Value -is [PSCustomObject]) -or -not $p.Value.PSObject.Properties['windows-x86_64']) {{ continue }}
  $entry = $p.Value.'windows-x86_64'
  $url = "$base/$($entry.relative_path)"
  $zip = Join-Path $tmp ([IO.Path]::GetFileName($entry.relative_path))
  Write-Host "[vf fetch] downloading $($p.Name) ($($p.Value.version))..."
  curl.exe -sSL $url -o $zip
  $hash = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLower()
  if ($hash -ne $entry.sha256.ToLower()) {{ throw "SHA-256 mismatch for $($p.Name): $hash != $($entry.sha256)" }}
  $stage = Join-Path $tmp $p.Name
  if (Test-Path $stage) {{ Remove-Item $stage -Recurse -Force }}
  Expand-Archive -Path $zip -DestinationPath $stage -Force
  Get-ChildItem $stage -Recurse -Filter '*.dll' | ForEach-Object {{ Copy-Item $_.FullName -Destination $bin -Force }}
  Remove-Item $stage -Recurse -Force
}}
Write-Host "[vf fetch] done -> $bin"
"#,
            dest = dest.display(),
        );
        let st = Command::new("powershell.exe")
            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &ps])
            .status();
        match st {
            Ok(s) if s.success() => 0,
            _ => 1,
        }
    }

    fn cmd_doctor(layout: &Layout) -> i32 {
        println!("volta-forever {VERSION} (Windows x86_64)");
        println!("  home:        {}", layout.home.display());
        println!(
            "  proxy DLL:   {} ({})",
            layout.nvcuda_dll.display(),
            if layout.nvcuda_dll.exists() { "ok" } else { "MISSING" }
        );
        println!(
            "  inject DLL:  {} ({})",
            layout.inject_dll.display(),
            if layout.inject_dll.exists() { "ok" } else { "MISSING" }
        );
        println!(
            "  nvJitLink:   {}",
            layout
                .jitlink_dll
                .as_ref()
                .map_or_else(|| "not installed".into(), |p| p.display().to_string())
        );
        println!(
            "  forwarders:  {}",
            layout
                .forward_dir
                .as_ref()
                .map_or_else(|| "not generated yet".into(), |p| p.display().to_string())
        );
        let bf16_rt = layout
            .forward_dir
            .as_ref()
            .map(|d| d.join("vf_cublas_bf16.dll"))
            .filter(|p| p.is_file());
        println!(
            "  bf16/i8 TC:  {}",
            bf16_rt.map_or_else(|| "not built".into(), |p| format!("{} (ok)", p.display()))
        );
        println!(
            "  Triton TC:   {}",
            layout
                .python_dir
                .as_ref()
                .map_or_else(|| "not installed".into(), |p| format!("{} (ok)", p.display()))
        );
        println!(
            "  CUDA 12.9:   {}",
            layout
                .cuda12_bin
                .as_ref()
                .map_or_else(|| "not found (run `vf fetch --all`)".into(), |p| p.display().to_string())
        );

        let sys_nvcuda = Path::new(r"C:\Windows\System32\nvcuda.dll");
        println!(
            "  host driver: {} ({})",
            sys_nvcuda.display(),
            if sys_nvcuda.exists() { "present" } else { "NOT FOUND" }
        );

        if let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,driver_version,compute_cap,driver_model.current",
                "--format=csv,noheader",
            ])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                println!("  GPUs:");
                for line in text.lines() {
                    println!("    {line}");
                }
            }
        }
        0
    }

    fn usage() {
        eprintln!(
            "volta-forever {VERSION} for Windows x86_64\n\
             \n\
             Usage:\n\
               vf <program> [args...]     Run a CUDA 13 program with Volta compatibility\n\
               vf shell [pwsh|cmd]        Open an interactive shell with automatic child inheritance\n\
               vf venv [--off] <DIR>      Enable/disable zero-prefix VF in a Python virtual environment\n\
               vf doctor                  Check GPUs, driver, CUDA 12.9 libraries, and VF installation\n\
               vf fetch [--all|--only R]  Download NVIDIA CUDA 12.9.2 Windows x86_64 runtime DLLs\n\
               vf deploy [--off] <DIR>    Drop-in DLL deployment (no process injection)\n\
               vf version                 Print version"
        );
    }

    pub fn run() -> i32 {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
            usage();
            return 0;
        }
        if args[0] == "version" || args[0] == "--version" {
            println!("{VERSION}");
            return 0;
        }
        let layout = match locate_layout() {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[vf] {e}");
                return 1;
            }
        };
        match args[0].as_str() {
            "doctor" => cmd_doctor(&layout),
            "fetch" => cmd_fetch(&args[1..]),
            "shell" => cmd_shell(&layout, &args[1..]),
            "venv" => cmd_venv(&layout, &args[1..]),
            "deploy" => cmd_deploy(&layout, &args[1..]),
            "--" if args.len() > 1 => launch_injected(&layout, &args[1], &args[2..], &[]),
            prog => launch_injected(&layout, prog, &args[1..], &[]),
        }
    }

    #[allow(dead_code)]
    fn _unused_os_string(_: OsString) {}
}
