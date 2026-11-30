//! Windows DLL redirection and symbol-interception library (`vf_inject.dll`).
//!
//! Replaces Linux `LD_AUDIT` (`vf-audit`):
//! - Hooks `ntdll!LdrLoadDll` to redirect `nvcuda.dll`, `nvJitLink_130_0.dll`, and CUDA 13 math
//!   libraries by filename (even when callers pass absolute paths or `LOAD_LIBRARY_SEARCH_SYSTEM32`).
//! - Hooks `kernel32!CreateProcessW` so child processes (e.g., `vf shell`, Python subprocesses,
//!   PyTorch DataLoader workers) automatically inherit `vf_inject.dll`.
//! - Hooks `nvmlDeviceGetCudaComputeCapability` when `nvml.dll` loads, and `cudnnGetProperty` /
//!   `cudnnGetVersion` when `cudnn64_*.dll` loads (if `@cudnn-version=M.m.p` is configured).
//! - Exposes `vf_inject_bypass_enter` / `vf_inject_bypass_leave` so `vf-proxy` and forwarders can
//!   load the real `System32\nvcuda.dll` or CUDA 12.9 libraries without recursing.
//! - Exposes `vf_inject_init` for in-process activation (used by `vf venv` Python startup hooks).

#[cfg(windows)]
mod win {
    use std::cell::Cell;
    use std::ffi::{OsStr, OsString, c_int, c_void};
    use std::fs::File;
    use std::io::Write;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use minhook::MinHook;
    use windows_sys::Win32::Foundation::{CloseHandle, FALSE, HANDLE, HMODULE};
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::LibraryLoader::{
        DisableThreadLibraryCalls, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
        GET_MODULE_HANDLE_EX_FLAG_PIN, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW, GetProcAddress, LoadLibraryW,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAllocEx, VirtualFreeEx,
    };
    use windows_sys::Win32::System::Threading::{
        CREATE_SUSPENDED, CreateRemoteThread, INFINITE, IsWow64Process, PROCESS_INFORMATION,
        ResumeThread, STARTUPINFOW, WaitForSingleObject,
    };

    // --- Logging ---

    mod log {
        use super::*;
        use std::fmt::Arguments;

        static FILE: Mutex<Option<File>> = Mutex::new(None);
        static LEVEL: AtomicU8 = AtomicU8::new(1);

        pub fn open() {
            if let Some(level) = std::env::var("VF_LOG_LEVEL").ok().and_then(|v| v.parse().ok()) {
                LEVEL.store(level, Ordering::Relaxed);
            }
            if let Ok(path) = std::env::var("VF_LOG")
                && !path.is_empty()
            {
                if let Ok(file) = File::options().create(true).append(true).open(&path) {
                    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
                }
            }
        }

        fn write(level: u8, args: Arguments<'_>) {
            if LEVEL.load(Ordering::Relaxed) < level {
                return;
            }
            let line = format!("[vf-inject] {args}\n");
            let mut file = FILE.lock().unwrap_or_else(|e| e.into_inner());
            let _ = match file.as_mut() {
                Some(f) => f.write_all(line.as_bytes()),
                None => std::io::stderr().write_all(line.as_bytes()),
            };
        }

        pub fn warn(args: Arguments<'_>) {
            write(1, args);
        }
        pub fn info(args: Arguments<'_>) {
            write(2, args);
        }
    }

    // --- Thread-local bypass guard (prevents recursion when vf-proxy loads real System32\nvcuda.dll) ---

    thread_local! {
        static BYPASS_DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    struct BypassGuard;
    impl BypassGuard {
        fn enter() -> Self {
            BYPASS_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
            Self
        }
    }
    impl Drop for BypassGuard {
        fn drop(&mut self) {
            BYPASS_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn vf_inject_bypass_enter() {
        BYPASS_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn vf_inject_bypass_leave() {
        BYPASS_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }

    // --- Map & State ---

    struct MapEntry {
        /// Lowercased DLL filename to match, e.g. "nvcuda.dll".
        name_lower: String,
        /// Replacement absolute path as UTF-16 (without trailing NUL), empty = hide/not found.
        replacement_w: Vec<u16>,
        /// Lowercased replacement path for self-match check.
        replacement_lower: String,
        /// Display string for logging.
        replacement_str: String,
    }

    struct InjectState {
        own_dll_w: Vec<u16>,
        entries: Vec<MapEntry>,
        cudnn_version: Option<[c_int; 3]>,
        nvml_sm: Option<u32>,
        inherit: bool,
        skip_exes: Vec<String>,
    }

    static STATE: OnceLock<InjectState> = OnceLock::new();
    static HOOKS_INSTALLED: AtomicBool = AtomicBool::new(false);
    static PRELOADED: AtomicBool = AtomicBool::new(false);
    static PROCESS_EXITING: AtomicBool = AtomicBool::new(false);
    static SHUTDOWN_CBS: Mutex<Vec<extern "C" fn()>> = Mutex::new(Vec::new());

    fn should_trigger_preload(req_lower: &str, base_lower: &str) -> bool {
        if req_lower.contains("\\windows\\system32\\") || req_lower.contains("\\windows\\winsxs\\") {
            return false;
        }
        base_lower.ends_with(".pyd")
            || base_lower.contains("cuda")
            || base_lower.contains("cudnn")
            || base_lower.contains("cublas")
            || base_lower.contains("cufft")
            || base_lower.contains("curand")
            || base_lower.contains("cusolver")
            || base_lower.contains("cusparse")
            || base_lower.contains("nvrtc")
            || base_lower.contains("nvjitlink")
            || base_lower.contains("torch")
            || base_lower.contains("triton")
            || base_lower.contains("ggml")
            || base_lower.contains("cupy")
            || base_lower.contains("bitsandbytes")
            || base_lower.contains("onnx")
    }

    fn ensure_preloaded(st: &InjectState) {
        if PRELOADED.swap(true, Ordering::SeqCst) {
            return;
        }
        let _guard = BypassGuard::enter();
        // Pre-load our `nvcuda.dll` proxy before Windows's internal LdrpSnapModule resolves
        // transitive static PE imports such as `cudnn_engines_precompiled64_9.dll -> nvcuda.dll`
        // or Triton's `cuda_utils.pyd -> nvcuda.dll`. Because LdrpFindLoadedDllByName matches the
        // first loaded module by BaseDllName, loading our `nvcuda.dll` first ensures static
        // imports bind to `vf-proxy` instead of `System32\nvcuda.dll`.
        // Note: intentionally do NOT preload `nvrtc64_*` or CUDA math forwarders here, because
        // tools like CuPy's `cuda.pathfinder` inspect already-loaded `nvrtc` handles to infer
        // `CUDA_PATH`; those are redirected on-demand in `hooked_ldr_load_dll`.
        for entry in &st.entries {
            if entry.name_lower != "nvcuda.dll" || entry.replacement_w.is_empty() {
                continue;
            }
            let mut w = entry.replacement_w.clone();
            w.push(0);
            let h = unsafe { LoadLibraryW(w.as_ptr()) };
            if !h.is_null() {
                log::info(format_args!(
                    "preloaded {} -> {}",
                    entry.name_lower, entry.replacement_str
                ));
            }
            break;
        }
        // If the user mapped cuDNN 9 DLLs (e.g. substituting Volta-capable cuDNN 9.10.2 for
        // cuDNN 9.24.0), preload them in dependency order before PyTorch's 	orch\__init__.py
        // loads them alphabetically so static PE imports (cudnn_cnn64_9 -> cudnn_ops64_9) bind
        // to the substituted version instead of mixing 9.10.2 with 9.24.0.
        const CUDNN_PRELOAD_ORDER: &[&str] = &[
            "cudnn_ops64_9.dll",
            "cudnn_graph64_9.dll",
            "cudnn_cnn64_9.dll",
            "cudnn_adv64_9.dll",
            "cudnn_heuristic64_9.dll",
            "cudnn_engines_precompiled64_9.dll",
            "cudnn_engines_runtime_compiled64_9.dll",
            "cudnn64_9.dll",
        ];
        for &target_name in CUDNN_PRELOAD_ORDER {
            if let Some(entry) = st
                .entries
                .iter()
                .find(|e| e.name_lower == target_name && !e.replacement_w.is_empty())
            {
                let mut w = entry.replacement_w.clone();
                w.push(0);
                let h = unsafe { LoadLibraryW(w.as_ptr()) };
                if !h.is_null() {
                    log::info(format_args!(
                        "preloaded {} -> {}",
                        entry.name_lower, entry.replacement_str
                    ));
                    if st.cudnn_version.is_some() {
                        maybe_hook_cudnn(h);
                    }
                }
            }
        }
    }

    /// Registers a callback invoked right before `LdrShutdownProcess` runs DLL destructors.
    /// Used by forwarding DLLs so late-loaded CUDA 12.9 libraries are not called after their
    /// `DLL_PROCESS_DETACH` during `torch_cuda.dll` static teardown.
    #[unsafe(no_mangle)]
    pub extern "C" fn vf_inject_on_shutdown(cb: extern "C" fn()) {
        if let Ok(mut list) = SHUTDOWN_CBS.lock() {
            list.push(cb);
        }
    }

    type FnRtlExitUserProcess = unsafe extern "system" fn(u32) -> !;
    static ORIG_RTL_EXIT_USER_PROCESS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn hooked_rtl_exit_user_process(exit_code: u32) -> ! {
        if !PROCESS_EXITING.swap(true, Ordering::SeqCst) {
            let cbs: Vec<extern "C" fn()> = SHUTDOWN_CBS
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            for cb in cbs {
                cb();
            }
        }
        let orig: FnRtlExitUserProcess =
            unsafe { std::mem::transmute(ORIG_RTL_EXIT_USER_PROCESS.load(Ordering::Relaxed)) };
        unsafe { orig(exit_code) }
    }

    fn own_dll_path() -> Option<PathBuf> {
        let mut hmod: HMODULE = std::ptr::null_mut();
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                (own_dll_path as *const ()).cast(),
                &mut hmod,
            )
        };
        if ok == 0 || hmod.is_null() {
            return None;
        }
        let mut buf = vec![0u16; 32768];
        let len = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if len == 0 || len >= buf.len() {
            return None;
        }
        Some(PathBuf::from(OsString::from_wide(&buf[..len])))
    }

    fn resolve_replacement(raw: &str, base_dir: Option<&Path>) -> String {
        let raw = raw.trim();
        if raw.is_empty() {
            return String::new();
        }
        let p = Path::new(raw);
        if p.is_absolute() {
            raw.to_string()
        } else if let Some(base) = base_dir {
            base.join(p).to_string_lossy().into_owned()
        } else {
            raw.to_string()
        }
    }

    fn push_entry(entries: &mut Vec<MapEntry>, name: &str, repl: &str, base_dir: Option<&Path>) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        let resolved = resolve_replacement(repl, base_dir);
        let replacement_w: Vec<u16> = OsStr::new(&resolved).encode_wide().collect();
        entries.push(MapEntry {
            name_lower: name.to_ascii_lowercase(),
            replacement_w,
            replacement_lower: resolved.to_ascii_lowercase(),
            replacement_str: resolved,
        });
    }

    fn take_cudnn_version(entries: &mut Vec<MapEntry>) -> Option<[c_int; 3]> {
        let idx = entries.iter().position(|e| e.name_lower == "@cudnn-version")?;
        let entry = entries.remove(idx);
        let text = entry
            .replacement_str
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(&entry.replacement_str);
        let parts: Vec<c_int> = text.split('.').filter_map(|p| p.parse().ok()).collect();
        match parts.as_slice() {
            [a, b, c] if text.split('.').count() == 3 => Some([*a, *b, *c]),
            _ => None,
        }
    }

    fn init_state() -> InjectState {
        log::open();
        let own_path = own_dll_path();
        let own_dir = own_path.as_deref().and_then(|p| p.parent());
        let map_file = std::env::var("VF_AUDIT_MAP_FILE")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .or_else(|| own_dir.map(|d| d.join("vf-audit.map")).filter(|p| p.exists()));
        let base_dir = map_file.as_deref().and_then(|p| p.parent()).or(own_dir);

        let mut entries = Vec::new();
        // Semicolon-separated `name=replacement` pairs on Windows.
        if let Ok(spec) = std::env::var("VF_AUDIT_MAP") {
            for item in spec.split(';') {
                if let Some((name, repl)) = item.split_once('=') {
                    push_entry(&mut entries, name, repl, base_dir);
                }
            }
        }
        if let Some(ref mf) = map_file {
            if let Ok(content) = std::fs::read_to_string(mf) {
                for line in content.lines() {
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    if let Some((name, repl)) = line.split_once('=') {
                        push_entry(&mut entries, name, repl, base_dir);
                    }
                }
            }
        }

        let mut cudnn_version = None;
        while let Some(v) = take_cudnn_version(&mut entries) {
            cudnn_version = cudnn_version.or(Some(v));
        }

        for e in &entries {
            if e.replacement_str.is_empty() {
                log::info(format_args!("{} -> (not found)", e.name_lower));
            } else {
                log::info(format_args!("{} -> {}", e.name_lower, e.replacement_str));
            }
        }

        let nvml_sm = std::env::var_os("VOLTA_FOREVER").map(|_| {
            vf_adapt::requested_capability()
                .ok()
                .flatten()
                .unwrap_or(vf_adapt::TRANSLATED_FROM)
        });

        let inherit = std::env::var("VF_NO_INHERIT").as_deref() != Ok("1");
        let skip_exes = std::env::var("VF_INJECT_SKIP")
            .unwrap_or_default()
            .split(';')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        let own_dll_w = own_path
            .as_ref()
            .map(|p| p.as_os_str().encode_wide().chain(Some(0)).collect())
            .unwrap_or_default();

        InjectState {
            own_dll_w,
            entries,
            cudnn_version,
            nvml_sm,
            inherit,
            skip_exes,
        }
    }

    fn state() -> &'static InjectState {
        STATE.get_or_init(init_state)
    }

    // --- Hook 1: ntdll!LdrLoadDll ---

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *mut u16,
    }

    type FnLdrLoadDll = unsafe extern "system" fn(
        dll_path: *const u16,
        dll_characteristics: *const u32,
        dll_name: *const UnicodeString,
        dll_handle: *mut *mut c_void,
    ) -> i32;

    static ORIG_LDR_LOAD_DLL: AtomicUsize = AtomicUsize::new(0);
    const STATUS_DLL_NOT_FOUND: i32 = 0xC000_0135_u32 as i32;

    fn basename_lower(path: &str) -> String {
        path.rsplit(['\\', '/'])
            .next()
            .unwrap_or(path)
            .to_ascii_lowercase()
    }

    unsafe extern "system" fn hooked_ldr_load_dll(
        dll_path: *const u16,
        dll_characteristics: *const u32,
        dll_name: *const UnicodeString,
        dll_handle: *mut *mut c_void,
    ) -> i32 {
        let orig: FnLdrLoadDll = unsafe { std::mem::transmute(ORIG_LDR_LOAD_DLL.load(Ordering::Relaxed)) };
        if PROCESS_EXITING.load(Ordering::Relaxed)
            || BYPASS_DEPTH.with(|d| d.get() > 0)
            || dll_name.is_null()
        {
            return unsafe { orig(dll_path, dll_characteristics, dll_name, dll_handle) };
        }

        let us = unsafe { *dll_name };
        if us.buffer.is_null() || us.length == 0 {
            return unsafe { orig(dll_path, dll_characteristics, dll_name, dll_handle) };
        }
        let slice = unsafe { std::slice::from_raw_parts(us.buffer, (us.length / 2) as usize) };
        let req_str = String::from_utf16_lossy(slice);
        let req_lower = req_str.to_ascii_lowercase();
        let base = basename_lower(&req_str);
        // Handle bare module names without `.dll` suffix (e.g. `LoadLibraryW("nvcuda")`).
        let base_with_ext = if base.ends_with(".dll") {
            base.clone()
        } else {
            format!("{base}.dll")
        };

        let st = state();
        if !PRELOADED.load(Ordering::Relaxed) && should_trigger_preload(&req_lower, &base_with_ext) {
            ensure_preloaded(st);
        }
        let mut redirected_buf: Option<Vec<u16>> = None;
        let mut effective_path = dll_path;

        for entry in &st.entries {
            if entry.name_lower != base && entry.name_lower != base_with_ext {
                continue;
            }
            if !entry.replacement_lower.is_empty() && req_lower == entry.replacement_lower {
                break;
            }
            if entry.replacement_w.is_empty() {
                log::info(format_args!("{req_str} -> (not found)"));
                return STATUS_DLL_NOT_FOUND;
            }
            log::info(format_args!("{req_str} -> {}", entry.replacement_str));
            let mut w = entry.replacement_w.clone();
            w.push(0);
            redirected_buf = Some(w);
            // When redirecting to an absolute path, clear `LOAD_LIBRARY_SEARCH_*` pseudo-pointer flags
            // in `DllPath` (values < 0x10000) so `LdrLoadDll` loads our absolute path cleanly.
            if (dll_path as usize) < 0x10000 {
                effective_path = std::ptr::null();
            }
            break;
        }

        let status = {
            let _guard = BypassGuard::enter();
            if let Some(ref mut w) = redirected_buf {
                let byte_len = ((w.len() - 1) * 2) as u16;
                let new_us = UnicodeString {
                    length: byte_len,
                    maximum_length: (w.len() * 2) as u16,
                    buffer: w.as_mut_ptr(),
                };
                unsafe { orig(effective_path, dll_characteristics, &new_us, dll_handle) }
            } else {
                unsafe { orig(dll_path, dll_characteristics, dll_name, dll_handle) }
            }
        };

        // Post-load symbol hooks (after LdrLoadDll has returned and released the loader lock).
        if status >= 0 && !dll_handle.is_null() {
            let loaded = unsafe { *dll_handle };
            if !loaded.is_null() {
                if st.nvml_sm.is_some() && (base_with_ext == "nvml.dll") {
                    maybe_hook_nvml(loaded as HMODULE);
                } else if st.cudnn_version.is_some() && base_with_ext.starts_with("cudnn") {
                    maybe_hook_cudnn(loaded as HMODULE);
                }
            }
        }
        status
    }

    // --- Dynamic NVML & cuDNN symbol hooks ---

    static NVML_HOOKED: AtomicBool = AtomicBool::new(false);
    static REAL_NVML_CAP: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn hooked_nvml_cap(device: *mut c_void, major: *mut c_int, minor: *mut c_int) -> c_int {
        type Query = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int) -> c_int;
        let real: Query = unsafe { std::mem::transmute(REAL_NVML_CAP.load(Ordering::Relaxed)) };
        let status = unsafe { real(device, major, minor) };
        if status == 0 && !major.is_null() && !minor.is_null() {
            if unsafe { (*major, *minor) } == (7, 0) {
                if let Some(sm) = state().nvml_sm {
                    unsafe {
                        *major = (sm / 10) as c_int;
                        *minor = (sm % 10) as c_int;
                    }
                }
            }
        }
        status
    }

    fn maybe_hook_nvml(hmod: HMODULE) {
        if NVML_HOOKED.swap(true, Ordering::SeqCst) {
            return;
        }
        let Some(target) =
            (unsafe { GetProcAddress(hmod, c"nvmlDeviceGetCudaComputeCapability".as_ptr().cast()) })
        else {
            NVML_HOOKED.store(false, Ordering::SeqCst);
            return;
        };
        let target_ptr = target as *mut c_void;
        if let Ok(orig) = unsafe { MinHook::create_hook(target_ptr, hooked_nvml_cap as *mut c_void) } {
            REAL_NVML_CAP.store(orig as usize, Ordering::Relaxed);
            let _ = unsafe { MinHook::enable_hook(target_ptr) };
            log::info(format_args!("hooked nvmlDeviceGetCudaComputeCapability"));
        }
    }

    static CUDNN_HOOKED_ADDRS: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();
    static REAL_CUDNN_PROP: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn hooked_cudnn_get_property(kind: c_int, value: *mut c_int) -> c_int {
        if let Some(ver) = state().cudnn_version {
            if let Some(&part) = usize::try_from(kind).ok().and_then(|k| ver.get(k)) {
                if !value.is_null() {
                    unsafe { *value = part };
                }
                return 0;
            }
        }
        let real_addr = REAL_CUDNN_PROP.load(Ordering::Relaxed);
        if real_addr != 0 {
            type Prop = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
            let real: Prop = unsafe { std::mem::transmute(real_addr) };
            return unsafe { real(kind, value) };
        }
        1
    }

    unsafe extern "C" fn hooked_cudnn_get_version() -> usize {
        let [maj, min, pat] = state().cudnn_version.unwrap_or_default();
        (maj * 10000 + min * 100 + pat) as usize
    }

    fn maybe_hook_cudnn(hmod: HMODULE) {
        let set = CUDNN_HOOKED_ADDRS.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
        let Ok(mut hooked) = set.lock() else {
            return;
        };
        if let Some(target) = unsafe { GetProcAddress(hmod, c"cudnnGetProperty".as_ptr().cast()) } {
            let addr = target as usize;
            if hooked.insert(addr) {
                let ptr = target as *mut c_void;
                if let Ok(orig) = unsafe { MinHook::create_hook(ptr, hooked_cudnn_get_property as *mut c_void) } {
                    let _ = REAL_CUDNN_PROP.compare_exchange(
                        0,
                        orig as usize,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    let _ = unsafe { MinHook::enable_hook(ptr) };
                    log::info(format_args!("hooked cudnnGetProperty @ {addr:#x}"));
                }
            }
        }
        if let Some(target) = unsafe { GetProcAddress(hmod, c"cudnnGetVersion".as_ptr().cast()) } {
            let addr = target as usize;
            if hooked.insert(addr) {
                let ptr = target as *mut c_void;
                if unsafe { MinHook::create_hook(ptr, hooked_cudnn_get_version as *mut c_void) }.is_ok() {
                    let _ = unsafe { MinHook::enable_hook(ptr) };
                    log::info(format_args!("hooked cudnnGetVersion @ {addr:#x}"));
                }
            }
        }
    }

    // --- Hook 2: kernel32!CreateProcessW (child-process inheritance) ---

    type FnCreateProcessW = unsafe extern "system" fn(
        lp_application_name: *const u16,
        lp_command_line: *mut u16,
        lp_process_attributes: *const c_void,
        lp_thread_attributes: *const c_void,
        b_inherit_handles: i32,
        dw_creation_flags: u32,
        lp_environment: *const c_void,
        lp_current_directory: *const u16,
        lp_startup_info: *const STARTUPINFOW,
        lp_process_information: *mut PROCESS_INFORMATION,
    ) -> i32;

    static ORIG_CREATE_PROCESS_W: AtomicUsize = AtomicUsize::new(0);

    fn inject_remote(hprocess: HANDLE, dll_path_w: &[u16]) {
        if dll_path_w.is_empty() {
            return;
        }
        let mut is_wow64: i32 = 0;
        if unsafe { IsWow64Process(hprocess, &mut is_wow64) } != 0 && is_wow64 != 0 {
            return; // 32-bit child process: skip 64-bit DLL injection
        }
        let byte_len = dll_path_w.len() * 2;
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
            return;
        }
        let ok = unsafe {
            WriteProcessMemory(
                hprocess,
                remote,
                dll_path_w.as_ptr().cast(),
                byte_len,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            unsafe { VirtualFreeEx(hprocess, remote, 0, MEM_RELEASE) };
            return;
        }
        let k32_name: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
        let k32 = unsafe { GetModuleHandleW(k32_name.as_ptr()) };
        let Some(load_lib) = (unsafe { GetProcAddress(k32, c"LoadLibraryW".as_ptr().cast()) }) else {
            unsafe { VirtualFreeEx(hprocess, remote, 0, MEM_RELEASE) };
            return;
        };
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
        if !thread.is_null() {
            unsafe {
                WaitForSingleObject(thread, 15_000);
                CloseHandle(thread);
            }
        }
        unsafe { VirtualFreeEx(hprocess, remote, 0, MEM_RELEASE) };
    }

    fn should_skip_child(app: *const u16, cmd: *mut u16, skip: &[String]) -> bool {
        if skip.is_empty() {
            return false;
        }
        let read_w = |p: *const u16| -> Option<String> {
            if p.is_null() {
                return None;
            }
            let mut len = 0usize;
            while unsafe { *p.add(len) } != 0 && len < 4096 {
                len += 1;
            }
            Some(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) }))
        };
        let candidate = read_w(app).or_else(|| read_w(cmd)).unwrap_or_default().to_ascii_lowercase();
        skip.iter().any(|s| candidate.contains(s))
    }

    unsafe extern "system" fn hooked_create_process_w(
        lp_application_name: *const u16,
        lp_command_line: *mut u16,
        lp_process_attributes: *const c_void,
        lp_thread_attributes: *const c_void,
        b_inherit_handles: i32,
        dw_creation_flags: u32,
        lp_environment: *const c_void,
        lp_current_directory: *const u16,
        lp_startup_info: *const STARTUPINFOW,
        lp_process_information: *mut PROCESS_INFORMATION,
    ) -> i32 {
        let orig: FnCreateProcessW =
            unsafe { std::mem::transmute(ORIG_CREATE_PROCESS_W.load(Ordering::Relaxed)) };
        let st = state();
        if !st.inherit
            || st.own_dll_w.is_empty()
            || lp_process_information.is_null()
            || should_skip_child(lp_application_name, lp_command_line, &st.skip_exes)
        {
            return unsafe {
                orig(
                    lp_application_name,
                    lp_command_line,
                    lp_process_attributes,
                    lp_thread_attributes,
                    b_inherit_handles,
                    dw_creation_flags,
                    lp_environment,
                    lp_current_directory,
                    lp_startup_info,
                    lp_process_information,
                )
            };
        }

        let caller_suspended = (dw_creation_flags & CREATE_SUSPENDED) != 0;
        let ok = unsafe {
            orig(
                lp_application_name,
                lp_command_line,
                lp_process_attributes,
                lp_thread_attributes,
                b_inherit_handles,
                dw_creation_flags | CREATE_SUSPENDED,
                lp_environment,
                lp_current_directory,
                lp_startup_info,
                lp_process_information,
            )
        };
        if ok != FALSE {
            let pi = unsafe { *lp_process_information };
            inject_remote(pi.hProcess, &st.own_dll_w);
            if !caller_suspended {
                unsafe { ResumeThread(pi.hThread) };
            }
        }
        ok
    }

    // --- Activation ---

    #[unsafe(no_mangle)]
    pub extern "C" fn vf_inject_init() -> c_int {
        vf_inject_init_inner(false)
    }

    fn vf_inject_init_inner(from_dllmain: bool) -> c_int {
        if HOOKS_INSTALLED.swap(true, Ordering::SeqCst) {
            return 0;
        }
        let st = state();

        // Pin ourselves in memory so hooked ntdll/kernel32 prologues can never jump into unmapped code.
        let mut self_mod: HMODULE = std::ptr::null_mut();
        unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                (vf_inject_init as *const ()).cast(),
                &mut self_mod,
            );
        }

        // 1. Hook ntdll!LdrLoadDll and ntdll!RtlExitUserProcess
        let ntdll_w: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        let ntdll = unsafe { GetModuleHandleW(ntdll_w.as_ptr()) };
        if let Some(ldr_load) = unsafe { GetProcAddress(ntdll, c"LdrLoadDll".as_ptr().cast()) } {
            let target = ldr_load as *mut c_void;
            match unsafe { MinHook::create_hook(target, hooked_ldr_load_dll as *mut c_void) } {
                Ok(orig) => {
                    ORIG_LDR_LOAD_DLL.store(orig as usize, Ordering::Relaxed);
                }
                Err(e) => {
                    log::warn(format_args!("failed to hook LdrLoadDll: {e:?}"));
                }
            }
        }
        if let Some(exit_proc) = unsafe { GetProcAddress(ntdll, c"RtlExitUserProcess".as_ptr().cast()) } {
            let target = exit_proc as *mut c_void;
            if let Ok(orig) = unsafe { MinHook::create_hook(target, hooked_rtl_exit_user_process as *mut c_void) } {
                ORIG_RTL_EXIT_USER_PROCESS.store(orig as usize, Ordering::Relaxed);
            }
        }

        // 2. Hook kernel32!CreateProcessW for child-process inheritance
        if st.inherit {
            let k32_w: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
            let k32 = unsafe { GetModuleHandleW(k32_w.as_ptr()) };
            if let Some(cpw) = unsafe { GetProcAddress(k32, c"CreateProcessW".as_ptr().cast()) } {
                let target = cpw as *mut c_void;
                if let Ok(orig) = unsafe { MinHook::create_hook(target, hooked_create_process_w as *mut c_void) } {
                    ORIG_CREATE_PROCESS_W.store(orig as usize, Ordering::Relaxed);
                }
            }
        }

        if let Err(e) = unsafe { MinHook::enable_all_hooks() } {
            log::warn(format_args!("MinHook::enable_all_hooks failed: {e:?}"));
            return -1;
        }

        // 3. If nvml.dll is already loaded before injection, hook it now.
        {
            let _guard = BypassGuard::enter();
            if st.nvml_sm.is_some() {
                let nvml_w: Vec<u16> = "nvml.dll\0".encode_utf16().collect();
                let h = unsafe { GetModuleHandleW(nvml_w.as_ptr()) };
                if !h.is_null() {
                    maybe_hook_nvml(h);
                }
            }
        }
        // 4. When called outside DllMain (e.g. `vf venv` startup), preload nvcuda.dll immediately
        //    so even early static imports bind to our proxy.
        if !from_dllmain {
            let _guard = BypassGuard::enter();
            for entry in &st.entries {
                if entry.name_lower == "nvcuda.dll" && !entry.replacement_w.is_empty() {
                    let mut w = entry.replacement_w.clone();
                    w.push(0);
                    let _ = unsafe { LoadLibraryW(w.as_ptr()) };
                    break;
                }
            }
        }
        let _ = INFINITE;
        0
    }

    #[unsafe(no_mangle)]
    #[allow(non_snake_case)]
    pub unsafe extern "system" fn DllMain(
        hinst: HMODULE,
        reason: u32,
        _reserved: *mut c_void,
    ) -> i32 {
        const DLL_PROCESS_ATTACH: u32 = 1;
        if reason == DLL_PROCESS_ATTACH {
            unsafe { DisableThreadLibraryCalls(hinst) };
            // When injected into a suspended process by `vf.exe` (single thread active), install
            // hooks immediately before the target's main thread resumes.
            if std::env::var("VF_INJECT_AUTO").as_deref() == Ok("1") {
                vf_inject_init_inner(true);
            }
        }
        1
    }
}
