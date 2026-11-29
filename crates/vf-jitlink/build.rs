fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "windows" {
        let map = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("version.map"),
        )
        .unwrap();
        let mut def = String::from("LIBRARY nvJitLink_130_0.dll\nEXPORTS\n");
        let mut in_global = false;
        for line in map.lines() {
            let t = line.trim();
            if t == "global:" {
                in_global = true;
                continue;
            }
            if t == "local:" {
                in_global = false;
                continue;
            }
            if in_global {
                if let Some(sym) = t.strip_suffix(';') {
                    def.push_str("    ");
                    def.push_str(sym.trim());
                    def.push('\n');
                }
            }
        }
        let def_path = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("nvJitLink_130_0.def");
        std::fs::write(&def_path, def).unwrap();
        println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
    } else {
        let map = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("version.map");
        println!("cargo:rustc-cdylib-link-arg=-Wl,--version-script={}", map.display());
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libnvJitLink.so.13");
    }
    println!("cargo:rerun-if-changed=version.map");
}
