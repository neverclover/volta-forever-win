//! CUDA 12.9 ptxas front end for compilers that hand PTX to a subprocess.
//! Keep all backend tuning options. Adapt file inputs to the Volta offline ISA.

#[cfg(unix)]
#[path = "vf-ptxas/unix.rs"]
mod unix;

#[cfg(unix)]
fn main() -> std::process::ExitCode {
    unix::main()
}

#[cfg(not(unix))]
fn main() -> std::process::ExitCode {
    eprintln!("vf-ptxas is only supported on Unix/Linux.");
    std::process::ExitCode::FAILURE
}