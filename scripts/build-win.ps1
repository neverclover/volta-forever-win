<#
.SYNOPSIS
  Build all Windows x86_64 binaries and forwarding DLLs for volta-forever into dist\win\.
#>
param(
    [string]$Cuda12Bin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin",
    [string]$Cuda13Bin = "",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (Test-Path "$env:USERPROFILE\.cargo\bin") {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
}

Push-Location $root
try {
    if (-not $SkipTests) {
        Write-Host "=== Running Windows workspace unit tests ==="
        cargo test --workspace
    }

    Write-Host "=== Building Release binaries ==="
    cargo build --release -p vf-proxy -p vf-jitlink -p vf-win-inject
    cargo build --release -p vf-launcher -p vf-fwdgen -p vf-cli --bin vf-translate --bin vf --bin vf-fwdgen

    $dist = Join-Path $root "dist\win"
    New-Item -ItemType Directory -Force -Path $dist | Out-Null
    # Keep dist\win\bin present so cuda-pathfinder/CuPy 14.x (which infers CUDA_PATH from
    # loaded nvrtc64_130_0.dll's grandparent and calls os.add_dll_directory(CUDA_PATH\bin)) works.
    New-Item -ItemType Directory -Force -Path (Join-Path $dist "bin") | Out-Null
    Copy-Item "target\release\cuda.dll" (Join-Path $dist "nvcuda.dll") -Force
    Copy-Item "target\release\vf_inject.dll" (Join-Path $dist "vf_inject.dll") -Force
    Copy-Item "target\release\nvJitLink.dll" (Join-Path $dist "nvJitLink_130_0.dll") -Force
    Copy-Item "target\release\vf.exe" (Join-Path $dist "vf.exe") -Force
    Copy-Item "target\release\vf-translate.exe" (Join-Path $dist "vf-translate.exe") -Force

    if (Test-Path $Cuda12Bin) {
        Write-Host "=== Generating 22 Windows CUDA 13 forwarding DLLs ==="
        $fwdArgs = @("win", "--old", $Cuda12Bin, "--out", (Join-Path $dist "forward"))
        if ($Cuda13Bin -and (Test-Path $Cuda13Bin)) {
            $fwdArgs += @("--new", $Cuda13Bin)
        }
        & ".\target\release\vf-fwdgen.exe" @fwdArgs
    } else {
        Write-Warning "CUDA 12.9 bin directory not found at $Cuda12Bin; skipping forwarder generation. Run `vf fetch --all` or pass -Cuda12Bin."
    }

    Write-Host "=== Running vf doctor ==="
    & (Join-Path $dist "vf.exe") doctor
} finally {
    Pop-Location
}
