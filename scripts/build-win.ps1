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
    New-Item -ItemType Directory -Force -Path (Join-Path $dist "python") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $dist "forward") | Out-Null

    function Copy-HotSwap([string]$Src, [string]$Dst) {
        try {
            Copy-Item $Src $Dst -Force
        } catch {
            $prev = "$Dst.prev"
            if (Test-Path $prev) { Remove-Item $prev -Force -ErrorAction SilentlyContinue }
            if (Test-Path $Dst) { Move-Item $Dst $prev -Force }
            Copy-Item $Src $Dst -Force
        }
    }

    Copy-HotSwap "target\release\cuda.dll" (Join-Path $dist "nvcuda.dll")
    Copy-HotSwap "target\release\vf_inject.dll" (Join-Path $dist "vf_inject.dll")
    Copy-HotSwap "target\release\nvJitLink.dll" (Join-Path $dist "nvJitLink_130_0.dll")
    Copy-HotSwap "target\release\vf.exe" (Join-Path $dist "vf.exe")
    Copy-HotSwap "target\release\vf-translate.exe" (Join-Path $dist "vf-translate.exe")
    Copy-Item "python\*.py" (Join-Path $dist "python") -Force

    if (Test-Path $Cuda12Bin) {
        Write-Host "=== Generating 22 Windows CUDA 13 forwarding DLLs ==="
        $fwdArgs = @("win", "--old", $Cuda12Bin, "--out", (Join-Path $dist "forward"))
        if ($Cuda13Bin -and (Test-Path $Cuda13Bin)) {
            $fwdArgs += @("--new", $Cuda13Bin)
        }
        & ".\target\release\vf-fwdgen.exe" @fwdArgs

        $nvcc = Join-Path $Cuda12Bin "nvcc.exe"
        $faSrc = Join-Path $root "crates\vf-fwdgen\bf16tc\flash_attn_sm70.cu"
        $solSrc = Join-Path $root "crates\vf-fwdgen\bf16tc\sol_attn_sm70.cu"
        $h3OpsSrc = Join-Path $root "crates\vf-fwdgen\bf16tc\h3_ops_sm70.cu"
        if ((Test-Path $nvcc) -and (Test-Path $faSrc)) {
            Write-Host "=== Compiling native sm_70 FlashAttention-2 + SOL-Attn + H3-Ops DLL (vf_flash_attn_sm70.dll) ==="
            $faOut = Join-Path $dist "forward\vf_flash_attn_sm70.dll"
            $faTmp = Join-Path $dist "forward\vf_flash_attn_sm70.new.dll"
            $cuInputs = @($faSrc)
            if (Test-Path $solSrc) { $cuInputs += $solSrc }
            if (Test-Path $h3OpsSrc) { $cuInputs += $h3OpsSrc }
            $cuArgs = ($cuInputs | ForEach-Object { "`"$_`"" }) -join " "
            $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
            $vcvars = $null
            if (Test-Path $vswhere) {
                $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
                if ($vsPath) {
                    $cand = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
                    if (Test-Path $cand) { $vcvars = $cand }
                }
            }
            if ($vcvars) {
                cmd /c "`"$vcvars`" >nul && `"$nvcc`" -arch=sm_70 -O3 --use_fast_math -std=c++17 --shared -o `"$faTmp`" $cuArgs"
            } else {
                & $nvcc -arch=sm_70 -O3 --use_fast_math -std=c++17 --shared -o $faTmp @cuInputs
            }
            if ($LASTEXITCODE -ne 0) {
                throw "nvcc failed compiling sm_70 attention/ops DLL (exit $LASTEXITCODE)"
            }
            Copy-HotSwap $faTmp $faOut
            Remove-Item $faTmp, ($faTmp -replace '\.dll$', '.lib'), ($faTmp -replace '\.dll$', '.exp') -Force -ErrorAction SilentlyContinue
        }
    } else {
        Write-Warning "CUDA 12.9 bin directory not found at $Cuda12Bin; skipping forwarder generation. Run `vf fetch --all` or pass -Cuda12Bin."
    }

    Write-Host "=== Running vf doctor ==="
    & (Join-Path $dist "vf.exe") doctor
} finally {
    Pop-Location
}
