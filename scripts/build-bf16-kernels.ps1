<#
.SYNOPSIS
  Build crates\vf-fwdgen\bf16tc\kernels.cu into uncompressed sm_70 kernels.fatbin and update kernels.manifest.
#>
param(
    [string]$Nvcc = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$src = Join-Path $root "crates\vf-fwdgen\bf16tc"
$cuobjdump = Join-Path (Split-Path -Parent $Nvcc) "cuobjdump.exe"

# Locate MSVC cl.exe for nvcc -ccbin
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$msvcVer = (Get-ChildItem (Join-Path $vsRoot "VC\Tools\MSVC") | Sort-Object Name | Select-Object -Last 1).FullName
$ccbin = Join-Path $msvcVer "bin\Hostx64\x64"

$work = Join-Path $env:TEMP ("vf-bf16-kern-" + $PID)
New-Item -ItemType Directory -Force -Path $work | Out-Null
try {
    Copy-Item (Join-Path $src "kernels.cu") $work
    Copy-Item (Join-Path $src "abi.h") $work

    $flags = @(
        "-gencode", "arch=compute_70,code=sm_70",
        "-Wno-deprecated-gpu-targets",
        "-O3",
        "-fmad=false",
        "--compress-mode=none",
        "-std=c++17"
    )
    Push-Location $work
    try {
        & $Nvcc -ccbin $ccbin @flags -fatbin -o kernels.fatbin kernels.cu
        if ($LASTEXITCODE -ne 0) { throw "nvcc fatbin build failed" }

        & $Nvcc -ccbin $ccbin -arch=compute_70 -Wno-deprecated-gpu-targets -O3 -fmad=false -std=c++17 -ptx -o kernels.ptx kernels.cu
        if ($LASTEXITCODE -ne 0) { throw "nvcc ptx check failed" }

        $extFuncs = Select-String -Path "kernels.ptx" -Pattern '\.extern \.func'
        if ($extFuncs) {
            throw "PTX calls external functions: $($extFuncs -join '; ')"
        }

        $elfs = (& $cuobjdump -lelf kernels.fatbin) -join "`n"
        Write-Host "=== ELF images ===`n$elfs"
        if ($elfs -notmatch 'sm_70') { throw "missing sm_70 image" }
        $ptxList = (& $cuobjdump -lptx kernels.fatbin 2>$null) -join "`n"
        if ($ptxList -match 'PTX file\s+\d+:') { throw "fatbin unexpectedly holds PTX: $ptxList" }

        Write-Host "=== Kernel Resource Usage (sm_70) ==="
        & $cuobjdump -res-usage kernels.fatbin | Select-String -Pattern 'Function |REG:|STACK:'
    } finally {
        Pop-Location
    }

    $verLine = (& $Nvcc --version | Select-Object -Last 1).Trim()
    $hCu = (Get-FileHash (Join-Path $work "kernels.cu") -Algorithm SHA256).Hash.ToLower()
    $hAbi = (Get-FileHash (Join-Path $work "abi.h") -Algorithm SHA256).Hash.ToLower()
    $hFat = (Get-FileHash (Join-Path $work "kernels.fatbin") -Algorithm SHA256).Hash.ToLower()

    $manifest = @(
        "# What scripts/build-bf16-kernels.ps1 made kernels.fatbin from. Checked by vf-fwdgen's unit tests."
        "compiler $verLine"
        "flags $($flags -join ' ')"
        "source kernels.cu $hCu"
        "source abi.h $hAbi"
        "fatbin kernels.fatbin $hFat"
    ) -join "`n"
    $manifest += "`n"

    Copy-Item (Join-Path $work "kernels.fatbin") (Join-Path $src "kernels.fatbin") -Force
    [System.IO.File]::WriteAllText((Join-Path $src "kernels.manifest"), $manifest, (New-Object System.Text.UTF8Encoding($false)))
    $sz = (Get-Item (Join-Path $src "kernels.fatbin")).Length
    Write-Host "built $src\kernels.fatbin ($sz bytes) and updated kernels.manifest"
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
