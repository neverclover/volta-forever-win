<#
.SYNOPSIS
  Package dist\win\ into a clean GitHub Release zip archive with SHA256 checksum.
#>
param(
    [string]$OutDir = "",
    [string]$Tag = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$distWin = Join-Path $root "dist\win"
if (-not (Test-Path (Join-Path $distWin "vf.exe"))) {
    throw "dist\win\vf.exe not found. Run scripts\build-win.ps1 first."
}

$cargoToml = Get-Content -Raw (Join-Path $root "Cargo.toml")
if ($Tag) {
    $version = $Tag.TrimStart("v")
} elseif ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
    $version = $Matches[1]
} else {
    throw "Could not parse workspace version from Cargo.toml"
}

if (-not $OutDir) {
    $OutDir = Join-Path $root "dist"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$stageName = "volta-forever-$version-windows-x86_64"
$stageDir = Join-Path $env:TEMP $stageName
if (Test-Path $stageDir) {
    Remove-Item -Recurse -Force $stageDir
}
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

# Copy top-level runtime binaries (exclude backup *.prev*, build-time vf-fwdgen.exe, and stale root python copies)
Get-ChildItem -File $distWin | Where-Object {
    $_.Name -notlike "*.prev*" -and $_.Name -notlike "volta_forever_*.py" -and $_.Name -ne "vf-fwdgen.exe"
} | ForEach-Object {
    Copy-Item -Force $_.FullName $stageDir
}

# Copy forward\ DLLs only (exclude .exp, .lib, .gen build artifacts)
$fwdDst = Join-Path $stageDir "forward"
New-Item -ItemType Directory -Force -Path $fwdDst | Out-Null
Get-ChildItem -File (Join-Path $distWin "forward") -Filter "*.dll" | ForEach-Object {
    Copy-Item -Force $_.FullName $fwdDst
}

# Copy python\ hooks (exclude __pycache__)
$pySrc = Join-Path $distWin "python"
if (Test-Path $pySrc) {
    $pyDst = Join-Path $stageDir "python"
    New-Item -ItemType Directory -Force -Path $pyDst | Out-Null
    Get-ChildItem -File $pySrc -Filter "*.py" | ForEach-Object {
        Copy-Item -Force $_.FullName $pyDst
    }
}

# Copy docs and license files
Copy-Item -Force (Join-Path $root "LICENSE") $stageDir
if (Test-Path (Join-Path $root "LICENSE-APACHE-2.0")) {
    Copy-Item -Force (Join-Path $root "LICENSE-APACHE-2.0") $stageDir
}
if (Test-Path (Join-Path $root "crates\vf-tables\LICENSE")) {
    Copy-Item -Force (Join-Path $root "crates\vf-tables\LICENSE") (Join-Path $stageDir "LICENSE.LGPL-2.1")
}
Copy-Item -Force (Join-Path $root "NOTICE") $stageDir
Copy-Item -Force (Join-Path $root "README.md") $stageDir
Copy-Item -Force (Join-Path $root "WINDOWS.md") $stageDir
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "bin") | Out-Null

$zipPath = Join-Path $OutDir "$stageName.zip"
if (Test-Path $zipPath) {
    Remove-Item -Force $zipPath
}
Compress-Archive -Path $stageDir -DestinationPath $zipPath -CompressionLevel Optimal
Remove-Item -Recurse -Force $stageDir

$hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
$shaPath = "$zipPath.sha256"
"$hash  $stageName.zip" | Set-Content -Encoding Ascii $shaPath

Write-Host "Packaged: $zipPath"
Write-Host "SHA256:   $hash"
