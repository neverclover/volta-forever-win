<#
.SYNOPSIS
  Package dist\win\ into a GitHub Release zip archive with SHA256 checksum.
#>
param(
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$distWin = Join-Path $root "dist\win"
if (-not (Test-Path (Join-Path $distWin "vf.exe"))) {
    throw "dist\win\vf.exe not found. Run scripts\build-win.ps1 first."
}

$cargoToml = Get-Content -Raw (Join-Path $root "Cargo.toml")
if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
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

Copy-Item -Recurse -Force (Join-Path $distWin "*") $stageDir
Copy-Item -Force (Join-Path $root "LICENSE") $stageDir
Copy-Item -Force (Join-Path $root "NOTICE") $stageDir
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
