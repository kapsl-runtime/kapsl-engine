# Package the portable Windows runtime that installers/install.ps1 downloads:
# the bare executable, and a .zip bundle that adds the core DLLs beside it.
#
# Every release channel runs this script after package-windows-runtime.ps1,
# which stages the core files in wix/core, so a channel cannot publish its
# installer scripts without the assets they request.
param(
    [string]$Version = $env:KAPSL_VERSION,
    [string]$Binary = "kapsl-runtime/target/release/kapsl.exe",
    [string]$CoreDirectory = "wix/core",
    [string]$OutputDirectory = "dist"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $Version) {
    throw "KAPSL_VERSION is required."
}
foreach ($required in @($Binary, (Join-Path $CoreDirectory "kapsl.exe"))) {
    if (-not (Test-Path $required -PathType Leaf)) {
        throw "Portable Windows runtime input does not exist: $required"
    }
}

$arch = if ($env:RUNNER_ARCH) { $env:RUNNER_ARCH.ToLower() } else { $env:PROCESSOR_ARCHITECTURE.ToLower() }
if ($arch -in @("x64", "amd64")) { $arch = "x86_64" }
if ($arch -eq "arm64") { $arch = "aarch64" }

New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null

# These names are what install.ps1 requests; verify-installer-assets.sh checks
# them before and after publication.
$binName = "kapsl-$Version-windows-$arch.exe"
$binPath = Join-Path $OutputDirectory $binName
Copy-Item $Binary $binPath -Force
$hash = (Get-FileHash -Path $binPath -Algorithm SHA256).Hash.ToLower()
"$hash  $binName" | Set-Content -Path "$binPath.sha256"

$bundleName = "kapsl-$Version-windows-$arch.zip"
$bundlePath = Join-Path $OutputDirectory $bundleName
$bundleRoot = Join-Path $OutputDirectory "kapsl-$Version-windows-$arch"
New-Item -ItemType Directory -Path $bundleRoot -Force | Out-Null
Copy-Item (Join-Path $CoreDirectory "kapsl.exe") (Join-Path $bundleRoot "kapsl.exe") -Force
Copy-Item (Join-Path $CoreDirectory "*.dll") $bundleRoot -Force
if (Test-Path $bundlePath) {
    Remove-Item $bundlePath -Force
}
Compress-Archive -Path (Join-Path $bundleRoot "*") -DestinationPath $bundlePath
Remove-Item $bundleRoot -Recurse -Force
$bundleHash = (Get-FileHash -Path $bundlePath -Algorithm SHA256).Hash.ToLower()
"$bundleHash  $bundleName" | Set-Content -Path "$bundlePath.sha256"

Write-Host "Packaged $binPath and $bundlePath"
