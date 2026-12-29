# Published Kapsl CLI installer for Windows
# Usage: irm https://downloads.kapsl.net/install.ps1 | iex
# Saved-script usage: .\install.ps1 -PrefetchBackends llama-cpp,onnx
#
# Kapsl runs on the CPU on Windows. llama.cpp and ONNX Runtime come from signed
# CPU backend packs, which Kapsl downloads and verifies on first use;
# -PrefetchBackends fetches them now. -Accelerator cuda and tensorrt remain for
# releases before 0.3.2, which added GPU support through provider packs.
[CmdletBinding()]
param(
    [ValidateSet("cpu", "cuda", "cuda12", "tensorrt", "tensorrt10")]
    [string]$Accelerator = "cpu",
    [ValidateSet("stable", "beta")]
    [string]$Channel = "stable",
    # A comma-separated list of llama-cpp and onnx, or all, or none.
    [string]$PrefetchBackends = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$BaseUrl = if ($env:KAPSL_BASE_URL) { $env:KAPSL_BASE_URL } else { "https://downloads.kapsl.net" }
$BinName = "kapsl"
$InstallDir = if ($env:KAPSL_INSTALL_DIR) { $env:KAPSL_INSTALL_DIR } else { "$env:LOCALAPPDATA\Kapsl\bin" }

# Backward-compatible automation fallback. Interactive users should use
# the -Accelerator and -PrefetchBackends parameters.
if (-not $PSBoundParameters.ContainsKey("Accelerator") -and $env:KAPSL_ACCELERATOR) {
    $Accelerator = $env:KAPSL_ACCELERATOR
}
if (-not $PSBoundParameters.ContainsKey("PrefetchBackends") -and $env:KAPSL_PREFETCH_BACKENDS) {
    $PrefetchBackends = $env:KAPSL_PREFETCH_BACKENDS
}
$Accelerator = $Accelerator.ToLowerInvariant()
$Channel = $Channel.ToLowerInvariant()
$RuntimePath = if ($Channel -eq "beta") { "runtime/beta" } else { "runtime" }

# ---------------------------------------------------------------------------
# Detect architecture
# ---------------------------------------------------------------------------
function Get-Platform {
    # Not [RuntimeInformation]::OSArchitecture: the PSReadLine 2.0.0 that comes
    # with Windows has a RuntimeInformation of its own without that property, and
    # every interactive Windows PowerShell window loads it.
    # PROCESSOR_ARCHITEW6432 is the system's architecture in a 32-bit process.
    $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    switch ($arch) {
        "AMD64" { return "windows-x86_64" }
        "Arm64" { return "windows-aarch64" }
        default {
            Write-Error "Unsupported architecture: $arch"
            exit 1
        }
    }
}

# ---------------------------------------------------------------------------
# Resolve latest version from R2
# ---------------------------------------------------------------------------
function Get-LatestVersion {
    $url = "$BaseUrl/$RuntimePath/latest.txt"
    try {
        return (Invoke-RestMethod -Uri $url -UseBasicParsing).Trim()
    } catch {
        Write-Error "Failed to fetch latest version from $url"
        exit 1
    }
}

# Releases before 0.3.2 carry ONNX Runtime beside kapsl.exe and add GPU support
# through provider packs. Only those releases publish one.
function Install-ProviderPack {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Provider,
        [Parameter(Mandatory = $true)]
        [string]$ProviderVersion,
        [Parameter(Mandatory = $true)]
        [string]$TempDirectory
    )

    if ($Platform -ne "windows-x86_64") {
        throw "The $Provider provider pack is currently available only for Windows x86_64."
    }

    $PackFile = "kapsl-provider-$Provider$ProviderVersion-$Version-$Platform.zip"
    $PackUrl = "$BaseUrl/$RuntimePath/v$Version/$PackFile"
    $PackArchive = Join-Path $TempDirectory $PackFile
    $PackExtract = Join-Path $TempDirectory "$Provider-provider"

    Write-Host "Installing Kapsl $Provider$ProviderVersion provider pack..."
    Invoke-WebRequest -Uri $PackUrl -OutFile $PackArchive -UseBasicParsing
    New-Item -ItemType Directory -Path $PackExtract -Force | Out-Null
    Expand-Archive -Path $PackArchive -DestinationPath $PackExtract -Force
    Copy-Item -Path (Join-Path $PackExtract "*") -Destination $InstallDir -Recurse -Force
}

# Download, verify and cache one signed backend pack through the installed
# runtime, which owns the pack index, its signature and the cache layout.
function Install-BackendPack {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Backend
    )

    $Exe = Join-Path $InstallDir "$BinName.exe"
    & $Exe backend install --help *> $null
    if ($LASTEXITCODE -ne 0) {
        if ($PrefetchAll) {
            Write-Host "kapsl $Version cannot prefetch backend packs; it fetches the $Backend pack on first use."
            return
        }
        throw "kapsl $Version has no 'kapsl backend install' command, so the $Backend pack cannot be prefetched. Install a newer version, or leave $Backend out of -PrefetchBackends."
    }

    Write-Host "Prefetching the signed $Backend backend pack..."
    & $Exe backend install $Backend --target "$Platform-cpu"
    if ($LASTEXITCODE -ne 0) {
        throw "Prefetching the $Backend backend pack failed (kapsl exited with $LASTEXITCODE)."
    }
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
$Platform = Get-Platform

if ($Accelerator -notin @("cpu", "cuda", "cuda12", "tensorrt", "tensorrt10")) {
    throw "Unsupported accelerator '$Accelerator'. Use cpu, cuda, or tensorrt."
}

# `all` means "whatever this install can use"; a named backend is a request
# the installer must not silently drop.
$PrefetchAll = $false
$Prefetch = [System.Collections.Generic.List[string]]::new()
foreach ($Backend in ($PrefetchBackends -split "[,\s]+")) {
    switch ($Backend.ToLowerInvariant()) {
        { $_ -in @("", "none") } { }
        "all" { $PrefetchAll = $true; foreach ($b in @("llama-cpp", "onnx")) { if (-not $Prefetch.Contains($b)) { $Prefetch.Add($b) } } }
        { $_ -in @("llama-cpp", "llama_cpp", "llama.cpp") } { if (-not $Prefetch.Contains("llama-cpp")) { $Prefetch.Add("llama-cpp") } }
        "onnx" { if (-not $Prefetch.Contains("onnx")) { $Prefetch.Add("onnx") } }
        { $_ -in @("vllm", "sglang") } { throw "vllm and sglang run on Linux x86_64 with CUDA only." }
        default { throw "Unsupported backend prefetch '$Backend'. Use a comma-separated list of llama-cpp and onnx, or all, or none." }
    }
}

$Version = $env:KAPSL_VERSION
if (-not $Version) {
    Write-Host "Fetching latest version... " -NoNewline
    $Version = Get-LatestVersion
    Write-Host $Version
}

$BundleFile = "$BinName-$Version-$Platform.zip"
$BundleUrl = "$BaseUrl/$RuntimePath/v$Version/$BundleFile"
$BinFile = "$BinName-$Version-$Platform.exe"
$DownloadUrl = "$BaseUrl/$RuntimePath/v$Version/$BinFile"

Write-Host "Installing kapsl $Version ($Channel, $Platform) to $InstallDir..."

New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) "kapsl-install-$([Guid]::NewGuid().ToString())"
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

try {
    $TempBundle = Join-Path $TempDir $BundleFile
    $ExtractDir = Join-Path $TempDir "bundle"
    $BundleDir = $null

    try {
        Invoke-WebRequest -Uri $BundleUrl -OutFile $TempBundle -UseBasicParsing
        New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null
        Expand-Archive -Path $TempBundle -DestinationPath $ExtractDir -Force

        $BundleExe = Get-ChildItem -Path $ExtractDir -Filter "$BinName.exe" -Recurse -File | Select-Object -First 1
        if (-not $BundleExe) {
            throw "Downloaded bundle does not contain $BinName.exe"
        }
        $BundleDir = $BundleExe.Directory.FullName
    } catch {
        Write-Host "Bundle install failed or is unavailable: $($_.Exception.Message)"
    }

    # A bundle from before 0.3.2 carries ONNX Runtime beside kapsl.exe. Releases
    # old enough to have no bundle predate 0.3.2 too.
    $BuiltInEngines = (-not $BundleDir) -or (Test-Path (Join-Path $BundleDir "onnxruntime_providers_shared.dll"))
    if ($Accelerator -ne "cpu" -and -not $BuiltInEngines) {
        throw "Kapsl $Version runs on the CPU on Windows: llama.cpp and ONNX Runtime come from CPU packs. GPU support on Windows (the CUDA and TensorRT provider packs) ended in Kapsl 0.3.2. Run the installer without -Accelerator, or use Linux x86_64 for CUDA."
    }

    if ($BundleDir) {
        Copy-Item -Path (Join-Path $BundleDir "*") -Destination $InstallDir -Recurse -Force
    } else {
        Write-Host "Falling back to single executable."
        $TempFile = Join-Path $TempDir $BinFile
        try {
            Invoke-WebRequest -Uri $DownloadUrl -OutFile $TempFile -UseBasicParsing
        } catch {
            Write-Error "Download failed: $BundleUrl and $DownloadUrl"
            exit 1
        }

        $DestPath = Join-Path $InstallDir "$BinName.exe"
        Move-Item -Path $TempFile -Destination $DestPath -Force
    }

    if ($Accelerator -in @("cuda", "cuda12", "tensorrt", "tensorrt10")) {
        Install-ProviderPack -Provider "cuda" -ProviderVersion "12" -TempDirectory $TempDir
    }
    if ($Accelerator -in @("tensorrt", "tensorrt10")) {
        Install-ProviderPack -Provider "tensorrt" -ProviderVersion "10" -TempDirectory $TempDir
    }
} finally {
    Remove-Item $TempDir -Recurse -Force -ErrorAction SilentlyContinue
}

# Prefetch is explicit. Normal installations leave the packs to Kapsl's signed
# lazy backend manager. A release with built-in engines needs none.
foreach ($Backend in $Prefetch) {
    if ($BuiltInEngines) {
        if (-not $PrefetchAll) {
            throw "kapsl $Version has llama.cpp and ONNX Runtime built in and uses no $Backend pack on Windows. Leave $Backend out of -PrefetchBackends."
        }
        Write-Host "kapsl $Version has llama.cpp and ONNX Runtime built in; there is no $Backend pack to prefetch."
        continue
    }
    Install-BackendPack -Backend $Backend
}

$DestPath = Join-Path $InstallDir "$BinName.exe"
Write-Host "Installed to $DestPath"

# Add to user PATH if not already present
$UserPath = [Environment]::GetEnvironmentVariable("PATH", "User")
if ($UserPath -notlike "*$InstallDir*") {
    [Environment]::SetEnvironmentVariable("PATH", "$UserPath;$InstallDir", "User")
    Write-Host ""
    Write-Host "Added $InstallDir to your user PATH."
    Write-Host "Restart your terminal for the change to take effect."
}

Write-Host ""
if ($Accelerator -ne "cpu") {
    Write-Host "Installed accelerator profile: $Accelerator"
}
if (-not $BuiltInEngines) {
    if ($Prefetch.Count -eq 0) {
        Write-Host "No backends were installed. Kapsl downloads the llama.cpp or ONNX Runtime pack the first time you run a GGUF or ONNX model."
    } else {
        Write-Host "Kapsl downloads any other backend pack the first time a model needs it."
    }
}
Write-Host "Run 'kapsl --help' to get started."
