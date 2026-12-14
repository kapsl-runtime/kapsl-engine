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
    $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
    switch ($arch) {
        "X64"   { return "windows-x86_64" }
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

# ---------------------------------------------------------------------------
# Connection, disk and memory checks
# ---------------------------------------------------------------------------
# Why a request failed before the server answered, or $null when the server
# answered (with an error status, too).
function Get-ConnectionFailure {
    param([System.Exception]$Exception)
    $last = $Exception
    for ($e = $Exception; $e; $e = $e.InnerException) {
        if ($e.PSObject.Properties["Response"] -and $e.Response) {
            return $null
        }
        if ($e -is [System.Net.Sockets.SocketException]) {
            switch ([string]$e.SocketErrorCode) {
                { $_ -in @("HostNotFound", "NoData", "TryAgain") } { return "its host name could not be resolved" }
                "ConnectionRefused" { return "the connection was refused" }
                "TimedOut" { return "the connection timed out" }
            }
        }
        if ($e -is [System.Net.WebException]) {
            switch ([string]$e.Status) {
                "NameResolutionFailure" { return "its host name could not be resolved" }
                "ProxyNameResolutionFailure" { return "the proxy's host name could not be resolved" }
                "ConnectFailure" { return "the connection was refused" }
                "Timeout" { return "the connection timed out" }
                { $_ -in @("TrustFailure", "SecureChannelFailure") } { return "the secure (TLS) connection failed" }
            }
        }
        if ($e -is [System.Security.Authentication.AuthenticationException]) {
            return "the secure (TLS) connection failed"
        }
        if ($e -is [System.TimeoutException] -or $e -is [System.Threading.Tasks.TaskCanceledException]) {
            return "the connection timed out"
        }
        $last = $e
    }
    return $last.Message
}

# Stop before anything is downloaded when the download server cannot be
# reached. Any HTTP answer, a 404 included, shows that the connection works.
function Test-DownloadServer {
    $server = ([Uri]$BaseUrl).Authority
    Write-Host "Checking the connection to $server... " -NoNewline
    $reason = $null
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$RuntimePath/latest.txt" -Method Head -UseBasicParsing -TimeoutSec 30 | Out-Null
    } catch {
        $reason = Get-ConnectionFailure $_.Exception
    }
    if (-not $reason) {
        Write-Host "ok"
        return
    }
    Write-Host "failed"
    throw "Cannot reach ${server}: $reason. Check this computer's internet connection, and any proxy or firewall between it and $server."
}

# Bytes as people read them, for example 12.4 GB.
function Format-Size {
    param([double]$Bytes)
    $units = @("bytes", "KB", "MB", "GB", "TB")
    $i = 0
    while ($Bytes -ge 1024 -and $i -lt $units.Count - 1) {
        $Bytes /= 1024
        $i++
    }
    if ($i -eq 0) {
        return "$([long]$Bytes) bytes"
    }
    return [string]::Format([System.Globalization.CultureInfo]::InvariantCulture, "{0:0.0} {1}", $Bytes, $units[$i])
}

# The bytes free on the drive that holds $Path, or $null when it cannot be read.
function Get-FreeSpace {
    param([string]$Path)
    try {
        $root = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($Path))
        return [long]([System.IO.DriveInfo]::new($root)).AvailableFreeSpace
    } catch {
        return $null
    }
}

# Stop unless the drive that holds $Path has $Bytes free for $What.
function Assert-DiskSpace {
    param([long]$Bytes, [string]$What, [string]$Path)
    $free = Get-FreeSpace $Path
    if ($null -ne $free -and $free -lt $Bytes) {
        throw "Not enough disk space: $What needs $(Format-Size $Bytes) on the drive that holds $Path, which has $(Format-Size $free) free. Free some space, or choose another directory: KAPSL_INSTALL_DIR for Kapsl, TEMP for the download."
    }
}

# The size in bytes of the file at $Url, or $null when the server does not say.
function Get-RemoteSize {
    param([string]$Url)
    try {
        $response = Invoke-WebRequest -Uri $Url -Method Head -UseBasicParsing -TimeoutSec 30
        $length = "$($response.Headers['Content-Length'])"
        if ($length -match '^\d+$') {
            return [long]$length
        }
    } catch {
    }
    return $null
}

# The bytes the zip archive $Path holds unpacked, or $null when it cannot be read.
function Get-UnpackedSize {
    param([string]$Path)
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [System.IO.Compression.ZipFile]::OpenRead($Path)
        try {
            $total = [long]0
            foreach ($entry in $archive.Entries) {
                $total += $entry.Length
            }
            return $total
        } finally {
            $archive.Dispose()
        }
    } catch {
        return $null
    }
}

# Show what this computer has free for Kapsl: disk space, memory and GPU
# memory. Information only: each download checks its own room.
function Show-Resources {
    $packDir = if ($env:KAPSL_BACKEND_CACHE_DIR) { $env:KAPSL_BACKEND_CACHE_DIR } else { Join-Path $env:LOCALAPPDATA "kapsl\backends" }
    Write-Host "Free disk space:"
    foreach ($place in @(
            @($InstallDir, "Kapsl"),
            @([System.IO.Path]::GetTempPath(), "download"),
            @($packDir, "backend packs"))) {
        $free = Get-FreeSpace $place[0]
        $text = if ($null -ne $free) { Format-Size $free } else { "unknown" }
        Write-Host "  $text in $($place[0]) ($($place[1]))"
    }
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem
        Write-Host "Free memory: $(Format-Size ($os.FreePhysicalMemory * 1KB)) of $(Format-Size ($os.TotalVisibleMemorySize * 1KB))"
    } catch {
    }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        return
    }
    try {
        $gpus = & nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits 2>$null
    } catch {
        return
    }
    foreach ($line in @($gpus)) {
        $fields = @("$line" -split ",\s*")
        # Some GPUs report no memory of their own ([N/A]).
        if ($fields.Count -ne 4 -or $fields[2] -notmatch '^\d+$' -or $fields[3] -notmatch '^\d+$') {
            continue
        }
        Write-Host "Free GPU memory: GPU $($fields[0]) ($($fields[1].Trim())) $(Format-Size ([long]$fields[2] * 1MB)) of $(Format-Size ([long]$fields[3] * 1MB))"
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

Test-DownloadServer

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

Show-Resources

try {
    $TempBundle = Join-Path $TempDir $BundleFile
    $ExtractDir = Join-Path $TempDir "bundle"
    $BundleDir = $null

    $BundleBytes = Get-RemoteSize $BundleUrl
    if ($null -ne $BundleBytes) {
        Assert-DiskSpace $BundleBytes "the download of $BundleFile" $TempDir
    }
    try {
        Invoke-WebRequest -Uri $BundleUrl -OutFile $TempBundle -UseBasicParsing
        # The archive's contents go to the temporary directory, then to the
        # install directory.
        $Unpacked = Get-UnpackedSize $TempBundle
        if ($null -ne $Unpacked) {
            $TempRoot = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($TempDir))
            $InstallRoot = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($InstallDir))
            if ($TempRoot -eq $InstallRoot) {
                Assert-DiskSpace (2 * $Unpacked) "unpacking $BundleFile" $InstallDir
            } else {
                Assert-DiskSpace $Unpacked "unpacking $BundleFile" $TempDir
                Assert-DiskSpace $Unpacked "installing $BundleFile" $InstallDir
            }
        }
        New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null
        Expand-Archive -Path $TempBundle -DestinationPath $ExtractDir -Force

        $BundleExe = Get-ChildItem -Path $ExtractDir -Filter "$BinName.exe" -Recurse -File | Select-Object -First 1
        if (-not $BundleExe) {
            throw "Downloaded bundle does not contain $BinName.exe"
        }
        $BundleDir = $BundleExe.Directory.FullName
    } catch {
        if ($_.Exception.Message.StartsWith("Not enough disk space")) {
            throw
        }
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
    Write-Host "GGUF and ONNX models: signed llama.cpp and ONNX Runtime CPU packs, verified and installed on first use."
}
Write-Host "Run 'kapsl --help' to get started."
