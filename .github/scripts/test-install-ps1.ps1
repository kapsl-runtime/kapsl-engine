# Exercise installers/install.ps1 against a local fixture release, as
# test-install-script.sh does for install.sh. Windows only: the fixture runtimes
# are small console programs built with Windows PowerShell's Add-Type.
#
# install.ps1 adds its install directory to the user's PATH. CI runners are
# thrown away; on a workstation, pass -Installer with a copy that skips that step.
[CmdletBinding()]
param(
    [string]$Installer = (Join-Path $PSScriptRoot "../../installers/install.ps1")
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Version = "9.9.9"
$Platform = "windows-x86_64"
$Port = 18082
$BaseUrl = "http://127.0.0.1:$Port"
$Installer = (Resolve-Path $Installer).Path
$VerifyAssets = Join-Path $PSScriptRoot "verify-installer-assets.sh"
$TestRoot = Join-Path ([System.IO.Path]::GetTempPath()) "kapsl-install-ps1-$([Guid]::NewGuid().ToString('N'))"
$ReleaseDir = Join-Path $TestRoot "release"
$AssetDir = Join-Path $ReleaseDir "runtime/v$Version"
$ServerLog = Join-Path $TestRoot "http-server.log"
$Shell = [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
$script:Failures = 0
$Server = $null
New-Item -ItemType Directory -Path $AssetDir -Force | Out-Null

# --- fixture runtimes -------------------------------------------------------
# New-FixtureRuntime <path> <marker> <has backend install>: prints the marker;
# `backend install` records each request beside the program instead of fetching.
$RuntimeSource = @'
using System;
using System.IO;
static class Program {
    static readonly bool HasBackendInstall = HAS_BACKEND_INSTALL;
    static int Main(string[] args) {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        if (args.Length >= 2 && args[0] == "backend" && args[1] == "install") {
            if (!HasBackendInstall) {
                Console.Error.WriteLine("error: unrecognized subcommand 'install'");
                return 2;
            }
            if (args.Length >= 3 && args[2] == "--help") return 0;
            if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("FIXTURE_BACKEND_INSTALL_FAILS"))) {
                Console.Error.WriteLine("fixture pack signature mismatch");
                return 1;
            }
            File.AppendAllText(Path.Combine(dir, "backend-install.log"), string.Join(" ", args) + "\n");
            return 0;
        }
        Console.WriteLine("MARKER");
        return 0;
    }
}
'@
function New-FixtureRuntime {
    param([string]$Path, [string]$Marker, [bool]$BackendInstall)
    $source = $RuntimeSource.Replace("MARKER", $Marker).Replace("HAS_BACKEND_INSTALL", $BackendInstall.ToString().ToLowerInvariant())
    $sourceFile = Join-Path $TestRoot "$Marker.cs"
    Set-Content -Path $sourceFile -Value $source -Encoding ascii
    New-Item -ItemType Directory -Path (Split-Path $Path) -Force | Out-Null
    & powershell.exe -NoProfile -NonInteractive -Command "Add-Type -TypeDefinition (Get-Content -Raw '$sourceFile') -OutputAssembly '$Path' -OutputType ConsoleApplication"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Path)) {
        throw "Could not build the fixture runtime $Marker"
    }
}

# New-Bundle <marker> <current|legacy>: a current bundle (0.3.2 and later) holds
# kapsl.exe alone; a legacy one carries ONNX Runtime beside it.
function New-Bundle {
    param([string]$Marker, [string]$Layout)
    $payload = Join-Path $TestRoot "payload-$Marker"
    Remove-Item $payload -Recurse -Force -ErrorAction SilentlyContinue
    New-FixtureRuntime -Path (Join-Path $payload "kapsl.exe") -Marker $Marker -BackendInstall $true
    if ($Layout -eq "legacy") {
        Set-Content -Path (Join-Path $payload "onnxruntime_providers_shared.dll") -Value "core sidecar"
    }
    Compress-Archive -Path (Join-Path $payload "*") -DestinationPath (Join-Path $AssetDir "kapsl-$Version-$Platform.zip") -Force
}

$CurrentBundle = Join-Path $TestRoot "current.zip"
$LegacyBundle = Join-Path $TestRoot "legacy.zip"
New-Bundle -Marker "legacy" -Layout legacy
Copy-Item (Join-Path $AssetDir "kapsl-$Version-$Platform.zip") $LegacyBundle
New-Bundle -Marker "current" -Layout current
Copy-Item (Join-Path $AssetDir "kapsl-$Version-$Platform.zip") $CurrentBundle
New-FixtureRuntime -Path (Join-Path $AssetDir "kapsl-$Version-$Platform.exe") -Marker "single-exe" -BackendInstall $false

# Only releases before 0.3.2 publish provider packs.
foreach ($provider in @("cuda12", "tensorrt10")) {
    $providerPayload = Join-Path $TestRoot "payload-provider-$provider"
    New-Item -ItemType Directory -Path $providerPayload -Force | Out-Null
    Set-Content -Path (Join-Path $providerPayload "kapsl-provider-$provider.json") -Value "{}"
    Compress-Archive -Path (Join-Path $providerPayload "*") -DestinationPath (Join-Path $AssetDir "kapsl-provider-$provider-$Version-$Platform.zip") -Force
}

# --- harness ----------------------------------------------------------------
function Invoke-Install {
    param([string]$Name, [string[]]$Arguments = @(), [hashtable]$Environment = @{}, [switch]$WindowsPowerShellWindow)
    $script:InstallDir = Join-Path $TestRoot "install-$Name"
    $script:LogFile = Join-Path $TestRoot "log-$Name.txt"
    Remove-Item $script:InstallDir -Recurse -Force -ErrorAction SilentlyContinue
    $variables = @{
        KAPSL_BASE_URL = $BaseUrl; KAPSL_VERSION = $Version; KAPSL_INSTALL_DIR = $script:InstallDir
        KAPSL_ACCELERATOR = $null; KAPSL_PREFETCH_BACKENDS = $null
    }
    foreach ($key in $Environment.Keys) { $variables[$key] = $Environment[$key] }
    $saved = @{}
    foreach ($key in $variables.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $variables[$key])
    }
    try {
        if ($WindowsPowerShellWindow) {
            # The published command, in Windows PowerShell with the PSReadLine
            # that an interactive window loads.
            & powershell.exe -NoProfile -NonInteractive -Command "Import-Module PSReadLine; Get-Content -Raw '$Installer' | Invoke-Expression" *> $script:LogFile
        } else {
            & $Shell -NoProfile -NonInteractive -File $Installer @Arguments *> $script:LogFile
        }
        $script:Status = $LASTEXITCODE
    } finally {
        foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
    }
}

function Fail {
    param([string]$Message)
    Write-Host "  FAIL: $Message"
    if (Test-Path $script:LogFile) {
        Get-Content $script:LogFile | ForEach-Object { Write-Host "        $_" }
    }
    $script:Failures++
}

function Assert-Status {
    param([int]$Expected)
    if ($script:Status -ne $Expected) { Fail "installer exited $($script:Status); expected $Expected" }
}

function Assert-Failed {
    param([string]$What)
    if ($script:Status -eq 0) { Fail "$What unexpectedly succeeded" }
}

function Assert-Binary {
    param([string]$Expected)
    $exe = Join-Path $script:InstallDir "kapsl.exe"
    if (-not (Test-Path $exe)) { Fail "no kapsl.exe installed; expected '$Expected'"; return }
    $actual = (& $exe | Out-String).Trim()
    if ($actual -ne $Expected) { Fail "installed '$actual', expected '$Expected'" }
}

function Assert-NothingInstalled {
    if (Test-Path (Join-Path $script:InstallDir "kapsl.exe")) { Fail "a refused install still installed kapsl.exe" }
}

function Assert-OnlyKapsl {
    $extra = @(Get-ChildItem $script:InstallDir -Force | Where-Object { $_.Name -notin @("kapsl.exe", "backend-install.log") })
    if ($extra.Count -gt 0) { Fail "expected only kapsl.exe to be installed; also found: $($extra.Name -join ' ')" }
}

function Assert-File {
    param([string]$Name)
    if (-not (Test-Path (Join-Path $script:InstallDir $Name))) { Fail "expected '$Name' to be installed" }
}

function Assert-Log {
    param([string]$Text)
    # PowerShell wraps an error's message over several "|"-prefixed lines.
    $output = (Get-Content -Raw $script:LogFile) -replace '\s*\r?\n\s*(\|\s*)?', ' ' -replace '\s+', ' '
    if (-not $output.Contains($Text)) { Fail "expected output containing '$Text'" }
}

function Assert-NotLog {
    param([string]$Text)
    if ((Get-Content -Raw $script:LogFile).Contains($Text)) { Fail "unexpected output containing '$Text'" }
}

function Assert-BackendInstall {
    param([string]$Line)
    $log = Join-Path $script:InstallDir "backend-install.log"
    if (-not ((Test-Path $log) -and ((Get-Content $log) -contains $Line))) { Fail "expected the installer to run 'kapsl $Line'" }
}

function Assert-NoBackendInstall {
    $log = Join-Path $script:InstallDir "backend-install.log"
    if (Test-Path $log) { Fail "expected no 'kapsl backend install'; got $((Get-Content $log) -join ';')" }
}

try {
    $Server = Start-Process -FilePath "python" -ArgumentList @("-m", "http.server", "$Port", "--bind", "127.0.0.1", "--directory", $ReleaseDir) `
        -RedirectStandardError $ServerLog -RedirectStandardOutput (Join-Path $TestRoot "http-server.out") -PassThru -NoNewWindow
    $ready = $false
    foreach ($attempt in 1..20) {
        try {
            Invoke-WebRequest -Uri "$BaseUrl/runtime/v$Version/kapsl-$Version-$Platform.zip" -Method Head -UseBasicParsing | Out-Null
            $ready = $true
            break
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $ready) { throw "Timed out waiting for the fixture HTTP server." }

    # --- cases --------------------------------------------------------------
    Write-Host "case: the default install is the CPU runtime alone; its packs come on first use"
    Invoke-Install "cpu"
    Assert-Status 0
    Assert-Binary "current"
    Assert-OnlyKapsl
    Assert-NoBackendInstall
    Assert-Log "No backends were installed. Kapsl downloads the llama.cpp or ONNX Runtime pack the first time you run a GGUF or ONNX model."

    Write-Host "case: the published command works in a Windows PowerShell window"
    Invoke-Install "windows-powershell" -WindowsPowerShellWindow
    Assert-Status 0
    Assert-Binary "current"
    Assert-OnlyKapsl

    Write-Host "case: llama-cpp and onnx prefetch goes through kapsl backend install"
    Invoke-Install "prefetch-packs" -Arguments @("-PrefetchBackends", "llama-cpp,onnx")
    Assert-Status 0
    Assert-Log "Kapsl downloads any other backend pack the first time a model needs it."
    Assert-NotLog "No backends were installed"
    Assert-BackendInstall "backend install llama-cpp --target $Platform-cpu"
    Assert-BackendInstall "backend install onnx --target $Platform-cpu"

    Write-Host "case: all prefetches every pack, also from KAPSL_PREFETCH_BACKENDS"
    Invoke-Install "prefetch-all" -Environment @{ KAPSL_PREFETCH_BACKENDS = "all" }
    Assert-Status 0
    Assert-BackendInstall "backend install llama-cpp --target $Platform-cpu"
    Assert-BackendInstall "backend install onnx --target $Platform-cpu"

    Write-Host "case: a failed pack prefetch fails the install"
    Invoke-Install "prefetch-fails" -Arguments @("-PrefetchBackends", "onnx") -Environment @{ FIXTURE_BACKEND_INSTALL_FAILS = "1" }
    Assert-Failed "a failed pack prefetch"
    Assert-Log "fixture pack signature mismatch"

    Write-Host "case: vllm, sglang and unknown backends fail before downloading"
    foreach ($backend in @("vllm", "sglang")) {
        Invoke-Install "prefetch-$backend" -Arguments @("-PrefetchBackends", $backend)
        Assert-Failed "a $backend prefetch on Windows"
        Assert-Log "vllm and sglang run on Linux x86_64 with CUDA only"
        Assert-NothingInstalled
    }
    Invoke-Install "prefetch-invalid" -Arguments @("-PrefetchBackends", "llama-cpp,triton")
    Assert-Failed "an unknown backend prefetch"
    Assert-Log "Unsupported backend prefetch 'triton'"
    Assert-NothingInstalled

    Write-Host "case: CUDA and TensorRT are refused from 0.3.2 instead of installing the CPU runtime"
    foreach ($accelerator in @("cuda", "tensorrt")) {
        Invoke-Install "gpu-$accelerator" -Arguments @("-Accelerator", $accelerator)
        Assert-Failed "a $accelerator install of a release without provider packs"
        Assert-Log "GPU support on Windows (the CUDA and TensorRT provider packs) ended in Kapsl 0.3.2"
        Assert-NothingInstalled
    }

    Write-Host "case: a release before 0.3.2 keeps its built-in engines and provider packs"
    Copy-Item $LegacyBundle (Join-Path $AssetDir "kapsl-$Version-$Platform.zip") -Force
    Invoke-Install "legacy-cuda" -Arguments @("-Accelerator", "cuda")
    Assert-Status 0
    Assert-Binary "legacy"
    Assert-File "onnxruntime_providers_shared.dll"
    Assert-File "kapsl-provider-cuda12.json"
    Invoke-Install "legacy-tensorrt" -Arguments @("-Accelerator", "tensorrt")
    Assert-Status 0
    Assert-File "kapsl-provider-cuda12.json"
    Assert-File "kapsl-provider-tensorrt10.json"
    Invoke-Install "legacy-prefetch-all" -Arguments @("-PrefetchBackends", "all")
    Assert-Status 0
    Assert-NoBackendInstall
    Assert-Log "has llama.cpp and ONNX Runtime built in; there is no llama-cpp pack to prefetch"
    Invoke-Install "legacy-prefetch-named" -Arguments @("-PrefetchBackends", "onnx")
    Assert-Failed "a named prefetch on a release with built-in engines"
    Assert-NoBackendInstall
    Copy-Item $CurrentBundle (Join-Path $AssetDir "kapsl-$Version-$Platform.zip") -Force

    Write-Host "case: an old release without a bundle uses the bare executable"
    Move-Item (Join-Path $AssetDir "kapsl-$Version-$Platform.zip") (Join-Path $TestRoot "held.zip")
    Invoke-Install "no-bundle"
    Assert-Status 0
    Assert-Binary "single-exe"
    Move-Item (Join-Path $TestRoot "held.zip") (Join-Path $AssetDir "kapsl-$Version-$Platform.zip")

    Write-Host "case: the release check covers every asset install.ps1 downloaded"
    $script:LogFile = $ServerLog
    $requested = @(Select-String -Path $ServerLog -Pattern "GET /runtime/v$Version/([^ ]+) HTTP" |
        ForEach-Object { $_.Matches[0].Groups[1].Value } | Sort-Object -Unique)
    # A Windows checkout may turn the script's line endings into CRLF.
    $verifier = (Get-Content -Raw $VerifyAssets) -replace "`r", ""
    $checked = @($verifier | & bash -s -- --version $Version --platform $Platform --list | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($LASTEXITCODE -ne 0 -or $checked.Count -eq 0) { Fail "verify-installer-assets.sh --list failed" }
    # Not required of a release: the provider packs, which only releases before 0.3.2 have.
    $covered = $checked + @("kapsl-provider-cuda12-$Version-$Platform.zip", "kapsl-provider-tensorrt10-$Version-$Platform.zip")
    if ($requested.Count -eq 0) { Fail "the fixture server recorded no asset downloads" }
    foreach ($asset in $requested) {
        if ($asset -notin $covered) { Fail "install.ps1 downloaded '$asset', which verify-installer-assets.sh does not check" }
    }
    foreach ($asset in $checked) {
        if ($asset -notin $requested) { Fail "the release check requires '$asset', which no case downloaded" }
    }
} finally {
    if ($Server) { Stop-Process -Id $Server.Id -Force -ErrorAction SilentlyContinue; $Server.WaitForExit() }
    Remove-Item $TestRoot -Recurse -Force -ErrorAction SilentlyContinue
}

if ($script:Failures -ne 0) {
    Write-Host "$($script:Failures) install.ps1 check(s) failed."
    exit 1
}
Write-Host "All install.ps1 cases passed."
