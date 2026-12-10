param(
    [Parameter(Mandatory = $true)]
    [string]$Version,
    [Parameter(Mandatory = $true)]
    [string]$NumericVersion,
    [Parameter(Mandatory = $true)]
    [string]$ProductName,
    [Parameter(Mandatory = $true)]
    [string]$UpgradeCode
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-Architecture {
    $runnerArch = $env:RUNNER_ARCH.ToLowerInvariant()
    switch ($runnerArch) {
        "x64" {
            return @{
                Artifact = "x86_64"
                Wix = "x64"
                ProgramFiles = "ProgramFiles64Folder"
                Win64 = "yes"
            }
        }
        "arm64" {
            return @{
                Artifact = "aarch64"
                Wix = "arm64"
                ProgramFiles = "ProgramFiles64Folder"
                Win64 = "yes"
            }
        }
        default {
            return @{
                Artifact = $runnerArch
                Wix = "x86"
                ProgramFiles = "ProgramFilesFolder"
                Win64 = "no"
            }
        }
    }
}

function New-CoreMsi {
    param([string]$SourceDirectory)

    $files = @(Get-ChildItem -Path $SourceDirectory -File | Sort-Object Name)
    if ($files.Count -eq 0) {
        throw "No files were staged for the Windows core installer."
    }

    $componentLines = @()
    $componentRefLines = @()
    for ($index = 0; $index -lt $files.Count; $index++) {
        $componentId = "RuntimeFileComponent$index"
        $fileId = "RuntimeFile$index"
        $fileName = $files[$index].Name
        $componentLines += "          <Component Id=""$componentId"" Guid=""*"" Win64=""$($script:Architecture.Win64)"">"
        $componentLines += "            <File Id=""$fileId"" Source=""$fileName"" KeyPath=""yes"" />"
        if ($fileName -eq "kapsl.exe") {
            $componentLines += '            <Environment Id="KapslPathEnv" Name="PATH" Value="[INSTALLFOLDER]" Action="set" Part="last" Permanent="no" System="yes" />'
        }
        $componentLines += '          </Component>'
        $componentRefLines += "      <ComponentRef Id=""$componentId"" />"
    }

    $wxsLines = @(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Wix xmlns="http://schemas.microsoft.com/wix/2006/wi">'
        '  <Product'
        '    Id="*"'
        "    Name=""$ProductName"""
        '    Language="1033"'
        "    Version=""$NumericVersion"""
        '    Manufacturer="Kapsl"'
        "    UpgradeCode=""$UpgradeCode"">"
        '    <Package InstallerVersion="500" Compressed="yes" InstallScope="perMachine" />'
        "    <MajorUpgrade DowngradeErrorMessage=""A newer version of $ProductName is already installed."" />"
        '    <MediaTemplate EmbedCab="yes" />'
        '    <Directory Id="TARGETDIR" Name="SourceDir">'
        "      <Directory Id=""$($script:Architecture.ProgramFiles)"">"
        '        <Directory Id="INSTALLFOLDER" Name="Kapsl">'
    ) + $componentLines + @(
        '        </Directory>'
        '      </Directory>'
        '    </Directory>'
        "    <Feature Id=""MainFeature"" Title=""$ProductName"" Level=""1"">"
    ) + $componentRefLines + @(
        '    </Feature>'
        '  </Product>'
        '</Wix>'
    )

    $wxsPath = Join-Path $SourceDirectory "installer.wxs"
    $wxsLines | Set-Content -Path $wxsPath -Encoding utf8

    $msiName = "kapsl-runtime-$Version-windows-$($script:Architecture.Artifact).msi"
    $msiPath = Join-Path (Resolve-Path "dist").Path $msiName
    Push-Location $SourceDirectory
    try {
        & candle.exe -arch $script:Architecture.Wix "installer.wxs"
        if ($LASTEXITCODE -ne 0) {
            throw "candle.exe failed with exit code $LASTEXITCODE"
        }
        & light.exe "installer.wixobj" -o $msiPath
        if ($LASTEXITCODE -ne 0) {
            throw "light.exe failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }

    $hash = (Get-FileHash -Path $msiPath -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $msiName" | Set-Content -Path "$msiPath.sha256"
}

$script:Architecture = Get-Architecture
New-Item -ItemType Directory -Path "dist" -Force | Out-Null
New-Item -ItemType Directory -Path "wix/core" -Force | Out-Null

# llama.cpp and ONNX Runtime come from signed backend packs, so the installer
# holds the runtime alone.
Copy-Item "kapsl-runtime/target/release/kapsl.exe" "wix/core/kapsl.exe" -Force

New-CoreMsi -SourceDirectory "wix/core"

Get-ChildItem -Path "dist" -File | Sort-Object Name
