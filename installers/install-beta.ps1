# Published latest Kapsl beta Windows installer.
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

try {
    $source = Invoke-RestMethod -Uri "https://downloads.kapsl.net/install-beta-base.ps1" -UseBasicParsing
} catch {
    throw "Cannot download the Kapsl installer from https://downloads.kapsl.net/install-beta-base.ps1: $($_.Exception.Message) Check this computer's internet connection, and any proxy or firewall between it and downloads.kapsl.net."
}
$installer = [ScriptBlock]::Create([string]$source)
& $installer -Channel "beta"
