# Published Kapsl Windows installer with CUDA 12 and TensorRT 10 support, for releases
# before 0.3.2. From 0.3.2 Windows runs on the CPU, and install.ps1 stops with that
# explanation.
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$source = Invoke-RestMethod -Uri "https://downloads.kapsl.net/install.ps1" -UseBasicParsing
$installer = [ScriptBlock]::Create([string]$source)
& $installer -Accelerator "tensorrt"
