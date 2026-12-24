<#
.SYNOPSIS
  Exports a self-contained MLCraft offline USB runtime pack for school computer labs.
.DESCRIPTION
  Bundles worker metadata, shared JSON schemas, and pinned wheel requirements for:
  - PyTorch 2.16.0 (CUDA 13.x / ROCm 10.2 / native Intel torch.xpu / CPU)
  - Polars 2.2.0 (Python) / 0.55.2 (Rust)
  - Rust Burn 0.22.1 + Windows ML 2.6.93 / ONNX Runtime 1.30.1 manifests
#>
param(
  [ValidateSet("nvidia_cuda13", "amd_rocm10_win", "intel_xpu_native", "cpu_burn_wgpu")]
  [string]$Pack = "cpu_burn_wgpu",
  [string]$OutputDir = ".\runtime_packs"
)

$ErrorActionPreference = "Stop"
$packDir = Join-Path $OutputDir $Pack
New-Item -ItemType Directory -Force -Path $packDir | Out-Null

$manifest = @{
  product = "MLCraft"
  version = "0.1.0"
  pack = $Pack
  createdAtUtc = (Get-Date).ToUniversalTime().ToString("o")
  pins = @{
    tauri = "2.13.1"
    tauriApi = "2.13.0"
    tauriBundler = "2.11.1"
    polarsPython = "2.2.0"
    polarsRust = "0.55.2"
    pytorch = "2.16.0"
    burn = "0.22.1"
    winml = "2.6.93"
    onnxRuntime = "1.30.1"
  }
} | ConvertTo-Json -Depth 5

Set-Content -Path (Join-Path $packDir "pack-manifest.json") -Value $manifest -Encoding UTF8
Copy-Item -Path ".\shared" -Destination (Join-Path $packDir "shared") -Recurse -Force
Copy-Item -Path ".\workers\pyproject.toml" -Destination (Join-Path $packDir "pyproject.toml") -Force

Write-Host "Exported MLCraft offline lab pack manifest to $packDir" -ForegroundColor Green
