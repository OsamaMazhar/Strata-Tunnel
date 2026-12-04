# Portable CUDA 12.9.1 for the Windows head: NVIDIA's redistributable archives instead of the full installer.
# Downloads cuda_nvcc, cuda_cudart, cuda_cccl, libcublas and cuda_profiler_api, checks each SHA-256 against NVIDIA's
# manifest and extracts them into one folder. That folder's bin is the head's runtime_dir in the tunnel config.
#
#   powershell -ExecutionPolicy Bypass -File scripts\get-cuda-12.9.ps1 [-Dest C:\CUDA-12.9]
param([string]$Dest = 'C:\CUDA-12.9')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$stage = Join-Path $env:TEMP 'cuda-12.9-download'
New-Item -ItemType Directory -Force $stage, $Dest | Out-Null
& curl.exe -fsSL --retry 4 "$base/redistrib_12.9.1.json" -o "$stage\redistrib.json"
if ($LASTEXITCODE) { throw 'Could not download the CUDA manifest' }
$redist = Get-Content "$stage\redistrib.json" -Raw | ConvertFrom-Json
foreach ($package in 'cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'libcublas', 'cuda_profiler_api') {
    $asset = $redist.$package.'windows-x86_64'
    $archive = Join-Path $stage (Split-Path $asset.relative_path -Leaf)
    if (!(Test-Path $archive) -or (Get-Item $archive).Length -ne [long]$asset.size) {
        Write-Host "Downloading $package"
        & curl.exe -fsSL --retry 4 -C - "$base/$($asset.relative_path)" -o $archive
        if ($LASTEXITCODE) { throw "Download failed: $package" }
    }
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $asset.sha256) { throw "Checksum mismatch: $package" }
    & tar.exe -xf $archive --strip-components=1 -C $Dest
    if ($LASTEXITCODE) { throw "Extraction failed: $package" }
}
& "$Dest\bin\nvcc.exe" --version
Write-Host "CUDA 12.9 ready at $Dest (runtime_dir: $Dest\bin)"
