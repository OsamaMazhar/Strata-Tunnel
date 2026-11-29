$ErrorActionPreference = 'Stop'
if ((Get-Location).ProviderPath -ne $PSScriptRoot) { throw "Run from $PSScriptRoot" }
$artifacts = Join-Path $PSScriptRoot 'artifacts'
$engineDir = Join-Path $artifacts 'inkling-cuda13-0.1.69'
$null = New-Item -ItemType Directory -Path $engineDir -Force

function Get-VerifiedArtifact([string]$Name, [string]$Url, [long]$Size, [string]$Sha256) {
    $path = Join-Path $artifacts $Name
    $source = $path
    if (-not (Test-Path -LiteralPath $path)) {
        $source = "$path.part"
        if (-not (Test-Path -LiteralPath $source) -or (Get-Item -LiteralPath $source).Length -lt $Size) {
            Write-Host "Downloading $Name ($Size bytes)"
            & curl.exe --fail --location --silent --show-error --retry 2 --connect-timeout 20 --max-time 3600 --continue-at - --output $source $Url
            if ($LASTEXITCODE -ne 0) { throw "Download failed: $Name (curl $LASTEXITCODE)" }
        }
    }
    if ((Get-Item -LiteralPath $source).Length -ne $Size -or (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $Sha256) {
        throw "Wrong size or SHA-256: $source"
    }
    if ($source -ne $path) { Move-Item -LiteralPath $source -Destination $path }
    return $path
}

$engineName = 'strata-inkling-0.1.69-windows-x86_64-cuda-cuda13.tar.gz'
$engineHash = '46fcc2644ed44b57d308c98daf095efdd85b5036d18a498a404cd4d77201b4be'
$archive = Get-VerifiedArtifact $engineName "https://github.com/Niko1221/Strata/releases/download/v0.2.22/$engineName" 419143924 $engineHash
& tar.exe -xzf $archive -C $engineDir
if ($LASTEXITCODE -ne 0) { throw 'Could not unpack the engine' }
$engine = @(Get-ChildItem -LiteralPath $engineDir -Recurse -File -Filter 'strata-inkling.exe')
if ($engine.Count -ne 1) { throw 'Expected one strata-inkling executable' }
$exePath = $engine[0].FullName
$version = (& $exePath --version | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $version -notmatch '\b0\.1\.69\b') { throw "Unexpected engine version: $version" }

$modelName = 'Inkling-2-Mini-UD-IQ1_S.gguf'
$revision = '19bf97a66719d0165f6f8082a9d59581912a3863'
$modelHash = '17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db'
$model = Get-VerifiedArtifact $modelName "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/$revision/$modelName" 7764293056 $modelHash
$promptIds = @(16, 11, 17, 11, 18, 11)
$engineArgs = @('--native', $model, '--gpu', '0', '--parallel', '1', '--max-context', '512', '--draft', 'off', '--temp', '0', '--prompt-ids', ($promptIds -join ','), '--gen', '32')

function Invoke-GreedyTokens {
    $lines = @(& $exePath @engineArgs)
    if ($LASTEXITCODE -ne 0) { throw "Generation failed with exit code $LASTEXITCODE" }
    $sequences = @($lines | Where-Object { $_ -match '^\s*\d+(?:,\d+)*,?\s*$' })
    if ($sequences.Count -ne 1) { throw "Expected a token sequence; engine stdout: $($lines -join ' ')" }
    return [int[]]($sequences[0].Trim().TrimEnd(',') -split ',')
}

$first = @(Invoke-GreedyTokens)
$second = @(Invoke-GreedyTokens)
if (($first -join ',') -ne ($second -join ',')) { throw "Greedy runs differ: $first vs $second" }
$report = [ordered]@{
    scope = 'single-process reference only'; release = 'v0.2.22'; engine = $version; engine_sha256 = $engineHash
    model = $modelName; model_revision = $revision; model_sha256 = $modelHash
    gpu = (& nvidia-smi -i 0 --query-gpu=name,driver_version --format=csv,noheader); runs = 2
    temperature = 0; drafting = 'off'; context = 512; max_new_tokens = 32; prompt_ids = $promptIds; token_ids = $first
}
$report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $artifacts 'inkling-baseline.json') -Encoding UTF8
Write-Host "$version - $($first.Count) identical greedy tokens in two independent runs: $($first -join ',')"