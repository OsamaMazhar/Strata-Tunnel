param([string]$ReferencePath, [switch]$CompareCacheScopes, [switch]$CompareMemoryScopes, [switch]$ComparePrimaryKv, [switch]$BeyondKvWindow)

$ErrorActionPreference = 'Stop'
if ((Get-Location).ProviderPath -ne $PSScriptRoot) { throw "Run from $PSScriptRoot" }
if (([int]$CompareCacheScopes.IsPresent + [int]$CompareMemoryScopes.IsPresent + [int]$ComparePrimaryKv.IsPresent) -gt 1) { throw 'Choose one comparison at a time' }
if ($ComparePrimaryKv -and $ReferencePath) { throw 'The primary KV A/B uses the installed 0.1.70 engine, not a SHM reference' }
if ($BeyondKvWindow -and -not $ComparePrimaryKv) { throw 'Use -ComparePrimaryKv with -BeyondKvWindow' }
$roundCount = if ($BeyondKvWindow) { 1 } else { 3 }
$middle = [int][math]::Floor($roundCount / 2)
$expertStudy = $CompareCacheScopes -or $CompareMemoryScopes
$modes = if ($ComparePrimaryKv) { @('all-vram', 'window-20480') } elseif ($CompareCacheScopes) { @('global', 'stage') } elseif ($CompareMemoryScopes) { @('full-128', 'stage-128', 'stage-640') } else { @('single-reference', 'single-matched', 'relay') }
$runs = [Collections.Generic.List[object]]::new()
$series = if ($ComparePrimaryKv) { 'qwen-primary-kv-ab-0170' } elseif ($CompareCacheScopes) { 'qwen-cache-ab' } elseif ($CompareMemoryScopes) { 'qwen-memory-ab' } else { 'qwen-speed' }
$dir = Join-Path $PSScriptRoot ("artifacts\$series\" + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff'))
$null = New-Item -ItemType Directory -Path $dir -Force
$path = Join-Path $dir 'speed.json'
$report = [ordered]@{ status = 'running'; method = 'Same RTX 5070 and CUDA binary, fresh processes, 14 input IDs, 32 greedy output IDs. Decode = 31 / (last - first arrival in seconds). Times exclude model startup. Three rotated rounds.'; runs = @() }
if ($CompareCacheScopes) { $report.method = 'Two 24/24 workers on GPU 0. Only expert cache scope varies. Three alternating pairs; decode rate and expert file bytes cover the 31 intervals after first output. MB is decimal.' }
if ($CompareMemoryScopes) { $report.method = 'Three rotated rounds on GPU 0; all workers cache only owned layers. Compare full vs stage allocations at 128 nominal GPU slots, then stage at 640. RAM stays at 10 GiB per worker. Driver VRAM overhead = both workers ready minus before load. MB is decimal; MiB is binary.' }
if ($ComparePrimaryKv) { $report.method = 'One local 5070, installed Qwen 0.1.70, no helper. Three alternating pairs of fresh processes, 32768 context allocated (310 input IDs, 32 greedy outputs). Only the K8V4 GPU window varies. Decode = 31 / seconds between first and last output. Free VRAM is sampled at READY; file MB is the engine DONE expert-tier counter for decode, not prefill or system disk traffic.' }
if ($BeyondKvWindow) {
    $report.method = 'One fresh process per arm, full-VRAM first, on the local 5070 only. Same 24576 synthetic input IDs and 32 greedy outputs in a 32768 context, exceeding the 20480 streamed window. File MB is the engine DONE expert-tier counter for decode, not prefill or system disk traffic. One pair is a capacity/parity check, not a statistical speed result.'
    $report.local_ram_dimms = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,SMBIOSMemoryType,ConfiguredClockSpeed)
    $report.local_adapters = @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | Select-Object Name,LinkSpeed)
}
$signature = $null
$primaryTokens = $null

function Save-Report {
    $report.runs = $runs.ToArray()
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $path -Encoding UTF8
}

try {
    for ($round = 0; $round -lt $roundCount; $round++) {
        for ($slot = 0; $slot -lt $modes.Count; $slot++) {
            $mode = $modes[($round + $slot) % $modes.Count]
            if ($ComparePrimaryKv) {
                $window = if ($mode -eq 'all-vram') { 0 } else { 20480 }
                $file = & (Join-Path $PSScriptRoot 'run-qwen-split-parity.ps1') -PrimaryBaseline -PrimaryContext 32768 -PrimaryKvWindow $window -LongPrompt -BeyondKvWindow:$BeyondKvWindow -PassThru
                $details = Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
                $primary = $details.arms.unsplit
                $common = $details.common_args.Clone()
                foreach ($option in '--expert-profile','--kv-resident') {
                    $index = [array]::IndexOf($common, $option)
                    if ($index -lt 0) { throw "Missing primary argument $option" }
                    $common[$index + 1] = '<verified separately>'
                }
                $identity = @($details.engine_sha256, $details.profile_sha256, $details.model_revision, ($common -join '|'), ($details.environment | ConvertTo-Json -Compress), ($details.prompt_ids -join ','), $primary.effective.expert_slots_primary, $primary.effective.arena_mib) -join ';'
                if ($signature -and $signature -ne $identity) { throw 'Primary engine, model, input, expert placement or other controls changed' }
                $signature = $identity
                $arrived = $primary.tokens -join ','
                $same = $null -eq $primaryTokens -or $primaryTokens -eq $arrived
                if ($null -eq $primaryTokens) { $primaryTokens = $arrived }
                $runs.Add([pscustomobject]@{ round = $round + 1; mode = $mode; decode_tps = $primary.decode_tps; ms_per_token = 1000 / $primary.decode_tps;
                    ttft_ms = $primary.ttft_ms; free_vram_mib = $primary.ready_free_vram_mib; expert_file_mb_per_request = $primary.request_expert_file_mb;
                    expert_file_blobs_per_request = $primary.request_expert_file_blobs; gpu_expert_slots = [int]$primary.effective.expert_slots_primary; matches_first = $same; file = $file })
                Save-Report
                if (-not $same) { throw "Output differs from first primary run: $file" }
                Write-Host ('Round {0} {1}: {2:N2} tok/s; {3} MiB available at READY' -f ($round + 1), $mode, $primary.decode_tps, $primary.ready_free_vram_mib)
                continue
            }
            $arm = if ($CompareCacheScopes) { @{ Mode = 'relay'; CacheScope = $mode } } elseif ($CompareMemoryScopes) {
                $scope, $slots = $mode.Split('-'); @{ Mode = 'relay'; CacheScope = 'stage'; MemoryScope = $scope; ExpertCacheSlots = [int]$slots }
            } else { @{ Mode = $mode } }
            $sample = & (Join-Path $PSScriptRoot 'run-qwen-shm-relay.ps1') -ReferencePath $ReferencePath @arm -PassThru
            $details = Get-Content -LiteralPath $sample.file -Raw | ConvertFrom-Json
            if (-not $ReferencePath) { $ReferencePath = $details.reference }
            $row = [ordered]@{ round = $round + 1; mode = $mode; decode_tps = $sample.timing.decode_tokens_s; ms_per_token = $sample.timing.decode_ms_per_token;
                ttft_ms = $sample.timing.ttft_ms; startup_s = $sample.timing.load_to_ready_s; file = $sample.file }
            if ($expertStudy) {
                $common = $details.worker_args.Clone()
                if ($CompareMemoryScopes) {
                    $slotIndex = 1 + [array]::IndexOf($common, '--expert-cache')
                    if ($slotIndex -lt 1 -or [int]$common[$slotIndex] -ne $arm.ExpertCacheSlots -or $details.memory_scope -ne $arm.MemoryScope) { throw 'Effective worker settings differ from this arm' }
                    $common[$slotIndex] = '<arm>'
                }
                $identity = @($details.worker_sha256, $details.model_revision, $details.reference, $details.cut, ($common -join '|'), ($details.prompt_ids -join ',')) -join ';'
                if ($signature -and $signature -ne $identity) { throw 'A/B engine, model, arguments or reference changed' }
                $signature = $identity
                $row.expert_file_mb_per_token = $details.decode_expert_file_bytes_per_token / 1e6
                $row.gpu_foreign = $details.expert_cache.head.gpu_foreign + $details.expert_cache.tail.gpu_foreign
                $row.ram_foreign = $details.expert_cache.head.ram_foreign + $details.expert_cache.tail.ram_foreign
                if ($mode -eq 'global' -and ($row.gpu_foreign -eq 0 -or $row.ram_foreign -eq 0)) { throw 'Global control did not reproduce cross-stage residency' }
                if ($CompareMemoryScopes) {
                    $row.ready_added_mib = $details.ready_gpu_used_mib - $details.before_load_gpu_used_mib
                    $row.gpu_owned = $details.expert_cache.head.gpu_owned + $details.expert_cache.tail.gpu_owned
                    [long]$allocatedBytes = 0
                    foreach ($role in 'head','tail') {
                        $mem = $details.stage_allocations.$role
                        $allocatedBytes += $mem.weight_arena_bytes + $mem.projection_allocated_bytes + $mem.session_bytes
                    }
                    $row.weight_and_session_mib = $allocatedBytes / 1MB
                }
            }
            $runs.Add([pscustomobject]$row)
            Save-Report
            Write-Host ('Round {0} {1}: {2:N2} tok/s; first token {3:N0} ms' -f ($round + 1), $mode, $sample.timing.decode_tokens_s, $sample.timing.ttft_ms)
        }
    }
    $stats = [ordered]@{}
    foreach ($mode in $modes) {
        $samples = @($runs | Where-Object mode -eq $mode)
        $rates = @($samples.decode_tps | Sort-Object)
        $first = @($samples.ttft_ms | Sort-Object)
        $stats[$mode] = [ordered]@{ samples = $rates.Count; median_tps = $rates[$middle]; min_tps = $rates[0]; max_tps = $rates[-1]; median_ttft_ms = $first[$middle]; median_ms_per_token = 1000 / $rates[$middle] }
        if ($ComparePrimaryKv) {
            $stats[$mode].median_free_vram_mib = @($samples | ForEach-Object free_vram_mib | Sort-Object)[$middle]
            $stats[$mode].median_expert_file_mb_per_request = @($samples | ForEach-Object expert_file_mb_per_request | Sort-Object)[$middle]
            $stats[$mode].median_expert_file_blobs_per_request = @($samples | ForEach-Object expert_file_blobs_per_request | Sort-Object)[$middle]
            $stats[$mode].gpu_expert_slots = $samples[0].gpu_expert_slots
        }
        if ($expertStudy) {
            $stats[$mode].median_file_mb_per_token = @($samples.expert_file_mb_per_token | Sort-Object)[1]
            $stats[$mode].max_foreign_gpu = ($samples.gpu_foreign | Measure-Object -Maximum).Maximum
            $stats[$mode].max_foreign_ram = ($samples.ram_foreign | Measure-Object -Maximum).Maximum
            if ($CompareMemoryScopes) {
                $stats[$mode].median_ready_added_mib = @($samples.ready_added_mib | Sort-Object)[1]
                $stats[$mode].median_weight_and_session_mib = @($samples.weight_and_session_mib | Sort-Object)[1]
                $stats[$mode].median_gpu_experts = @($samples.gpu_owned | Sort-Object)[1]
            }
        }
    }
    $report.summary = $stats
    if ($ComparePrimaryKv) {
        $report.output_ids_identical = $true
        $report.full_vs_window_decode_pct = 100 * ($stats['all-vram'].median_tps / $stats['window-20480'].median_tps - 1)
    } elseif ($CompareCacheScopes) {
        $report.decode_gain_pct = 100 * ($stats['stage'].median_tps / $stats['global'].median_tps - 1)
        $report.file_read_reduction_pct = 100 * (1 - $stats['stage'].median_file_mb_per_token / $stats['global'].median_file_mb_per_token)
    } elseif ($CompareMemoryScopes) {
        $report.ready_mib_saved_by_trim = $stats['full-128'].median_ready_added_mib - $stats['stage-128'].median_ready_added_mib
        $report.fixed_allocation_mib_saved = $stats['full-128'].median_weight_and_session_mib - $stats['stage-128'].median_weight_and_session_mib
        $report.ready_mib_saved_after_reinvestment = $stats['full-128'].median_ready_added_mib - $stats['stage-640'].median_ready_added_mib
        $report.gain_from_larger_cache_pct = 100 * ($stats['stage-640'].median_tps / $stats['stage-128'].median_tps - 1)
    } else {
        $report.loss_vs_reference_pct = 100 * (1 - $stats['relay'].median_tps / $stats['single-reference'].median_tps)
        $report.loss_vs_matched_pct = 100 * (1 - $stats['relay'].median_tps / $stats['single-matched'].median_tps)
    }
    $report.status = 'ok'
    $stats | ConvertTo-Json -Depth 3 | Write-Host
} catch { $report.status = 'error'; $report.error = $_.Exception.Message; throw }
finally { Save-Report; Write-Host "Speed report: $path" }