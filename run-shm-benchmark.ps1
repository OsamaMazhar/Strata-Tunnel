$ErrorActionPreference = 'Stop'
if ((Get-Location).ProviderPath -ne $PSScriptRoot) { throw "Run from $PSScriptRoot" }
$build = Join-Path $PSScriptRoot 'artifacts\shm-build'
$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
if (-not $cmake) { $cmake = Join-Path $env:ProgramFiles 'CMake\bin\cmake.exe' }
& $cmake -S $PSScriptRoot -B $build -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
& $cmake --build $build --config Release --target strata-shm-bench
if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }
$exe = Get-ChildItem $build -Recurse -File -Filter 'strata-shm-bench.exe' | Select-Object -First 1 -ExpandProperty FullName
$runId = [guid]::NewGuid().ToString('N')
$peers = @()
try {
    foreach ($role in 'local', 'tail') {
        $info = [System.Diagnostics.ProcessStartInfo]::new($exe, "$role $runId")
        $info.WorkingDirectory = $PSScriptRoot
        $info.UseShellExecute = $false
        $info.RedirectStandardError = $true
        $peers += [System.Diagnostics.Process]::Start($info)
    }
    $output = @(& $exe head $runId)
    if ($LASTEXITCODE -ne 0) { throw 'Round-trip verification failed' }
    foreach ($peer in $peers) {
        if (-not $peer.WaitForExit(16000)) { throw "Peer $($peer.StartInfo.Arguments) timed out" }
        if ($peer.ExitCode -ne 0) { throw "Peer $($peer.StartInfo.Arguments) exited $($peer.ExitCode): $($peer.StandardError.ReadToEnd())" }
    }
    $rows = @($output | ForEach-Object { $_ | ConvertFrom-Json })
    if ($rows.Count -ne 3) { throw 'Missing packet-size measurements' }
    $report = [ordered]@{ scope = 'Windows SHM only: head -> local bridge -> echo -> local bridge -> head'; cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name); utc = [DateTime]::UtcNow.ToString('o'); results = $rows }
    $report | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $PSScriptRoot 'artifacts\shm-baseline.json') -Encoding UTF8
    $rows | Format-Table -AutoSize
} finally {
    foreach ($peer in $peers) {
        if (-not $peer.HasExited) { $peer.Kill(); $peer.WaitForExit() }
        $peer.Dispose()
    }
}