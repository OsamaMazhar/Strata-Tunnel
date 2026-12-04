# Run the tunnel's OpenAI-compatible API on the Windows head as a scheduled task, and manage it.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install-head-service.ps1 -Python C:\path\to\python.exe
#   powershell -ExecutionPolicy Bypass -File scripts\install-head-service.ps1 -Stop     # clean stop (also stops the tail)
#   powershell -ExecutionPolicy Bypass -File scripts\install-head-service.ps1 -Remove
#
# The task runs as the current user in the interactive session (LogonType Interactive, RunLevel Limited): the head
# pins several GiB of expert RAM, which did not work from an OpenSSH session. Such a task cannot start at boot, so it
# starts 1 minute after this user logs on, and restarts up to 5 times (every minute) if the tail is not reachable yet.
# On first install it creates .local\api-key.txt (a random key; clients send it as "Authorization: Bearer <key>")
# and, when run elevated, a firewall rule for the API port.
param(
    [string]$Python = 'python.exe',
    [string]$Config = '.local\tunnel.json',
    [int]$Port = 8080,
    [string]$TaskName = 'Strata-Tunnel API',
    [switch]$Stop,
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$local = Join-Path $repo '.local'

function Stop-Tunnel {
    $state = Get-Content (Join-Path $local 'tunnel-service.json') -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
    if ($state -and $state.state -in 'loading', 'ready') {
        New-Item -ItemType File -Force (Join-Path $local "tunnel-stop-$($state.run_id)") | Out-Null
        foreach ($i in 1..60) { Start-Sleep 2; if ((Get-ScheduledTask $TaskName -ErrorAction SilentlyContinue).State -ne 'Running') { break } }
    }
    if ((Get-ScheduledTask $TaskName -ErrorAction SilentlyContinue).State -eq 'Running') { Stop-ScheduledTask $TaskName }
}

if ($Stop) { Stop-Tunnel; "stopped"; return }
if ($Remove) { Stop-Tunnel; Unregister-ScheduledTask $TaskName -Confirm:$false; "removed $TaskName"; return }

$pythonPath = (Get-Command $Python).Source
if (!(Test-Path (Join-Path $repo $Config))) { throw "Missing $Config (copy examples\gyro-s-linux-tail.example.json and edit it)" }
$keyFile = Join-Path $local 'api-key.txt'
if (!(Test-Path $keyFile)) {
    $bytes = New-Object byte[] 24; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    [IO.File]::WriteAllText($keyFile, 'sk-tunnel-' + (($bytes | ForEach-Object { $_.ToString('x2') }) -join ''))
    "created $keyFile"
}
$log = Join-Path $local 'serve.log'
$command = "`"$pythonPath`" -u serve-qwen-dual.py --config `"$Config`" --host 0.0.0.0 --port $Port --api-key-file `"$keyFile`" > `"$log`" 2>&1"
$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/d /c `"$command`"" -WorkingDirectory $repo
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"; $trigger.Delay = 'PT1M'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskName $TaskName -Action $action -Principal $principal -Trigger $trigger -Settings $settings -Force | Out-Null
"registered task '$TaskName' (starts at logon; log: $log)"

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole('Administrators')
if ($admin) {
    if (!(Get-NetFirewallRule -DisplayName "Strata-Tunnel API $Port" -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName "Strata-Tunnel API $Port" -Direction Inbound -Protocol TCP -LocalPort $Port `
            -Profile Private -Action Allow | Out-Null
    }
    "firewall: inbound TCP $Port allowed on private networks"
} else {
    "firewall: run once elevated, or allow inbound TCP $Port yourself, so other PCs can reach the API"
}
Start-ScheduledTask $TaskName
"started; check: Get-Content $log -Tail 5"
