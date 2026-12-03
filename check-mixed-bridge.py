"""Run Strata-Tunnel's byte-check probe between a Windows head and a Linux tail, both reached over SSH.

  python check-mixed-bridge.py --head WIN_SSH_HOST --tail LINUX_SSH_HOST --tail-ip LINUX_LAN_IP

The Linux tail listens; the Windows head connects to --tail-ip. 200 measured rows plus 16 warmups must arrive intact.
"""
import argparse
import base64
import ipaddress
import re
import secrets
import subprocess

TAIL = HEAD = TAIL_BIN = HEAD_BIN = None   # set from the command line


def powershell(script):
    encoded = base64.b64encode(script.encode('utf-16le')).decode()
    return ['ssh', '-o', 'BatchMode=yes', HEAD, f'powershell -NoProfile -EncodedCommand {encoded}']


def verify(ip):
    ip = str(ipaddress.IPv4Address(ip))
    run_id = secrets.token_hex(16)
    with subprocess.Popen(
        ['ssh', '-o', 'BatchMode=yes', TAIL,
         f'timeout 60 {TAIL_BIN}/strata_bridge tcp-listen {run_id} 0 {ip}'],
        stdout=subprocess.PIPE, text=True,
    ) as bridge:
        match = re.fullmatch(r'BRIDGE_LISTENING (\d+)\s*', bridge.stdout.readline())
        if not match:
            raise RuntimeError('Linux bridge did not announce a listening port')
        port = int(match[1])
        with subprocess.Popen(
            ['ssh', '-o', 'BatchMode=yes', TAIL,
             f'timeout 60 {TAIL_BIN}/strata_bridge_probe tail {run_id}'],
            stdout=subprocess.PIPE, text=True,
        ) as tail:
            script = rf"""
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$bin="{HEAD_BIN}"
$out=Join-Path $env:TEMP 'strata-tunnel-{run_id}.out'
$err=Join-Path $env:TEMP 'strata-tunnel-{run_id}.err'
$p=Start-Process "$bin\strata_bridge.exe" -ArgumentList 'tcp-connect','{run_id}','{port}','{ip}' -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
try {{
  $deadline=(Get-Date).AddSeconds(15)
  while (!(Select-String -Quiet -SimpleMatch -Path $out 'BRIDGE_READY')) {{
    $p.Refresh()
    if ($p.HasExited -or (Get-Date) -ge $deadline) {{ throw 'Windows bridge did not become ready' }}
    Start-Sleep -Milliseconds 100
  }}
  & "$bin\strata_bridge_probe.exe" head '{run_id}' 200
  if ($LASTEXITCODE -ne 0) {{ throw 'Windows head probe failed' }}
  if (!$p.WaitForExit(10000)) {{ throw 'Windows bridge failed to exit' }}
  Get-Content $out
  if (!(Select-String -Quiet -SimpleMatch -Path $out 'BRIDGED 216 11062656')) {{ throw 'Windows bridge did not report all rows' }}
}} finally {{
  if (!$p.HasExited) {{ Stop-Process -Id $p.Id }}
  Get-Content $err
  Remove-Item -LiteralPath $out,$err
}}
"""
            result = subprocess.run(powershell(script), timeout=50)
            if result.returncode:
                raise RuntimeError(f'Windows probe failed with exit code {result.returncode}')
            tail_out, _ = tail.communicate(timeout=10)
            bridge_out, _ = bridge.communicate(timeout=10)
            print(tail_out, bridge_out, sep='', end='')
            if tail.returncode or bridge.returncode or 'PROBE_TAIL 216' not in tail_out or 'BRIDGED 216 11062656' not in bridge_out:
                raise RuntimeError('Linux tail probe failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--head', required=True, help='SSH host of the Windows head')
    parser.add_argument('--tail', required=True, help='SSH host of the Linux tail')
    parser.add_argument('--tail-ip', required=True, help='LAN IPv4 address of the Linux tail')
    parser.add_argument('--head-bin', default=r'$env:USERPROFILE\Strata-Tunnel\build-bridge', help='Windows bridge build directory')
    parser.add_argument('--tail-bin', default='~/Strata-Tunnel/build-linux', help='Linux bridge build directory')
    args = parser.parse_args()
    TAIL, HEAD, TAIL_BIN, HEAD_BIN = args.tail, args.head, args.tail_bin, args.head_bin
    verify(args.tail_ip)
