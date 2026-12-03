"""Preflight checker and automatic placement / config generator for Strata Tunnel (CUDA >= 13)."""

from __future__ import annotations

import argparse
import csv
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import tunnel_config as tc


PROJECT = Path(__file__).resolve().parent
ENGINES = ('strata', 'strata-vision', 'strata-dsv41', 'llama-server')

# Built-in approximate quantization profiles for --simulate when no local model pack is provided.
SIMULATE_PROFILES = {
    'q4_k_xl': {
        'name': 'Qwen3.8-Flash-Next-UD-Q4_K_XL-v31',
        'layers': 48, 'experts_per_layer': 512, 'qsa_interval': 4, 'hc': 4, 'n_embd': 2560,
        'avg_expert_blob_bytes': 3_133_952, 'max_expert_blob_bytes': 3_993_600,
    },
    'iq4_xs': {
        'name': 'Qwen3.8-Flash-Next-UD-IQ4_XS-v31',
        'layers': 48, 'experts_per_layer': 512, 'qsa_interval': 4, 'hc': 4, 'n_embd': 2560,
        'avg_expert_blob_bytes': 2_457_000, 'max_expert_blob_bytes': 2_867_200,
    },
    'iq3_xxs': {
        'name': 'Qwen3.8-Flash-Next-UD-IQ3_XXS-v31',
        'layers': 48, 'experts_per_layer': 512, 'qsa_interval': 4, 'hc': 4, 'n_embd': 2560,
        'avg_expert_blob_bytes': 2_046_000, 'max_expert_blob_bytes': 2_785_280,
    },
}


class Report:
    def __init__(self):
        self.checks = []

    def add(self, status, area, message, detail=None, fix=None):
        entry = {'status': status, 'area': area, 'message': message}
        if detail:
            entry['detail'] = detail
        if fix:
            entry['fix'] = fix
        self.checks.append(entry)

    def ok(self, area, message, detail=None):
        self.add('PASS', area, message, detail=detail)

    def warn(self, area, message, detail=None, fix=None):
        self.add('WARN', area, message, detail=detail, fix=fix)

    def fail(self, area, message, detail=None, fix=None):
        self.add('FAIL', area, message, detail=detail, fix=fix)

    def skip(self, area, message, detail=None):
        self.add('SKIP', area, message, detail=detail)

    @property
    def failed(self):
        return any(item['status'] == 'FAIL' for item in self.checks)


def check_local_port_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def check_tcp_reachable(host, port, timeout=3.0):
    started = time.perf_counter()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True, round((time.perf_counter() - started) * 1000.0, 2), None
    except OSError as error:
        return False, None, str(error)


def running_local_engines():
    if os.name == 'nt':
        try:
            out = tc.checked(['tasklist.exe', '/FO', 'CSV', '/NH'], 10)
            names = {Path(row[0]).stem.lower() for row in csv.reader(out.splitlines()) if row}
            return sorted(name for name in ENGINES if name in names)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            return []
    found = []
    for name in ENGINES:
        res = subprocess.run(['pgrep', '-x', name], capture_output=True)
        if res.returncode == 0:
            found.append(name)
    return found


def local_physical_cores():
    if os.name == 'nt':
        try:
            out = tc.checked(
                ['powershell.exe', '-NoProfile', '-Command',
                 '(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum'],
                10,
            ).strip()
            val = int(out)
            if val > 0:
                return val
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
    else:
        try:
            pairs = set()
            phys = core = None
            for line in Path('/proc/cpuinfo').read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    if phys is not None and core is not None:
                        pairs.add((phys, core))
                    phys = core = None
                elif line.startswith('physical id'):
                    phys = line.partition(':')[2].strip()
                elif line.startswith('core id'):
                    core = line.partition(':')[2].strip()
            if phys is not None and core is not None:
                pairs.add((phys, core))
            if pairs:
                return len(pairs)
        except OSError:
            pass
    return max(2, (os.cpu_count() or 4) // 2)


def recommended_pool_workers(physical_cores):
    cores = int(physical_cores) if physical_cores and int(physical_cores) > 0 else 6
    return max(2, min(8, cores - 1))


def recommended_partial_pin_gib(ram_gib, *, min_gib=2.0, max_gib=16.0):
    val = max(min_gib, min(max_gib, float(ram_gib) * 0.35))
    return round(val * 2.0) / 2.0


def build_remote_windows_probe_script(tail_cfg, bridge_port):
    runtime_dir = tc.ps_literal(tail_cfg.get('runtime_dir') or '')
    model_root = tc.ps_literal(tail_cfg.get('model_root') or '')
    ple_table = tc.ps_literal(tail_cfg.get('ple_table') or '')
    remote_dir = tc.ps_literal(tail_cfg.get('remote_dir') or 'C:/Strata-Tunnel')
    lock_path = tc.ps_literal(tail_cfg.get('compute_lock_path') or 'D:/AI/compute/state/lock.json')
    engines = ','.join(tc.ps_literal(e) for e in ENGINES)
    return f"""
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$res = @{{ platform = 'windows'; host = $env:COMPUTERNAME }}
try {{
    $py = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($py) {{
        $res.python_path = $py.Source
        $pv = ((& $py.Source --version 2>&1) | Select-Object -First 1) -as [string]
        if ($pv -match '(\\d+\\.\\d+\\.\\d+)') {{ $res.python_version = $Matches[1] }}
    }}
}} catch {{}}
try {{
    $os = Get-CimInstance Win32_OperatingSystem
    $res.ram_total_bytes = [int64]$os.TotalVisibleMemorySize * 1024
    $res.ram_free_bytes = [int64]$os.FreePhysicalMemory * 1024
}} catch {{}}
try {{
    $res.cpu_cores = [int]((Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum)
}} catch {{}}
try {{
    $gpuCsv = nvidia-smi -i 0 --query-gpu=name,compute_cap,driver_version,memory.total,memory.free,memory.used --format=csv,noheader,nounits 2>$null
    $banner = (nvidia-smi 2>$null | Select-Object -First 6) -join "`n"
    $res.gpu_csv = ($gpuCsv | Select-Object -First 1)
    $res.gpu_banner = $banner
}} catch {{}}
$procs = @(Get-Process -Name {engines} -ErrorAction SilentlyContinue | Select-Object -ExpandProperty ProcessName -Unique)
$res.running_engines = $procs
$res.compute_lock_present = (Test-Path -LiteralPath {lock_path})
$listen = @(Get-NetTCPConnection -LocalPort {int(bridge_port)} -State Listen -ErrorAction SilentlyContinue)
$res.bridge_port_in_use = ($listen.Count -gt 0)
function Inspect-CudaDir([string]$d) {{
    if (-not $d -or -not (Test-Path -LiteralPath $d -PathType Container)) {{ return $null }}
    $files = @(Get-ChildItem -LiteralPath $d -Filter 'cublas*64_*.dll' -File -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)
    return @{{ path = $d; files = $files }}
}}
$res.configured_runtime = Inspect-CudaDir {runtime_dir}
$cand = @()
if ($env:CUDA_PATH) {{ $cand += (Join-Path $env:CUDA_PATH 'bin\\x64'); $cand += (Join-Path $env:CUDA_PATH 'bin') }}
$cudaBase = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\\CUDA'
if (Test-Path -LiteralPath $cudaBase) {{
    Get-ChildItem -LiteralPath $cudaBase -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object {{
        $cand += (Join-Path $_.FullName 'bin\\x64')
        $cand += (Join-Path $_.FullName 'bin')
    }}
}}
$cand += 'C:\\CUDA\\bin\\x64'; $cand += 'C:\\CUDA\\bin'
$foundRt = @()
foreach ($c in ($cand | Select-Object -Unique)) {{
    $info = Inspect-CudaDir $c
    if ($info -and $info.files.Count -gt 0) {{ $foundRt += $info }}
}}
$res.discovered_runtimes = $foundRt
$rdir = {remote_dir}
try {{
    New-Item -ItemType Directory -Path $rdir -Force | Out-Null
    $probe = Join-Path $rdir ('.doctor-write-test-' + [guid]::NewGuid().ToString('N'))
    [IO.File]::WriteAllText($probe, 'ok')
    Remove-Item -LiteralPath $probe -Force
    $res.remote_dir_writable = $true
}} catch {{
    $res.remote_dir_writable = $false
    $res.remote_dir_error = $_.Exception.Message
}}
$mroot = {model_root}
if ($mroot) {{
    $res.model_root_exists = (Test-Path -LiteralPath $mroot)
    $res.pack_exists = (Test-Path -LiteralPath (Join-Path $mroot 'pack\\native_experts.txt'))
    $res.receipt_exists = (Test-Path -LiteralPath (Join-Path $mroot 'pack-receipt.json'))
    $res.basalt_exists = (@(Get-ChildItem -LiteralPath $mroot -Filter '*.basalt' -File -ErrorAction SilentlyContinue).Count -gt 0)
}}
$ptab = {ple_table}
if ($ptab) {{
    $res.ple_exists = (Test-Path -LiteralPath $ptab -PathType Leaf)
    if ($res.ple_exists) {{
        $item = Get-Item -LiteralPath $ptab
        $res.ple_bytes = [int64]$item.Length
        $res.ple_mtime_ticks = [int64]$item.LastWriteTimeUtc.Ticks
        $vpath = $ptab + '.verified.json'
        $res.ple_receipt_exists = (Test-Path -LiteralPath $vpath -PathType Leaf)
        if ($res.ple_receipt_exists) {{
            try {{ $res.ple_receipt = Get-Content -LiteralPath $vpath -Raw | ConvertFrom-Json }} catch {{}}
        }}
    }}
}}
$res | ConvertTo-Json -Depth 6 -Compress
"""


def build_remote_linux_probe_script(tail_cfg, bridge_port):
    runtime_dir = tc.sh_literal(tail_cfg.get('runtime_dir') or '')
    model_root = tc.sh_literal(tail_cfg.get('model_root') or '')
    ple_table = tc.sh_literal(tail_cfg.get('ple_table') or '')
    remote_dir = tc.sh_literal(tail_cfg.get('remote_dir') or '/tmp/strata-tunnel')
    return f"""
python3 - <<'PY'
import glob, json, os, pathlib, re, shutil, socket, subprocess, uuid

res = {{'platform': 'linux', 'host': socket.gethostname()}}
py = shutil.which('python3') or shutil.which('python')
if py:
    res['python_path'] = py
    res['python_version'] = f'{{os.sys.version_info.major}}.{{os.sys.version_info.minor}}.{{os.sys.version_info.micro}}'
try:
    info = {{}}
    for line in pathlib.Path('/proc/meminfo').read_text().splitlines():
        k, _, rest = line.partition(':')
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            info[k] = int(parts[0]) * 1024
    res['ram_total_bytes'] = info.get('MemTotal')
    res['ram_free_bytes'] = info.get('MemAvailable', info.get('MemFree'))
except OSError:
    pass
try:
    pairs = set()
    phys = core = None
    for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
        if not line.strip():
            if phys is not None and core is not None:
                pairs.add((phys, core))
            phys = core = None
        elif line.startswith('physical id'):
            phys = line.partition(':')[2].strip()
        elif line.startswith('core id'):
            core = line.partition(':')[2].strip()
    if phys is not None and core is not None:
        pairs.add((phys, core))
    res['cpu_cores'] = len(pairs) if pairs else max(2, (os.cpu_count() or 4) // 2)
except OSError:
    pass
try:
    res['gpu_csv'] = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=name,compute_cap,driver_version,memory.total,memory.free,memory.used',
         '--format=csv,noheader,nounits'], text=True, timeout=5
    ).splitlines()[0].strip()
    res['gpu_banner'] = '\\n'.join(subprocess.check_output(['nvidia-smi'], text=True, timeout=5).splitlines()[:6])
except Exception:
    pass
running = []
for name in {list(ENGINES)!r}:
    if subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        running.append(name)
res['running_engines'] = running
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    try:
        s.bind(('0.0.0.0', {int(bridge_port)}))
        res['bridge_port_in_use'] = False
    except OSError:
        res['bridge_port_in_use'] = True

def inspect_cuda(d):
    if not d or not os.path.isdir(d):
        return None
    files = sorted(f for f in os.listdir(d) if re.match(r'^libcublas(?:lt)?\\.so\\.\\d+', f, re.I))
    return {{'path': d, 'files': files}}

rt_cfg = {runtime_dir}
res['configured_runtime'] = inspect_cuda(rt_cfg)
cands = ['/usr/local/cuda/lib64', '/usr/lib/x86_64-linux-gnu'] + sorted(glob.glob('/usr/local/cuda-*/lib64'), reverse=True)
if os.environ.get('CUDA_PATH'):
    cands.insert(0, os.path.join(os.environ['CUDA_PATH'], 'lib64'))
found = []
seen = set()
for c in cands:
    if c in seen:
        continue
    seen.add(c)
    info = inspect_cuda(c)
    if info and info['files']:
        found.append(info)
res['discovered_runtimes'] = found
rdir = pathlib.Path(os.path.expanduser({remote_dir}))
try:
    rdir.mkdir(parents=True, exist_ok=True)
    probe = rdir / ('.doctor-write-test-' + uuid.uuid4().hex)
    probe.write_text('ok')
    probe.unlink()
    res['remote_dir_writable'] = True
except OSError as err:
    res['remote_dir_writable'] = False
    res['remote_dir_error'] = str(err)
mroot = {model_root}
if mroot:
    mp = pathlib.Path(mroot)
    res['model_root_exists'] = mp.exists()
    res['pack_exists'] = (mp / 'pack/native_experts.txt').is_file()
    res['receipt_exists'] = (mp / 'pack-receipt.json').is_file()
    res['basalt_exists'] = bool(list(mp.glob('*.basalt'))) if mp.is_dir() else (mp.is_file() and mp.suffix == '.basalt')
ptab = {ple_table}
if ptab:
    pp = pathlib.Path(ptab)
    res['ple_exists'] = pp.is_file()
    if pp.is_file():
        res['ple_bytes'] = pp.stat().st_size
        vp = pathlib.Path(str(pp) + '.verified.json')
        res['ple_receipt_exists'] = vp.is_file()
        if vp.is_file():
            try:
                res['ple_receipt'] = json.loads(vp.read_text(encoding='utf-8-sig'))
            except Exception:
                pass
print(json.dumps(res))
PY
"""


def parse_remote_cuda_files(info, *, host_platform='windows', min_major=tc.MIN_CUDA_MAJOR):
    if not info:
        return {'ok': False, 'path': None, 'detected_major': None, 'found': [], 'reason': 'Directory does not exist'}
    files = info.get('files') or []
    if host_platform == 'windows':
        cb_re = re.compile(r'^cublas64_(\d+)\.dll$', re.I)
        lt_re = re.compile(r'^cublaslt64_(\d+)\.dll$', re.I)
    else:
        cb_re = re.compile(r'^libcublas\.so\.(\d+)(?:\..*)?$', re.I)
        lt_re = re.compile(r'^libcublaslt\.so\.(\d+)(?:\..*)?$', re.I)
    cb, lt = {}, {}
    for name in files:
        if m := cb_re.match(name):
            cb[int(m.group(1))] = name
        if m := lt_re.match(name):
            lt[int(m.group(1))] = name
    paired = sorted(set(cb) & set(lt), reverse=True)
    qual = [v for v in paired if v >= min_major]
    if qual:
        v = qual[0]
        return {'ok': True, 'path': info['path'], 'detected_major': v, 'found': [cb[v], lt[v]],
                'reason': f'Found CUDA {v} cuBLAS runtime ({cb[v]}, {lt[v]})'}
    if paired:
        v = paired[0]
        return {'ok': False, 'path': info['path'], 'detected_major': v, 'found': [cb[v], lt[v]],
                'reason': f'Found CUDA {v} runtime, but Strata Tunnel requires CUDA >= {min_major}'}
    return {'ok': False, 'path': info['path'], 'detected_major': None, 'found': files,
            'reason': f'Missing CUDA >= {min_major} cuBLAS libraries in {info["path"]}'}


def parse_gpu_csv_and_banner(csv_line, banner):
    if not csv_line:
        return None
    parts = [item.strip() for item in csv_line.split(',')]
    if len(parts) < 6:
        return None
    cuda_ver = tc.parse_cuda_version_from_nvidia_smi(banner or '')
    return {
        'name': parts[0],
        'compute_cap': parts[1],
        'sm': tc.compute_cap_to_sm(parts[1]),
        'driver_version': parts[2],
        'cuda_version': f'{cuda_ver[0]}.{cuda_ver[1]}' if cuda_ver else None,
        'cuda_major': cuda_ver[0] if cuda_ver else None,
        'vram_total_mib': int(float(parts[3])),
        'vram_free_mib': int(float(parts[4])),
        'vram_used_mib': int(float(parts[5])),
    }


def probe_bridge_tcp_roundtrip(connection, bridge_ip, bridge_port, *, host_platform='windows', timeout=8):
    """Launch a 6-second single-connection echo listener on tail and connect from head to verify firewall + RTT."""
    import base64
    token = f'ST-DOCTOR-{os.getpid()}-{int(time.time())}'.encode('ascii')
    py_code = (
        "import socket\n"
        f"ip, port, tok = {bridge_ip!r}, {int(bridge_port)}, {token!r}\n"
        "with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:\n"
        "    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "    srv.settimeout(6.0)\n"
        "    srv.bind((ip, port))\n"
        "    srv.listen(1)\n"
        "    print('PROBE_LISTENING', flush=True)\n"
        "    conn, _addr = srv.accept()\n"
        "    with conn:\n"
        "        conn.settimeout(3.0)\n"
        "        data = conn.recv(len(tok))\n"
        "        if data == tok:\n"
        "            conn.sendall(b'OK:' + data)\n"
    )
    b64 = base64.b64encode(py_code.encode('utf-8')).decode('ascii')
    one_liner = f"import base64;exec(base64.b64decode('{b64}'))"
    ssh_exe, _, ssh_flags, _, target = tc.ssh_connection(connection)
    if host_platform == 'windows':
        ps = (
            "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
            f"$py=(Get-Command python.exe).Source; & $py -c {tc.ps_literal(one_liner)}"
        )
        cmd = [str(ssh_exe), '-n', '-T', *ssh_flags, target, *tc.remote_ps_command(ps)]
    else:
        cmd = [str(ssh_exe), '-n', '-T', *ssh_flags, target, *tc.remote_sh_command(f'python3 -c {tc.sh_literal(one_liner)}')]

    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    ) as proc:
        try:
            deadline = time.monotonic() + timeout
            ready = False
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if line.strip() == 'PROBE_LISTENING':
                    ready = True
                    break
                if proc.poll() is not None:
                    break
            if not ready:
                stderr = proc.stderr.read().strip() if proc.stderr else ''
                return False, None, stderr or 'Tail probe listener failed to bind'
            started = time.perf_counter()
            with socket.create_connection((bridge_ip, int(bridge_port)), timeout=3.0) as sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(3.0)
                sock.sendall(token)
                reply = sock.recv(len(token) + 3)
                rtt_ms = round((time.perf_counter() - started) * 1000.0, 2)
            if reply == b'OK:' + token:
                return True, rtt_ms, None
            return False, None, f'Unexpected probe echo: {reply!r}'
        except OSError as error:
            return False, None, str(error)
        finally:
            try:
                proc.wait(timeout=3)
            except subprocess.SubprocessError:
                proc.kill()
                proc.wait(timeout=3)


def check_sftp(connection):
    ssh_exe, sftp_exe, _, sftp_flags, target = tc.ssh_connection(connection)
    _ = ssh_exe
    res = subprocess.run(
        [str(sftp_exe), *sftp_flags, '-b', '-', target],
        input='pwd\n', text=True, encoding='utf-8', errors='replace',
        capture_output=True, timeout=15,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if res.returncode != 0:
        return False, (res.stderr.strip() or res.stdout.strip())[-400:]
    return True, res.stdout.strip().splitlines()[-1] if res.stdout.strip() else 'ok'


def engine_path_hint(sm, role):
    if not sm:
        return 'artifacts/shm-engine/strata.exe' if role == 'head' else 'artifacts/shm-engine-sm86/strata.exe'
    if role == 'head' and sm == 'sm120':
        return 'artifacts/shm-engine/strata.exe'
    return f'artifacts/shm-engine-{sm}/strata.exe'


def build_template_config(
    *,
    base_config,
    connection_path,
    bridge_port,
    bridge_ip,
    model_info,
    head_gpu,
    tail_gpu,
    head_runtime_dir,
    tail_runtime_dir,
    head_model_root,
    tail_model_root,
    head_ple_table,
    tail_ple_table,
    profile_path,
    tail_platform,
    tail_remote_dir,
    recommendation,
    context,
    kv_format,
    kv_resident,
    prefill_batch,
    drafting,
    vram_reserve_mib,
    ram_headroom_gib,
    head_cores=None,
    tail_cores=None,
):
    best = recommendation['best']
    head_sm = head_gpu.get('sm') if head_gpu else None
    tail_sm = tail_gpu.get('sm') if tail_gpu else None
    head_cfg = dict((base_config or {}).get('head') or {})
    tail_cfg = dict((base_config or {}).get('tail') or {})

    head_engine = head_cfg.get('engine') or engine_path_hint(head_sm, 'head')
    head_bridge = head_cfg.get('bridge') or ('artifacts/shm-tools/strata_bridge.exe' if tc.current_platform() == 'windows' else 'artifacts/shm-tools/strata_bridge')
    tail_engine = (base_config or {}).get('tail_engine_file') or engine_path_hint(tail_sm, 'tail')

    base = base_config or {}
    head_pool = int(base.get('head_pool_workers', base.get('pool_workers', recommended_pool_workers(head_cores))))
    tail_pool = int(base.get('tail_pool_workers', base.get('pool_workers', recommended_pool_workers(tail_cores))))
    head_pin = float(base.get('head_partial_pin_gib', recommended_partial_pin_gib(best['head']['recommended_ram_gib'], min_gib=4.0, max_gib=16.0)))
    tail_pin = float(base.get('tail_partial_pin_gib', recommended_partial_pin_gib(best['tail']['recommended_ram_gib'], min_gib=2.0, max_gib=16.0)))

    out = {
        'schema_version': 2,
        'backend': model_info['format'],
        'connection': str(connection_path or base.get('connection') or '.local/connection.json').replace('\\', '/'),
        'bridge_port': int(bridge_port),
        'cut': int(best['cut']),
        'context': int(context),
        'kv_format': kv_format,
        'kv_resident': int(kv_resident),
        'vram_reserve_mib': int(vram_reserve_mib),
        'ram_headroom_gib': int(ram_headroom_gib),
        'prefill_batch': int(prefill_batch),
        'drafting': drafting,
        'spec_width': int(base.get('spec_width', 4 if drafting == 'dflash2' else 1)),
        'spec_split': bool(base.get('spec_split', False)),
        'draft_conf': float(base.get('draft_conf', 0.7)),
        'draft_taps': str(base.get('draft_taps', tc.DEFAULT_DRAFT_TAPS)),
        'head_experts': int(best['head']['gpu_experts']),
        'tail_experts': int(best['tail']['gpu_experts']),
        'head_ram_gib': int(best['head']['recommended_ram_gib']),
        'tail_ram_gib': int(best['tail']['recommended_ram_gib']),
        'adapt_every': int(base.get('adapt_every', 4)),
        'adapt_swaps': int(base.get('adapt_swaps', 16)),
        'head_pcie_frac': float(base.get('head_pcie_frac', 0.25)),
        'tail_pcie_frac': float(base.get('tail_pcie_frac', 0.20)),
        'head_partial_pin_gib': head_pin,
        'tail_partial_pin_gib': tail_pin,
        'l2_prefetch': bool(base.get('l2_prefetch', True)),
        'tail_engine_file': str(tail_engine).replace('\\', '/'),
        'model': {
            'id': model_info['id'],
            'format': model_info['format'],
            'layers': int(model_info['layers']),
            'experts_per_layer': int(model_info['experts_per_layer']),
            'qsa_interval': int(model_info['qsa_interval']),
            'hc': int(model_info['hc']),
            'n_embd': int(model_info['n_embd']),
            'ple': {
                'enabled': bool(head_ple_table or tail_ple_table),
                'verify': model_info['ple']['verify'],
                'io': model_info['ple']['io'],
            },
        },
        'head': {
            'name': (head_gpu or {}).get('name') or head_cfg.get('name') or 'Head',
            'platform': tc.current_platform(),
            'model_root': str(head_model_root or head_cfg.get('model_root') or 'D:/Models/Qwen-Flash-Next-UD-Q4_K_XL-v31').replace('\\', '/'),
            'engine': str(head_engine).replace('\\', '/'),
            'bridge': str(head_bridge).replace('\\', '/'),
            'runtime_dir': str(head_runtime_dir or head_cfg.get('runtime_dir') or 'C:/CUDA/bin/x64').replace('\\', '/'),
            'profile': str(profile_path or head_cfg.get('profile') or 'upstream/terminal/data/expert-profile.bin').replace('\\', '/'),
        },
        'tail': {
            'name': (tail_gpu or {}).get('name') or tail_cfg.get('name') or 'Tail',
            'platform': tail_platform,
            'remote_dir': str(tail_remote_dir).replace('\\', '/'),
            'model_root': str(tail_model_root or tail_cfg.get('model_root') or 'C:/Models/Qwen-Flash-Next-UD-Q4_K_XL-v31').replace('\\', '/'),
            'runtime_dir': str(tail_runtime_dir or tail_cfg.get('runtime_dir') or 'C:/CUDA/bin/x64').replace('\\', '/'),
        },
    }
    if head_pool == tail_pool:
        out['pool_workers'] = head_pool
    else:
        out['head_pool_workers'] = head_pool
        out['tail_pool_workers'] = tail_pool
    if bridge_ip:
        out['bridge_ip'] = bridge_ip
    if model_info.get('revision'):
        out['model']['revision'] = model_info['revision']
    if model_info['ple'].get('bytes') and model_info['ple'].get('sha256'):
        out['model']['ple']['bytes'] = model_info['ple']['bytes']
        out['model']['ple']['sha256'] = model_info['ple']['sha256']
    if head_ple_table:
        out['head']['ple_table'] = str(head_ple_table).replace('\\', '/')
    if tail_ple_table:
        out['tail']['ple_table'] = str(tail_ple_table).replace('\\', '/')
    if (base_config or {}).get('draft_model'):
        out['draft_model'] = str(base_config['draft_model']).replace('\\', '/')
    if (base_config or {}).get('draft_vocab'):
        out['draft_vocab'] = str(base_config['draft_vocab']).replace('\\', '/')
    if (base_config or {}).get('vision'):
        out['vision'] = base_config['vision']
    return out


def format_gib(num_bytes):
    return f'{num_bytes / tc.GIB:.1f} GiB' if num_bytes is not None else 'n/a'


def print_human_report(report, summary):
    print('=== Strata Tunnel Doctor (CUDA >= 13) ===')
    for item in report.checks:
        tag = f"[{item['status']:4s}]"
        print(f"{tag} {item['area']:<18s} {item['message']}")
        if item.get('detail'):
            print(f"       -> {item['detail']}")
        if item.get('fix'):
            print(f"       fix: {item['fix']}")

    rec = summary.get('recommendation')
    if rec:
        best = rec['best']
        h, t = best['head'], best['tail']
        model = summary['model']
        print('\n=== Recommended Placement ===')
        status_text = 'FULL RESIDENCY (0 B expert SSD reads)' if rec['feasible'] else 'INSUFFICIENT MEMORY FOR FULL RESIDENCY (closest candidate shown)'
        print(f"Model: {model['name']} ({model['format']}, {model['layers']} layers x {model['experts_per_layer']} experts, {model['total_expert_bytes'] / tc.GIB:.2f} GiB experts)")
        print(f"Mode : context={summary['context']}, kv={summary['kv_format']} (gpu_window={summary['kv_resident']}), prefill_batch={summary['prefill_batch']}, drafting={summary['drafting']}")
        print(f"State: {status_text}")
        if rec.get('feasible_cut_range'):
            lo_c, hi_c = rec['feasible_cut_range']
            print(f"Cut  : {best['cut']}  (feasible range: {lo_c}..{hi_c} -> Head layers 0..{best['cut'] - 1}, Tail layers {best['cut']}..{model['layers'] - 1})")
        else:
            print(f"Cut  : {best['cut']}  (Head layers 0..{best['cut'] - 1}, Tail layers {best['cut']}..{model['layers'] - 1})")
        print(f"Head : head_experts={h['gpu_experts']} ({h['gpu_experts_gib']:.2f} GiB VRAM, ~{h['projected_ready_free_vram_mib']:.0f} MiB VRAM free at ready) | "
              f"head_ram_gib={h['recommended_ram_gib']} (needs {h['ram_experts_gib']:.2f} GiB, margin {h['ram_margin_gib']:+.2f} GiB)")
        print(f"Tail : tail_experts={t['gpu_experts']} ({t['gpu_experts_gib']:.2f} GiB VRAM, ~{t['projected_ready_free_vram_mib']:.0f} MiB VRAM free at ready) | "
              f"tail_ram_gib={t['recommended_ram_gib']} (needs {t['ram_experts_gib']:.2f} GiB, margin {t['ram_margin_gib']:+.2f} GiB)")
        print(f"GPU expert coverage: {best['total_gpu_experts']} / {h['owned_experts'] + t['owned_experts']} ({best['gpu_expert_pct']}%)")
        tpl = summary.get('config_template')
        if tpl:
            hp = tpl.get('head_pool_workers', tpl.get('pool_workers'))
            tp = tpl.get('tail_pool_workers', tpl.get('pool_workers'))
            print(f"Dynamic tuning: pool_workers={hp}/{tp}, adapt={tpl.get('adapt_every')}x{tpl.get('adapt_swaps')}, "
                  f"pcie_frac={tpl.get('head_pcie_frac')}/{tpl.get('tail_pcie_frac')}, "
                  f"partial_pin_gib={tpl.get('head_partial_pin_gib')}/{tpl.get('tail_partial_pin_gib')}, "
                  f"spec_width={tpl.get('spec_width')}, l2_prefetch={tpl.get('l2_prefetch')}")

    matrix = summary.get('mode_matrix') or []
    if matrix:
        print('\n=== Mode Comparison ===')
        print(f"{'Mode':<16s} {'Fits':<5s} {'Cut':>4s} {'Head GPU/RAM':>16s} {'Tail GPU/RAM':>16s} {'GPU %':>6s} {'Min RAM Margin':>15s}")
        for row in matrix:
            b = row['best']
            fits = 'YES' if row['feasible'] else 'NO'
            h_str = f"{b['head']['gpu_experts']}/{b['head']['recommended_ram_gib']}G"
            t_str = f"{b['tail']['gpu_experts']}/{b['tail']['recommended_ram_gib']}G"
            print(f"{row['label']:<16s} {fits:<5s} {b['cut']:>4d} {h_str:>16s} {t_str:>16s} {b['gpu_expert_pct']:>5.1f}% {b['min_ram_margin_gib']:>+13.2f} G")

    hints = summary.get('build_hints') or []
    if hints:
        print('\n=== Engine Build Hints ===')
        for hint in hints:
            print(f'  {hint}')

    if summary.get('written_config'):
        print(f"\nWrote config template: {summary['written_config']}")
        print(f"Next: run-tunnel.cmd --config {summary['written_config']}")
    elif summary.get('config_template') and summary.get('show_template'):
        print('\n=== Suggested tunnel.json Template ===')
        print(json.dumps(summary['config_template'], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='existing tunnel.json to inspect')
    parser.add_argument('--connection', type=Path, help='SSH connection.json for the tail host')
    parser.add_argument('--head-model-root', type=Path, help='model pack or Basalt directory on head')
    parser.add_argument('--tail-model-root', type=str, help='model pack or Basalt path on tail')
    parser.add_argument('--head-runtime-dir', type=Path, help='CUDA >= 13 cuBLAS DLL/SO directory on head')
    parser.add_argument('--tail-runtime-dir', type=str, help='CUDA >= 13 cuBLAS DLL/SO directory on tail')
    parser.add_argument('--head-ple-table', type=Path, help='optional standalone PLE GGUF on head')
    parser.add_argument('--tail-ple-table', type=str, help='optional standalone PLE GGUF on tail')
    parser.add_argument('--profile', type=Path, help='STRP v1 expert-profile.bin for exact ranked sizing')
    parser.add_argument('--bridge-port', type=int, help='layer bridge TCP port on tail (default 55009)')
    parser.add_argument('--bridge-ip', type=str, help='dedicated tail IPv4 for layer bridge (default connection.host)')
    parser.add_argument('--api-port', type=int, default=8080, help='local HTTP API port on head (default 8080)')
    parser.add_argument('--tail-platform', choices=('windows', 'linux'), help='tail OS platform (default windows)')
    parser.add_argument('--cut', type=int, help='evaluate a specific layer cut instead of auto-searching')
    parser.add_argument('--context', type=int, help=f'context length in tokens (default {tc.DEFAULT_CONTEXT})')
    parser.add_argument('--kv-format', default=None, help=f'KV format (default {tc.DEFAULT_KV_FORMAT})')
    parser.add_argument('--kv-resident', type=int, help=f'GPU KV window cells (default {tc.DEFAULT_KV_RESIDENT})')
    parser.add_argument('--prefill-batch', type=int, help='target prefill batch size (0 or 2-2048, default 2048)')
    parser.add_argument('--drafting', choices=('off', 'dflash2'), help='target text drafting mode')
    parser.add_argument('--vision', action='store_true', help='account for head CPU vision encoder RAM overhead')
    parser.add_argument('--vram-reserve-mib', type=int, default=tc.DEFAULT_VRAM_RESERVE_MIB)
    parser.add_argument('--ram-headroom-gib', type=int, default=tc.DEFAULT_RAM_HEADROOM_GIB)
    parser.add_argument('--no-port-probe', action='store_true', help='skip live TCP round-trip probe on bridge_port')
    parser.add_argument('--simulate', action='store_true', help='plan cut/experts offline using supplied hardware specs')
    parser.add_argument('--quant', choices=tuple(SIMULATE_PROFILES), default='q4_k_xl',
                        help='model quantization preset when --simulate has no local model pack')
    parser.add_argument('--head-vram-gib', type=float, help='free VRAM on head in GiB (for --simulate or override)')
    parser.add_argument('--head-ram-gib', type=float, help='free RAM on head in GiB (for --simulate or override)')
    parser.add_argument('--tail-vram-gib', type=float, help='free VRAM on tail in GiB (for --simulate or override)')
    parser.add_argument('--tail-ram-gib', type=float, help='free RAM on tail in GiB (for --simulate or override)')
    parser.add_argument('--write-config', type=Path, help='write the generated tunnel.json template to PATH')
    parser.add_argument('--force', action='store_true', help='allow --write-config to overwrite an existing file')
    parser.add_argument('--show-template', action='store_true', help='print the generated JSON config template to stdout')
    parser.add_argument('--json', action='store_true', help='emit machine-readable JSON output')
    args = parser.parse_args()

    report = Report()
    base_config = None
    base_dir = PROJECT
    if args.config:
        cfg_path = args.config.resolve()
        if not cfg_path.is_file():
            parser.error(f'Config file not found: {cfg_path}')
        base_config = tc.read_json(cfg_path)
        base_dir = cfg_path.parent

    head_cfg = dict((base_config or {}).get('head') or {})
    tail_cfg = dict((base_config or {}).get('tail') or {})

    context = args.context if args.context is not None else int((base_config or {}).get('context', tc.DEFAULT_CONTEXT))
    kv_format = args.kv_format or (base_config or {}).get('kv_format', tc.DEFAULT_KV_FORMAT)
    kv_resident = args.kv_resident if args.kv_resident is not None else int((base_config or {}).get('kv_resident', min(tc.DEFAULT_KV_RESIDENT, context)))
    prefill_batch = args.prefill_batch if args.prefill_batch is not None else int((base_config or {}).get('prefill_batch', 2048))
    drafting = args.drafting or (base_config or {}).get('drafting', 'off')
    vision_on = args.vision or bool((base_config or {}).get('vision'))
    bridge_port = args.bridge_port if args.bridge_port is not None else int((base_config or {}).get('bridge_port', 55009))
    bridge_ip = args.bridge_ip or (base_config or {}).get('bridge_ip')
    tail_platform = args.tail_platform or tc.normalize_platform(tail_cfg.get('platform'), default='windows')
    tail_remote_dir = tail_cfg.get('remote_dir') or ('C:/Strata-Tunnel' if tail_platform == 'windows' else '/tmp/strata-tunnel')

    head_model_root = args.head_model_root or (tc.resolve_path(head_cfg['model_root'], base_dir) if head_cfg.get('model_root') else None)
    tail_model_root = args.tail_model_root or tail_cfg.get('model_root')
    head_ple_table = args.head_ple_table or (tc.resolve_path(head_cfg['ple_table'], base_dir) if head_cfg.get('ple_table') else None)
    tail_ple_table = args.tail_ple_table or tail_cfg.get('ple_table')
    head_runtime_dir = args.head_runtime_dir or (tc.resolve_path(head_cfg['runtime_dir'], base_dir) if head_cfg.get('runtime_dir') else None)
    tail_runtime_dir = args.tail_runtime_dir or tail_cfg.get('runtime_dir')
    profile_path = args.profile or (tc.resolve_path(head_cfg['profile'], base_dir) if head_cfg.get('profile') else None)
    if profile_path is None:
        default_prof = PROJECT / 'upstream/terminal/data/expert-profile.bin'
        if default_prof.is_file():
            profile_path = default_prof

    conn_path = args.connection
    if conn_path is None and base_config and base_config.get('connection'):
        conn_path = tc.resolve_path(base_config['connection'], base_dir)
    if conn_path is None and (PROJECT / '.local/connection.json').is_file():
        conn_path = PROJECT / '.local/connection.json'

    head_gpu = None
    tail_gpu = None
    head_hw = None
    tail_hw = None
    head_cores = None if args.simulate else local_physical_cores()
    tail_cores = None
    detected_head_runtime = head_runtime_dir
    detected_tail_runtime = tail_runtime_dir

    # 1. Inspect model metadata
    model_cfg = dict((base_config or {}).get('model') or {})
    if head_model_root and Path(head_model_root).exists():
        model_info = tc.inspect_model(head_model_root, model_cfg=model_cfg, ple_table=head_ple_table)
        if model_info['has_pack']:
            report.ok('head:model', f"{model_info['name']} ({model_info['format']}, {model_info['layers']}L x {model_info['experts_per_layer']}E, {model_info['total_expert_bytes'] / tc.GIB:.2f} GiB experts)")
        else:
            report.warn('head:model', f'Model directory exists but pack/basalt payload was not found: {head_model_root}',
                        fix='Run prepare-tunnel-assets.py to verify shards and build the native pack')
    elif args.simulate:
        preset = SIMULATE_PROFILES[args.quant]
        model_info = tc.inspect_model(None, model_cfg=preset)
        model_info['name'] = preset['name']
        report.ok('model:simulate', f"Using built-in profile '{args.quant}' ({model_info['layers']}L x {model_info['experts_per_layer']}E, ~{model_info['total_expert_bytes'] / tc.GIB:.2f} GiB experts)")
    else:
        preset = SIMULATE_PROFILES[args.quant]
        model_info = tc.inspect_model(None, model_cfg=preset)
        model_info['name'] = preset['name']
        report.warn('head:model', 'No --head-model-root / config model_root found; falling back to Q4_K_XL size profile for placement estimation',
                    fix='Pass --head-model-root PATH or --config PATH for exact per-layer blob sizing')

    profile_pairs = None
    if profile_path and Path(profile_path).is_file():
        try:
            prof_data = tc.read_expert_profile(profile_path, layers=model_info['layers'], experts_per_layer=model_info['experts_per_layer'])
            profile_pairs = prof_data['pairs']
            report.ok('head:profile', f"Loaded STRP v1 profile ({prof_data['count']} ranked pairs, sha256 {prof_data['sha256'][:12]}...)")
        except ValueError as err:
            report.fail('head:profile', str(err))
    elif not args.simulate:
        report.warn('head:profile', 'Expert profile not found; placement will approximate layer-uniform expert order',
                    fix='Point head.profile to upstream/terminal/data/expert-profile.bin')

    if args.simulate:
        if None in (args.head_vram_gib, args.head_ram_gib, args.tail_vram_gib, args.tail_ram_gib):
            parser.error('--simulate requires --head-vram-gib, --head-ram-gib, --tail-vram-gib, and --tail-ram-gib')
        head_hw = {'vram_free_mib': args.head_vram_gib * 1024.0, 'ram_free_gib': args.head_ram_gib}
        tail_hw = {'vram_free_mib': args.tail_vram_gib * 1024.0, 'ram_free_gib': args.tail_ram_gib}
        report.ok('simulate', f'Head free {args.head_vram_gib:.1f} GiB VRAM / {args.head_ram_gib:.1f} GiB RAM; '
                              f'Tail free {args.tail_vram_gib:.1f} GiB VRAM / {args.tail_ram_gib:.1f} GiB RAM')
    else:
        # 2. Local (Head) checks
        py_ver = sys.version_info
        if py_ver >= (3, 11):
            report.ok('head:python', f'Python {py_ver.major}.{py_ver.minor}.{py_ver.micro}')
        else:
            report.fail('head:python', f'Python {py_ver.major}.{py_ver.minor} is too old (need >= 3.11)')

        head_mem = tc.local_memory_bytes()
        if head_mem:
            report.ok('head:ram', f"Free {format_gib(head_mem['free_bytes'])} / Total {format_gib(head_mem['total_bytes'])}")
        else:
            report.fail('head:ram', 'Unable to query local system RAM')

        head_gpu = tc.local_gpu_info(0)
        if head_gpu:
            cuda_str = head_gpu['cuda_version'] or 'unknown'
            detail = f"Driver {head_gpu['driver_version']}, CUDA {cuda_str}, compute {head_gpu['compute_cap']} ({head_gpu['sm']}), VRAM free {head_gpu['vram_free_mib']} / {head_gpu['vram_total_mib']} MiB"
            if head_gpu['cuda_major'] is not None and head_gpu['cuda_major'] < tc.MIN_CUDA_MAJOR:
                report.fail('head:gpu', f"{head_gpu['name']} driver CUDA {cuda_str} < {tc.MIN_CUDA_MAJOR}", detail=detail,
                            fix=f'Upgrade the NVIDIA driver on head to support CUDA >= {tc.MIN_CUDA_MAJOR}')
            else:
                report.ok('head:gpu', head_gpu['name'], detail=detail)
        else:
            report.fail('head:gpu', 'nvidia-smi failed on head', fix='Install an NVIDIA CUDA >= 13 driver and ensure nvidia-smi is on PATH')

        active_head = running_local_engines()
        if active_head:
            report.warn('head:engines', f"Active inference process(es) on head: {', '.join(active_head)}",
                        fix='Stop active engines before launching Strata Tunnel (and re-run doctor for idle VRAM/RAM)')
        else:
            report.ok('head:engines', 'No conflicting local inference engine running')

        # Local CUDA >= 13 runtime DLL check
        if head_runtime_dir:
            rt_check = tc.check_cuda_runtime_dir(head_runtime_dir, host_platform=tc.current_platform())
            if rt_check['ok']:
                report.ok('head:cuda_dll', rt_check['reason'], detail=rt_check['path'])
            else:
                discovered = tc.discover_local_cuda_runtime_dirs()
                fix = f"Use detected CUDA {discovered[0]['detected_major']} dir: {discovered[0]['path']}" if discovered else 'Install CUDA 13+ Toolkit and point head.runtime_dir to its bin/x64 (or lib64) directory'
                report.fail('head:cuda_dll', rt_check['reason'], fix=fix)
        else:
            discovered = tc.discover_local_cuda_runtime_dirs()
            if discovered:
                detected_head_runtime = discovered[0]['path']
                report.ok('head:cuda_dll', f"Auto-detected {discovered[0]['reason']}", detail=discovered[0]['path'])
            else:
                report.fail('head:cuda_dll', f'No CUDA >= {tc.MIN_CUDA_MAJOR} cuBLAS runtime directory found automatically',
                            fix='Pass --head-runtime-dir pointing to cublas64_13.dll + cublasLt64_13.dll (Windows) or libcublas.so.13 (Linux)')

        # Local API port
        if check_local_port_free('127.0.0.1', args.api_port):
            report.ok('head:api_port', f'127.0.0.1:{args.api_port} is free')
        else:
            report.warn('head:api_port', f'127.0.0.1:{args.api_port} is currently in use',
                        fix=f'Pass --port <free-port> when starting run-tunnel.cmd')

        # Local PLE check (if configured)
        if head_ple_table:
            p = Path(head_ple_table)
            vp = Path(str(p) + '.verified.json')
            if p.is_file() and vp.is_file():
                report.ok('head:ple', f'PLE table and verification receipt found ({format_gib(p.stat().st_size)})', detail=str(p))
            elif p.is_file():
                report.warn('head:ple', f'PLE table exists but {vp.name} receipt is missing',
                            fix='Run prepare-tunnel-assets.py --role head to generate the receipt')
            else:
                report.fail('head:ple', f'Configured head PLE table not found: {p}')

        # Local binaries check
        for label, key in (('head:engine', 'engine'), ('head:bridge', 'bridge')):
            path_val = head_cfg.get(key)
            if path_val:
                resolved = tc.resolve_path(path_val, base_dir)
                if resolved.is_file():
                    report.ok(label, f'Found {resolved.name}', detail=str(resolved))
                else:
                    report.fail(label, f'Missing binary: {resolved}', fix='Build with build-shm-engine.cmd')
        if base_config and base_config.get('tail_engine_file'):
            te = tc.resolve_path(base_config['tail_engine_file'], base_dir)
            if te.is_file():
                report.ok('tail:engine_bin', f'Found {te.name} on head for SFTP deploy', detail=str(te))
            else:
                report.fail('tail:engine_bin', f'Missing tail engine binary on head: {te}',
                            fix='Build with build-shm-engine.cmd sm<tail-arch>')

        if head_gpu and head_mem:
            head_hw = {
                'vram_free_mib': (args.head_vram_gib * 1024.0) if args.head_vram_gib is not None else float(head_gpu['vram_free_mib']),
                'ram_free_gib': args.head_ram_gib if args.head_ram_gib is not None else (head_mem['free_bytes'] / tc.GIB),
            }

        # 3. SSH / SFTP & Remote (Tail) checks
        if conn_path and Path(conn_path).is_file():
            try:
                connection = tc.read_json(conn_path)
                host = str(ipaddress.IPv4Address(connection['host']))
                ssh_port = int(connection.get('port', 22))
                if not bridge_ip:
                    bridge_ip = host
                id_file = Path(connection['identityFile'])
                kh_file = Path(connection['knownHostsFile'])
                if not id_file.is_file():
                    report.fail('ssh:key', f'SSH identityFile missing: {id_file}')
                if not kh_file.is_file():
                    report.fail('ssh:known_hosts', f'SSH knownHostsFile missing: {kh_file}')

                tcp_ok, rtt_ms, tcp_err = check_tcp_reachable(host, ssh_port, timeout=3.0)
                if not tcp_ok:
                    report.fail('ssh:tcp', f'Cannot reach {host}:{ssh_port} ({tcp_err})',
                                fix='Start OpenSSH Server (sshd) on the tail host and allow inbound TCP 22')
                else:
                    report.ok('ssh:tcp', f'TCP {host}:{ssh_port} reachable ({rtt_ms} ms)')
                    # SFTP check
                    sftp_ok, sftp_info = check_sftp(connection)
                    if sftp_ok:
                        report.ok('ssh:sftp', f'Non-interactive SFTP ok ({sftp_info})')
                    else:
                        report.fail('ssh:sftp', f'SFTP batch check failed: {sftp_info}',
                                    fix='Enable the SFTP subsystem in sshd_config on the tail host')

                    # Remote telemetry & environment probe
                    probe_tail_cfg = {
                        'runtime_dir': tail_runtime_dir or '',
                        'model_root': tail_model_root or '',
                        'ple_table': tail_ple_table or '',
                        'remote_dir': tail_remote_dir,
                        'compute_lock_path': tail_cfg.get('compute_lock_path') or 'D:/AI/compute/state/lock.json',
                    }
                    script = (
                        build_remote_windows_probe_script(probe_tail_cfg, bridge_port)
                        if tail_platform == 'windows'
                        else build_remote_linux_probe_script(probe_tail_cfg, bridge_port)
                    )
                    raw_remote = tc.remote_exec(connection, script, host_platform=tail_platform, timeout=30)
                    remote = json.loads(raw_remote)
                    if remote.get('cpu_cores'):
                        tail_cores = int(remote['cpu_cores'])
                    report.ok('ssh:exec', f"Authenticated to {connection['user']}@{host} ({remote.get('host', '?')}, {tail_platform})")

                    # Remote Python
                    r_py = remote.get('python_version')
                    if r_py:
                        parts = tuple(int(x) for x in r_py.split('.')[:2])
                        if parts >= (3, 11):
                            report.ok('tail:python', f"Python {r_py} ({remote.get('python_path')})")
                        else:
                            report.fail('tail:python', f'Tail Python {r_py} < 3.11')
                    else:
                        report.fail('tail:python', 'python was not found on the tail SSH PATH')

                    # Remote RAM
                    r_tot = remote.get('ram_total_bytes')
                    r_free = remote.get('ram_free_bytes')
                    if r_tot and r_free:
                        report.ok('tail:ram', f'Free {format_gib(r_free)} / Total {format_gib(r_tot)}')
                    else:
                        report.fail('tail:ram', 'Unable to query tail system RAM')

                    # Remote GPU
                    tail_gpu = parse_gpu_csv_and_banner(remote.get('gpu_csv'), remote.get('gpu_banner'))
                    if tail_gpu:
                        cuda_str = tail_gpu['cuda_version'] or 'unknown'
                        detail = f"Driver {tail_gpu['driver_version']}, CUDA {cuda_str}, compute {tail_gpu['compute_cap']} ({tail_gpu['sm']}), VRAM free {tail_gpu['vram_free_mib']} / {tail_gpu['vram_total_mib']} MiB"
                        if tail_gpu['cuda_major'] is not None and tail_gpu['cuda_major'] < tc.MIN_CUDA_MAJOR:
                            report.fail('tail:gpu', f"{tail_gpu['name']} driver CUDA {cuda_str} < {tc.MIN_CUDA_MAJOR}", detail=detail,
                                        fix=f'Upgrade the NVIDIA driver on tail to support CUDA >= {tc.MIN_CUDA_MAJOR}')
                        else:
                            report.ok('tail:gpu', tail_gpu['name'], detail=detail)
                    else:
                        report.fail('tail:gpu', 'nvidia-smi failed on tail')

                    # Remote running engines / lock
                    r_eng = remote.get('running_engines') or []
                    if isinstance(r_eng, str):
                        r_eng = [r_eng]
                    if r_eng:
                        report.warn('tail:engines', f"Active inference process(es) on tail: {', '.join(r_eng)}")
                    elif remote.get('compute_lock_present'):
                        report.warn('tail:compute_lock', 'Compute queue lock file is currently active on tail')
                    else:
                        report.ok('tail:engines', 'No conflicting inference engine or compute lock on tail')

                    # Remote writable dir
                    if remote.get('remote_dir_writable'):
                        report.ok('tail:deploy_dir', f'Writable deploy directory: {tail_remote_dir}')
                    else:
                        report.fail('tail:deploy_dir', f"Cannot write to {tail_remote_dir}: {remote.get('remote_dir_error')}")

                    # Remote CUDA >= 13 runtime
                    if tail_runtime_dir:
                        t_rt = parse_remote_cuda_files(remote.get('configured_runtime'), host_platform=tail_platform)
                        if t_rt['ok']:
                            report.ok('tail:cuda_dll', t_rt['reason'], detail=t_rt['path'])
                        else:
                            cand_list = remote.get('discovered_runtimes') or []
                            if isinstance(cand_list, dict):
                                cand_list = [cand_list]
                            good = [parse_remote_cuda_files(c, host_platform=tail_platform) for c in cand_list]
                            good = [g for g in good if g['ok']]
                            fix = f"Use detected CUDA {good[0]['detected_major']} dir on tail: {good[0]['path']}" if good else f'Install CUDA >= {tc.MIN_CUDA_MAJOR} cuBLAS runtime on tail'
                            report.fail('tail:cuda_dll', t_rt['reason'], fix=fix)
                    else:
                        cand_list = remote.get('discovered_runtimes') or []
                        if isinstance(cand_list, dict):
                            cand_list = [cand_list]
                        good = [parse_remote_cuda_files(c, host_platform=tail_platform) for c in cand_list]
                        good = [g for g in good if g['ok']]
                        if good:
                            detected_tail_runtime = good[0]['path']
                            report.ok('tail:cuda_dll', f"Auto-detected {good[0]['reason']}", detail=good[0]['path'])
                        else:
                            report.fail('tail:cuda_dll', f'No CUDA >= {tc.MIN_CUDA_MAJOR} cuBLAS runtime found on tail',
                                        fix='Pass --tail-runtime-dir pointing to CUDA >= 13 cuBLAS DLLs/SOs on tail')

                    # Bridge port listener & live TCP probe
                    if remote.get('bridge_port_in_use'):
                        report.fail('tail:bridge_port', f'TCP port {bridge_port} is already listening on tail',
                                    fix='Pick a different bridge_port or stop the existing listener')
                    else:
                        report.ok('tail:bridge_port', f'TCP port {bridge_port} is free on tail')
                        probe_passed = False
                        if not args.no_port_probe and r_py:
                            probe_ok, probe_rtt, probe_err = probe_bridge_tcp_roundtrip(
                                connection, bridge_ip, bridge_port, host_platform=tail_platform,
                            )
                            if probe_ok:
                                probe_passed = True
                                report.ok('bridge:probe', f'End-to-end TCP bridge probe to {bridge_ip}:{bridge_port} succeeded ({probe_rtt} ms RTT)')
                            else:
                                report.fail('bridge:probe', f'TCP bridge probe to {bridge_ip}:{bridge_port} failed: {probe_err}',
                                            fix=f'Allow inbound TCP {bridge_port} on tail from this head IP')
                        if tail_platform == 'windows':
                            fw_rules = remote.get('firewall_allow_rules')
                            if isinstance(fw_rules, str):
                                fw_rules = [fw_rules]
                            if fw_rules:
                                report.ok('tail:firewall', f"Inbound allow rule(s) cover TCP {bridge_port}: {', '.join(fw_rules[:3])}")
                            elif fw_rules is not None and not probe_passed:
                                report.warn('tail:firewall', f'No explicit Windows inbound allow rule matched TCP {bridge_port}',
                                            fix=f"New-NetFirewallRule -DisplayName 'Strata-Tunnel Bridge' -Direction Inbound -Action Allow -Protocol TCP -LocalPort {bridge_port}")

                    # Remote model & PLE presence
                    if tail_model_root:
                        if remote.get('pack_exists') or remote.get('basalt_exists'):
                            report.ok('tail:model', f'Tail model assets present at {tail_model_root}')
                        elif remote.get('model_root_exists'):
                            report.warn('tail:model', f'Tail model root exists but pack/basalt payload missing: {tail_model_root}',
                                        fix='Run prepare-tunnel-assets.py --role tail on the tail host')
                        else:
                            report.fail('tail:model', f'Tail model root not found: {tail_model_root}')
                    if tail_ple_table:
                        if remote.get('ple_exists') and remote.get('ple_receipt_exists'):
                            report.ok('tail:ple', f"Tail PLE table and receipt present ({format_gib(remote.get('ple_bytes'))})", detail=tail_ple_table)
                        elif remote.get('ple_exists'):
                            report.warn('tail:ple', f'Tail PLE table exists without .verified.json receipt: {tail_ple_table}',
                                        fix='Run prepare-tunnel-assets.py --role tail on the tail host')
                        else:
                            report.fail('tail:ple', f'Tail PLE table not found: {tail_ple_table}')

                    if tail_gpu and r_free:
                        tail_hw = {
                            'vram_free_mib': (args.tail_vram_gib * 1024.0) if args.tail_vram_gib is not None else float(tail_gpu['vram_free_mib']),
                            'ram_free_gib': args.tail_ram_gib if args.tail_ram_gib is not None else (r_free / tc.GIB),
                        }
            except Exception as error:
                report.fail('ssh:connect', f'Tail preflight failed: {error}')
        else:
            report.skip('ssh:connect', 'No connection.json provided or found at .local/connection.json; skipping remote checks')
            if args.tail_vram_gib is not None and args.tail_ram_gib is not None:
                tail_hw = {'vram_free_mib': args.tail_vram_gib * 1024.0, 'ram_free_gib': args.tail_ram_gib}

    # 4. Compute placement recommendation + mode matrix
    recommendation = None
    mode_matrix = []
    config_template = None
    build_hints = []

    if head_gpu and head_gpu.get('sm'):
        arg = '' if head_gpu['sm'] == 'sm120' else f" {head_gpu['sm']}"
        build_hints.append(f"Head ({head_gpu['name']}, {head_gpu['sm']}): build-shm-engine.cmd{arg}")
    if tail_gpu and tail_gpu.get('sm'):
        build_hints.append(f"Tail ({tail_gpu['name']}, {tail_gpu['sm']}): build-shm-engine.cmd {tail_gpu['sm']}")

    if head_hw and tail_hw:
        recommendation = tc.recommend_placement(
            head_hw, tail_hw, model_info,
            profile_pairs=profile_pairs, context=context, kv_format=kv_format,
            kv_resident=kv_resident, prefill_batch=prefill_batch, drafting=drafting,
            vision=vision_on, vram_reserve_mib=args.vram_reserve_mib,
            ram_headroom_gib=args.ram_headroom_gib, forced_cut=args.cut,
        )
        if recommendation['feasible']:
            b = recommendation['best']
            report.ok('placement', f"Full residency fits at cut={b['cut']} (head_experts={b['head']['gpu_experts']}, tail_experts={b['tail']['gpu_experts']}, "
                                   f"head_ram_gib={b['head']['recommended_ram_gib']}, tail_ram_gib={b['tail']['recommended_ram_gib']})")
        else:
            b = recommendation['best']
            report.warn('placement', f"Requested mode (prefill={prefill_batch}, drafting={drafting}) is tight for full residency at cut={b['cut']}",
                        fix='Check Mode Comparison below (try smaller --prefill-batch, --drafting off, or a smaller quantization)')

        for label, pf, df in (
            ('2048 + dflash2', 2048, 'dflash2'),
            ('2048 + off', 2048, 'off'),
            ('512 + off', 512, 'off'),
            ('serial + off', 0, 'off'),
        ):
            r = tc.recommend_placement(
                head_hw, tail_hw, model_info,
                profile_pairs=profile_pairs, context=context, kv_format=kv_format,
                kv_resident=kv_resident, prefill_batch=pf, drafting=df,
                vision=vision_on, vram_reserve_mib=args.vram_reserve_mib,
                ram_headroom_gib=args.ram_headroom_gib, forced_cut=args.cut,
            )
            mode_matrix.append({'label': label, 'prefill_batch': pf, 'drafting': df, **r})

        config_template = build_template_config(
            base_config=base_config,
            connection_path=conn_path,
            bridge_port=bridge_port,
            bridge_ip=bridge_ip if bridge_ip and (not conn_path or bridge_ip != (tc.read_json(conn_path).get('host') if Path(conn_path).is_file() else None)) else None,
            model_info=model_info,
            head_gpu=head_gpu,
            tail_gpu=tail_gpu,
            head_runtime_dir=detected_head_runtime,
            tail_runtime_dir=detected_tail_runtime,
            head_model_root=head_model_root,
            tail_model_root=tail_model_root,
            head_ple_table=head_ple_table,
            tail_ple_table=tail_ple_table,
            profile_path=profile_path,
            tail_platform=tail_platform,
            tail_remote_dir=tail_remote_dir,
            recommendation=recommendation,
            context=context,
            kv_format=kv_format,
            kv_resident=kv_resident,
            prefill_batch=prefill_batch,
            drafting=drafting,
            vram_reserve_mib=args.vram_reserve_mib,
            ram_headroom_gib=args.ram_headroom_gib,
            head_cores=head_cores,
            tail_cores=tail_cores,
        )

    written_config = None
    if args.write_config:
        if config_template is None:
            report.fail('write_config', 'Cannot generate config template without both head and tail hardware readings',
                        fix='Provide --connection (or --simulate with --head-*/--tail-* VRAM/RAM)')
        else:
            dest = args.write_config
            if dest.exists() and not args.force:
                report.fail('write_config', f'Refusing to overwrite existing file without --force: {dest}')
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tc.write_json(dest, config_template)
                written_config = str(dest)
                report.ok('write_config', f'Wrote decoupled config template to {dest}')

    summary = {
        'min_cuda_major': tc.MIN_CUDA_MAJOR,
        'ok': not report.failed,
        'checks': report.checks,
        'head_gpu': head_gpu,
        'tail_gpu': tail_gpu,
        'head_hw': head_hw,
        'tail_hw': tail_hw,
        'model': {k: model_info[k] for k in ('name', 'id', 'format', 'layers', 'experts_per_layer', 'total_expert_bytes', 'row_bytes')},
        'context': context,
        'kv_format': kv_format,
        'kv_resident': kv_resident,
        'prefill_batch': prefill_batch,
        'drafting': drafting,
        'recommendation': recommendation,
        'mode_matrix': mode_matrix,
        'build_hints': build_hints,
        'config_template': config_template,
        'written_config': written_config,
        'show_template': args.show_template,
    }

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print_human_report(report, summary)

    sys.exit(1 if report.failed else 0)


if __name__ == '__main__':
    main()
