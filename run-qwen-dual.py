"""Launch a Qwen Q4_K_XL request on the 5070 and its registered 3060 worker."""

import argparse
import base64
import csv
import hashlib
import ipaddress
import json
import msvcrt
import os
from pathlib import Path
import re
import runpy
import struct
import subprocess
import sys
import time
import uuid


PROJECT = Path(__file__).resolve().parent
STAGE = PROJECT / 'run-qwen-tcp-stage.py'
OUTPUT = PROJECT / 'artifacts/qwen-tcp-relay'
REVISION = 'f5d175de2cf7f720d45d6064019a81fcf056e986'
RANKING_SHA256 = '8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf'
PLE_BYTES = 54_400_261_312
PLE_SHA256 = 'e3d76a2747c1fe53e3420d1bb7fd9593aafd03035fee4926317db80ad5c5296a'
CONTEXT = 131_072
TIMEOUT = 3600
CUT = 31
PLACEMENT = {'head': (1500, 1880, 44), 'tail': (1700, 2150, 22)}
# Reserve head VRAM for large prompt blocks. The tail needs a larger VRAM share to fit its experts in available RAM.
WIDE_PREFILL_PLACEMENT = {'head': (1500, 1280, 44), 'tail': (1700, 2112, 22)}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def checked(argv, timeout):
    result = subprocess.run(argv, capture_output=True, encoding='utf-8', errors='replace', timeout=timeout)
    if result.returncode:
        raise RuntimeError((result.stderr.strip() or result.stdout.strip())[-3500:])
    return result.stdout.strip()


def ps_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def ssh_connection(connection):
    host = str(ipaddress.IPv4Address(connection['host']))
    user = connection['user']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', user):
        raise ValueError('Invalid worker account name')
    folder = Path(os.environ['WINDIR']) / 'System32/OpenSSH'
    flags = ['-i', connection['identityFile'], '-o', 'UserKnownHostsFile=' + connection['knownHostsFile'],
             '-o', 'StrictHostKeyChecking=yes', '-o', 'HostKeyAlgorithms=ssh-ed25519', '-o', 'IdentitiesOnly=yes',
             '-o', 'BatchMode=yes', '-o', 'ForwardAgent=no', '-o', 'ConnectTimeout=3', '-o', 'ConnectionAttempts=1']
    return folder, flags, f'{user}@{host}'


def remote_command(code):
    script = "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';" + code
    encoded = base64.b64encode(script.encode('utf-16-le')).decode('ascii')
    return ['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded]


def remote(connection, code):
    folder, flags, target = ssh_connection(connection)
    return checked([str(folder / 'ssh.exe'), '-n', '-T', *flags, target, *remote_command(code)], 12)


def verify_table(path):
    table = Path(path)
    receipt = read_json(str(table) + '.verified.json')
    stat = table.stat()
    if stat.st_size != PLE_BYTES or receipt != {
        'bytes': PLE_BYTES, 'sha256': PLE_SHA256, 'mtime_ns': stat.st_mtime_ns,
    }:
        raise RuntimeError(f'Q8_0 table needs download and SHA256 verification: {table}')


def load_tokenizer(model):
    sys.path.insert(0, str(PROJECT / 'upstream/terminal'))
    from serve.frontend import ChatTemplate
    from tools.strata_tokenizer import Tokenizer

    folder = Path(model) / 'pack/tokenizer'
    vocab = read_json(folder / 'vocab.json')
    meta = read_json(folder / 'tokenizer.json')
    tokenizer = Tokenizer(sorted(vocab, key=vocab.get), (folder / 'merges.txt').read_text('utf-8').splitlines(),
                          read_json(folder / 'token_type.json'), meta['pre'], meta['special_ids'])
    return tokenizer, vocab, ChatTemplate(folder / 'chat_template.jinja')


def make_workload(config, ids, max_tokens, eos_ids, thinking=0, close_token=None):
    model = Path(config['head']['model_root'])
    receipt = read_json(model / 'pack-receipt.json')
    if receipt['revision'] != REVISION:
        raise RuntimeError('This launcher requires Qwen Q4_K_XL v31')
    shards = sorted(Path(shard['name']).name for shard in receipt['shards'])
    if len(shards) != 4 or not all('-UD-Q4_K_XL-' in name for name in shards):
        raise RuntimeError('Unexpected Q4_K_XL source shards')

    if len(ids) + max_tokens > CONTEXT:
        raise ValueError(f'{len(ids)} input + {max_tokens} output tokens exceeds {CONTEXT}')

    work = {
        'status': 'workload', 'version': '0.1.69', 'model_revision': REVISION,
        'prompt_ids': ids, 'requested_tokens': max_tokens, 'eos_ids': sorted(eos_ids),
        'reasoning_effort': 'medium' if thinking else 'off', 'reasoning_budget_tokens': thinking,
        'common_args': [
            '--serve', '--pack', 'pack', '--native', shards[0], '--ple-gguf', shards[-1], '--ple-io', 'direct',
            '--expert-profile', 'expert-profile.bin', '--resident-experts', '--resident-budget-gib', '44',
            '--no-prefill-borrow', '--expert-cache', '1700', '--prefill', '64', '--max-context', str(CONTEXT),
            '--kv', 'k8v4', '--kv-resident', '32768', '--vram-reserve-mib', '640', '--pool-workers', '2',
            '--adapt-every', '0', '--adapt-swaps', '0', '--pcie-frac', '0', '--conversation-cache-mib', '0',
            '--spec', '2', '--suffix-draft', '0', '--lookup-max-t', '0', '--lookup-chain', '0', '--stats',
        ],
        'environment': {
            'STRATA_UNBUFFERED_LOAD': '1', 'STRATA_ROUTE_PRIOR': '0', 'STRATA_VRAM_FREE': 'device',
            'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_RESIDENT_HEADROOM_GIB': '5', 'STRATA_RESIDENT_PIN': '1',
            'STRATA_ARENA_RAM_FALLBACK': '0', 'STRATA_ADAPT_FETCH': '0', 'STRATA_PREFILL_CPU_SHARE': '0',
        },
    }
    if thinking:
        work['reasoning_close_token'] = close_token
    return work


def build_workload(options, config, prompt):
    tokenizer, vocab, template = load_tokenizer(config['head']['model_root'])
    rendered = template.render([{'role': 'user', 'content': prompt}],
                               enable_thinking=options.thinking > 0, reasoning_effort='medium')
    ids = tokenizer.encode(rendered, parse_special=True)
    eos = {vocab['<|im_end|>'], vocab['<|endoftext|>']}
    if options.thinking:
        close = tokenizer.encode('</think>', parse_special=True)
        if len(close) != 1 or not rendered.endswith('<think>\n'):
            raise RuntimeError('The model template could not open a bounded thinking block')
    else:
        close = [None]
    return make_workload(config, ids, options.max_tokens, eos, options.thinking, close[0]), tokenizer


def stage_profiles(source, folder):
    stage = runpy.run_path(str(STAGE))
    layers, experts = stage['LAYERS'], stage['EXPERTS_PER_LAYER']
    pairs = stage['read_expert_profile'](Path(source), expected_sha256=RANKING_SHA256)
    if len(pairs) != layers * experts:
        raise RuntimeError('The model expert profile must rank every expert')
    profiles = {}
    for role, begin, end in (('head', 0, CUT), ('tail', CUT, layers)):
        owned = [pair for pair in pairs if begin <= pair[0] < end]
        count = len(owned)
        blob = struct.pack('<4s5I', b'STRP', 1, layers, experts, count, count)
        blob += b''.join(struct.pack('<HH', *pair) for pair in owned)
        ranks = [-1] * (layers * experts)
        for rank, (layer, expert) in enumerate(owned):
            ranks[layer * experts + expert] = rank
        blob += struct.pack(f'<{len(ranks)}i', *ranks)
        path = folder / f'{role}-profile.bin'
        path.write_bytes(blob)
        profiles[role] = (path, hashlib.sha256(blob).hexdigest())
    return profiles


def stage_options(stage, role, placement=PLACEMENT):
    budget_slots, fixed_count, ram_gib = placement[role]
    args = ['--resident-gib', str(ram_gib), '--expert-slots', str(budget_slots),
            '--fixed-gpu-experts', str(fixed_count)]
    for item in ('engine', 'bridge', 'model_root', 'runtime_dir', 'profile', 'ple_table'):
        args.extend(('--' + item.replace('_', '-'), str(stage[item])))
    return args


def run_dual(config, folder, workfile, vision_grid=None, embeddings=None, on_token=None):
    head, tail = config['head'], config['tail']
    verify_table(head['ple_table'])
    engines = {'strata', 'strata-vision', 'strata-dsv41', 'llama-server'}
    processes = csv.reader(checked(['tasklist.exe', '/FO', 'CSV', '/NH'], 15).splitlines())
    if any(Path(row[0]).stem.lower() in engines for row in processes if row):
        raise RuntimeError('The 5070 is already running an inference engine')
    connection = read_json(config['connection'])
    ip = str(ipaddress.IPv4Address(config.get('bridge_ip', connection['host'])))
    port = int(config['bridge_port'])
    if not 1024 <= port <= 65535:
        raise ValueError('bridge_port must be between 1024 and 65535')
    remote_table = ps_literal(tail['ple_table'])
    names = ','.join(ps_literal(name) for name in sorted(engines))
    ready = remote(connection, f"if (Get-Process -Name {names} -ErrorAction SilentlyContinue) "
                   "{ throw 'The 3060 is already running an inference engine' }; "
                   f"$p={remote_table}; $i=Get-Item -LiteralPath $p; "
                   "$r=Get-Content -LiteralPath ($p+'.verified.json') -Raw | ConvertFrom-Json; "
                   f"if ($i.Length -ne {PLE_BYTES} -or $r.bytes -ne {PLE_BYTES} "
                   f"-or $r.sha256 -ne '{PLE_SHA256}' -or $r.mtime_ticks -ne $i.LastWriteTimeUtc.Ticks) "
                   "{ throw 'The 3060 Q8_0 table has not been verified' }; "
                   f"if (Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue) "
                   "{ throw 'The configured bridge port is in use' }; 'ready'")
    if ready != 'ready':
        raise RuntimeError('The 3060 failed its table and bridge preflight')

    profiles = stage_profiles(head['profile'], folder)
    common = ['--run-id', folder.name, '--ip', ip, '--port', str(port), '--cut', str(CUT), '--spec-width', '1',
              '--request-timeout', str(TIMEOUT), '--require-resident-experts']
    remote_args = ['tail', *common, *stage_options(tail | {'engine': '{input:engine}', 'bridge': '{input:bridge}',
                                                        'profile': '{input:profile}'}, 'tail'),
                   '--workload', '{input:workload}', '--output-dir', '{outDir}']

    def job(args, timeout):
        return json.loads(checked([config['node'], config['queue'], 'job', *args], timeout))

    inputs = {'script': STAGE, 'engine': config['tail_engine_file'], 'bridge': head['bridge'],
              'profile': profiles['tail'][0], 'workload': workfile}
    if vision_grid is not None:
        inputs['grid'] = vision_grid
        remote_args.extend(('--vision-grid', '{input:grid}'))
    inputs_args = [arg for name, path in inputs.items() for arg in ('--input', f'{name}={path}')]
    params = folder / 'worker-params.json'
    write_json(params, {'interpreter': 'python', 'timeoutMinutes': 70, 'args': remote_args})
    print('Starting 3060 through the registered worker queue...', flush=True)
    job_id = job(['new', '--scope', 'admin', '--stage', 'EVAL', '--runner', 'script', '--agent', 'codex',
                  *inputs_args, '--params', str(params), '--submit'], 180)['jobId']
    print(f'3060 job {job_id}', flush=True)

    deadline = time.monotonic() + 330
    tail_status = ("$p=Join-Path $env:LOCALAPPDATA 'StrataTunnel/monitor/tail.json'; "
                   "if (Test-Path -LiteralPath $p) { $status=Get-Content -LiteralPath $p -Raw | ConvertFrom-Json; "
                   f"if ($status.run_id -eq '{folder.name}') {{ $status.phase }} }}")
    while time.monotonic() < deadline:
        phase = remote(connection, tail_status)
        if phase == 'ready':
            break
        if phase == 'failed':
            raise RuntimeError(f'3060 job {job_id} failed before generation. Check the worker cache log.')
        time.sleep(2)
    else:
        state = job(['status', job_id], 30)['state']
        raise RuntimeError(f'3060 did not confirm expert residency. Job {job_id} is {state}.')

    print('3060 verified its experts. Starting 5070...', flush=True)
    argv = [sys.executable, '-u', str(STAGE), 'head', *common,
            *stage_options(head | {'profile': profiles['head'][0]}, 'head'),
            '--workload', str(workfile), '--output-dir', str(OUTPUT)]
    if vision_grid is not None:
        argv.extend(('--vision-grid', str(vision_grid), '--vision-embeddings', str(embeddings)))
    if on_token is None:
        subprocess.run(argv, check=True, timeout=TIMEOUT + 330, stdout=subprocess.DEVNULL)
    else:
        with subprocess.Popen([*argv, '--stream-tokens'], stdout=subprocess.PIPE, text=True,
                              encoding='utf-8', errors='replace') as process:
            for line in process.stdout:
                if re.fullmatch(r'T \d+\n', line):
                    on_token(int(line[2:]))
            if process.wait():
                failure = read_json(folder / 'head/stage.json').get('error', 'The 5070 worker failed')
                raise RuntimeError(failure)
    result = job(['watch', job_id, '--minutes', '4', '--poll', '5', '--pull'], 260)
    if result['state'] != 'verified':
        raise RuntimeError(f'3060 job {job_id} ended in state {result["state"]}')
    head = read_json(folder / 'head/stage.json')
    tail = read_json(Path(result['localJobDir']) / 'out' / folder.name / 'tail/stage.json')
    if (head['status'] != 'complete' or tail['status'] != 'complete' or head['host'] == tail['host']
            or 'RTX 5070' not in head['gpu'] or 'RTX 3060' not in tail['gpu']
            or head['layer_range'] != [0, CUT] or tail['layer_range'] != [CUT, 48]
            or any(head[key] != tail[key] for key in ('run_id', 'model_revision', 'bridge_summary'))
            or any(stage['profile_sha256'] != profiles[stage['role']][1] for stage in (head, tail))):
        raise RuntimeError('The two stage reports did not reconcile')
    if vision_grid is not None:
        expected = hashlib.sha256(vision_grid.read_bytes()).hexdigest()
        if head.get('vision_grid_sha256') != expected or tail.get('vision_grid_sha256') != expected:
            raise RuntimeError('The two stages used different vision position grids')
    report = {'status': 'complete', 'job_id': job_id, 'ple_sha256': PLE_SHA256, 'head': head, 'tail': tail}
    write_json(folder / 'relay.json', report)
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    request = parser.add_mutually_exclusive_group()
    request.add_argument('--prompt-file', type=Path)
    request.add_argument('--smoke', action='store_true')
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--thinking', type=int, default=0, help='medium thinking token budget')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--pause', action='store_true', help='keep the launcher console open on completion')
    options = parser.parse_args()
    if options.smoke:
        options.max_tokens = 32
        prompt = '请用一句中文解释为什么海水是咸的。'
    elif options.prompt_file:
        prompt = options.prompt_file.read_text(encoding='utf-8-sig').strip()
    else:
        prompt = input('提示词 > ').strip()
    if not prompt or not 2 <= options.max_tokens <= 16_384 or not 0 <= options.thinking < options.max_tokens:
        parser.error('Enter a prompt, 2–16384 output tokens, and a thinking budget below the output limit')
    config = read_json(options.config)
    work, tokenizer = build_workload(options, config, prompt)
    print(f'Q4_K_XL + Q8_0 | 31/17 | {len(work["prompt_ids"])} input / {options.max_tokens} max output', flush=True)
    if options.dry_run:
        return
    folder = OUTPUT / uuid.uuid4().hex
    folder.mkdir(parents=True)
    file = folder / 'workload.json'
    write_json(file, work)
    print(f'Logs: {folder}', flush=True)
    with (OUTPUT / '.dual-q8.lock').open('a+b') as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError('A dual-machine launch is already using this profile') from error
        head = run_dual(config, folder, file)
    output = tokenizer.decode(head['tokens']).strip()
    (folder / 'answer.txt').write_text(output + '\n', encoding='utf-8')
    print(f'\n{output}\n\n{head["generated_tokens"]} tokens | {head["decode_tokens_s"]:.2f} tok/s | '
          f'TTFT {head["ttft_ms"] / 1000:.2f} s\nReport: {folder / "relay.json"}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--pause' not in sys.argv[1:]:
            raise
        print(f'\n{error}', file=sys.stderr, flush=True)
        sys.exit(1)
    finally:
        if '--pause' in sys.argv[1:] and sys.stdin.isatty():
            input('\n按 Enter 关闭窗口。')
