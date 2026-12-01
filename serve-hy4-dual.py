"""Start one side of the Windows CUDA Hy4 Flash layer split."""

import argparse
from ipaddress import IPv4Address
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
DEFAULT_ENGINE = ROOT / 'artifacts/hy4-engine/strata-hy4.exe'


def port(value):
    number = int(value)
    if not 1024 <= number <= 65535:
        raise argparse.ArgumentTypeError('expected a port from 1024 to 65535')
    return number


def gib(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('expected a finite number of GiB, zero or greater')
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('head', 'tail'))
    parser.add_argument('--tunnel-ip', required=True, type=IPv4Address, help='tail IPv4 address on both hosts')
    parser.add_argument('--tunnel-port', type=port, default=55009)
    parser.add_argument('--cut', type=int, choices=range(2, 42), default=28, metavar='LAYER')
    parser.add_argument('--context', type=int, default=131072)
    parser.add_argument('--chunk', type=int, choices=(256, 512, 1024, 2048, 4096), default=2048)
    parser.add_argument('--kv', choices=('fp16', 'q8'), default='q8')
    parser.add_argument('--draft', choices=('off', 'dfly2'), default='off', help='head only')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--engram', type=Path, required=True)
    parser.add_argument('--engine', type=Path, default=DEFAULT_ENGINE)
    parser.add_argument('--runtime-dir', type=Path, action='append', default=[], help='CUDA DLL directory, repeatable')
    parser.add_argument('--ram-experts-gib', type=gib, help='defaults to 50 on head and 20 on tail')
    parser.add_argument('--vram-reserve-gib', type=gib, help='override the automatic VRAM reserve')
    parser.add_argument('--sync-prefill', action='store_true', help='head waits for each block, for A/B tests')
    parser.add_argument('--strata-source', type=Path, default=ROOT / 'upstream')
    parser.add_argument('--tokenizer', type=Path, help='head tokenizer directory or use the directory next to the model')
    parser.add_argument('--bind', type=IPv4Address, default=IPv4Address('127.0.0.1'))
    parser.add_argument('--api-port', type=port, default=8097)
    parser.add_argument('--output-tokens', type=int, default=16384)
    parser.add_argument('--reasoning-budget-tokens', type=int, default=3072)
    parser.add_argument('--log-dir', type=Path, help='write the profile/logs to this directory')
    parser.add_argument('--plan', action='store_true', help='print configuration without loading a model or opening sockets')
    args = parser.parse_args(argv)
    if args.role == 'tail' and args.draft != 'off':
        parser.error('load DFly2 on the head')
    if args.tunnel_ip.is_unspecified or args.tunnel_ip.is_multicast:
        parser.error('provide the tail interface address')
    if not 512 <= args.context <= 131072 or args.chunk > args.context:
        parser.error('expected a context from 512 to 131072 and a chunk no larger than the context')
    if args.role == 'head' and not 0 < args.output_tokens < args.context:
        parser.error('--output-tokens must be positive and smaller than --context')
    if args.reasoning_budget_tokens < 0:
        parser.error('--reasoning-budget-tokens must be zero or greater')
    return args


def engine_profile(args, directory):
    model = args.model.resolve()
    ram = args.ram_experts_gib
    if ram is None:
        ram = 50 if args.role == 'head' else 20
    engine_args = [
        '--native', str(model), '--engram', str(args.engram.resolve()),
        '--max-context', str(args.context), '--chunk', str(args.chunk), '--kv', args.kv,
        '--draft', args.draft, '--session-reuse', str(int(args.role == 'head')),
        '--ram-experts-gb', str(ram), '--tunnel-role', args.role, '--tunnel-ip', str(args.tunnel_ip),
        '--tunnel-port', str(args.tunnel_port), '--tunnel-cut', str(args.cut),
    ]
    env = {'HY4_CUDA_GRAPH': '0', 'HY4_PF_STREAM': '0', 'HY4_VCACHE_FRAC': '0'}
    if args.vram_reserve_gib is not None:
        env['HY4_RESERVE_GB'] = str(args.vram_reserve_gib)
    if args.role == 'head':
        env['HY4_TUNNEL_PREFILL_PIPELINE'] = '0' if args.sync_prefill else '1'
    return {
        'exe': str(args.engine.resolve()), 'arch': 'hy4flash',
        'model_name': 'hy4-flash-sq-96-dual',
        'tokenizer': str((args.tokenizer or (model.parent / 'tokenizer')).resolve()),
        'cwd': str(model.parent), 'log': str(directory / 'head.log'),
        'drafting': args.draft, 'reasoning_budget_tokens': args.reasoning_budget_tokens,
        'args': engine_args, 'env': env, 'lib_dirs': [str(path.resolve()) for path in args.runtime_dir],
    }


def serve_tail(profile, directory):
    env = {**os.environ, **profile['env']}
    env['PATH'] = os.pathsep.join([*profile['lib_dirs'], env.get('PATH', '')])
    command = [profile['exe'], '--serve', *profile['args']]
    with (directory / 'tail-1.log').open('w', encoding='utf-8', buffering=1) as log:
        with subprocess.Popen(command, cwd=profile['cwd'], env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace') as worker:
            for line in worker.stdout:
                log.write(line)
                print(line, end='', flush=True)
            return worker.wait()


def main(argv=None):
    args = parse_args(argv)
    directory = (args.log_dir or (ROOT / 'artifacts/hy4-runs' / uuid4().hex[:12])).resolve()
    profile = engine_profile(args, directory)
    if args.plan:
        print(json.dumps(profile, indent=2))
        return 0
    if sys.platform != 'win32':
        raise SystemExit('The Hy4 layer-tunnel executable in this release requires Windows CUDA.')
    for path in (args.engine, args.model, args.engram):
        if not path.is_file():
            raise SystemExit(f'File not found: {path}')
    for path in args.runtime_dir:
        if not path.is_dir():
            raise SystemExit(f'Runtime directory not found: {path}')
    if args.role == 'head':
        terminal = args.strata_source.resolve() / 'terminal'
        if not (terminal / 'serve/server.py').is_file():
            raise SystemExit(f'Expected the Strata v0.2.23 source tree at {args.strata_source}.')
        if not (Path(profile['tokenizer']) / 'chat_template.jinja').is_file():
            raise SystemExit(f'Export and convert the model tokenizer first: {profile["tokenizer"]}')
    directory.mkdir(parents=True, exist_ok=True)
    if args.role == 'tail':
        return serve_tail(profile, directory)
    config = directory / 'profile.json'
    config.write_text(json.dumps(profile, indent=2)+'\n', encoding='utf-8')
    config.with_suffix('.shared-settings.json').write_text(
        json.dumps({'max_tokens': args.output_tokens})+'\n', encoding='utf-8')
    sys.path.insert(0, str(terminal))
    os.environ.setdefault('STRATA_REQUEST_LINES', '1')
    from serve import server
    return server.main(['--engine', 'strata', '--config', str(config), '--host', str(args.bind),
                        '--port', str(args.api_port), '--ready-file', str(directory / 'ready.json'),
                        '--shutdown-timeout', '15', '--offline'])


if __name__ == '__main__':
    raise SystemExit(main())
