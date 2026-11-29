"""Load the ranked Qwen expert subset into the 3060, then serve GPU results."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import secrets
import socket
import struct
import subprocess
import time


REQUEST = struct.Struct('<6i')
STOP = REQUEST.pack(-1, 0, 0, 0, 0, 0)
ACT_BYTES = 2560 * 4


def read_exact(sock, size):
    data = bytearray(size)
    pending = memoryview(data)
    while pending:
        count = sock.recv_into(pending)
        if count == 0:
            raise EOFError('Connection closed before completion')
        pending = pending[count:]
    return data


def load_weights(plan, root, np, torch):
    receipt = json.loads((root / 'pack-receipt.json').read_text(encoding='utf-8'))
    known = {shard['name']: shard['size'] for shard in receipt['shards']}
    if receipt['revision'] != plan['revision'] or known != plan['shards']:
        raise RuntimeError('The worker model does not match the verified source')
    gpu = torch.empty(plan['bytes'], dtype=torch.uint8, device='cuda')
    buffer = bytearray(16 * 1024**2)
    view = memoryview(buffer)
    pos = used = 0
    with ExitStack() as stack:
        files = {}
        for name, size in known.items():
            path = root / 'gguf' / Path(name).name
            if path.stat().st_size != size:
                raise RuntimeError(f'Invalid source size: {name}')
            files[name] = stack.enter_context(path.open('rb', buffering=0))
        for row in plan['rows']:
            for piece in row['pieces']:
                offset, size = piece['offset'], piece['bytes']
                file = files[piece['file']]
                if (offset < 0 or size <= 0 or size > len(buffer) or
                        offset + size > known[piece['file']] or piece['packOffset'] != pos + used):
                    raise RuntimeError('Invalid quantized expert slice')
                if used + size > len(buffer):
                    gpu[pos:pos + used].copy_(torch.from_numpy(np.frombuffer(buffer, 'u1', used)))
                    pos += used
                    used = 0
                file.seek(offset)
                if file.readinto(view[used:used + size]) != size:
                    raise RuntimeError('Incomplete expert weight read')
                used += size
        if used:
            gpu[pos:pos + used].copy_(torch.from_numpy(np.frombuffer(buffer, 'u1', used)))
    if pos + used != plan['bytes']:
        raise RuntimeError('The loaded expert bytes differ from the manifest')
    return gpu


def serve(config, evaluator, meta, lookup):
    token = bytes.fromhex(config['token'])
    if len(token) != 32:
        raise RuntimeError('Invalid session authentication')
    counts = {'batches': 0, 'rows': 0}
    used = set()
    with socket.socket() as listener:
        listener.bind((config['host_ip'], config['port']))
        listener.listen(1)
        listener.settimeout(300)
        print('LAN_EXPERT_READY', flush=True)
        while True:
            conn, addr = listener.accept()
            with conn:
                if addr[0] != config['coordinator_ip']:
                    continue
                conn.settimeout(15)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                if not secrets.compare_digest(read_exact(conn, len(token)), token):
                    raise RuntimeError('LAN expert authentication failed')
                conn.sendall(b'VEX1')
                while True:
                    try:
                        header = read_exact(conn, REQUEST.size)
                    except EOFError:
                        break
                    if header == STOP:
                        conn.sendall(STOP)
                        return {**counts, 'unique_experts': len(used)}
                    layer, count, *experts = REQUEST.unpack(header)
                    keys = [(layer, expert) for expert in experts[:count]]
                    if not 1 <= count <= 4 or not all(key in lookup for key in keys):
                        raise RuntimeError('Request named an expert outside the GPU pool')
                    activation = read_exact(conn, ACT_BYTES)
                    output = evaluator.evaluate(activation, [lookup[key] for key in keys], meta)
                    if len(output) != ACT_BYTES * count:
                        raise RuntimeError('Unexpected CUDA output size')
                    conn.sendall(header + output)
                    counts['batches'] += 1
                    counts['rows'] += count
                    used.update(keys)


def work(args):
    config = json.loads(args.config.read_text(encoding='utf-8'))
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    if socket.gethostname().upper() != config['worker_host']:
        raise RuntimeError('Unexpected worker host')
    native = runpy.run_path(str(args.evaluator))
    np, torch, quant = native['load_quant'](args.deps)
    device = torch.cuda.get_device_name(0)
    free, _ = torch.cuda.mem_get_info()
    if 'RTX 3060' not in device or free < plan['bytes'] + 768 * 1024**2:
        raise RuntimeError(f'Insufficient available RTX 3060 VRAM: {device}, {free} bytes free')
    started = time.perf_counter()
    worker = native['Evaluator'](torch, np, quant, args.kernel)
    data = load_weights(plan, args.model_root, np, torch)
    meta = torch.tensor(native['spec_from_reads'](plan['rows'], [data]), dtype=torch.int64, device='cuda')
    lookup = {(row['layer'], row['expert']): row['slot'] for row in plan['rows']}
    if len(lookup) != len(plan['rows']):
        raise RuntimeError('Duplicate expert in worker manifest')
    torch.cuda.synchronize()
    loaded_s = time.perf_counter() - started
    ready_free = torch.cuda.mem_get_info()[0]
    stats = serve(config, worker, meta, lookup)
    report = {'host': socket.gethostname(), 'gpu': device, 'expert_bytes': data.numel(),
              'expert_slots': len(lookup), 'profile_sha256': plan['profile_sha256'],
              'ready_free_vram_bytes': ready_free, 'load_s': loaded_s, **stats,
              'model_weight_reads_during_compute_bytes': 0}
    (args.output_dir / 'script-result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda-python', type=Path)
    for option in ('config', 'plan', 'evaluator', 'deps', 'kernel', 'model-root', 'output-dir'):
        parser.add_argument('--' + option, type=Path, required=True)
    options = parser.parse_args()
    if options.cuda_python:
        args = [str(options.cuda_python), '-B', '-s', '-u', str(Path(__file__).resolve())]
        for option in ('config', 'plan', 'evaluator', 'deps', 'kernel', 'model_root', 'output_dir'):
            args.extend(('--' + option.replace('_', '-'), str(getattr(options, option))))
        env = {**os.environ, 'CUDA_CACHE_DISABLE': '1', 'CUDA_VISIBLE_DEVICES': '0'}
        subprocess.run(args, cwd=options.cuda_python.parent.parent, env=env, check=True, timeout=300)
    else:
        work(options)
