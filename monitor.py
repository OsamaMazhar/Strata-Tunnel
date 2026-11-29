"""Read-only browser dashboard for Strata Tunnel nodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener


STAGE_FIELDS = (
    'run_id', 'role', 'layer_range', 'model', 'phase', 'updated_at', 'prompt_tokens', 'context_tokens',
    'requested_tokens', 'generated_tokens', 'reasoning_budget_tokens',
    'draft', 'ttft_ms', 'decode_tokens_s', 'expert_gpu_slots', 'expert_ram_slots', 'expert_ram_bytes',
    'expert_file_bytes', 'forward_payload_bytes', 'reverse_payload_bytes', 'drafts_proposed', 'drafts_accepted',
)
SAMPLE_SECONDS = 2
MAX_NODE_BYTES = 64 * 1024


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
        (key, ctypes.c_uint64) for key in ('total', 'available', 'page_total', 'page_available',
                                          'virtual_total', 'virtual_available', 'virtual_extended')
    ]


def host_memory():
    if os.name != 'nt':
        return None
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        return None
    return {'total_bytes': memory.total, 'used_bytes': memory.total - memory.available}


def gpu_sample(index):
    try:
        result = subprocess.run(
            ['nvidia-smi', '-i', str(index),
             '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        name, load, used, total, temperature = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        try:
            degrees = int(float(temperature))
        except (ValueError, OverflowError):
            degrees = None
        return {'name': name, 'load_pct': int(load), 'used_mib': int(used), 'total_mib': int(total),
                'temperature_c': degrees}
    except (OSError, subprocess.SubprocessError, ValueError, StopIteration):
        return None


def stages_in(directory):
    stages = []
    for role in ('head', 'tail'):
        try:
            with (directory / f'{role}.json').open(encoding='utf-8-sig') as file:
                data = json.loads(file.read(MAX_NODE_BYTES))
            if isinstance(data, dict) and data.get('role') == role:
                stages.append({field: data[field] for field in STAGE_FIELDS if field in data})
        except (OSError, ValueError):
            continue
    return stages


class Node:
    def __init__(self, options):
        self.name = options.name
        self.index = options.gpu
        self.state_dir = options.state_dir
        self.sample = {'gpu': None, 'ram': None, 'sampled_at': None}
        threading.Thread(target=self.poll, name='monitor-sample', daemon=True).start()

    def poll(self):
        while True:
            self.sample = {'gpu': gpu_sample(self.index), 'ram': host_memory(), 'sampled_at': time.time()}
            time.sleep(SAMPLE_SECONDS)

    def snapshot(self):
        return {'name': self.name, 'online': True, **self.sample, 'stages': stages_in(self.state_dir)}


def fetch_peer(peer):
    name, origin = peer
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(f'{origin}/api/node', timeout=2) as response:
            data = json.loads(response.read(MAX_NODE_BYTES))
        if not isinstance(data, dict) or 'stages' not in data:
            raise ValueError('Invalid node response')
        return {**data, 'name': name, 'online': True}
    except (OSError, URLError, ValueError):
        return {'name': name, 'online': False, 'gpu': None, 'ram': None, 'stages': []}


def request_handler(node, peers, allowed, html):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_body(self, content_type, body):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data):
            self.send_body('application/json; charset=utf-8', json.dumps(data).encode('utf-8'))

        def do_GET(self):
            source = IPv4Address(self.client_address[0])
            if not source.is_loopback and source not in allowed:
                self.send_error(403)
                return
            if self.path == '/':
                self.send_body('text/html; charset=utf-8', html)
            elif self.path == '/api/node' and node is not None:
                self.send_json(node.snapshot())
            elif self.path == '/api/cluster':
                nodes = [node.snapshot()] if node is not None else []
                if peers:
                    with ThreadPoolExecutor(max_workers=len(peers)) as pool:
                        nodes.extend(pool.map(fetch_peer, peers))
                self.send_json({'nodes': nodes})
            else:
                self.send_error(404)

    return Handler


def ipv4(text):
    try:
        return IPv4Address(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError('Expected a numeric IPv4 address') from error


def peer_address(text):
    name, separator, origin = text.partition('=')
    url = urlsplit(origin)
    if (not name or not separator or url.scheme != 'http' or
            not url.hostname or url.username or url.password or url.path not in ('', '/') or url.query or url.fragment):
        raise argparse.ArgumentTypeError('Expected NAME=http://IP:PORT')
    ipv4(url.hostname)
    try:
        if not url.port:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError('The peer URL needs a valid port') from error
    return name, origin.rstrip('/')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default=socket.gethostname())
    parser.add_argument('--bind', type=ipv4, default=IPv4Address('127.0.0.1'))
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--allow-client', action='append', type=ipv4, default=[])
    parser.add_argument('--peer', action='append', type=peer_address, default=[], metavar='NAME=http://IP:PORT')
    parser.add_argument('--viewer-only', action='store_true', help='show only the configured peer nodes')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--state-dir', type=Path,
                        default=Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'StrataTunnel/monitor')
    options = parser.parse_args()
    if not 0 <= options.port <= 65535 or options.gpu < 0:
        parser.error('Invalid port or GPU index')
    if not options.bind.is_loopback and not options.allow_client:
        parser.error('A LAN bind requires at least one --allow-client address')
    if options.viewer_only and not options.peer:
        parser.error('--viewer-only requires at least one --peer')

    html = Path(__file__).with_name('monitor-dashboard.html').read_bytes()
    handler = request_handler(None if options.viewer_only else Node(options), options.peer,
                              set(options.allow_client), html)
    with ThreadingHTTPServer((str(options.bind), options.port), handler) as server:
        print(f'MONITOR http://{options.bind}:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
