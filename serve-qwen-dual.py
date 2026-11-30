"""Serve the fixed two-host Qwen profile through Strata's OpenAI-compatible API."""

import argparse
import hashlib
import msvcrt
import os
from pathlib import Path
import queue
import runpy
import struct
import tempfile
import threading
import time

from resident_cluster import Cluster, MAX_PREFILL_BATCH, resident_placement


PROJECT = Path(__file__).resolve().parent
DUAL = runpy.run_path(str(PROJECT / 'run-qwen-dual.py'))
OUTPUT = DUAL['OUTPUT']
CONTEXT = DUAL['CONTEXT']
MODEL_ID = 'qwen3.8-flash-next-q4-k-xl-v31-q8-0-dual-vision'
PROJECTOR_BYTES = 907_542_944
PROJECTOR_SHA256 = '2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355'
IMAGE_PAD = 248056
EMBEDDING_WIDTH = 2560
DEFAULT_OUTPUT = 8192
MAX_OUTPUT = 16_384


def build_grid(ids, embeddings, destination):
    positions = [index for index, token in enumerate(ids) if token == IMAGE_PAD]
    grids = []
    rows_total = 0
    with Path(embeddings).open('rb') as source:
        while header := source.read(20):
            if len(header) != 20 or len(grids) >= 64:
                raise ValueError('Invalid vision embeddings header or image count')
            magic, rows, nx, ny, width = struct.unpack('<4s4I', header)
            end = rows_total + rows
            if (magic != b'SVE1' or width != EMBEDDING_WIDTH or not 1 <= rows <= 16_384
                    or nx * ny != rows or end > len(positions)):
                raise ValueError('Image embeddings do not match the prompt or model')
            start = positions[rows_total]
            if start + rows >= len(ids) or positions[end - 1] != start + rows - 1:
                raise ValueError('An image requires contiguous image tokens followed by text or an end marker')
            digest = hashlib.sha256()
            remaining = rows * width * 4
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError('Truncated vision embeddings')
                digest.update(block)
                remaining -= len(block)
            grids.append(struct.pack('<III', start, nx, ny) + digest.digest())
            rows_total = end
    if not grids or rows_total != len(positions):
        raise ValueError('The prompt and vision embeddings have different image token counts')
    destination.write_bytes(struct.pack('<4sII', b'VPL2', len(ids), len(grids)) + b''.join(grids))


class DualEngine:
    max_context = CONTEXT
    last = None
    batch = 0
    reused = 0

    def __init__(self, cluster, eos, hold_key, vision_enabled):
        self.cluster, self.eos, self.hold_key = cluster, eos, hold_key
        self.info = {'version': 'strata-tunnel-resident', 'images': int(vision_enabled), 'hold': 'hold',
                     'head_pid': cluster.head.pid, 'tail_pid': cluster.tail_pid, 'requests_served': 0}

    def alive(self):
        return self.cluster.alive()

    @property
    def progress(self):
        stage = self.cluster.head.status.data
        processed = stage.get('prompt_tokens_processed')
        if stage.get('phase') == 'prefilling' and processed is not None:
            return processed, stage['prompt_tokens']
        return None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        from serve.server import EngineDied

        max_new = min(max_new, MAX_OUTPUT)
        budget, close = (sampling or {}).get(self.hold_key, (0, None))
        budget = min(int(budget), max_new - 1)
        work = DUAL['make_workload'](self.cluster.config, ids, max_new, self.eos, budget, close)
        if cancel.is_set():
            return
        items = queue.SimpleQueue()
        temp = tempfile.TemporaryDirectory(prefix='vision-', dir=self.cluster.folder) if embeddings else None
        grid = Path(temp.name) / 'grid.bin' if temp else None
        try:
            if grid:
                build_grid(ids, embeddings, grid)
        except BaseException:
            temp.cleanup()
            raise

        def request():
            try:
                self.last = self.cluster.generate(work, items.put, grid, embeddings)
                self.reused = self.last['reused']
                self.info['requests_served'] = self.last['request']
            except Exception as error:
                print(f'Dual request {self.cluster.folder.name} failed: {error}', flush=True)
                items.put(EngineDied(f'Dual request failed. See {self.cluster.folder.name}: {error}'))
            finally:
                items.put(StopIteration)

        thread = threading.Thread(target=request, name='dual-api-request')
        thread.start()
        try:
            while not cancel.is_set():
                try:
                    event = items.get(timeout=2)
                except queue.Empty:
                    yield None
                    continue
                if event is StopIteration:
                    break
                if isinstance(event, Exception):
                    raise event
                yield event
        finally:
            # Strata owns the encoded file until this generator closes. The worker uses it during startup.
            thread.join()
            if temp:
                temp.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8080, help='loopback upstream port for the existing LAN bridge')
    parser.add_argument('--prefill-batch', type=int, help='text and image prefill rows per batch (0 for serial), overriding the config')
    parser.add_argument('--drafting', choices=('off', 'dflash2'), help='override the resident text draft mode')
    parser.add_argument('--draft-conf', type=float, help='minimum cumulative DFlash2 confidence (default 0.7)')
    parser.add_argument('--vision', action=argparse.BooleanOptionalAction, default=None,
                        help='enable configured vision assets or start a text-only API with --no-vision')
    for role in ('head', 'tail'):
        parser.add_argument(f'--{role}-experts', type=int, help=f'fixed number of {role} GPU experts')
        parser.add_argument(f'--{role}-ram-gib', type=int, help=f'RAM budget in GiB for the {role} experts')
    args = parser.parse_args()
    config = DUAL['read_json'](args.config)
    prefill_batch = config.get('prefill_batch', 0) if args.prefill_batch is None else args.prefill_batch
    if type(prefill_batch) is not int or not (prefill_batch == 0 or 2 <= prefill_batch <= MAX_PREFILL_BATCH):
        parser.error(f'--prefill-batch must be 0 (serial) or between 2 and {MAX_PREFILL_BATCH}')
    config['prefill_batch'] = prefill_batch
    for key in ('drafting', 'draft_conf', 'head_experts', 'tail_experts', 'head_ram_gib', 'tail_ram_gib'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    drafting = config.get('drafting', 'off')
    vision_settings = config.get('vision') if args.vision is not False else None
    if args.vision is True and vision_settings is None:
        parser.error('--vision requires a vision section in the config')
    try:
        placement = resident_placement(config)
    except ValueError as error:
        parser.error(str(error))
    head = config['head']
    DUAL['verify_table'](head['ple_table'])
    tokenizer, vocab, template = DUAL['load_tokenizer'](head['model_root'])
    from serve.server import HOLD_KEY, Service, Vision, serve

    vision = None
    if (settings := vision_settings) is not None:
        mmproj = Path(settings['mmproj'])
        with mmproj.open('rb') as stream:
            if mmproj.stat().st_size != PROJECTOR_BYTES or hashlib.file_digest(stream, 'sha256').hexdigest() != PROJECTOR_SHA256:
                raise RuntimeError('The vision projector does not match Qwen v31')
        if not Path(settings['exe']).is_file() or not Path(settings['model']).is_file():
            raise RuntimeError('The 5070 is missing the image encoder or tokenizer GGUF')
        env = os.environ.copy()
        env['PATH'] = head['runtime_dir'] + os.pathsep + env['PATH']
        vision = Vision(settings | {'gpu': False, 'elastic': True}, env=env, lazy=True)
    cluster = Cluster(config)
    state_path = args.config.with_name('tunnel-service.json')
    marker = args.config.with_name(f'tunnel-stop-{cluster.folder.name}')
    httpd = service = None

    def state(phase, **data):
        temporary = state_path.with_name(f'{state_path.name}.{os.getpid()}.tmp')
        DUAL['write_json'](temporary, {'state': phase, 'pid': os.getpid(), 'run_id': cluster.folder.name,
                                      'log_dir': str(cluster.folder), 'prefill_batch': prefill_batch,
                                      'drafting': drafting, 'vision': vision is not None, **data})
        temporary.replace(state_path)

    with (OUTPUT / '.dual-q8.lock').open('a+b') as lock:
        failure = None
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if vision:
                vision.shutdown()
            raise RuntimeError('The fixed dual-machine profile is already in use') from error
        try:
            state('loading')
            print(f'Prefill batch: {prefill_batch or "serial"}', flush=True)
            print(f'Vision: {"on" if vision else "off"}', flush=True)
            print(f'Text drafting: {drafting}', flush=True)
            for role, (_, fixed, gib) in placement.items():
                print(f'{role}: {fixed} GPU experts, {gib} GiB expert RAM budget', flush=True)
            cluster.start()
            engine = DualEngine(cluster, {vocab['<|im_end|>'], vocab['<|endoftext|>']}, HOLD_KEY, vision is not None)
            service = Service(engine, tokenizer, template, MODEL_ID, vision, sampling_defaults={'temperature': 0})
            service.shared = {'max_tokens': DEFAULT_OUTPUT, 'temperature': 0}
            service.offline = True
            service.max_queue = 1
            service.gpu_index = 0
            service.terminal_topology_mode = 'two hosts, fixed 31/17 split'
            httpd = serve(service, host='127.0.0.1', port=args.port)
            state('ready', head_pid=cluster.head.pid, tail_pid=cluster.tail_pid)
            print(f'Dual API ready at http://127.0.0.1:{httpd.server_address[1]}/v1', flush=True)
            while cluster.alive() and not marker.exists():
                time.sleep(0.5)
            if not marker.exists():
                raise RuntimeError('A resident worker exited. Check the service logs.')
            state('stopping')
            with service.admission_changed:
                service.draining = True
                while service.admission_reserved and cluster.alive():
                    service.admission_changed.wait(timeout=1)
        except KeyboardInterrupt:
            state('stopping')
        except Exception as error:
            failure = str(error)
            raise
        finally:
            if httpd:
                httpd.shutdown()
                httpd.server_close()
            cluster.close()
            if vision:
                vision.shutdown()
            marker.unlink(missing_ok=True)
            if failure:
                state('failed', error=failure)
            else:
                state('stopped')


if __name__ == '__main__':
    main()
