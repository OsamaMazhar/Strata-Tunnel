"""Run one real Qwen layer worker and its local TCP bridge endpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import socket
import subprocess
import threading
import time


ROW_BYTES = 51216
DEFAULT_CUT = 24
LAYERS = 48
PROJECT = Path(__file__).resolve().parent
IQ3_REFERENCE = PROJECT / 'references/iq3-xxs-v31-greedy.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


class StageStatus:
    """Publish the latest stage state without giving the monitor process control."""

    def __init__(self, options, layer_range):
        self.path = options.monitor_state_dir / f'{options.role}.json'
        self.data = {'run_id': options.run_id, 'role': options.role, 'layer_range': layer_range,
                     'model': options.model_root.name, 'requested_tokens': None, 'generated_tokens': 0,
                     'draft': options.drafter if options.spec_width > 1 else 'off'}
        self.last_write = 0.0

    def update(self, phase=None, **data):
        self.data.update(data)
        if phase is not None:
            self.data['phase'] = phase
        now = time.monotonic()
        if phase is None and now - self.last_write < 0.5:
            return
        self.last_write = now
        self.data['updated_at'] = time.time()
        temporary = self.path.with_name(f'{self.path.name}.{os.getpid()}.tmp')
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(self.data) + '\n', encoding='utf-8')
            temporary.replace(self.path)
        except OSError:
            # Telemetry is optional. A locked or unavailable state directory must not interrupt inference.
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


class Child:
    def __init__(self, argv, log_path, env=None, stdin=False):
        self.events = queue.Queue()
        self.lines = []
        self.process = subprocess.Popen(
            argv, env=env, stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.reader = threading.Thread(target=self.read_lines, args=(log_path,), daemon=True)
        self.reader.start()

    def read_lines(self, log_path):
        try:
            with log_path.open('w', encoding='utf-8', buffering=1) as log:
                for raw in self.process.stdout:
                    received_at = time.perf_counter()
                    log.write(raw)
                    line = raw.rstrip()
                    self.lines.append(line)
                    self.events.put((received_at, line))
        finally:
            self.events.put((time.perf_counter(), None))

    def next_line(self, deadline, bridge=None):
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise RuntimeError(f'Process {self.process.pid} timed out. Last output: {self.lines[-4:]}')
            if bridge and bridge.process.poll() not in (None, 0):
                raise RuntimeError(f'Bridge exited during inference: {bridge.lines[-4:]}')
            try:
                received_at, line = self.events.get(timeout=min(remaining, 1) if bridge else remaining)
                break
            except queue.Empty:
                continue
        if line is None:
            raise RuntimeError(f'Process {self.process.pid} exited before its marker. Last output: {self.lines[-4:]}')
        return received_at, line

    def expect(self, pattern, timeout, bridge=None):
        deadline = time.perf_counter() + timeout
        while True:
            _, line = self.next_line(deadline, bridge)
            if re.fullmatch(pattern, line):
                return line

    def wait(self, timeout):
        code = self.process.wait(timeout=timeout)
        self.reader.join(timeout=5)
        if code:
            raise RuntimeError(f'Process {self.process.pid} exited {code}. Last output: {self.lines[-4:]}')

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=10)
        self.reader.join(timeout=5)


def worker_args(options, reference):
    root = options.model_root
    receipt = read_json(root / 'pack-receipt.json')
    if receipt['revision'] != reference['model_revision']:
        raise RuntimeError('Model revision differs from the reference')
    for shard in receipt['shards']:
        path = root / 'gguf' / Path(shard['name']).name
        if not path.is_file() or path.stat().st_size != shard['size']:
            raise RuntimeError(f'Missing model shard or incorrect size: {path}')

    values = {
        '--pack': root / 'pack',
        '--expert-profile': options.profile,
        '--resident-budget-gib': str(options.resident_gib),
        '--expert-cache': str(options.expert_slots),
        '--pool-workers': '2',
        '--prefill': '64',
    }
    args = reference['common_args'][:]
    if options.spec_width > 1:
        values['--spec'] = str(options.spec_width)
    if options.spec_width == 2 and not any(key in args for key in ('--spec-split', '--no-spec-split')):
        args.append('--spec-split')
    for key in ('--native', '--ple-gguf'):
        values[key] = root / 'gguf' / Path(args[args.index(key) + 1]).name
    for key, value in values.items():
        args[args.index(key) + 1] = str(value)
    for path in (root / 'pack' / 'dense.bin', root / 'pack' / 'index.txt', options.profile):
        if not path.is_file():
            raise RuntimeError(f'Missing worker input: {path}')
    return args


def run_stage(options):
    reference = read_json(options.workload or options.reference)
    expected_arm = None
    expected = None
    prompt = reference['prompt_ids']
    count = reference['requested_tokens']
    control = ''
    if reference['version'] != '0.1.69' or type(count) is not int or count < 2:
        raise RuntimeError('Use a v0.2.22 request with at least two output tokens')
    if options.workload:
        eos = reference['eos_ids']
        if not eos or any(type(token) is not int or token < 0 for token in eos):
            raise RuntimeError('A workload needs an array of EOS token IDs')
        budget = reference.get('reasoning_budget_tokens', 0)
        if type(budget) is not int or not 0 <= budget < count:
            raise RuntimeError('Invalid workload reasoning budget')
        if budget:
            closing_token = reference['reasoning_close_token']
            if type(closing_token) is not int or closing_token < 0:
                raise RuntimeError('Invalid closing token for the reasoning budget')
            control += f'hold={budget}:{closing_token} '
        control += 'eos=' + ','.join(map(str, eos)) + ' '
    else:
        expected_arm = reference.get('expected_arm', 'unsplit')
        if expected_arm not in ('unsplit', 'lan_serial'):
            raise RuntimeError('Expected a token reference from an unsplit or serial TCP run')
        expected = reference['arms'][expected_arm]['tokens']
        if reference['status'] != 'match' or count != len(expected):
            raise RuntimeError('Use a reference with a complete list of greedy output tokens')
    args = worker_args(options, reference)
    head = options.role == 'head'
    begin, end = (0, options.cut) if head else (options.cut, LAYERS)
    steps = len(prompt) + count - 1
    env = {key: value for key, value in os.environ.items() if not key.startswith('STRATA_')}
    env.update(reference['environment'])
    env.update(STRATA_TUNNEL_RUN=options.run_id, STRATA_TUNNEL_ROLE=options.role, STRATA_TUNNEL_CUT=str(options.cut),
               STRATA_TUNNEL_CACHE_SCOPE='stage', STRATA_TUNNEL_MEMORY_SCOPE='stage', CUDA_VISIBLE_DEVICES='0')
    if options.spec_width > 1:
        if options.drafter == 'dflash2':
            env['STRATA_TUNNEL_DRAFT_TAPS'] = options.draft_taps
            if head:
                args.extend(['--draft', 'dflash2', '--draft-model', str(options.draft_model),
                             '--mtp-draft-vocab', str(options.draft_vocab), '--draft-fallback', 'none',
                             '--draft-cap', str(options.spec_width), '--draft-conf', str(options.draft_conf)])
        else:
            env['STRATA_TUNNEL_DRAFT_MTP'] = '1'
            if head:
                args.extend(['--mtp', str(options.mtp_runtime),
                             '--mtp-window', args[args.index('--max-context') + 1],
                             '--spec-min-p', str(options.draft_conf)])
    env['PATH'] = str(options.runtime_dir) + os.pathsep + env['PATH']
    device = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=name,pci.bus_id,driver_version',
                                      '--format=csv,noheader'], encoding='utf-8').strip()

    folder = options.output_dir / options.run_id / options.role
    folder.mkdir(parents=True)
    status = StageStatus(options, [begin, end])
    status.update('starting', requested_tokens=count if head else None, prompt_tokens=len(prompt),
                  context_tokens=int(args[args.index('--max-context') + 1]),
                  reasoning_budget_tokens=reference.get('reasoning_budget_tokens', 0) if options.workload else 0)
    with options.engine.open('rb') as binary, options.profile.open('rb') as profile:
        report = {'status': 'running', 'run_id': options.run_id, 'role': options.role, 'host': socket.gethostname(),
                  'gpu': device, 'model_revision': reference['model_revision'],
                  'engine_sha256': hashlib.file_digest(binary, 'sha256').hexdigest(),
                  'profile_sha256': hashlib.file_digest(profile, 'sha256').hexdigest(), 'worker_args': args,
                  'layer_range': [begin, end], 'spec_width': options.spec_width, 'reference_arm': expected_arm,
                  'prompt_tokens': len(prompt), 'requested_tokens': count}
    if options.workload:
        report.update(reasoning_effort=reference.get('reasoning_effort'),
                      reasoning_budget_tokens=reference.get('reasoning_budget_tokens', 0))
    bridge = worker = None
    try:
        operation = 'tcp-connect' if head else 'tcp-listen'
        bridge = Child([str(options.bridge), operation, options.run_id, str(options.port), options.ip], folder / 'bridge.log')
        if head:
            bridge.expect('BRIDGE_READY', 30)
        else:
            print(bridge.expect(r'BRIDGE_LISTENING \d+', 15), flush=True)

        worker = Child([str(options.engine), *args], folder / 'worker.log', env, stdin=head)
        pid = worker.process.pid
        marker = f'SHM_READY {options.role} {pid} {begin} {end} {ROW_BYTES}'
        print(worker.expect(marker, 300, bridge), flush=True)
        for line in worker.lines:
            inventory = re.fullmatch(r'SHM_CACHE (\d+) \d+ (\d+) \d+ (\d+)', line)
            if inventory:
                own_gpu, own_ram, ram_bytes = map(int, inventory.groups())
                status.data.update(expert_gpu_slots=own_gpu, expert_ram_slots=own_ram, expert_ram_bytes=ram_bytes)
                break
        status.update('prefilling' if head else 'ready')
        tokens, elapsed = [], []
        if head:
            token_ids = ','.join(map(str, prompt))
            started_at = time.perf_counter()
            worker.process.stdin.write(f'GEN {count} temperature=0 {control}{token_ids}\n')
            worker.process.stdin.close()
        done_pattern = rf'SHM_DONE {options.role} {pid} {begin} {end} {end - begin} (\d+) (\d+)'
        deadline = time.perf_counter() + (options.request_timeout or (300 if head else 600))
        while True:
            received_at, line = worker.next_line(deadline, bridge)
            match = re.fullmatch(r'T (\d+)', line)
            if head and match:
                tokens.append(int(match[1]))
                elapsed.append(received_at - started_at)
                span = elapsed[-1] - elapsed[0]
                status.update('decoding' if len(tokens) == 1 else None, generated_tokens=len(tokens),
                              ttft_ms=1000 * elapsed[0],
                              decode_tokens_s=(len(tokens) - 1) / span if span > 0 else None)
            completion = re.fullmatch(done_pattern, line)
            if completion:
                done = line
                break
        worker.wait(25)
        bridge.wait(25)
        observed_steps, logical_bytes = map(int, completion.groups())
        if logical_bytes != observed_steps * ROW_BYTES or not len(prompt) <= observed_steps <= steps:
            raise RuntimeError('Invalid committed position count')
        if not options.workload and observed_steps != steps:
            raise RuntimeError('Parity reference ended before its requested length')
        steps = observed_steps
        generated = steps - len(prompt) + 1
        report['generated_tokens'] = generated
        activation_bytes = steps * ROW_BYTES
        if options.spec_width > 1:
            stats = [line for line in worker.lines if line.startswith('SHM_SPEC ')]
            if len(stats) != 1:
                raise RuntimeError('Missing speculative verification counts')
            windows, proposed, accepted, activation_bytes, feedback_bytes = map(int, stats[0].split()[1:])
            if not 0 < windows <= steps or accepted != steps - windows or accepted > proposed:
                raise RuntimeError('Inconsistent speculative verification counts')
            if f'BRIDGE_FEEDBACK {feedback_bytes}' not in bridge.lines:
                raise RuntimeError('Verifier feedback byte totals differ from the worker')
            report.update(draft=options.drafter, draft_host='head', target_windows=windows, drafts_proposed=proposed,
                          drafts_accepted=accepted, draft_conf=options.draft_conf, reverse_payload_bytes=feedback_bytes)
        forwarded = f'BRIDGED {steps} {activation_bytes}'
        if forwarded not in bridge.lines:
            raise RuntimeError('Bridge frame or byte totals differ from the worker')
        cache = [line for line in worker.lines if line.startswith('SHM_CACHE ')]
        inventory = re.fullmatch(r'SHM_CACHE ([1-9]\d*) 0 ([1-9]\d*) 0 (\d+)', cache[0]) if len(cache) == 1 else None
        if not inventory:
            raise RuntimeError('Worker expert cache was not restricted to its own layers')
        gpu_slots, ram_slots, ram_bytes = map(int, inventory.groups())
        counters = [line for line in worker.lines if line.startswith('SHM_FILE_BYTES ')]
        read_bytes = list(map(int, counters[0].split()[1:])) if len(counters) == 1 else []
        if len(read_bytes) != steps:
            raise RuntimeError('Worker expert I/O count does not cover every position')
        report.update(worker_summary=done, bridge_summary=forwarded, expert_cache=cache[0],
                      expert_gpu_slots=gpu_slots, expert_ram_slots=ram_slots, expert_ram_bytes=ram_bytes,
                      expert_file_bytes=sum(read_bytes), expert_decode_file_bytes=sum(read_bytes[len(prompt):]),
                      forward_payload_bytes=activation_bytes)
        vram = [line for line in worker.lines if line.startswith('SHM_VRAM ')]
        if len(vram) == 1:
            report['vram_free_bytes_at_ready'], report['vram_total_bytes'] = map(int, vram[0].split()[1:])
        if options.require_resident_experts and (gpu_slots + ram_slots != (end - begin) * 512 or sum(read_bytes)):
            raise RuntimeError('Stage did not keep every owned expert in VRAM or RAM')
        if head:
            report['tokens'] = tokens
            if len(tokens) != generated:
                raise RuntimeError('Output token count differs from the committed position count')
            report.update(ttft_ms=1000 * elapsed[0],
                          decode_tokens_s=(generated - 1) / (elapsed[-1] - elapsed[0]) if generated > 1 else None)
            if options.workload:
                outcomes = [re.fullmatch(r'SHM_GENERATION (\d+) (\d+) ([01]) (eos|length)', line)
                            for line in worker.lines if line.startswith('SHM_GENERATION ')]
                if len(outcomes) != 1 or not outcomes[0] or int(outcomes[0][1]) != generated:
                    raise RuntimeError('Missing workload completion counters')
                report.update(reasoning_tokens=int(outcomes[0][2]), reasoning_forced=outcomes[0][3] == '1',
                              finish_reason=outcomes[0][4])
            else:
                report['expected'] = expected
            if expected is not None and tokens != expected:
                mismatch = next((i for i, pair in enumerate(zip(tokens, expected), 1) if pair[0] != pair[1]), None)
                raise RuntimeError(f'Token parity failed, first differing position {mismatch}; received {len(tokens)} of {count}')
        report['status'] = 'complete' if options.workload else 'match'
    except Exception as error:
        report.update(status='error', error=str(error))
        raise
    finally:
        for child in (worker, bridge):
            if child:
                child.close()
        metrics = ('expert_gpu_slots', 'expert_ram_slots', 'expert_ram_bytes', 'expert_file_bytes',
                   'drafts_proposed', 'drafts_accepted', 'ttft_ms', 'decode_tokens_s',
                   'forward_payload_bytes', 'reverse_payload_bytes')
        status.update({'match': 'verified', 'complete': 'complete'}.get(report['status'], 'failed'),
                      **{key: report[key] for key in metrics if key in report})
        path = folder / 'stage.json'
        path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print('STAGE_REPORT ' + str(path), flush=True)
    print(json.dumps(report), flush=True)


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('head', 'tail'))
    parser.add_argument('--preset', choices=('iq3-dflash2',), help='validated full-resident IQ3 DFlash2 configuration')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--ip', default='127.0.0.1', help='exact numeric IPv4 to bind or connect')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--cut', type=int, default=DEFAULT_CUT, help='first Flash-Next layer on the tail')
    parser.add_argument('--expert-slots', type=int)
    parser.add_argument('--resident-gib', type=float)
    parser.add_argument('--require-resident-experts', action='store_true')
    parser.add_argument('--spec-width', type=int, help='1 disables drafting, 2–8 sets the verifier window')
    parser.add_argument('--drafter', choices=('dflash2', 'mtp'), default='dflash2')
    parser.add_argument('--draft-taps', help="ordered tap layer IDs from the same DFlash2 pack")
    parser.add_argument('--draft-model', type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument('--draft-vocab', type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument('--mtp-runtime', type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument('--draft-conf', type=float, default=0.7)
    for option in ('engine', 'bridge', 'model-root', 'runtime-dir', 'profile'):
        parser.add_argument('--' + option, type=lambda value: Path(value).resolve(strict=True), required=True)
    request = parser.add_mutually_exclusive_group()
    request.add_argument('--reference', type=lambda value: Path(value).resolve(strict=True))
    request.add_argument('--workload', type=lambda value: Path(value).resolve(strict=True),
                         help='run a greedy request with EOS and thinking budget, without assuming reference tokens')
    parser.add_argument('--request-timeout', type=int, help='wall-clock time allowed for prompt ingestion and generation')
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'artifacts/qwen-tcp-relay')
    parser.add_argument('--monitor-state-dir', type=Path,
                        default=Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'StrataTunnel/monitor')
    options = parser.parse_args()
    preset = options.preset == 'iq3-dflash2'
    if options.expert_slots is None:
        options.expert_slots = 2400 if preset else 640
    if options.resident_gib is None:
        options.resident_gib = 25 if preset else 10
    if options.spec_width is None:
        options.spec_width = 2 if preset else 1
    if preset:
        options.require_resident_experts = True
        if not options.workload:
            options.reference = options.reference or IQ3_REFERENCE
        if options.spec_width > 1 and options.drafter == 'dflash2':
            options.draft_taps = options.draft_taps or '5,15,25,35,45'
    if not options.workload and (options.reference is None or not options.reference.is_file()):
        parser.error('Use --reference FILE or the bundled reference in --preset iq3-dflash2')
    if options.workload and (not options.workload.is_file() or options.spec_width != 1):
        parser.error('--workload requires a file and serial verification (--spec-width 1)')
    if options.request_timeout is not None and options.request_timeout <= 0:
        parser.error('--request-timeout must be positive')
    if not re.fullmatch(r'[0-9a-fA-F]{32}', options.run_id):
        parser.error('--run-id must be 32 hexadecimal digits')
    if not 0 <= options.port <= 65535 or (options.role == 'head' and not options.port):
        parser.error('Invalid TCP port, or missing head --port')
    if not 2 <= options.cut < LAYERS:
        parser.error(f'--cut must be between 2 and {LAYERS - 1}')
    if not 1 <= options.expert_slots <= 2600:
        parser.error('--expert-slots must be between 1 and 2600')
    if not 1 <= options.resident_gib < 2**34:
        parser.error('--resident-gib must be at least 1 and fit the engine byte counter')
    if not 1 <= options.spec_width <= 8 or not 0 <= options.draft_conf <= 1:
        parser.error('Invalid --spec-width or --draft-conf')
    has_dflash_files = options.draft_model is not None or options.draft_vocab is not None
    has_draft_files = has_dflash_files or options.mtp_runtime is not None
    if options.spec_width > 1:
        if options.role == 'tail' and has_draft_files:
            parser.error('Only the head loads draft weights and vocabulary')
        if options.drafter == 'dflash2':
            if options.mtp_runtime or not re.fullmatch(r'\d+(?:,\d+)*', options.draft_taps or ''):
                parser.error('DFlash2 needs --draft-taps from the draft pack on both hosts')
            if options.role == 'head' and not (options.draft_model and options.draft_vocab):
                parser.error('The DFlash2 head requires --draft-model and --draft-vocab')
        else:
            if options.draft_taps or has_dflash_files:
                parser.error('MTP uses --mtp-runtime on the head')
            if options.role == 'head' and not (options.mtp_runtime and options.mtp_runtime.is_dir()):
                parser.error('The MTP head requires --mtp-runtime')
    elif options.draft_taps or has_draft_files:
        parser.error('Draft options require --spec-width of at least 2')
    return options


if __name__ == '__main__':
    run_stage(parse_options())
