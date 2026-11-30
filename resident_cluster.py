"""Manage the lifetime of the two workers used by the resident Qwen API."""

import hashlib
from pathlib import Path
import re
import runpy
import subprocess
import time
import uuid


PROJECT = Path(__file__).resolve().parent
DUAL = runpy.run_path(str(PROJECT / 'run-qwen-dual.py'))
STAGE = runpy.run_path(str(PROJECT / 'run-qwen-tcp-stage.py'))
MAX_PREFILL_BATCH = STAGE['MAX_PREFILL_BATCH']


def resident_placement(config):
    wide = config.get('prefill_batch', 0) > 512 or config.get('drafting', 'off') == 'dflash2'
    defaults = DUAL['WIDE_PREFILL_PLACEMENT'] if wide else DUAL['PLACEMENT']
    placement = {}
    for role, (cache, default_experts, gib) in defaults.items():
        fixed = config.get(f'{role}_experts', default_experts)
        gib = config.get(f'{role}_ram_gib', gib)
        if type(fixed) is not int or not 1 <= fixed <= 2600:
            raise ValueError(f'{role}_experts must be an integer from 1 to 2600')
        if type(gib) is not int or not 1 <= gib < 2**34:
            raise ValueError(f'{role}_ram_gib must be a positive integer that fits the worker budget counter')
        placement[role] = max(cache, fixed) if fixed > default_experts else cache, fixed, gib
    return placement


class Cluster:
    def __init__(self, config):
        self.config = config
        self.folder = DUAL['OUTPUT'] / uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.head = self.tail = None
        self.tail_pid = None
        self.failed = False

    def start(self):
        config = self.config
        head, tail = config['head'], config['tail']
        prefill_batch = config.get('prefill_batch', 0)
        drafting = config.get('drafting', 'off')
        if drafting not in ('off', 'dflash2'):
            raise ValueError('Resident drafting must be off or dflash2')
        placement = resident_placement(config)
        draft_common = []
        draft_head = []
        if drafting == 'dflash2':
            model = Path(config['draft_model']).resolve(strict=True)
            vocab = Path(config['draft_vocab']).resolve(strict=True)
            confidence = config.get('draft_conf', 0.7)
            if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
                raise ValueError('draft_conf must be a number between 0 and 1')
            draft_common = ['--drafter', 'dflash2', '--draft-taps', '5,15,25,35,45', '--draft-conf', str(confidence)]
            draft_head = ['--draft-model', str(model), '--draft-vocab', str(vocab)]
        DUAL['verify_table'](head['ple_table'])
        connection = DUAL['read_json'](config['connection'])
        runner = DUAL['remote']
        quote = DUAL['ps_literal']
        port = int(config['bridge_port'])
        if not 1024 <= port <= 65535:
            raise ValueError('Invalid layer bridge port')
        engines = 'strata,strata-vision,strata-dsv41,llama-server'
        shell = DUAL['checked'](['tasklist.exe', '/FO', 'CSV', '/NH'], 15)
        if any(f'"{exe}.exe"' in shell.lower() for exe in engines.split(',')):
            raise RuntimeError('Stop the 5070 model before starting the resident pair')
        remote_table = quote(tail['ple_table'])
        runner(connection, f"if (Get-Process -Name {engines} -ErrorAction SilentlyContinue) "
               "{ throw 'The 3060 is already running an inference engine' }; "
               "if (Test-Path -LiteralPath 'D:/AI/compute/state/lock.json') "
               "{ throw 'The 3060 already has an active compute queue lock' }; "
               f"if (Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue) "
               "{ throw 'The 3060 layer bridge port is already in use' }; "
               f"$p={remote_table}; $i=Get-Item -LiteralPath $p; "
               "$r=Get-Content -LiteralPath ($p+'.verified.json') -Raw | ConvertFrom-Json; "
               f"if ($i.Length -ne {DUAL['PLE_BYTES']} -or $r.bytes -ne {DUAL['PLE_BYTES']} "
               f"-or $r.sha256 -ne '{DUAL['PLE_SHA256']}' -or $r.mtime_ticks -ne $i.LastWriteTimeUtc.Ticks) "
               "{ throw 'The 3060 Q8_0 table has not been verified' }")

        profiles = DUAL['stage_profiles'](head['profile'], self.folder)
        boot = self.folder / 'model.json'
        DUAL['write_json'](boot, DUAL['make_workload'](config, [0], 1, [248046]))
        assets = {'stage.py': Path(DUAL['STAGE']), 'strata.exe': Path(config['tail_engine_file']),
                  'bridge.exe': Path(head['bridge']), 'profile.bin': profiles['tail'][0], 'model.json': boot}
        remote_dir = self.deploy(connection, assets)
        ip = config.get('bridge_ip', connection['host'])
        common = ['--run-id', self.folder.name, '--ip', ip, '--port', str(port), '--cut', str(DUAL['CUT']),
                  '--spec-width', '2' if draft_head else '1', '--request-timeout', str(DUAL['TIMEOUT']), '--require-resident-experts',
                  '--prefill-batch', str(prefill_batch), '--resident', *draft_common]
        tail_args = ['-X', 'utf8', '-u', remote_dir + '/stage.py', 'tail', *common,
                     *DUAL['stage_options'](tail | {'engine': remote_dir + '/strata.exe', 'bridge': remote_dir + '/bridge.exe',
                                                  'profile': remote_dir + '/profile.bin'}, 'tail', placement),
                     '--workload', remote_dir + '/model.json', '--output-dir', 'C:/Strata-Tunnel/resident-runs',
                     '--resident-tail']
        code = "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); $python=(Get-Command python.exe).Source; "
        code += '& $python ' + ' '.join(map(quote, tail_args)) + '; exit $LASTEXITCODE'
        ssh, flags, target = DUAL['ssh_connection'](connection)
        command = [str(ssh / 'ssh.exe'), '-T', *flags, '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                   target, *DUAL['remote_command'](code)]
        print('Loading the 3060 resident stage...', flush=True)
        self.tail = STAGE['Child'](command, self.folder / 'tail-ssh.log', stdin=True, history_limit=80)
        ready = self.tail.expect(r'RESIDENT_READY tail \d+', 360)
        self.tail_pid = int(ready.split()[-1])
        args = STAGE['parse_options'](['head', *common, *draft_head, *DUAL['stage_options'](head | {'profile': profiles['head'][0]}, 'head', placement),
                                      '--workload', str(boot), '--output-dir', str(DUAL['OUTPUT'])])
        print('Loading the 5070 resident stage...', flush=True)
        self.head = STAGE['ResidentStage'](args)
        print(f'Resident workers ready: 5070 PID {self.head.pid}, 3060 PID {self.tail_pid}', flush=True)

    def deploy(self, connection, assets):
        digests = {}
        for name, file in assets.items():
            with file.open('rb') as stream:
                digests[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        version = hashlib.sha256(''.join(digests.values()).encode('ascii')).hexdigest()[:24]
        destination = f'C:/Strata-Tunnel/resident/{version}'
        quote = DUAL['ps_literal']
        runner = DUAL['remote']
        runner(connection, f'New-Item -ItemType Directory -Path {quote(destination)} -Force | Out-Null')
        pending = []
        for name, file in assets.items():
            path = f'{destination}/{name}'
            digest = digests[name]
            check = f"$p={quote(path)}; if ((Test-Path -LiteralPath $p) -and (Get-FileHash -LiteralPath $p).Hash -eq '{digest}') {{'ok'}}"
            if runner(connection, check) != 'ok':
                pending.append((name, file, path, digest))
        if pending:
            ssh, flags, target = DUAL['ssh_connection'](connection)
            batch = ''.join(f'put "{file.as_posix()}" "{path}.part"\n' for _, file, path, _ in pending)
            subprocess.run([str(ssh / 'sftp.exe'), *flags, '-b', '-', target], input=batch,
                           text=True, encoding='utf-8', capture_output=True, timeout=120, check=True)
            for _, _, path, digest in pending:
                part = quote(path + '.part')
                runner(connection, f"if ((Get-FileHash -LiteralPath {part}).Hash -ne '{digest}') "
                       f"{{ throw 'Worker deployment checksum failed' }}; Move-Item -LiteralPath {part} -Destination {quote(path)} -Force")
        return destination

    def alive(self):
        return bool(not self.failed and self.head and self.head.alive() and self.tail and self.tail.process.poll() is None)

    def generate(self, work, emit, grid=None, embeddings=None):
        if not self.alive():
            raise RuntimeError('One of the resident workers is offline')
        try:
            result = self.head.generate(work, emit, grid, embeddings)
            if result['prefill_batches']:
                timing = self.tail.expect(rf"RESIDENT_PREFILL {result['request']} \d+", 30)
                result['tail_prefill_compute_ms'] = int(timing.split()[-1]) / 1000
            self.tail.expect(f"RESIDENT_DONE {result['request']} {result['steps']} {result['bytes']}", 30)
        except BaseException:
            self.failed = True
            raise
        result.update(head_pid=self.head.pid, tail_pid=self.tail_pid, expert_file_bytes=0)
        DUAL['write_json'](self.folder / f"request-{result['request']}.json", result)
        return result

    def close(self):
        if self.head:
            self.head.close()
        if self.tail:
            try:
                self.tail.process.stdin.close()
                self.tail.wait(8)
            except (OSError, RuntimeError, subprocess.SubprocessError):
                pass
            finally:
                self.tail.close()
