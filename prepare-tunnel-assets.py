"""Verify model GGUF shards (pinned Qwen Q4_K_XL v31 or --generic) and prepare a local native Strata pack."""

import argparse
import hashlib
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parent
DUAL = runpy.run_path(str(PROJECT / 'run-qwen-dual.py'))
SHARDS = (
    (10_946_618, 'acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858'),
    (49_720_539_552, '45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4'),
    (32_803_030_176, '8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82'),
    (28_800_138_432, '5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36'),
)
FILETIME_EPOCH = 116_444_736_000_000_000


def hash_and_verify(path, expected_size=None, expected_sha256=None):
    before = path.stat()
    if expected_size is not None and before.st_size != expected_size:
        raise ValueError(f'Unexpected file size for {path}: {before.st_size}, expected {expected_size}')
    print(f'Hashing {path}', flush=True)
    with path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'File changed during verification: {path}')
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f'SHA-256 mismatch for {path}: got {digest}, expected {expected_sha256}')
    return after, digest


def check_pack(pack):
    for name in ('dense.bin', 'index.txt', 'native_experts.txt', 'tokenizer/vocab.json',
                 'tokenizer/merges.txt', 'tokenizer/tokenizer.json', 'tokenizer/token_type.json',
                 'tokenizer/chat_template.jinja'):
        file = pack / name
        if not file.is_file() or file.stat().st_size == 0:
            raise ValueError(f'Incomplete pack: {file}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=('head', 'tail'), required=True, help='format of the local Engram receipt')
    parser.add_argument('--model-root', type=Path, required=True, help='directory containing the gguf subdirectory')
    parser.add_argument('--ple-table', type=Path, help='optional standalone Engram/PLE GGUF on this machine')
    parser.add_argument('--generic', action='store_true',
                        help='discover and hash whatever GGUF shards exist in MODEL_ROOT/gguf instead of enforcing pinned Q4_K_XL v31')
    parser.add_argument('--revision', help='optional revision label stored in pack-receipt.json (for --generic)')
    args = parser.parse_args()
    if not args.generic and args.ple_table is None:
        parser.error('--ple-table is required unless --generic is passed')

    root = args.model_root.absolute()
    pack = root / 'pack'
    packer = PROJECT / 'upstream/terminal/tools/iq_pack.py'
    if pack.exists():
        check_pack(pack)
    elif not packer.is_file():
        parser.error('Clone the pinned Strata upstream checkout before preparing a pack')

    shards = []
    if args.generic:
        gguf_files = sorted((root / 'gguf').glob('*.gguf'))
        if not gguf_files:
            parser.error(f'No .gguf shards found under {root / "gguf"}')
        for file in gguf_files:
            stat, digest = hash_and_verify(file)
            shards.append({'name': file.name, 'size': stat.st_size, 'sha256': digest})
        revision = args.revision or hashlib.sha256(''.join(s['sha256'] for s in shards).encode('ascii')).hexdigest()
    else:
        for number, (size, digest) in enumerate(SHARDS, 1):
            name = f'Qwen3.8-Flash-Next-UD-Q4_K_XL-{number:05d}-of-00004.gguf'
            hash_and_verify(root / 'gguf' / name, size, digest)
            shards.append({'name': name, 'size': size, 'sha256': digest})
        revision = DUAL['REVISION']

    if args.ple_table is not None:
        exp_bytes = None if args.generic else DUAL['PLE_BYTES']
        exp_sha = None if args.generic else DUAL['PLE_SHA256']
        ple, ple_digest = hash_and_verify(args.ple_table, exp_bytes, exp_sha)
        receipt = {'bytes': ple.st_size, 'sha256': ple_digest}
        if args.role == 'head':
            receipt['mtime_ns'] = ple.st_mtime_ns
        else:
            receipt['mtime_ticks'] = FILETIME_EPOCH + ple.st_mtime_ns // 100
        DUAL['write_json'](Path(str(args.ple_table) + '.verified.json'), receipt)

    if not pack.exists():
        with TemporaryDirectory(dir=root, prefix='tunnel-pack-') as folder:
            staging = Path(folder) / 'pack'
            subprocess.run([sys.executable, str(packer), '--gguf', str(root / 'gguf' / shards[0]['name']),
                            '--out', str(staging), '--compat-bf16'], check=True)
            check_pack(staging)
            staging.rename(pack)

    DUAL['write_json'](root / 'pack-receipt.json', {'revision': revision, 'shards': shards})
    print(f'Prepared {args.role} assets at {root}')


if __name__ == '__main__':
    main()
