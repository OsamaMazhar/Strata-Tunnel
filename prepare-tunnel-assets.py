"""Verify the pinned Qwen files and prepare a local native model pack."""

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


def verify(path, size, sha256):
    before = path.stat()
    if before.st_size != size:
        raise ValueError(f'Unexpected file size for {path}: {before.st_size}, expected {size}')
    print(f'Verifying {path}', flush=True)
    with path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    after = path.stat()
    if digest != sha256 or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'SHA-256 mismatch or file changed during verification: {path}')
    return after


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
    parser.add_argument('--ple-table', type=Path, required=True, help='matching Q8_0 Engram file on this machine')
    args = parser.parse_args()
    root = args.model_root.absolute()
    pack = root / 'pack'
    packer = PROJECT / 'upstream/terminal/tools/iq_pack.py'
    if pack.exists():
        check_pack(pack)
    elif not packer.is_file():
        parser.error('Clone the pinned Strata upstream checkout before preparing a pack')

    shards = []
    for number, (size, digest) in enumerate(SHARDS, 1):
        name = f'Qwen3.8-Flash-Next-UD-Q4_K_XL-{number:05d}-of-00004.gguf'
        verify(root / 'gguf' / name, size, digest)
        shards.append({'name': name, 'size': size, 'sha256': digest})
    ple = verify(args.ple_table, DUAL['PLE_BYTES'], DUAL['PLE_SHA256'])
    if not pack.exists():
        with TemporaryDirectory(dir=root, prefix='tunnel-pack-') as folder:
            staging = Path(folder) / 'pack'
            subprocess.run([sys.executable, str(packer), '--gguf', str(root / 'gguf' / shards[0]['name']),
                            '--out', str(staging), '--compat-bf16'], check=True)
            check_pack(staging)
            staging.rename(pack)

    receipt = {'bytes': DUAL['PLE_BYTES'], 'sha256': DUAL['PLE_SHA256']}
    if args.role == 'head':
        receipt['mtime_ns'] = ple.st_mtime_ns
    else:
        receipt['mtime_ticks'] = FILETIME_EPOCH + ple.st_mtime_ns // 100
    DUAL['write_json'](Path(str(args.ple_table) + '.verified.json'), receipt)
    DUAL['write_json'](root / 'pack-receipt.json', {'revision': DUAL['REVISION'], 'shards': shards})
    print(f'Prepared {args.role} assets at {root}')


if __name__ == '__main__':
    main()
