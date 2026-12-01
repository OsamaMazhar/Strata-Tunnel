"""Copy a Windows sparse Hy4 tail pack from a verified full pack."""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile


SECTION = struct.Struct('<QQ32sIIQ')
EXPERT = struct.Struct('<HBBHHQIIII')
BLOCK = 4 << 20


def tail_extents(source, size, cut):
    header = source.read(4096)
    if len(header) != 4096 or header[:8] != b'STRATA\x00\x01':
        raise ValueError('Expected a Hy4 v1.0 Strata pack')
    sections = [SECTION.unpack_from(header, 16 + i * SECTION.size) for i in range(6)]
    if [section[3] for section in sections] != list(range(6)):
        raise ValueError('Unexpected Strata section directory')
    offset, length = sections[3][:2]
    weights, length_weights = sections[4][:2]
    if not (length == 41 * 512 * EXPERT.size and 4096 <= offset < offset + length <= weights
            and weights + length_weights <= size):
        raise ValueError('Expected the 42-layer Hy4 expert layout')
    source.seek(offset)
    entries = list(EXPERT.iter_unpack(source.read(length)))
    if len(entries) != 41 * 512:
        raise ValueError('Truncated expert directory')
    boundary = (cut - 1) * 512
    start = min(entry[5] for entry in entries[boundary:])
    if (start <= 0 or any(entry[5] + entry[6] > start for entry in entries[:boundary])
            or any(entry[5] + entry[6] > length_weights for entry in entries[boundary:])):
        raise ValueError('Expert bodies are not grouped by layer')
    return [(0, weights), (weights + start, size - weights - start)]


def mark_sparse(file):
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(file.fileno()))
    returned = ctypes.c_uint32()
    if not kernel.DeviceIoControl(handle, 0x000900c4, None, 0, None, 0, ctypes.byref(returned), None):
        raise ctypes.WinError(ctypes.get_last_error())


def copy_extents(file, extents, destination=None):
    digest = hashlib.sha256()
    for offset, length in extents:
        file.seek(offset)
        if destination is not None:
            destination.seek(offset)
        while length:
            block = file.read(min(BLOCK, length))
            if not block:
                raise EOFError('Truncated sparse extent')
            digest.update(block)
            if destination is not None:
                destination.write(block)
            length -= len(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='complete original Hy4 .strata pack')
    parser.add_argument('destination', type=Path, help='new file on a Windows sparse-capable volume')
    parser.add_argument('--cut', type=int, choices=range(2, 42), default=28, metavar='LAYER')
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('the sparse pack writer requires Windows')
    if args.destination.exists():
        parser.error('destination already exists')
    size = args.model.stat().st_size
    with args.model.open('rb') as source:
        extents = tail_extents(source, size, args.cut)
        print(f'Copying {sum(length for _, length in extents) / 1e9:.2f} GB for cut {args.cut}.', flush=True)
        with tempfile.NamedTemporaryFile(mode='w+b', prefix='hy4-tail-', suffix='.part',
                                         dir=args.destination.parent, delete=False) as target:
            partial = Path(target.name)
            try:
                mark_sparse(target)
                target.truncate(size)
                expected = copy_extents(source, extents, target)
                target.flush()
                os.fsync(target.fileno())
                if copy_extents(target, extents) != expected:
                    raise IOError('Sparse extent readback did not match the source')
                target.close()
                partial.rename(args.destination)
            finally:
                target.close()
                partial.unlink(missing_ok=True)
    print(f'Verified extent SHA-256: {expected}')


if __name__ == '__main__':
    main()
