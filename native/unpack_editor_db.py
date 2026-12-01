"""Extract a trusted sparse editor archive without allocating its virtual size."""

import argparse
import ctypes
import json
import os
import tarfile
from ctypes import wintypes
from pathlib import Path


def mark_sparse(file):
    if os.name != "nt":
        return
    import msvcrt

    api = ctypes.WinDLL("kernel32", use_last_error=True).DeviceIoControl
    api.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    api.restype = wintypes.BOOL
    returned = wintypes.DWORD()
    if not api(
        msvcrt.get_osfhandle(file.fileno()),
        0x900C4,
        None,
        0,
        None,
        0,
        ctypes.byref(returned),
        None,
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def unpack(archive, destination):
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    logical = written = count = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            target = (root / member.name).resolve()
            assert target.is_relative_to(root), "Archive path escapes destination"
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            assert member.isfile(), "Links and special files are not accepted"
            assert member.sparse is not None or member.size < 512 * 1024 * 1024, (
                "Large non-sparse archive member refused"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output, tar.extractfile(member) as source:
                if member.sparse is not None:
                    mark_sparse(output)
                    extents = member.sparse
                else:
                    extents = [(0, member.size)]
                for offset, size in extents:
                    if size == 0:
                        continue
                    source.seek(offset)
                    output.seek(offset)
                    remaining = size
                    while remaining:
                        data = source.read(min(1024 * 1024, remaining))
                        assert data, "Unexpected end of archive"
                        output.write(data)
                        remaining -= len(data)
                        written += len(data)
                output.truncate(member.size)
            logical += member.size
            count += 1
    return {
        "files": count,
        "logical_bytes": logical,
        "written_bytes": written,
        "destination": str(root),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(unpack(args.archive, args.destination), indent=2))
