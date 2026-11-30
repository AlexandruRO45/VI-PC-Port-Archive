"""Read a reviewed pixel entry only when a slot 57 creation archive and all six profile spans match."""
import argparse
from pathlib import Path
import struct
import sys

from mesh57_profile import read_creation


def pixel_entry(request, archive, profile):
    variant, parts = read_creation(archive, request)
    if profile.name != f"{variant:016x}.mesh57-state":
        raise ValueError("fixed-state variant disagrees with profile name")
    data = profile.read_bytes()
    # Mesh57Profile has a fixed Win32 ABI; the static assertion in mesh57_profile.h protects this offset.
    header_size = 532
    if len(data) < header_size + 12 or data[:8] not in (b"X2WM572\0", b"X2WM573\0", b"X2WM574\0", b"X2WM575\0", b"X2WM576\0"):
        raise ValueError("profile lacks a reviewed pixel entry")
    enable, address, wave = struct.unpack_from("<3I", data, header_size)
    if address > 0xffff or enable & ~address or wave not in (32, 64):
        raise ValueError("invalid reviewed pixel entry")
    if struct.unpack_from("<6I", data, 8) != tuple(map(len, parts)):
        raise ValueError("profile span lengths disagree")
    offset = header_size + 12
    version = data[6] - ord("0")
    if version >= 3:
        offset += 12  # MS constant mapping
    if version >= 4:
        if offset + 4 > len(data):
            raise ValueError("truncated view count")
        count, = struct.unpack_from("<I", data, offset)
        if not 1 <= count <= 15:
            raise ValueError("invalid MS view entry count")
        offset += 4 + 12 * count
    if version >= 5:
        offset += 4  # MS resource heap SGPR
    for part in parts:
        if data[offset:offset + len(part)] != part:
            raise ValueError("profile creation or shader bytes differ")
        offset += len(part)
    if offset != len(data):
        raise ValueError("trailing profile data")
    return f"meshps1 {enable} {address} {wave}" + (" guest_root" if version == 6 else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="req_<request>.ps57 with adjacent .m57 and .root")
    parser.add_argument("archive", type=Path, help="req_<variant>.s57 from the same creation")
    parser.add_argument("reviewed_profile", type=Path, help="<variant>.mesh57-state carrying reviewed pixel entry metadata")
    args = parser.parse_args()
    try:
        print(pixel_entry(args.request, args.archive, args.reviewed_profile))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
