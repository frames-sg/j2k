#!/usr/bin/env python3
"""Write the fixtures of this directory. README.md describes them.

Usage: generate.py PATH_TO_OPJ_COMPRESS
"""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
WIDTH, HEIGHT, TILE = 64, 48, 16
RESOLUTIONS = 3
COMPONENTS = 3
# One layer and one precinct per resolution of each component.
PACKETS = RESOLUTIONS * COMPONENTS
SOD = b"\xff\x93"
EOC = b"\xff\xd9"


def source() -> bytes:
    samples = bytes(
        value % 256
        for y in range(HEIGHT)
        for x in range(WIDTH)
        for value in (3 * x + y, 2 * y + x + 40, x * y // 16 + 90)
    )
    return b"P6\n%d %d\n255\n" % (WIDTH, HEIGHT) + samples


def encode(opj_compress: str) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        image, codestream = Path(folder, "in.ppm"), Path(folder, "out.j2k")
        image.write_bytes(source())
        size = f"{TILE},{TILE}"
        command = [opj_compress, "-i", image, "-o", codestream]
        subprocess.run([*command, "-t", size, "-n", str(RESOLUTIONS)], check=True)
        return codestream.read_bytes()


def split(codestream: bytes) -> tuple[bytes, list[bytes]]:
    """The main header and the tile-parts, one per tile and in tile order."""
    at = 2
    while codestream[at : at + 2] != b"\xff\x90":
        at += 2 + struct.unpack_from(">H", codestream, at + 2)[0]
    header, parts = codestream[:at], []
    while codestream[at:] != EOC:
        length = struct.unpack_from(">I", codestream, at + 6)[0]
        parts.append(codestream[at : at + length])
        at += length
    return header, parts


def with_data(part: bytes, data: bytes) -> bytes:
    """The tile-part with only `data` after its header."""
    head = part[: part.index(SOD) + 2]
    return head[:6] + struct.pack(">I", len(head) + len(data)) + head[10:] + data


def ppm(headers: list[bytes]) -> bytes:
    """One PPM segment with the packet headers of each tile-part."""
    data = b"".join(struct.pack(">I", len(part)) + part for part in headers)
    return b"\xff\x60" + struct.pack(">HB", 3 + len(data), 0) + data


def main() -> None:
    sound = encode(sys.argv[1])
    header, parts = split(sound)
    empty = b"\0" * PACKETS  # The header of a packet without data is a 0 bit.
    bare = [with_data(part, b"") for part in parts]

    def write(name: str, *pieces: bytes) -> None:
        (HERE / name).write_bytes(b"".join(pieces) + EOC)

    write("sound.j2k", header, *parts)
    write("one_absent.j2k", header, *(p for i, p in enumerate(parts) if i != 5))
    write("six_absent.j2k", header, *parts[::2])
    write("one_emptied.j2k", header, *parts[:5], bare[5], *parts[6:])
    write("empty_packets.j2k", header, *(with_data(p, empty) for p in parts))
    write("ppm_empty_packets.j2k", header, ppm([empty] * len(parts)), *bare)
    headers = [b"" if i == 5 else empty for i in range(len(parts))]
    write("ppm_one_without_packets.j2k", header, ppm(headers), *bare)


if __name__ == "__main__":
    main()
