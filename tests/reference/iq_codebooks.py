"""Extract the pinned GGML IQ codebooks for the CPU and GPU kernels."""

import argparse
from pathlib import Path
import re
import struct

from generate import HERE, verify_checkout


IQ2_CODEBOOKS = (("iq2xxs_grid", 256), ("iq2xs_grid", 512), ("iq2s_grid", 1024))
IQ3_CODEBOOKS = (("iq3xxs_grid", 256), ("iq3s_grid", 512))
IQ2_MAGNITUDES = {8: 0, 25: 1, 43: 2}
IQ1_MAGNITUDES = {0xff: 0, 0: 1, 1: 2}
OUTPUT = HERE.parent.parent / "shaders" / "iq_codebooks.bin"


def read_codebook(header, name, count, width, count_arg=None):
    body = re.search(rf"GGML_TABLE_BEGIN\(uint{width}_t, {name}, {count_arg or count}\)(.*?)GGML_TABLE_END", header, re.S)
    if body is None:
        raise ValueError(f"missing GGML codebook {name}")
    entries = [int(entry, 16) for entry in re.findall(r"0x[0-9a-fA-F]+", body.group(1))]
    if len(entries) != count:
        raise ValueError(f"unexpected entry count for {name}")
    return entries


def packed_codebooks(header):
    data = bytearray()
    for name, count in IQ2_CODEBOOKS:
        for entry in read_codebook(header, name, count, 64):
            lanes = entry.to_bytes(8, "little")
            packed = sum(IQ2_MAGNITUDES[value] << (2 * lane) for lane, value in enumerate(lanes))
            data.extend(struct.pack("<H", packed))
    for name, count in IQ3_CODEBOOKS:
        for entry in read_codebook(header, name, count, 32):
            data.extend(struct.pack("<I", entry))
    for entry in read_codebook(header, "iq1s_grid", 2048, 64, "NGRID_IQ1S"):
        lanes = entry.to_bytes(8, "little")
        packed = sum(IQ1_MAGNITUDES[value] << (2 * lane) for lane, value in enumerate(lanes))
        data.extend(struct.pack("<H", packed))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify_checkout(args.checkout, parser)
    header = (args.checkout / "ggml/src/ggml-common.h").read_text(encoding="utf-8")
    data = packed_codebooks(header)
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != data:
            parser.error(f"{OUTPUT} differs from the pinned codebooks")
    else:
        OUTPUT.write_bytes(data)


if __name__ == "__main__":
    main()
