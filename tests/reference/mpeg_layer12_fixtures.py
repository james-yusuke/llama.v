"""Build Layer I/II fixtures and requantize the pinned mono speech clip to Layer I."""

import argparse
from pathlib import Path
import subprocess

from flac_fixtures import packed
from mp3_fixtures import fixture_pcm


class Bits:
    def __init__(self, data):
        self.word = int.from_bytes(data, "big")
        self.remaining = len(data) * 8

    def read(self, width):
        self.remaining -= width
        if self.remaining < 0:
            raise ValueError("truncated Layer II fixture frame")
        return (self.word >> self.remaining) & ((1 << width) - 1)


def layer1_frame(widths, factors, samples, *, rate, bitrate, channels, mpeg1=True):
    """Pack a mono or joint-stereo Layer I frame from quantized test data."""
    rates = (44100, 48000, 32000) if mpeg1 else (22050, 24000, 16000)
    rates_kbps = ((0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448)
                  if mpeg1 else (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256))
    rate_code = rates.index(rate)
    bitrate_code = rates_kbps.index(bitrate)
    independent = 4 if channels == 2 else 0
    fields = []
    for band, widths_by_channel in enumerate(widths):
        for ch in range(2 if band < independent else 1):
            width = widths_by_channel[ch]
            fields.append((width - 1 if width else 0, 4))
    for band, widths_by_channel in enumerate(widths):
        for ch, width in enumerate(widths_by_channel):
            if width:
                fields.append((factors[band][ch], 6))
    for slot in samples:
        for band, widths_by_channel in enumerate(widths):
            for ch in range(2 if band < independent else 1):
                width = widths_by_channel[ch]
                fields.append((slot[band][ch], width))
    header = bytes([0xff, 0xff if mpeg1 else 0xf7, (bitrate_code << 4) | (rate_code << 2),
                    0x40 if channels == 2 else 0xc0])
    size = 4 * (12 * bitrate * 1000 // rate)
    frame = header + packed(fields)
    if len(frame) > size:
        raise ValueError("Layer I fixture does not fit in one frame")
    return frame.ljust(size, bytes(1))


def layer1_joint_fixture(mpeg1):
    active = {0, 1, 2, 3, 7, 13, 19, 28}
    widths = [(5 + (band % 3), 5 + (band % 3)) if band in active else (0, 0)
              for band in range(32)]
    factors = [(24 + band % 9, 28 + (band * 3) % 11) for band in range(32)]
    frames = []
    for frame in range(4):
        samples = [[tuple((9 * slot + 7 * band + 11 * ch + frame * 3) % ((1 << width) - 1)
                          if width else 0 for ch, width in enumerate(channels))
                    for band, channels in enumerate(widths)] for slot in range(12)]
        frames.append(layer1_frame(widths, factors, samples, rate=32000 if mpeg1 else 24000,
                                   bitrate=256 if mpeg1 else 128, channels=2, mpeg1=mpeg1))
    return b"".join(frames)


# Allocation profiles for the FFmpeg 48 kHz/128 kbps MPEG-1 Layer II mono
# fixture. Codes 17–19 group three samples into one 5-, 7-, or 10-bit code.
MONO_LAYER2_PROFILES = (
    (3, 4, (0, 17, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)),
    (8, 4, (0, 17, 18, 3, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16)),
    (12, 3, (0, 17, 18, 3, 19, 4, 5, 16)),
    (4, 2, (0, 17, 18, 16)),
)
SCALE_REUSE_MASKS = (7, 5, 4, 6)


def layer2_joint_fixture():
    indices = {0: (1, 2), 1: (3, 1), 2: (2, 0), 3: (2, 4), 4: (4,), 11: (2,), 25: (1,)}
    tables = [(width, entries) for count, width, entries in MONO_LAYER2_PROFILES for _ in range(count)]
    allocation = []
    for band, (width, lookup) in enumerate(tables):
        codes = indices.get(band, (0, 0) if band < 4 else (0,))
        allocation.append(([(code, width) for code in codes], [lookup[code] for code in codes]))
    frames = []
    for frame in range(3):
        fields = [field for entries, _ in allocation for field in entries]
        modes = {}
        for band, (_, codes) in enumerate(allocation):
            both = codes if band < 4 else codes * 2
            for ch, code in enumerate(both):
                if code:
                    mode = (band + ch + frame) % 4
                    fields.append((mode, 2))
                    modes[band, ch] = mode
        for (band, ch), mode in modes.items():
            for block in range(3):
                if SCALE_REUSE_MASKS[mode] & (4 >> block):
                    fields.append((24 + (band + ch * 3 + block * 2) % 13, 6))
        for group in range(12):
            for band, (_, codes) in enumerate(allocation):
                for ch, code in enumerate(codes):
                    variation = group + band + ch * 3 + frame
                    if code >= 17:
                        levels, width = ((3, 5), (5, 7), (9, 10))[code - 17]
                        bundled = sum((variation + i) % levels * levels ** i for i in range(3))
                        fields.append((bundled, width))
                    elif code:
                        fields.extend(((variation + i) % ((1 << code) - 1), code) for i in range(3))
        packet = bytes.fromhex("fffd8440") + packed(fields)
        if len(packet) > 384:
            raise ValueError("Layer II fixture does not fit in one frame")
        frames.append(packet.ljust(384, bytes(1)))
    return b"".join(frames)


def read_layer2_triplet(reader, code):
    if code == 0:
        return (0, 0, 0), 1
    if code < 17:
        levels = (1 << code) - 1
        return tuple(reader.read(code) - levels // 2 for _ in range(3)), levels
    levels, width = ((3, 5), (5, 7), (9, 10))[code - 17]
    packed_code = reader.read(width)
    return tuple(packed_code // levels ** pos % levels - levels // 2 for pos in range(3)), levels


def layer1_from_mono_layer2(data):
    """Requantize FFmpeg's 48 kHz/128 kbps mono MP2 fixture in the subband domain."""
    frame_size = 384
    if not data or len(data) % frame_size:
        raise ValueError("expected whole 48 kHz/128 kbps mono Layer II frames")
    result = bytearray()
    levels_layer1 = 1023
    for start in range(0, len(data), frame_size):
        frame = data[start:start + frame_size]
        if frame[:3] != bytes.fromhex("fffd84") or frame[3] >> 6 != 3:
            raise ValueError("expected MPEG-1 Layer II mono at 48 kHz and 128 kbps without CRC")
        reader = Bits(frame[4:])
        codes = [lookup[reader.read(width)] for count, width, lookup in MONO_LAYER2_PROFILES
                 for _ in range(count)]
        reuse = [reader.read(2) if code else 0 for code in codes]
        scales = []
        for code, mode in zip(codes, reuse):
            level = 0
            factors = []
            for block in range(3):
                if code and SCALE_REUSE_MASKS[mode] & (4 >> block):
                    level = reader.read(6)
                factors.append(level)
            scales.append(factors)
        widths = [(10 if code else 0,) for code in codes] + [(0,)] * 5
        for block in range(3):
            samples = [[[0] for _ in range(32)] for _ in range(12)]
            for group in range(0, 12, 3):
                for band, code in enumerate(codes):
                    values, levels_layer2 = read_layer2_triplet(reader, code)
                    for slot, value in enumerate(values):
                        requantized = round(value * levels_layer1 / levels_layer2) + levels_layer1 // 2
                        samples[group + slot][band][0] = max(0, min(levels_layer1 - 1, requantized))
            factors = [(values[block],) for values in scales] + [(0,)] * 5
            result += layer1_frame(widths, factors, samples, rate=48000, bitrate=448, channels=1)
    return bytes(result)


def mpeg_layer12_decoder_cases(directory):
    yield "mpeg1-layer1-joint-stereo", layer1_joint_fixture(mpeg1=True)
    yield "mpeg2-layer1-joint-stereo", layer1_joint_fixture(mpeg1=False)
    yield "mpeg1-layer2-joint-stereo", layer2_joint_fixture()
    scenarios = (
        ("mpeg1-layer2-low-mono", 32000, 1, 32),
        ("mpeg1-layer2-main-mono", 48000, 1, 128),
        ("mpeg1-layer2-high-stereo", 44100, 2, 224),
        ("mpeg2-layer2-low-sample-rate", 24000, 2, 64),
    )
    for name, rate, channels, bitrate in scenarios:
        destination = Path(directory) / f"encode-{name}.mp2"
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0",
            "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", "mp2",
            "-b:a", f"{bitrate}k", str(destination),
        ], input=fixture_pcm(1601, channels), check=True)
        data = destination.read_bytes()
        yield name, data
        if name == "mpeg1-layer2-main-mono":
            yield "mpeg1-layer1-mono", layer1_from_mono_layer2(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Layer I speech fixture from its Layer II source")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(layer1_from_mono_layer2(args.source.read_bytes()))
