"""Build compact native FLAC files covering the frame and subframe forms."""

import struct


def packed(fields):
    text = "".join(f"{value & ((1 << width) - 1):0{width}b}" for value, width in fields if width)
    text += "0" * (-len(text) % 8)
    return bytes(int(text[i:i + 8], 2) for i in range(0, len(text), 8))


def crc(data, polynomial, width):
    register = 0
    for byte in data:
        register ^= byte << (width - 8)
        for _ in range(8):
            register <<= 1
            if register >> width:
                register ^= (1 << width) | polynomial
    return register.to_bytes(width // 8, "big")


def stream(rate, depth, channels, minimum, maximum, total, frames):
    layout = rate << 44 | (channels - 1) << 41 | (depth - 1) << 36 | total
    info = struct.pack(">HH", minimum, maximum) + bytes(6) + struct.pack(">Q", layout) + bytes(16)
    return b"fLaC\x00\x00\x00\x22" + info + b"\x81\x00\x00\x01\x00" + b"".join(frames)


def frame(number, block, layout, subframes, variable=False, explicit_rate=None):
    # These fixtures only need one- or two-byte encodings of their frame/sample numbers.
    coded = bytes([number]) if number < 128 else bytes([0xc0 | number >> 6, 0x80 | number & 63])
    header = bytes([0xff, 0xf8 | variable, 0x60 | (13 if explicit_rate else 0), layout << 4])
    header += coded + bytes([block - 1])
    if explicit_rate:
        header += struct.pack(">H", explicit_rate)
    body = header + crc(header, 7, 8) + packed([field for sub in subframes for field in sub])
    return body + crc(body, 0x8005, 16)


def constant(value, width, wasted=0):
    header = [(0, 8)] if not wasted else [(1, 8), (1, wasted)]
    return header + [(value, width)]


def verbatim(values, width):
    return [(2, 8)] + [(value, width) for value in values]


def predicted(kind, width, warmup, partitions, *, method=0, coefficients=(), shift=0):
    fields = [(kind << 1, 8)] + [(value, width) for value in warmup]
    if coefficients:
        fields += [(3, 4), (shift, 5)] + [(value, 4) for value in coefficients]
    fields += [(method, 2), (len(partitions).bit_length() - 1, 4)]
    param_width = 4 + method
    for parameter, width, samples in partitions:
        if parameter is None:
            fields += [((1 << param_width) - 1, param_width), (width, 5)]
            fields += [(value, width) for value in samples]
        else:
            fields.append((parameter, param_width))
            for value in samples:
                folded = 2 * abs(value) - (value < 0)
                fields += [(1, (folded >> parameter) + 1), (folded, parameter)]
    return fields


def flac_decoder_cases():
    escaped = predicted(9, 8, [29], [(None, 7, [-1, 2, 0, -4, -8, 7, 1]),
                                     (None, 0, [0] * 8)])
    yield "variable-pcm8-8000", stream(8000, 8, 1, 16, 128, 151, [
        frame(0, 128, 0, [constant(-31, 7, wasted=1)], variable=True),
        frame(128, 16, 0, [escaped], variable=True),
        frame(144, 7, 0, [verbatim([-128, -1, 0, 1, 2, 64, 127], 8)], variable=True),
    ])

    mid = predicted(33, 24, [200001, 201003], [(2, 0, [2, -3, 0, 5, -7, 1, 4] * 2)],
                    coefficients=[3, -1], shift=1)
    side = predicted(10, 25, [-33409, 7831], [(16, 0, [55000, -81000, 408001, -285003,
                                                       -300001, 188003, 60005] * 2)], method=1)
    yield "mid-side-lpc-pcm24-48000", stream(48000, 24, 2, 16, 16, 32, [
        frame(0, 16, 10, [mid, side]),
        frame(1, 16, 1, [constant(-5632, 24), constant(250004, 24)]),
    ])

    left = [-2147483648, 2147483647, 15224, -16401] * 4
    right = [2147483647, -2147483648, -17344, -16400] * 4
    difference = [a - b for a, b in zip(left, right)]
    middle = [(a + b) >> 1 for a, b in zip(left, right)]
    yield "all-stereo-decorrelations-pcm32", stream(16000, 32, 2, 16, 16, 48, [
        frame(0, 16, 8, [verbatim(left, 32), verbatim(difference, 33)]),
        frame(1, 16, 9, [verbatim(difference, 33), verbatim(right, 32)]),
        frame(2, 16, 10, [verbatim(middle, 32), verbatim(difference, 33)]),
    ])

    channels = [verbatim([value, -value] * 8, 7) for value in [-64 + 1, 10, 63, 40, 51, -24]]
    yield "six-channels-pcm7-12345", stream(12345, 7, 6, 16, 16, 16, [
        frame(0, 16, 5, channels, explicit_rate=12345),
    ])
