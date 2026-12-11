"""Build deterministic RIFF/WAVE inputs for the pinned decoder comparisons."""

import argparse
from pathlib import Path
import struct
import wave


def wav_bytes(samples, rate, channels, bits, encoding=1, extensible=False):
    stride = channels * (bits // 8)
    fmt = struct.pack("<HHIIHH", 0xfffe if extensible else encoding,
                      channels, rate, rate * stride, stride, bits)
    if extensible:
        channel_mask = 3 if channels == 2 else 0
        fmt += struct.pack("<HHII", 22, bits, channel_mask, encoding)
        fmt += bytes.fromhex("00001000800000aa00389b71")
    elif encoding in (6, 7):
        fmt += struct.pack("<H", 0)
    media = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    if encoding in (6, 7):
        media += b"fact" + struct.pack("<II", 4, len(samples) // stride)
    media += b"data" + struct.pack("<I", len(samples)) + samples
    if len(samples) % 2:
        media += b"\0"
    return b"RIFF" + struct.pack("<I", len(media)) + media


def wav_decoder_cases():
    yield "unsigned-pcm8", wav_bytes(bytes([0, 1, 64, 127, 128, 200, 255]), 16000, 1, 8)
    pcm16 = [((i * 1151 + i * i * 467) % 52381) - 26190 for i in range(142)]
    packed16 = struct.pack(f"<{len(pcm16)}h", *pcm16)
    yield "stereo-pcm16-44100", wav_bytes(packed16, 44100, 2, 16)
    yield "stereo-pcm16-48000", wav_bytes(packed16[:69 * 4], 48000, 2, 16)
    packed24 = b"".join((value * 256 + i).to_bytes(3, "little", signed=True)
                        for i, value in enumerate(pcm16))
    yield "extensible-pcm24", wav_bytes(packed24, 16000, 2, 24, extensible=True)
    pcm32 = [-2147483648, 10, 2147483647, 1900000000, 240000000, -1100000000] * 2
    yield "multichannel-pcm32", wav_bytes(struct.pack("<12i", *pcm32), 16000, 6, 32)
    levels = [-0.5, 0.25, 0.3, 0.8, 0, -1, 0.4, 0.2, 0.3, 1, 0.61, -0.37, -0.21, 0.2]
    yield "ieee-float32-8000", wav_bytes(struct.pack("<14f", *levels), 8000, 1, 32, encoding=3)
    yield "ieee-float64-11025", wav_bytes(struct.pack("<14d", *levels), 11025, 2, 64,
                                       encoding=3, extensible=True)
    yield "g711-alaw", wav_bytes(bytes(range(256)), 16000, 1, 8, encoding=6)
    yield "g711-mulaw", wav_bytes(bytes(range(256)), 16000, 1, 8, encoding=7)


def write_jfk_48k(source, output):
    with wave.open(str(source), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError("expected the pinned mono PCM16 JFK recording")
        pcm = audio.readframes(audio.getnframes())
    # Repeat each frame three times and label it as 48 kHz. The two channels
    # have equal and opposite low-bit differences, so they average to the source.
    samples = bytearray()
    for index, (value,) in enumerate(struct.iter_unpack("<h", pcm)):
        for phase in range(3):
            delta = ((index + phase) % 63) - 31
            if value == -32768:
                delta = 0
            samples += (value * 256 + delta).to_bytes(3, "little", signed=True)
            samples += (value * 256 - delta).to_bytes(3, "little", signed=True)
    output.write_bytes(wav_bytes(samples, 48000, 2, 24, extensible=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the 48 kHz JFK WAV comparison input")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_jfk_48k(args.source, args.output)
