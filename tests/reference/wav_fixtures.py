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
    yield from wav_adpcm_cases()


MS_ADPCM_COEFFICIENTS = (256, 0, 512, -256, 0, 0, 192, 64, 240, 0, 460, -208, 392, -232)


def adpcm_wav(blocks, rate, channels, encoding, fact=None, extensible=False):
    stride = len(blocks[0])
    initial = 2 if encoding == 2 else 1
    frames = initial + 2 * (stride - (7 if encoding == 2 else 4) * channels) // channels
    fmt = struct.pack("<HHIIHH", 0xfffe if extensible else encoding,
                      channels, rate, rate * stride // frames, stride, 4)
    if extensible:
        fmt += struct.pack("<HHII", 22, frames, 3 if channels == 2 else 4, encoding)
        fmt += bytes.fromhex("00001000800000aa00389b71")
    elif encoding == 2:
        fmt += struct.pack("<HHH14h", 32, frames, 7, *MS_ADPCM_COEFFICIENTS)
    else:
        fmt += struct.pack("<HH", 2, frames)
    payload = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    if fact is not None:
        payload += b"fact" + struct.pack("<II", 4, fact)
    audio = b"".join(blocks)
    payload += b"data" + struct.pack("<I", len(audio)) + audio + bytes(len(audio) % 2)
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def wav_adpcm_cases():
    # Two initial samples per block are stored newest first. Mono nibbles are high first.
    def ms(predictor, delta, recent, older):
        return struct.pack("<Bhhh", predictor, delta, recent, older)

    yield "ms-adpcm-mono-fact-and-short-tail", adpcm_wav([
        ms(5, 114, -1000, 200) + bytes.fromhex("84276c329e05"),
        ms(1, 77, 250, -100) + bytes.fromhex("317d89"),
    ], 16000, 1, 2, fact=21)

    # Stereo headers group corresponding fields, with one left/right frame per byte.
    left_right = struct.pack("<BBhhhhhh", 6, 3, 1600, 230, -19000, 800, -17000, 200)
    yield "ms-adpcm-stereo-8000", adpcm_wav([
        left_right + bytes.fromhex("7788fe21db63f5"),
        left_right + bytes.fromhex("1326354afedcba"),
    ], 8000, 2, 2)

    def ima(initial, step):
        return struct.pack("<hBB", initial, step, 0)

    yield "ima-adpcm-mono-short-tail", adpcm_wav([
        ima(-111, 4) + bytes.fromhex("89adf13a107e5b6d"),
        ima(211, 37) + bytes.fromhex("6385321e"),
    ], 16000, 1, 0x11)

    header = ima(-1300, 53) + ima(2299, 6)
    yield "extensible-ima-adpcm-stereo-48000", adpcm_wav([
        header + bytes.fromhex("bda29f34447ef901196324f7d9aeb63c"),
        header + bytes.fromhex("9c7756be53dfe142"),
    ], 48000, 2, 0x11, extensible=True)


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
