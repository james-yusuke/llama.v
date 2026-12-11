"""Encode short deterministic test signals for the pinned MPEG audio decoder."""

from pathlib import Path
import struct
import subprocess


def fixture_pcm(frames, channels):
    signal = []
    for i in range(frames):
        envelope = 4 if frames // 4 <= i < frames // 2 else 1
        for ch in range(channels):
            periodic = (i * (211 + ch * 43) % 10937) - 5468
            transient = (((i * i * 31 + 23 * ch) % 2053) - 1026) * envelope
            signal.append(periodic + transient)
    return struct.pack(f"<{len(signal)}h", *signal)


def mp3_decoder_cases(directory):
    scenarios = (
        ("mpeg1-stereo-xing", 48000, 2, 4011, ["-q:a", "4"]),
        ("mpeg2-mono-info", 16000, 1, 2419, ["-b:a", "48k"]),
        ("mpeg25-mono-no-xing", 8000, 1, 1167, ["-b:a", "24k", "-write_xing", "0"]),
        ("mpeg1-stereo-no-xing", 44100, 2, 2771, ["-b:a", "96k", "-write_xing", "0"]),
    )
    for name, rate, channels, frames, settings in scenarios:
        destination = Path(directory) / f"encode-{name}.mp3"
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0",
            "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", "libmp3lame",
            *settings, str(destination),
        ], input=fixture_pcm(frames, channels), check=True)
        yield name, destination.read_bytes()
