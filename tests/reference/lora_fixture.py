"""Synthetic LoRA matrices for the reference probes."""

from math import prod
from struct import pack

ALIGNMENT = 32


def gguf_string(text):
    data = text.encode("utf-8")
    return pack("<Q", len(data)) + data


def write_adapter(path, architecture, alpha, pairs, invocation=()):
    metadata = [
        ("general.type", 8, gguf_string("adapter")),
        ("general.architecture", 8, gguf_string(architecture)),
        ("adapter.type", 8, gguf_string("lora")),
    ]
    if alpha is not None:
        metadata.append(("adapter.lora.alpha", 6, pack("<f", alpha)))
    if invocation:
        metadata.append(("adapter.alora.invocation_tokens", 9,
                         pack("<IQ", 4, len(invocation)) + pack(f"<{len(invocation)}I", *invocation)))
    tensors = []
    for target, shape_a, shape_b, kind_a, kind_b, salt in pairs:
        tensors.extend([
            (target + ".lora_a", shape_a, kind_a, salt),
            (target + ".lora_b", shape_b, kind_b, salt + 7),
        ])
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, kind, value in metadata:
        header += gguf_string(key) + pack("<I", kind) + value
    data = bytearray()
    for name, shape, kind, salt in tensors:
        data += bytes(-len(data) % ALIGNMENT)
        header += gguf_string(name) + pack("<I", len(shape))
        header += pack("<" + "Q" * len(shape), *shape) + pack("<IQ", kind, len(data))
        count = prod(shape)
        values = [(((i * 17 + salt * 13) % 29) - 14) / 64 for i in range(count)]
        code = {0: "f", 1: "e"}[kind]
        data += pack("<" + str(count) + code, *values)
    path.write_bytes(header + bytes(-len(header) % ALIGNMENT) + data)


def write_lora_fixtures(directory, moe):
    directory.mkdir(parents=True, exist_ok=True)
    if moe:
        path = directory / "loggenix-expert-lora.gguf"
        write_adapter(path, "qwen3moe", 3.0, [
            ("blk.0.ffn_down_exps.weight", (512, 1, 8), (1, 512, 8), 0, 0, 11),
        ])
        return [path]
    first = directory / "stories-lora-a.gguf"
    second = directory / "stories-lora-b.gguf"
    write_adapter(first, "llama", 4.0, [
        ("token_embd.weight", (2, 512), (2, 64), 0, 0, 1),
        ("output.weight", (64, 3), (3, 512), 0, 0, 3),
        ("blk.0.attn_q.weight", (64, 2), (2, 64), 0, 0, 5),
    ])
    write_adapter(second, "llama", None, [
        ("blk.0.attn_q.weight", (64, 2), (2, 64), 1, 1, 7),
        ("blk.1.ffn_down.weight", (172, 3), (3, 64), 1, 0, 9),
    ], invocation=(407, 261))
    return [first, second]
