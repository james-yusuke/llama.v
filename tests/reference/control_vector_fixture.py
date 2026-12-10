"""Synthetic control-vector GGUFs for the stories260K reference probe."""

from struct import pack

from lora_fixture import ALIGNMENT, gguf_string


def write_control_vector_fixtures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, layers, salt in (("stories-control-a.gguf", [1, 3, 5], 7),
                               ("stories-control-b.gguf", [1, 2], 11)):
        path = directory / name
        width = 64
        header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(layers), 0))
        data = bytearray()
        for layer in layers:
            header += gguf_string(f"direction.{layer}") + pack("<IQIQ", 1, width, 0, len(data))
            values = [((i * i + layer * i * salt + salt) % 31 - 15) / 32 for i in range(width)]
            data += pack(f"<{width}f", *values)
        path.write_bytes(header + bytes(-len(header) % ALIGNMENT) + data)
        paths.append(path)
    return paths
