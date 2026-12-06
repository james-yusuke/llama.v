# llama.v

English · [日本語](README-ja.md)

llama.v is a command-line tool written in V that generates text with small Llama GGUF models. It uses VTL for tensor operations and runs on a CPU or a Vulkan GPU.

## Run on CPU

The project has been tested with V 0.5.2. Run `v install --locked` to install the pinned versions of VTL and its transitive dependencies. The repository includes `stories260K.gguf`, a sample model of about 1.2 MB.

```sh
v install --locked
v -prod -o llama-v .
./llama-v -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw
```

`-n` sets the maximum number of tokens to generate. Generation stops at an end-of-sequence token or when the context is full. Use `--temp 0.8 --seed 42` for seeded sampling. Run `./llama-v --help` for all options.

## Run on GPU

Build with `-d vulkan` and pass `--gpu` at runtime. The GPU keeps the weights resident and uses VTL's Vulkan backend for matrix-vector products in layer projections and output logits. The CPU handles tokenization, normalization, RoPE, attention, and the KV cache.

### macOS

The Vulkan build has been tested on an Apple M4 with MoltenVK 1.4.2. Link MoltenVK directly to match the Vulkan initialization used by VTL beta.3. Install the Vulkan headers with Homebrew and extract MoltenVK into the project's `.build/` directory.

```sh
brew install vulkan-headers
mkdir -p .build/moltenvk/link
curl -fL https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar \
  -o .build/moltenvk/MoltenVK-macos.tar
tar -xf .build/moltenvk/MoltenVK-macos.tar -C .build/moltenvk

ln -sf ../MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib \
  .build/moltenvk/link/libMoltenVK.dylib
ln -sf libMoltenVK.dylib .build/moltenvk/link/libvulkan.dylib

moltenvk_link="$PWD/.build/moltenvk/link"
v -prod -d vulkan -ldflags "-L$moltenvk_link -Wl,-rpath,$moltenvk_link" -o llama-v .
```

### Linux

Install the Vulkan headers and loader (`libvulkan-dev` on Debian and Ubuntu) and a Vulkan driver for your GPU.

```sh
v -prod -d vulkan -o llama-v .
```

After building, run the following command. The CLI reports the selected GPU on standard error.

```sh
./llama-v --gpu -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

## Model support

- Single-file, little-endian GGUF v3 models with a dense Llama architecture and full-dimensional unscaled RoPE. Supported tokenizers include Llama SentencePiece and SmolLM's byte-level BPE.
- F32, F16, Q4_0, and Q8_0 weights. The file limit is 256 MiB. The loader expands weights to F32, up to 768 MiB, and the KV cache has a 128 MiB limit.
- CPU and Apple M4 GPU outputs were checked against llama.cpp for `stories260K`, four variants of `stories15M`, and Q8_0 builds of `stories42M`, `SmolLM2-135M`, and `SmolLM2-135M-Instruct`. [Model downloads and examples (Japanese)](models/README.md)

## License

The llama.v source code is MIT-licensed. The model catalog lists each sample model's source and license. [llama.v license](LICENSE) · [Model catalog and licenses (Japanese)](models/README.md)

VTL and its VSL dependency use the MIT License. MoltenVK, used for the macOS Vulkan build, uses Apache-2.0. [VTL license](https://github.com/vlang/vtl/blob/v0.2.0-beta.3/LICENSE) · [VSL license](https://github.com/vlang/vsl/blob/v0.2.0-beta.3/LICENSE) · [MoltenVK license](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/LICENSE)

See the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) for the model file format.
