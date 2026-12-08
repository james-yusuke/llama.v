# llama.v

English · [日本語](README-ja.md)

llama.v is a command-line tool written in V that generates text with small Llama and Qwen2 GGUF models. It uses VTL for CPU and Vulkan GPU tensor operations.

## Run on CPU

The project has been tested with V 0.5.2 at revision `ba41fa1`. Run `v install --locked` to install the pinned versions of VTL and its transitive dependencies. The repository includes `stories260K.gguf`, a sample model of about 1.2 MB.

```sh
v install --locked
v -prod -o llama-v .
./llama-v -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw
```

`-n N` caps the number of new tokens. `-n auto` (or `--auto`) generates until the model's end token or the context available within the cache limit. Use `--temp 0.8 --seed 42` for seeded sampling. Run `./llama-v --help` for all options.

For Qwen3-family models, `--thinking` formats a plain question as a thinking turn. `--until-answer` enables thinking, reserves room for the answer, and defaults to automatic generation. [Qwen3.5 example](models/README.md#download-and-run)

## Run on GPU

Build with `-d vulkan` and pass `--gpu` at runtime.

```mermaid
flowchart TB
    accTitle: CPU and GPU work during text generation
    input["Prompt and GGUF model"] --> host["CPU inference<br/>Tokenize and normalize<br/>Attention and RoPE<br/>KV cache"]
    host --> text["CPU<br/>Sample and decode"]
    host <-->|"Projections and logits"| backend["VTL matrix-vector products"]
    backend -->|"Default"| cpu["CPU"]
    backend -->|"--gpu"| gpu["Vulkan GPU<br/>Reuse packed Q4_0 and Q8_0"]
```

### macOS

Tested on Apple M4 with MoltenVK 1.4.2. The build links MoltenVK directly for VTL beta.3.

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

## CI and releases

GitHub Actions runs on pull requests, pushes to `main`, and manual dispatches. It fetches dependencies directly from the Git repositories and revisions in `v.mod.lock`. It runs CPU tests and builds CPU and Vulkan packages for Linux x86-64 and macOS Apple Silicon. Every package is extracted and checked with a CPU inference run using the included `stories260K.gguf`. [Workflow](.github/workflows/ci.yml)

Pushing a version tag such as `v0.1.0` runs the same checks and publishes the archives and `SHA256SUMS` to GitHub Releases. The macOS Vulkan package includes MoltenVK. The Linux Vulkan package requires a Vulkan loader (`libvulkan1` on Ubuntu) and a GPU driver for `--gpu`. [GitHub Releases](https://github.com/james-yusuke/llama.v/releases)

## Model support

- Single-file, little-endian GGUF v3 with `llama`, `qwen2`, `qwen3`, `qwen3moe`, or text-only `qwen35` layers. Qwen3.5 alternates gated full attention with Gated DeltaNet. The CPU updates its recurrent state, and either backend can run the projections.
- F32, F16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, and Q6_K weights. The CPU reads quantized matrices from the memory-mapped GGUF. Vulkan uploads packed blocks and decodes them during the matrix-vector product.
- GGUF files and Vulkan weights each have a 12 GiB limit. Decoded CPU weights have a 768 MiB limit, and the combined attention and recurrent cache has a 128 MiB limit. Start Qwen3.5 with `-c 256` for short prompts.
- Qwen3.5 0.8B, 2B, 4B, and 9B text models, Qwen3 0.6B, and DeepSeek-R1-Distill-Qwen 1.5B were tested on CPU and on Apple M4 with Vulkan. [Model downloads and examples](models/README.md)
- CPU and Apple M4 GPU outputs were checked against llama.cpp for `stories260K`, four variants of `stories15M`, and Q8_0 builds of `stories42M`, `SmolLM2-135M`, and `SmolLM2-135M-Instruct`.
- The official `Qwen2.5-0.5B-Instruct` Q4_0 and the `Tiny-Moe` Q8_0 conversion were tested on CPU and on Apple M4 with Vulkan. [Model downloads and examples](models/README.md)
- `Loggenix MoE 0.12B-A0.08B` v2 Q8_0 was tested on CPU and on Apple M4 with Vulkan. The published model routes each token to two of its eight experts. [Loggenix download and example](models/README.md#download-and-run)

## License

The llama.v source code is MIT-licensed. [llama.v license](LICENSE) · [Model sources and licenses](models/README.md#sources-and-licenses)

VTL and its VSL dependency use the MIT License. MoltenVK, used for the macOS Vulkan build, uses Apache-2.0. [VTL license](https://github.com/vlang/vtl/blob/v0.2.0-beta.3/LICENSE) · [VSL license](https://github.com/vlang/vsl/blob/v0.2.0-beta.3/LICENSE) · [MoltenVK license](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/LICENSE)

See the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) for the model file format.
