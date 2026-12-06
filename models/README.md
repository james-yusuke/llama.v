# Sample models

English · [日本語](README-ja.md) · [Project README](../README.md)

## Choose a model

```mermaid
flowchart LR
    accTitle: Choose a sample model
    choose{"What do you want to try?"}
    choose -->|"Quick start"| tiny["stories260K (bundled)"]
    choose -->|"Story completion"| stories["stories15M or stories42M"]
    choose -->|"Text completion"| base["SmolLM2-135M"]
    choose -->|"Answer a prompt"| chat["SmolLM2-135M-Instruct<br/>Qwen2.5-0.5B-Instruct"]
    choose -->|"Try MoE inference"| moe["Tiny-Moe"]
```

| GGUF file | Weights | Size |
| --- | --- | ---: |
| `stories260K.gguf` (bundled) | F32 | 1.2 MB |
| `stories15M-q4_0.gguf` | Q4_0 | 19.1 MB |
| `stories15M-q8_0.gguf` | Q8_0 | 26.7 MB |
| `stories15M.gguf` | F32 | 98.4 MB |
| `llama2.c-stories42M.Q8_0.gguf` | Q8_0 | 62.5 MB |
| `SmolLM2-135M.Q8_0.gguf` | Q8_0 | 144.8 MB |
| `SmolLM2-135M-Instruct-Q8_0.gguf` | Q8_0 | 144.8 MB |
| `qwen2.5-0.5b-instruct-q4_0.gguf` | Q4_0 | 428.7 MB |
| `Tiny-Moe.Q8_0.gguf` | Q8_0 | 157.3 MB |

## Download and run

Run these commands from the repository root after building `llama-v`. The quick start uses the bundled `stories260K`. [Build and quick start](../README.md#run-on-cpu)

<details>
<summary>stories15M</summary>

For Q4_0 or F32, set `file` to the corresponding filename in the table.

```sh
revision=7ab42450e893fb3e3e2831676418ebf062aa5be6
file=stories15M-q8_0.gguf
curl -fL "https://huggingface.co/ggml-org-dev/stories15M/resolve/$revision/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -p 'Once upon a time' -n 32
```

</details>

<details>
<summary>stories42M</summary>

```sh
curl -fL 'https://huggingface.co/mradermacher/llama2.c-stories42M-GGUF/resolve/2e358f492b302e20c9546c162a903d97801b9a2b/llama2.c-stories42M.Q8_0.gguf' \
  -o models/llama2.c-stories42M.Q8_0.gguf
./llama-v -m models/llama2.c-stories42M.Q8_0.gguf -p 'Once upon a time' -n 32
```

</details>

<details>
<summary>SmolLM2-135M (Base)</summary>

```sh
curl -fL 'https://huggingface.co/mradermacher/SmolLM2-135M-GGUF/resolve/bf92313aa80eb55329ae75ccce3743101784c802/SmolLM2-135M.Q8_0.gguf' \
  -o models/SmolLM2-135M.Q8_0.gguf
./llama-v -m models/SmolLM2-135M.Q8_0.gguf -p 'The capital of France is' -n 20
```

</details>

<details>
<summary>SmolLM2-135M-Instruct</summary>

Pass the conversation markers in the prompt. The Bash and Zsh `$'…'` syntax preserves the embedded newlines.

```sh
curl -fL 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf' \
  -o models/SmolLM2-135M-Instruct-Q8_0.gguf
./llama-v -m models/SmolLM2-135M-Instruct-Q8_0.gguf -n 20 \
  -p $'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n'
```

</details>

<details>
<summary>Qwen2.5-0.5B-Instruct</summary>

Use a Vulkan build for `--gpu` and pass the ChatML prompt as shown. The Bash and Zsh `$'…'` syntax preserves the embedded newlines. [Vulkan build instructions](../README.md#run-on-gpu)

```sh
revision=6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e
file=qwen2.5-0.5b-instruct-q4_0.gguf
curl -fL "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -n 8 \
  -p $'<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2 + 2? Answer with a single number.<|im_end|>\n<|im_start|>assistant\n'
```

The model generates `4` and stops. Omit `--gpu` to run on CPU.

</details>

<details>
<summary>Tiny-Moe</summary>

This Llama MoE model routes each token to both of its two experts. Add `--gpu` with a Vulkan build to run the projections on GPU. [Vulkan build instructions](../README.md#run-on-gpu)

```sh
revision=d6d8d9b4f317640c8a4ceafa3b14c1fede6045de
file=Tiny-Moe.Q8_0.gguf
curl -fL "https://huggingface.co/mradermacher/Tiny-Moe-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -p 'Once upon a time' -n 12
```

</details>

## Sources and licenses

- **stories260K** — The original model and its custom 512-token SentencePiece vocabulary are listed as MIT. The bundled little-endian conversion from ggml-org-dev matches the original `tok512.bin` vocabulary and scores. SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. [Original model](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) · [Training and vocabulary](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/readme.md) · [GGUF revision](https://huggingface.co/ggml-org-dev/stories260K/tree/4fb9893521c60d5a5aea336c7d60e1c09dd39d4c) · [MIT License](licenses/karpathy-MIT.txt)
- **stories15M and stories42M** — The original checkpoints are listed as MIT. The GGUF cards identify their sources and leave the file-wide license unspecified. The converted files include Meta's 32,000-token Llama 2 vocabulary. Section 1 of the Llama 2 Community License requires a license copy and attribution when redistributing it. Download the GGUF files from their distributors. [stories15M original](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin) · [stories15M GGUF](https://huggingface.co/ggml-org-dev/stories15M) · [stories42M original](https://huggingface.co/karpathy/tinyllamas/blob/main/stories42M.bin) · [stories42M GGUF](https://huggingface.co/mradermacher/llama2.c-stories42M-GGUF) · [Tokenizer provenance](https://github.com/karpathy/llama2.c#custom-tokenizers) · [Meta download terms](https://github.com/meta-llama/llama#download) · [License](licenses/llama2-community.txt) · [Attribution notice](licenses/NOTICE.stories15M)
- **SmolLM2-135M and SmolLM2-135M-Instruct** — Both originals and the listed GGUF conversions are marked Apache-2.0. [Base original](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [Base GGUF](https://huggingface.co/mradermacher/SmolLM2-135M-GGUF) · [Instruct original](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [Instruct GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)
- **Qwen2.5-0.5B-Instruct** — Qwen publishes the original and the official GGUF under Apache-2.0. SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`. [Original model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Official GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- **Tiny-Moe** — Corianas's original and mradermacher's GGUF are listed as CC BY-NC 4.0. SHA-256 `dd184a47f3fdfb9af47b84519852ca13c3edd74e96af9da361246f62225046d2`. [Original model](https://huggingface.co/Corianas/Tiny-Moe) · [GGUF](https://huggingface.co/mradermacher/Tiny-Moe-GGUF) · [License](https://creativecommons.org/licenses/by-nc/4.0/)
- **TinyStories training data** — The dataset used by the three `stories` models is published separately under CDLA-Sharing-1.0. [Dataset](https://huggingface.co/datasets/roneneldan/TinyStories) · [License](https://cdla.dev/sharing-1-0/)
