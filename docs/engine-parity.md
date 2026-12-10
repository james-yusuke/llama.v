# llama.cpp engine parity

The comparison target is llama.cpp v1.1.1 at commit
`1579b02545274244eb159d204218d8dfab37baf0`. The intended interface is a V engine
with the existing CLI. The upstream binaries and libraries are test inputs,
while the shipped engine uses V, VTL/VSL and the platform GPU drivers.

| Area | Current coverage |
| --- | --- |
| Model loading | Little-endian GGUF v2/v3 with 64-bit tensor offsets and sharded files. Tests check missing shards, metadata mismatches, duplicate names, range errors and offsets above 4 GiB. Mapped files, decoded weights, GPU weights and caches have configurable byte budgets. |
| Model architectures | Llama, Qwen2, Qwen3, Qwen3 MoE, Qwen3.5 text, and dense causal LFM2. |
| Weights | F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K. F16 and BF16 weights use F32 projection storage. |
| Tokenization | SentencePiece-style Llama and byte-level BPE, including Llama 3. End-of-generation IDs match the five reference fixtures. |
| Inference state | The V `engine` module exposes independent single-sequence contexts with a dense F32 KV cache and recurrent state for Qwen3.5 and LFM2. |
| CPU | Local reference fixtures on Apple Silicon. The bundled F32 case is checked by CPU jobs on Linux and macOS, and by the Windows CUDA build in CPU mode. |
| Vulkan | Packed projection kernels and local Apple M4 inference. Hosted CI verifies build and package startup. |
| CUDA | Packed projection kernels and Windows build verification. NVIDIA hardware verification is pending. |
| Remaining | Additional GGUF, model and tokenizer formats, batched and multi-sequence inference, state serialization, constrained sampling, adapters, embeddings, speculative decoding, multimodal inference, and other upstream backends. |

## Reproduce the reference

The checked-in fixtures contain the source revision, model SHA-256, exact
prompt and context size, end-of-generation IDs and the top 16 logits at each
step. The reference runs on CPU with one thread and F32 K/V storage. The test
feeds both engines the upstream token at each step so a different sampled
token cannot change the inputs for the later comparisons.

```sh
mkdir -p .build/port-reference/upstream
git init .build/port-reference/upstream
git -C .build/port-reference/upstream fetch --depth=1 \
  https://github.com/ggml-org/llama.cpp.git 1579b02545274244eb159d204218d8dfab37baf0
git -C .build/port-reference/upstream checkout --detach FETCH_HEAD
cmake -S .build/port-reference/upstream -B .build/port-reference/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build .build/port-reference/build --target llama --parallel
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build
v -prod engine/reference_test.v
LLAMA_V_EXTENDED_PARITY=1 v -prod engine/reference_test.v
LLAMA_V_LLAMA32_PARITY=1 v -prod engine/reference_test.v
LLAMA_V_LFM2_PARITY=1 v -prod engine/reference_test.v
```

Use `--case stories` when regenerating the bundled fixture alone. For the
extended run, put the checksummed Qwen3.5-0.8B Q4_0 and Loggenix 0.12B Q8_0 GGUFs
in `models/`. The Llama 3.2 and LFM2 runs use their checksummed Q4_0 GGUFs.
[Model sources and licenses](../models/README.md)

## Baseline observations

| Model | Prompt IDs | Greedy IDs on the fixed sequence | Remaining differences on Apple M4 CPU |
| --- | --- | --- | --- |
| stories260K F32 | Exact | 8/8 | EOG exact. All sampled top logits pass `0.001 + 0.001 × abs(reference)`. |
| Qwen3.5-0.8B Q4_0 | Exact | 4/4 | EOG exact. Maximum observed logit error 1.046 after correcting partial RoPE. |
| Loggenix MoE Q8_0 | Exact | 4/4 | EOG exact. Maximum observed logit error 0.0983. |
| Llama 3.2 1B Instruct Q4_0 | Exact | 6/6 | EOG exact. Maximum observed logit error 0.2014. |
| LFM2-350M Q4_0 | Exact | 4/4 | EOG exact. Maximum observed logit error 0.2366. |

`stories260K` converted to BF16 with the pinned `llama-quantize` matched all
eight reference greedy IDs on Apple M4 CPU. The maximum observed logit error
was 0.043. The same GGUF generated the same text on the Apple M4 Vulkan path.
The Q5_0 and Q5_1 conversions also matched all eight greedy IDs, with maximum
logit errors of 0.1303 and 0.1019, and generated the same text with Vulkan.

Using the same dequantized F32 Qwen3.5 weights in both engines reduced the
maximum observed error from 2.797 to 0.0000343 after the partial RoPE correction.

The bundled case gates CI. The extended cases require exact prompt, EOG and
greedy IDs for the recorded sequences. Their maximum logit error limits are
1.25 for Qwen3.5 Q4_0, 0.15 for Loggenix Q8_0, 0.30 for Llama 3.2 Q4_0, and
0.35 for LFM2 Q4_0.
[Upstream license](../licenses/llama.cpp.txt)
