# `xllm` — Pure-Xu Local LLM Inference & Serving Engine

[English](README.md) · [简体中文](README.zh-CN.md)

`xllm` (`github.com/xulang-org/xllm`) is a standalone, zero-C/C++-runtime LLM inference, serving, quantization, multimodal vision, structured decoding, and LoRA post-training engine written in pure Xu, compiled to native machine code (`arm64` / `x86_64`).

It provides a `llama.cpp`-style single-binary CLI and OpenAI/Anthropic/Ollama-compatible HTTP server built directly on Xu's lower-level `#tensor`, `#sync/pool`, `#net/http`, `#image`, and MIR tensor-fusion infrastructure (`--tensor-fusion --tensor-fast-math`). Lower-level tensor primitives remain in `xu/src/tensor` and GPU backends remain in `packages/gpu` / `packages/llm_metal`.

## Package Layout

- [main.xu](main.xu): Entrypoint (`@main`), model loaders (`GGUF` / SafeTensors / HF sharded directories), paged KV cache, SIMD/fusion forward kernels, multi-threaded CPU thread pool (`--threads N`), continuous batching HTTP/SSE server, LoRA/DPO/GRPO/RLVR/Distillation trainers, speculative decoding, and perplexity evaluation.
- [vision/mod.xu](vision/mod.xu) (`@vision`): `--mmproj` ViT+MLP vision encoder supporting both SafeTensors projectors and `mmproj.gguf` (`F32`/`F16`/`BF16`), native `#image/png`, `#image/jpeg`, PPM (`P6`/`P3`), 24-bit BMP, base64 `data:` URI, `http(s)://` URL, and `rgb:` decoding with configurable SSRF/LFI image loading policy (`ImageLoadPolicy`), bilinear resizing, channel normalization, and multi-image embedding extraction.
- [gbnf/mod.xu](gbnf/mod.xu) (`@gbnf`): GBNF grammar compiler, Trie-indexed `VocabIndex` + `GbnfMaskCache` (`grammar_hash` keyed), and native JSON Schema → GBNF compiler (`--json-schema` CLI & `response_format` / `text.format` `json_schema` HTTP enforcement, including `$ref`/`$defs`, `allOf`, `anyOf`/`oneOf`, `enum`/`const`, `pattern`, and numeric/length/item bounds).
- [quantize/mod.xu](quantize/mod.xu) (`@quantize`): Multi-source offline GGUF v3 quantizer accepting single-file SafeTensors (`F32`/`F16`/`BF16`), HuggingFace directories (sharded/single + `config.json` + `tokenizer.json` + `tokenizer_config.json`), or existing `GGUF` files, emitting `q4_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `q4_k_m`, and `q5_k_m`.
- [models/mod.xu](models/mod.xu) (`@models`): Local model cache manager (`models list`, `models pull`, `models rm`).

## Supported Formats & Architectures

- **Model containers**: HuggingFace model directories (`config.json` + single `model.safetensors` or sharded `model.safetensors.index.json` + `tokenizer.json` / `tokenizer_config.json`, supporting `F32`, `F16`, `BF16`, `F8_E4M3`), single-file SafeTensors (`F32`/`F16`/`BF16`), and streaming GGUF (`F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, tied or untied embeddings; `p4k4` SIMD packed layer weights + `--q8k-act` / `--f32-act` activation dots).
- **Architectures**: LLaMA, Qwen2 / Qwen3 (`qkv` biases, `qk_norm`, `attention.key_length`), Gemma / Gemma2 (`final_logit_softcapping`, `attn_logit_softcapping`, `use_geglu`, `post_attention_norm`/`ffn_post_norm`, `sqrt(dim)` embedding scale), Mistral (`sliding_window`), Mixture-of-Experts / MoE (`Mixtral`, `Qwen2-MoE`, `DeepSeek-V2/V3` style packed/split experts, shared experts), Multi-head Latent Attention / MLA (`DeepSeek-V2/V3/R1`), **Mamba SSM & Hybrid Attention+SSM GGUF** (with per-slot recurrent states and speculative rejection snapshot/replay rollback), **Multimodal VLM (`--mmproj`)** with inline `<image>` interleaving, partial RoPE, interleaved/NeoX RoPE (`--rope-type auto|norm|neox`), and linear/YaRN RoPE scaling.
- **Tokenizers & Chat Templates**: SentencePiece BPE (`▁` + `<0xHH>` byte-fallback), GPT-2 byte-level BPE with merge ranks, explicit `ids:1,2,3` inputs, and auto-detected chat templates (`ChatML`, `Llama-3`, `Gemma`, `Mistral`, or raw fallback).

## Build & Verify

```sh
make check
make build
make test
```

Build options:

- `make build` compiles `build/xllm` with `--tensor-fusion --tensor-fast-math`.
- `make build-strict` compiles `build/xllm-strict` with `--tensor-fusion` (strict IEEE rounding).
- `make bench-cpp` compares `xllm` against Clang C++ (`-O3` / `-O3 -ffast-math`).
- `make bench-llamacpp MODEL=/path/to/model.gguf` compares tokenizer, greedy parity, throughput, load time, and memory footprint against `llama.cpp`.

## CLI Usage

```sh
./build/xllm help [command]
./build/xllm <command> --help
./build/xllm --version

./build/xllm <verify|verify-f32act|bench|bench-f32act|generate|perplexity|inspect|merge-lora|quantize|models|serve|train-lora|train-dpo|train-grpo|train-rlvr|train-distill> <model_dir|model.safetensors|model.gguf> [args...] \
  [--ctx N] [--stride N] [--kv-dtype f32|f16|bf16|q8_0|fp8_e4m3fn|...] [--threads N] [--rope-type auto|norm|neox] [--max-slots N] [--api-key K] \
  [--lora PATH] [--lora-scale F] [--draft PATH] [--draft-k N] [--grammar PATH_OR_GBNF] [--json-schema PATH_OR_JSON] [--gbnf-max-branches N] [--models-dir DIR] \
  [--mmproj PATH] [--image PATH_OR_URL_OR_DATA_URI] [--allow-private-image-urls] [--block-private-image-urls] [--disable-remote-image-urls] \
  [--type q4_0|q8_0|q4_k|q5_k|q6_k|q4_k_m|q5_k_m] [--q8k-act] [--f32-act] \
  [--top-p N] [--min-p N] [--repeat-penalty N] [--presence-penalty N] [--frequency-penalty N] [--seed N] [--ignore-eos]
```

## Subcommands

- `verify` / `verify-f32act`: Compare sequential and continuous-batch outputs bit-for-bit across paged KV slots (supports `--lora`, `--threads`, and `--mmproj --image`).
- `bench` / `bench-f32act`: Measure load time, TTFT, p50/p99 decode latency, and single/continuous-batch throughput.
- `generate`: Single-sequence generation with sampling penalties, `top_k`/`top_p`/`min_p`, GBNF/JSON-Schema constrained decoding, VLM `<image>` prompts, `--lora`, and speculative decoding (`--draft` / `--draft-k`).
- `serve`: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`), Anthropic (`/v1/messages`), and Ollama (`/api/chat`, `/api/generate`) compatible HTTP/SSE server with paged KV prefix caching, SSE client-disconnect cancellation, CORS, `--api-key`, `/health`, and Prometheus `/metrics`.
- `perplexity` / `inspect` / `quantize` / `merge-lora` / `models`: Evaluation, model inspection, offline GGUF v3 quantization, LoRA merging, and local model cache management.
- `train-lora` / `train-dpo` / `train-grpo` / `train-rlvr` / `train-distill`: CPU `f32` LoRA post-training suite with JSONL datasets, gradient accumulation, warmup/cosine LR schedule, checkpoint save/resume, and PEFT SafeTensors export.

## Known Limitations

- **CPU-only execution**: `xllm` runs on CPU (`--threads N` via `#sync/pool` + `#tensor` MIR SIMD fusion) and does not dispatch to `packages/metal`, CUDA, or Vulkan GPU backends (see `packages/gpu` and `packages/llm_metal` for GPU inference).
- **Unsupported legacy/imatrix GGUF types**: `IQ1`–`IQ4` imatrix GGUF types are not supported.
- **CPU `f32` LoRA training only**: Post-training subcommands update LoRA adapters in `f32` on CPU (no distributed or GPU training).


## References & Acknowledgments

See [REFERENCES.md](REFERENCES.md) for the academic papers, technical specifications, and standards cited by this repository (audited and updated before every release).

## License

Licensed under the [Xu Commercial License 1.0](LICENSE) (free for personal, non-commercial, and evaluation use; commercial, production, and AI/ML training uses require a separate written commercial license — see [xulang.org](https://xulang.org)).
