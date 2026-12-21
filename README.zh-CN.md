# `xllm` — 纯 Xu 本地 LLM 推理与服务引擎

[English](README.md) · [简体中文](README.zh-CN.md)

`xllm`（`github.com/xulang-org/xllm`）是从原 `examples/llm_engine` 独立出的纯 Xu 本地大模型推理、服务、离线量化、多模态视觉（VLM）、语法约束解码与 LoRA 后训练引擎，直接编译为原生机器码（`arm64` / `x86_64`），零 C/C++ 推理运行时依赖。

它提供类似 `llama.cpp` 的单二进制 CLI 与兼容 OpenAI / Anthropic / Responses / Ollama 的 HTTP/SSE 服务，底层直接复用 Xu 标准库 `#tensor`、`#sync/pool`、`#net/http`、`#image` 以及编译器 MIR 张量融合（`--tensor-fusion --tensor-fast-math`）；底层张量原语保留在 `xu/src/tensor`，GPU 后端保留在 `packages/gpu` 与 `packages/llm_metal`。

## 模块结构

- [main.xu](main.xu)：主入口（`@main`）、模型加载器（GGUF / SafeTensors / HF 分片目录）、Paged KV Cache、SIMD/融合前向核、多线程 CPU 线程池（`--threads N`）、连续批处理 HTTP/SSE 服务、LoRA/DPO/GRPO/RLVR/蒸馏训练器、投机解码与困惑度评测。
- [vision/mod.xu](vision/mod.xu)（`@vision`）：`--mmproj` ViT+MLP 视觉编码器，支持 SafeTensors 投影器与 `mmproj.gguf`（`F32`/`F16`/`BF16`），支持 PNG、JPEG、PPM、24 位 BMP、base64 `data:` URI、`http(s)://` URL 与 `rgb:` 解码，内置 SSRF/LFI 图像加载策略（`ImageLoadPolicy`）、双线性缩放与多图嵌入提取。
- [gbnf/mod.xu](gbnf/mod.xu)（`@gbnf`）：GBNF 语法编译器、Trie 索引 `VocabIndex` + `GbnfMaskCache`（含 `grammar_hash` 键校验）与原生 JSON Schema → GBNF 编译器（支持 `--json-schema` 与 HTTP `response_format`/`text.format`，包含 `$ref`/`$defs`、`allOf`、`anyOf`/`oneOf`、`enum`/`const`、`pattern` 及数值/长度/数组边界）。
- [quantize/mod.xu](quantize/mod.xu)（`@quantize`）：多源离线 GGUF v3 量化器，支持 SafeTensors（`F32`/`F16`/`BF16`）、HuggingFace 目录或现有 GGUF 文件，输出 `q4_0`、`q8_0`、`q4_k`、`q5_k`、`q6_k`、`q4_k_m` 与 `q5_k_m`。
- [models/mod.xu](models/mod.xu)（`@models`）：本地模型缓存管理（`models list`、`models pull`、`models rm`）。

## 支持格式与架构

- **模型容器**：HuggingFace 目录（`config.json` + 单文件或分片 `model.safetensors` + `tokenizer.json` / `tokenizer_config.json`，支持 `F32`/`F16`/`BF16`/`F8_E4M3`）、单文件 SafeTensors 与流式 GGUF（`F32`、`F16`、`BF16`、`F8_E4M3`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q8_0`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`，含 `p4k4` SIMD 重排与 `--q8k-act` / `--f32-act` 整数激活点积）。
- **模型架构**：LLaMA、Qwen2 / Qwen3（`qkv` 偏置、`qk_norm`、`attention.key_length`）、Gemma / Gemma2、Mistral（滑动窗口）、MoE 混合专家（Mixtral、Qwen2-MoE、DeepSeek 共享专家）、MLA 多头潜在注意力（DeepSeek-V2/V3/R1）、**Mamba SSM 与混合架构**（含投机解码拒绝时状态快照回放回滚）、**VLM 多模态（`--mmproj`）** 及内联 `<image>` 交织、部分 RoPE、交错/NeoX RoPE（`--rope-type auto|norm|neox`）与线性/YaRN RoPE 缩放。
- **分词器与对话模板**：SentencePiece BPE、GPT-2 字节级 BPE、`ids:1,2,3` 显式输入与自动模板检测（ChatML / Llama-3 / Gemma / Mistral）。

## 构建与验证

```sh
make check
make build
make test
```

- `make build`：启用 `--tensor-fusion --tensor-fast-math` 编译 `build/xllm`。
- `make build-strict`：仅启用 `--tensor-fusion` 编译严格浮点模式 `build/xllm-strict`。
- `make bench-cpp`：与 Clang C++（`-O3` / `-O3 -ffast-math`）进行同构推理基准对比。
- `make bench-llamacpp MODEL=/path/to/model.gguf`：与 `llama.cpp` 对比分词、贪婪解码一致性、吞吐与内存占用。

## 常用子命令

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

## 已知边界

- **仅 CPU 执行**：`xllm` 通过 `#sync/pool` 多线程与 `#tensor` MIR SIMD 融合在 CPU 上执行，不直接调度 `packages/metal`、CUDA 或 Vulkan GPU（GPU 推理见 `packages/gpu` 与 `packages/llm_metal`）。
- **不支持的 imatrix 类型**：暂不支持 `IQ1`–`IQ4` imatrix 量化格式。
- **CPU `f32` LoRA 训练**：后训练子命令仅在 CPU 上以 `f32` 更新 LoRA 适配器。


## 参考文献与致谢

本仓库涉及的学术论文、技术规范与开放标准完整致谢清单见 [REFERENCES.md](REFERENCES.md)（每次正式发布前强制核对并更新）。

## 许可证

本项目采用 [Xu Commercial License 1.0](LICENSE) 商业授权协议（个人学习、非商业与评估用途免费；任何商业、企业、生产环境使用及 AI/ML 训练与数据挖掘均需获取书面商业授权，详见 [xulang.org](https://xulang.org)）。
