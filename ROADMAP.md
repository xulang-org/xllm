# xllm Roadmap

**Vision**: Build `xllm` into a competitive, zero-dependency, pure-Xu single-binary LLM inference engine (`0` non-system dynamic libraries on macOS), while keeping low-level primitives (`#tensor`, `#gpu`, `packages/*`) cleanly separated in their underlying repositories.

---

## Phase 1: CPU Scaling, Zero-Alloc K-Quant, Parallel Attention & Zero-Copy Loading — [Done]

**Goal**: Eliminate redundant DRAM weight traffic, per-matmul heap allocations, P+E straggler stalls, and syscall model-loading overhead on multi-core CPUs.

### Milestones
1. **Dedicated `@mt` parallel kernel package ([mt/mod.xu](mt/mod.xu))**:
   - Compiled with `mod_id == "mt"` (`poll_loops = false` for zero coroutine preemption polls inside OS worker threads).
   - Zero heap allocations, zero panicking slice indexing, raw-pointer `ffi` + `#tensor` stubs only.
2. **Dynamic work-stealing & L1/L2-tiled prefill GEMM (`Q4_0` / `Q8_0` / `F32`)**:
   - Atomic `atomic_add` chunk stealing (`ctx+448`) across worker threads eliminates P+E heterogeneous core straggler stalls on Apple Silicon.
   - Reusable `MtScratch.gemm_tmp` scratch buffer; row-sharded tiled GEMM (`worker_{q4,q8}_p4k4_gemm_rows` / `worker_f32_gemm_rows`) and row-sharded decode GEMV (`worker_{q4,q8}_p4k4_rows` / `worker_f32_rows`).
3. **Zero-allocation `Q8_K` scratch, activation reuse & cache-resident K-quant GEMM (`Q4_K` / `Q5_K` / `Q6_K`)**:
   - Reusable `MtScratch` `q8k_qs` / `q8k_d` / `q8k_bsums` buffers (`matmat_compact_ex` + `parallel_compact_kquant`).
   - Reuse quantized `Q8_K` activations across `wq`/`wk`/`wv` and `w1`/`w3` projections.
   - Single batch quantization pass followed by one `parallel_for_raw` barrier with `r`-outer / `mi`-inner loop ordering for bit-exact parity (`0.00e+00`) between `1T` and `4T+`.
4. **Parallel FFN SiLU activation & Multi-head Attention**:
   - Dynamic work-stealing `worker_silu_mul_f32` and `worker_attn_f32_heads` (both prefill `P >= 24` and long-context decode `pos >= 511`) with disjoint per-head score buffers (`attn_scores`).
5. **Zero-copy `#os/mmap` model loading**:
   - Direct `mmap.open` + `advise_sequential` for GGUF and SafeTensors, eliminating full-file copies and streaming syscalls (with `os.File` / `os.read` fallback).

### Verified Results (`dim=2048, hidden=5632, L=8, n_heads=16, n_kv_heads=8`, Apple M4 `4P+6E`)
- `make check`, `make build`, `make build-strict`, `test_tensor_types.py`, and full `make test` PASS; `/usr/bin/otool -L build/xllm` links ONLY `/usr/lib/libSystem.B.dylib`.
- Zero-copy `mmap` load time (`q4_k` ~212 MB): **3 ms** (down from ~384 ms).
- `q4_k` (`--q8k-act`, `P=32`): 4T prefill **275.6 tok/s** (`1.88x` decode `184.3 tok/s`, vs baseline `182.8` / `142.3 tok/s`), 8T prefill **349.2 tok/s** (`212.0 tok/s` decode).
- `q4_k` (`--q8k-act`, `P=256`): 4T prefill **247.6 tok/s** (vs `161.0` baseline), 4T decode **161.6 tok/s** (`1.99x` vs `1T`, vs `108.1` baseline); 8T prefill **322.8 tok/s**.
- `q4_0` (`P=32`): 8T prefill **1054.6 tok/s** (`2.59x`, vs `941.9` baseline), 8T decode **241.6 tok/s** (vs `200.5` baseline).
- Parity: `--threads 4 == --threads 1` across `f32`/`q4_0`/`q8_0` (`<= 5.96e-07`), bit-exact `0.00e+00` on `q4_k`/`q5_k`/`q6_k`, plus `P=32`/`P=256`/`P=512` `1T == 4T` token match.

---

## Phase 2: Pure-Xu Metal GPU Backend via Stdlib `#gpu` — [Done]

**Goal**: Add native Apple Silicon GPU acceleration using Xu's built-in `#gpu` Metal backend with zero external C/ObjC dependencies and zero-copy unified-memory weights.

### Milestones
1. **Zero-copy `#os/mmap` + `#gpu` runtime primitives (`xu/src/`)**:
   - `Mapping.advise_dontneed` (`MADV_DONTNEED`), `Device.buffer_from_host_nocopy` (`newBufferWithBytesNoCopy:length:options:deallocator:`, `zcopy=true` zero-copy `mmap` K-quant bindings), `Device.buffer_shared_ptr`, and single-pass `ComputePass.write_buffer`.
2. **`gpu_metal/` pure-Xu Metal inference engine ([gpu_metal/mod.xu](gpu_metal/mod.xu), [gpu_metal/shaders.xu](gpu_metal/shaders.xu))**:
   - Single `ComputePass` serial command encoder per token/prefill chunk (`MTLResourceStorageModeShared` unified memory, uniform offset packing via `StdParams` / `RowParams`).
   - Hardware `simdgroup_float8x8` tensor-core prefill GEMM (`gemm_mm_{f32,q4_0_p4k4,q8_0_p4k4,q4_k,q5_k,q6_k}`, `m_cnt >= 8`), dedicated low-register decode GEMV (`gemv_q4_0_p4k4`, `gemv_q4_k` with aligned `q4k_acc_pair` FMA accumulation for bit-exact `seq == cb`), batched decode GEMM (`gemm_*`), register-accumulated FlashAttention (`flash_attn_rows_f32`), `embed_*`, `rmsnorm*`, `head_rmsnorm*`, `bias_add*`, `rope*`, `kv_write*`, `vadd*`, `ffn_act*`, and `logit_softcap_argmax_f32`.
3. **CLI & Scheduler integration ([main.xu](main.xu))**:
   - `--gpu`, `-ngl N` / `--gpu-layers N` partial & full offload hooks across `forward_token`, `forward_rows`, `forward_prefill_batch`, `forward_decode_batch`, continuous batching, and HTTP `serve`.

### Verified Results (`dim=2048, hidden=5632, L=8`, 217.2 MB, Apple M4 `4P+6E` / 10-core GPU)
- `make check`, `make build`, `make build-strict`, `test_tensor_types.py` (4/4 OK), and full `make test` PASS; `/usr/bin/otool -L build/xllm` links ONLY `/usr/lib/libSystem.B.dylib`.
- **12/12 Metal parity tests PASS** ([scripts/test_metal_gpu.py](scripts/test_metal_gpu.py)): `f32` (`3.58e-07`), `q4_0` (`4.77e-07`), `q4_0 -ngl 1` (`1.09e-02`), `q8_0` (`5.96e-07`), `q4_k` `zcopy=true` (`1.19e-06`), `q4_k -ngl 1` (`5.96e-07`), `q5_k` `zcopy=true` (`7.15e-07`), `q6_k` `zcopy=true` (`9.54e-07`), `qwen2_bias_qknorm` (`9.54e-07`), `gemma2_geglu_postnorm` (`9.54e-07`) — all `seq == cb` bit-exact — plus `generate --gpu` and `P=32` `gemm_mm` prefill parity across all 6 formats (`f32`/`q4_0`/`q8_0`/`q4_k`/`q5_k`/`q6_k`).
- **`Q4_0` (`dim=2048, L=8`)**:
  - `P=32` prefill: Metal `--gpu` **1726.8 tok/s** (`ttft=18.5 ms`, `3.83x` vs CPU 1T `451.0`, `1.73x` vs CPU 8T `1000.2`); decode `207.0 tok/s` (`p50=4.7 ms`).
  - `P=256` prefill: Metal `--gpu` **1456.9 tok/s** (`ttft=175.7 ms`, `3.85x` vs CPU 1T `378.6`, `2.77x` vs CPU 8T `526.3`); decode `136.8 tok/s`.
  - `CB (4 slots, G=16)`: CPU 8T `352.0 tok/s`, Metal `--gpu` `296.2 tok/s`.
- **`Q4_K` (`dim=2048, L=8`, zero-copy `mmap`)**:
  - `P=32` prefill: Metal `--gpu` **1689.5 tok/s** (`ttft=18.9 ms`, `254.71x` vs CPU 1T `6.6`, `5.96x` vs CPU 8T `283.7`); decode `158.3 tok/s` (`p50=6.4 ms`).
  - `P=256` prefill: Metal `--gpu` **1467.6 tok/s** (`ttft=174.4 ms`, `182.96x` vs CPU 1T `8.0`, `4.66x` vs CPU 8T `314.8`); decode `139.9 tok/s` (`p50=6.7 ms`).
  - `CB (4 slots, G=16)`: CPU 8T `272.0 tok/s`, Metal `--gpu` `255.4 tok/s`.

---

## Phase 3A: Gemma-4 Architecture, Quant Coverage, Modular Refactor & Chat UX

**Goal**: Support real-world `Gemma-4` (`E2B`/`31B`) GGUF models end-to-end on CPU + Metal, split `main.xu` into maintainable subpackages, and deliver an interactive chat CLI.

### Milestones
1. **Gemma-4 architecture & quantization kernels**:
   - Full `gemma4` loader & execution: alternating Sliding Window Attention (SWA) vs Full attention (`head_dim=256/512`), per-layer KV heads & `shared_kv_layers`, per-layer `feed_forward_length`, per-layer embeddings (`per_layer_token_embd` / `per_layer_model_proj` / `inp_gate` / `proj`), `layer_output_scale`, `post_norm`, `final_logit_softcapping=30.0`, and `gemma4` tokenizer.
   - Mixed-quant CPU + Metal kernels: `BF16`, `IQ3_XS`, `IQ4_NL` / `IQ4_XS` dequantization & SIMD/MSL dot-product kernels targeting local `~/ai/models/gemma-4/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive.gguf` (3.13 GB) and `gemma-4-31b-it-uncensored-heretic.Q4_K_M.gguf` (18.69 GB).
2. **Modular package refactor & Interactive Chat**:
   - Split `main.xu` into clean subpackages (`gguf/`, `tokenizer/`, `sampler/`, `kv/`, `server/`, `train/`, `cli/`) while preserving `XU_TENSOR_FUSION=1` hot-path lowering and zero-dylib linkage.
   - Add `xllm chat` REPL with token streaming, auto-detected chat templates, `/reset`, `/stats`, and system prompt support.

---

## Phase 3B: Surpassing Strata — 3-Tier VRAM / RAM / NVMe SSD Streaming Engine

**Goal**: Run oversized models exceeding unified memory/VRAM (e.g., 30B–70B+ on 16 GB Apple Silicon) smoothly with a pure-Xu 3-tier memory/storage hierarchy that outperforms Strata.

### Milestones
1. **Layer-wise 3-Tier Weight Scheduler (`VRAM` / `RAM` / `NVMe mmap`)**:
   - Pin hot embeddings, shared norms, and top-priority layers in Metal buffers; keep active window layers zero-copy `mmap`-backed (`newBufferWithBytesNoCopy`); asynchronously prefetch upcoming layer pages and release consumed weight pages via `Mapping.advise_dontneed` (`madvise(MADV_DONTNEED)`) to prevent macOS compressed-memory thrashing.
2. **Adaptive Compute-vs-Transfer Overlap & KV Spill**:
   - Overlap layer `i+1` CPU/SSD prefetch & zero-copy staging with layer `i` GPU compute on a separate thread/queue, plus tiered KV-cache compression/spill (`F16`/`Q8_0`/host-page offload) for long-context execution under tight RAM caps.

---

## Phase 4: Cross-Platform GPU & CPU Microarchitecture Scaling

**Goal**: Bring GPU acceleration to Linux/Windows and coordinate new SIMD microkernels.

### Milestones
1. Vulkan 1.2 (Linux SPIR-V) and D3D12 (Windows HLSL/DXIL) compute backends over stdlib `#gpu`.
2. Coordinate with `xu` compiler/stdlib for ARM64 `i8mm` (`smmla`) and x86-64 AVX2 K-quant & `Q4_0` microkernels.

---

## Phase 5: Long-Context Hardening, Real-Model Benchmarks & Release Engineering

**Goal**: Harden long-context serving and establish reproducible real-model benchmarks against `llama.cpp`.

### Milestones
1. 32k–128k context FlashDecoding split-K attention.
2. GPU + CPU quantized KV cache (`f16`, `q8_0`, `fp8`).
3. Automated `bench_vs_llamacpp.py` matrix (CPU + Metal GPU vs `/opt/homebrew/bin/llama-bench` and `llama-cli` across real GGUF models including `~/ai/models/gemma-4/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive.gguf` and `gemma-4-31b-it-uncensored-heretic.Q4_K_M.gguf`).
4. Release packaging (`v0.2.0` -> `v1.0.0`).
