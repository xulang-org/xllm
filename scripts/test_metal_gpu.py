#!/usr/bin/env python3
"""Verify & benchmark pure-Xu Apple Silicon Metal GPU inference vs CPU (1T/4T/8T)."""

import argparse
from pathlib import Path
import random
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_xllm as tx


def max_seq_logit_diff(seq_a, seq_b):
    assert seq_a.keys() == seq_b.keys(), (seq_a.keys(), seq_b.keys())
    worst = 0.0
    for r in seq_a:
        ta = [t for t, _ in seq_a[r]]
        tb = [t for t, _ in seq_b[r]]
        assert ta == tb, f"req {r}: GPU tokens {ta} != CPU tokens {tb}"
        for (_, ba), (_, bb) in zip(seq_a[r], seq_b[r]):
            diff = abs(tx.bits_to_f32(ba) - tx.bits_to_f32(bb))
            if diff > worst:
                worst = diff
    return worst


def verify_gpu_vs_cpu(exe, model_path, label, cpu_verify_cmd, want_fmt, tol, want_ngl, want_zero_copy=None, gpu_extra=None):
    cpu_out = tx.run([exe, cpu_verify_cmd, str(model_path)])
    gpu_out = tx.run([exe, "verify", str(model_path), "--gpu", *(gpu_extra or [])])
    seq_c, cb_c, meta_c = tx.parse_verify(cpu_out)
    seq_g, cb_g, meta_g = tx.parse_verify(gpu_out)

    assert seq_c == cb_c, f"{label}: CPU seq != cb"
    assert seq_g == cb_g, f"{label}: GPU seq != cb"
    assert meta_g.get("format") == want_fmt, (label, meta_g)
    assert int(meta_g.get("metal_layers", -1)) == want_ngl, (label, meta_g)
    if want_zero_copy is not None:
        assert meta_g.get("metal_zero_copy") == ("true" if want_zero_copy else "false"), (label, meta_g)
    free_num, free_den = map(int, meta_g["kv_free_after"].split("/"))
    assert free_num == free_den and free_den > 0, (label, meta_g)

    diff = max_seq_logit_diff(seq_g, seq_c)
    assert diff < tol, f"{label}: GPU vs CPU logit diff {diff} >= tol {tol}"
    print(f"[PASS] {label:22} fmt={want_fmt:4} ngl={want_ngl} zcopy={meta_g.get('metal_zero_copy')} seq==cb max_diff={diff:.2e}")


def verify_partial_offload(exe, model_path, label, cpu_verify_cmd, tol, ngl=1):
    cpu_out = tx.run([exe, cpu_verify_cmd, str(model_path)])
    gpu_out = tx.run([exe, "verify", str(model_path), "-ngl", str(ngl)])
    seq_c, cb_c, _ = tx.parse_verify(cpu_out)
    seq_g, cb_g, meta_g = tx.parse_verify(gpu_out)
    assert seq_g == cb_g, f"{label} (-ngl {ngl}): GPU+CPU seq != cb"
    assert int(meta_g.get("metal_layers", -1)) == ngl, (label, meta_g)
    diff = max_seq_logit_diff(seq_g, seq_c)
    assert diff < tol, f"{label} (-ngl {ngl}): diff {diff} >= {tol}"
    print(f"[PASS] {label:22} -ngl {ngl} partial offload seq==cb max_diff={diff:.2e}")


def parse_bench_gpu(output):
    out = {}
    for line in output.splitlines():
        k, v = line.split(":", 1)
        out[k] = v if k in ("tokens", "metal_zero_copy") else int(v)
    return out


def write_fast_bench_gguf(path, cfg, quant_mode):
    dim = cfg["dim"]
    hidden = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    n_kv = cfg["n_kv_heads"]
    head_dim = dim // n_heads
    kv_dim = n_kv * head_dim
    vocab = cfg["vocab_size"]
    max_seq = cfg["max_seq_len"]

    if quant_mode == "q4_0":
        gtype, elems_per_blk, blk_bytes, n_slab = 2, 32, 18, 1024
    elif quant_mode == "q4_k":
        gtype, elems_per_blk, blk_bytes, n_slab = 12, 256, 144, 512
    else:
        raise ValueError(quant_mode)

    rng = random.Random(20261217)
    slab = bytearray()
    for _ in range(n_slab):
        if quant_mode == "q4_0":
            slab.extend(struct.pack("<e", 0.012))
            slab.extend(rng.randbytes(16))
        else:
            slab.extend(struct.pack("<ee", 0.004, 0.002))
            slab.extend(bytes(rng.randrange(1, 6) for _ in range(12)))
            slab.extend(rng.randbytes(128))
    slab_mv = memoryview(slab)

    tok_arr = struct.pack("<IQ", 8, vocab) + b"".join(tx.pack_gguf_str(f"tok_{i}") for i in range(vocab))
    kv_entries = [
        ("general.architecture", 8, tx.pack_gguf_str("llama")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("llama.embedding_length", 4, struct.pack("<I", dim)),
        ("llama.feed_forward_length", 4, struct.pack("<I", hidden)),
        ("llama.block_count", 4, struct.pack("<I", n_layers)),
        ("llama.attention.head_count", 4, struct.pack("<I", n_heads)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        ("llama.context_length", 4, struct.pack("<I", max_seq)),
        ("llama.rope.freq_base", 6, struct.pack("<f", float(cfg["rope_theta"]))),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        ("tokenizer.ggml.model", 8, tx.pack_gguf_str("llama")),
        ("tokenizer.ggml.tokens", 9, tok_arr),
    ]

    specs = [("token_embd.weight", [dim, vocab], gtype, vocab, dim)]
    for l in range(n_layers):
        gp = f"blk.{l}."
        specs.append((gp + "attn_norm.weight", [dim], 0, 1, dim))
        specs.append((gp + "attn_q.weight", [dim, dim], gtype, dim, dim))
        specs.append((gp + "attn_k.weight", [dim, kv_dim], gtype, kv_dim, dim))
        specs.append((gp + "attn_v.weight", [dim, kv_dim], gtype, kv_dim, dim))
        specs.append((gp + "attn_output.weight", [dim, dim], gtype, dim, dim))
        specs.append((gp + "ffn_norm.weight", [dim], 0, 1, dim))
        specs.append((gp + "ffn_gate.weight", [dim, hidden], gtype, hidden, dim))
        specs.append((gp + "ffn_up.weight", [dim, hidden], gtype, hidden, dim))
        specs.append((gp + "ffn_down.weight", [hidden, dim], gtype, dim, hidden))
    specs.append(("output_norm.weight", [dim], 0, 1, dim))
    specs.append(("output.weight", [dim, vocab], gtype, vocab, dim))

    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(specs), len(kv_entries)))
    for k, vtype, payload in kv_entries:
        header.extend(tx.pack_gguf_str(k))
        header.extend(struct.pack("<I", vtype))
        header.extend(payload)

    rel_off = 0
    for name, dims, dt, rows, cols in specs:
        header.extend(tx.pack_gguf_str(name))
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", dt, rel_off))
        nbytes = rows * (cols * 4 if dt == 0 else (cols // elems_per_blk) * blk_bytes)
        rel_off += ((nbytes + 31) // 32) * 32

    pad_hdr = (32 - (len(header) % 32)) % 32
    header.extend(b"\x00" * pad_hdr)

    norm_bytes = struct.pack(f"<{dim}f", *([1.0] * dim))
    with open(path, "wb") as f:
        f.write(header)
        for ti, (name, dims, dt, rows, cols) in enumerate(specs):
            if dt == 0:
                f.write(norm_bytes)
                nbytes = len(norm_bytes)
            else:
                nb = cols // elems_per_blk
                row_bytes = nb * blk_bytes
                span = max(1, n_slab - nb)
                chunk = bytearray()
                for r in range(rows):
                    b0 = (r * 37 + ti * 13) % span
                    off = b0 * blk_bytes
                    chunk.extend(slab_mv[off:off + row_bytes])
                f.write(chunk)
                nbytes = len(chunk)
            pad = (32 - (nbytes % 32)) % 32
            if pad:
                f.write(b"\x00" * pad)


def bench_one(exe, model_path, mode_args, bench_cmd="bench"):
    st = parse_bench_gpu(tx.run([exe, bench_cmd, str(model_path), *mode_args]))
    dec_tok_s = st["decode_steps"] * 1e9 / max(1, st["decode_total_ns"])
    pref_tok_s = st["prefill_tokens"] * 1e9 / max(1, st["prefill_ns"])
    cb_tok_s = (st["cb_steps"] * 1e9 / st["cb_total_ns"]) if st.get("cb_total_ns", 0) > 0 else 0.0
    toks = [int(t) for t in st["tokens"].split(",")] if st.get("tokens") else []
    return pref_tok_s, dec_tok_s, cb_tok_s, st["ttft_ns"] / 1e6, st["decode_p50_ns"] / 1e6, toks, st


def main():
    parser = argparse.ArgumentParser(description="Verify & benchmark Metal GPU backend in xllm.")
    parser.add_argument("--exe", type=Path, default=tx.XLLM_ROOT / "build/xllm")
    args = parser.parse_args()
    exe = args.exe.resolve()
    assert exe.is_file(), f"Missing executable: {exe}"

    with tempfile.TemporaryDirectory(prefix="xllm_metal_") as td:
        work = Path(td)
        tensors = tx.generate_weight_dict(tx.CFG)

        # 1. All 6 weight formats (F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)
        f32_path = work / "m_f32.st"
        tx.write_safetensors(f32_path, tx.CFG, tensors)
        verify_gpu_vs_cpu(exe, f32_path, "f32_safetensors", "verify", "f32", 1e-3, tx.CFG["n_layers"])

        q4_path = work / "m_q4_0.gguf"
        tx.write_gguf_q4_0(q4_path, tx.CFG, tensors)
        verify_gpu_vs_cpu(exe, q4_path, "q4_0_p4k4", "verify-f32act", "q4_0", 2e-2, tx.CFG["n_layers"])
        verify_partial_offload(exe, q4_path, "q4_0_partial", "verify-f32act", 2e-2, ngl=1)

        q8_path = work / "m_q8_0.gguf"
        tx.write_gguf_q4_0(q8_path, tx.CFG, tensors, quant_mode="q8_0")
        verify_gpu_vs_cpu(exe, q8_path, "q8_0_p4k4", "verify-f32act", "q8_0", 2e-2, tx.CFG["n_layers"])

        for kq in ("q4_k", "q5_k", "q6_k"):
            kpath = work / f"m_{kq}.gguf"
            tx.write_gguf_q4_0(kpath, tx.CFG, tensors, quant_mode=kq)
            verify_gpu_vs_cpu(exe, kpath, f"{kq}_mmap_nocopy", "verify", kq, 2e-2, tx.CFG["n_layers"], want_zero_copy=True)
            if kq == "q4_k":
                verify_gpu_vs_cpu(exe, kpath, "q4_k_kv_f16", "verify", kq, 2e-2, tx.CFG["n_layers"], want_zero_copy=True, gpu_extra=["--kv-dtype", "f16"])
                verify_partial_offload(exe, kpath, "q4_k_partial", "verify", 2e-2, ngl=1)

        # 2. Architectural variants: Qwen2 biases + qk_norm, Gemma2 (post_norms + GeGLU + softcaps + embed_scale)
        rng = random.Random(20261217)
        dim = tx.CFG["dim"]
        head_dim = dim // tx.CFG["n_heads"]
        kv_dim = tx.CFG["n_kv_heads"] * head_dim
        biases = [
            (tx.gen_weights(rng, dim, 0.05), tx.gen_weights(rng, kv_dim, 0.05), tx.gen_weights(rng, kv_dim, 0.05))
            for _ in range(tx.CFG["n_layers"])
        ]
        qk_norms = [
            ([tx.f32(0.8 + 0.3 * rng.random()) for _ in range(head_dim)],
             [tx.f32(0.8 + 0.3 * rng.random()) for _ in range(head_dim)])
            for _ in range(tx.CFG["n_layers"])
        ]
        qwen_path = work / "m_qwen_bias_qknorm.gguf"
        tx.write_gguf_q4_0(qwen_path, tx.CFG, tensors, biases=biases, qwen_mode=True, qk_norms=qk_norms)
        verify_gpu_vs_cpu(exe, qwen_path, "qwen2_bias_qknorm", "verify-f32act", "q4_0", 2e-2, tx.CFG["n_layers"])

        post_norms = [
            ([tx.f32(0.85 + 0.3 * rng.random()) for _ in range(dim)],
             [tx.f32(0.85 + 0.3 * rng.random()) for _ in range(dim)])
            for _ in range(tx.CFG["n_layers"])
        ]
        gemma_path = work / "m_gemma2.gguf"
        tx.write_gguf_q4_0(
            gemma_path, tx.CFG, tensors,
            arch_name="gemma2", post_norms=post_norms,
            extra_kv=[
                ("gemma2.attn_logit_softcapping", 6, struct.pack("<f", 20.0)),
                ("gemma2.final_logit_softcapping", 6, struct.pack("<f", 30.0)),
            ],
        )
        verify_gpu_vs_cpu(exe, gemma_path, "gemma2_geglu_postnorm", "verify-f32act", "q4_0", 2e-2, tx.CFG["n_layers"])

        # 3. generate --gpu parity + P=32 prefill parity across all 6 formats (exercises gemm_mm_* kernels)
        gen_cpu = tx.run([exe, "generate", str(work / "m_q4_k.gguf"), "ids:1,7,42", "6", "0", "40"]).splitlines()
        gen_gpu = tx.run([exe, "generate", str(work / "m_q4_k.gguf"), "ids:1,7,42", "6", "0", "40", "--gpu"]).splitlines()
        kv_c = dict(l.split(":", 1) for l in gen_cpu)
        kv_g = dict(l.split(":", 1) for l in gen_gpu)
        assert kv_c["generated_ids"] == kv_g["generated_ids"], (kv_c, kv_g)
        print(f"[PASS] {'generate --gpu':22} ids={kv_g['generated_ids']}")

        for fmt_tag, mpath, cpu_bcmd in (
            ("f32", f32_path, "bench"),
            ("q4_0", q4_path, "bench-f32act"),
            ("q8_0", q8_path, "bench-f32act"),
            ("q4_k", work / "m_q4_k.gguf", "bench"),
            ("q5_k", work / "m_q5_k.gguf", "bench"),
            ("q6_k", work / "m_q6_k.gguf", "bench"),
        ):
            _, _, _, _, _, tc, _ = bench_one(exe, mpath, ["8", "single", "32"], bench_cmd=cpu_bcmd)
            _, _, _, _, _, tg, _ = bench_one(exe, mpath, ["8", "single", "32", "--gpu"], bench_cmd="bench")
            assert tg == tc, f"P=32 gemm_mm parity failed for {fmt_tag}: {tg} vs {tc}"
        print("[PASS] P=32 prefill gemm_mm parity (all 6 formats: f32/q4_0/q8_0/q4_k/q5_k/q6_k)")

        # 4. Large-scale benchmark (dim=2048, hidden=5632, L=8, n_heads=16, n_kv_heads=8, vocab=2048)
        big_cfg = {
            "dim": 2048,
            "hidden_dim": 5632,
            "n_layers": 8,
            "n_heads": 16,
            "n_kv_heads": 8,
            "vocab_size": 2048,
            "max_seq_len": 512,
            "rope_theta": 10000,
        }
        print("\nBuilding dim=2048 L=8 benchmark models...")
        big_q4 = work / "big_q4_0.gguf"
        write_fast_bench_gguf(big_q4, big_cfg, "q4_0")
        big_q4k = work / "big_q4_k.gguf"
        write_fast_bench_gguf(big_q4k, big_cfg, "q4_k")
        print(f"Built big_q4_0={big_q4.stat().st_size/1e6:.1f} MB, big_q4_k={big_q4k.stat().st_size/1e6:.1f} MB")

        for fmt_label, mpath, fmt in (
            ("Q4_0 (dim=2048,L=8)", big_q4, "q4_0"),
            ("Q4_K (dim=2048,L=8)", big_q4k, "q4_k"),
        ):
            print(f"\n=== {fmt_label} ===")
            for plen in (32, 256):
                cpu_ref = None
                f32act_toks = None
                if fmt == "q4_0":
                    _, _, _, _, _, f32act_toks, _ = bench_one(
                        exe, mpath, ["16", "single", str(plen), "--threads", "4"], bench_cmd="bench-f32act"
                    )
                cases = [
                    ("CPU 1T", ["--threads", "1"]),
                    ("CPU 4T", ["--threads", "4"]),
                    ("CPU 8T", ["--threads", "8"]),
                    ("Metal --gpu", ["--gpu"]),
                ]
                if plen == 256:
                    cases.append(("Metal f16kv", ["--gpu", "--kv-dtype", "f16"]))
                results = []
                for name, extra in cases:
                    pt, dt, _, ttft, p50, toks, st = bench_one(exe, mpath, ["16", "single", str(plen), *extra])
                    if name.startswith("Metal"):
                        assert int(st.get("metal_layers", 0)) == big_cfg["n_layers"], st
                        if fmt == "q4_k":
                            assert st.get("metal_zero_copy") == "true", st
                            assert toks == cpu_ref, f"{fmt_label} P={plen} {name} vs CPU-1T divergence: {toks} vs {cpu_ref}"
                        else:
                            assert toks == f32act_toks, f"{fmt_label} P={plen} {name} vs CPU-f32act divergence: {toks} vs {f32act_toks}"
                    else:
                        if cpu_ref is None:
                            cpu_ref = toks
                        else:
                            assert toks == cpu_ref, f"{fmt_label} P={plen} {name} vs CPU-1T divergence: {toks} vs {cpu_ref}"
                    results.append((name, pt, dt, ttft, p50))
                base_pt, base_dt = results[0][1], results[0][2]
                for name, pt, dt, ttft, p50 in results:
                    print(
                        f"  P={plen:3} {name:12} | prefill={pt:7.1f} tok/s ({pt/base_pt:5.2f}x) | "
                        f"decode={dt:6.1f} tok/s ({dt/base_dt:5.2f}x) | ttft={ttft:6.1f} ms p50={p50:5.1f} ms"
                    )
            _, _, cb_8t, _, _, _, _ = bench_one(exe, mpath, ["16", "cb", "1", "--threads", "8"])
            _, _, cb_gpu, _, _, _, _ = bench_one(exe, mpath, ["16", "cb", "1", "--gpu"])
            print(f"  CB (4 slots, G=16): CPU 8T={cb_8t:6.1f} tok/s | Metal --gpu={cb_gpu:6.1f} tok/s ({cb_gpu/max(1e-9,cb_8t):5.2f}x vs 8T)")


if __name__ == "__main__":
    main()
