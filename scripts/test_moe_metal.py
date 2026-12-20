#!/usr/bin/env python3
"""Verify Metal MoE inference and bounded VRAM Hot-Expert LRU cache."""

import argparse
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gemma4 as tg4
import test_xllm as tx


def parse_kv(stdout: str) -> dict:
    out = {}
    for line in stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k] = v
    return out


def run_cmd(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout, proc.stderr


def build_synth_moe_gguf(
    path: Path,
    seed: int,
    arch: str,
    mixed_dense_l0: bool,
    packed_3d: bool,
    use_sigmoid: bool,
    with_bias: bool,
    with_shared: bool,
    with_sh_gate: bool,
):
    rng = random.Random(seed)
    dim = 256
    n_layers = 2
    n_heads = 4
    n_kv_heads = 2
    hd = 64
    hid = 256
    exp_cnt = 6
    k_used = 2
    exp_h = 256
    sh_h = 256
    vocab = 128

    blobs = []

    def add_f32(name, dims, vals):
        blobs.append((name, dims, 0, struct.pack(f"<{len(vals)}f", *vals)))

    def add_q4k(name, rows, cols):
        raw, _ = tg4.make_rand_q4k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 12, raw))

    def add_q4k_3d(name, n_exp, rows, cols):
        chunks = []
        for _ in range(n_exp):
            raw, _ = tg4.make_rand_q4k_matrix(rng, rows, cols)
            chunks.append(raw)
        blobs.append((name, [cols, rows, n_exp], 12, b"".join(chunks)))

    add_q4k("token_embd.weight", vocab, dim)
    for l in range(n_layers):
        p = f"blk.{l}."
        add_f32(p + "attn_norm.weight", [dim], [rng.uniform(0.8, 1.2) for _ in range(dim)])
        add_q4k(p + "attn_q.weight", n_heads * hd, dim)
        add_q4k(p + "attn_k.weight", n_kv_heads * hd, dim)
        add_q4k(p + "attn_v.weight", n_kv_heads * hd, dim)
        add_q4k(p + "attn_output.weight", dim, n_heads * hd)
        add_f32(p + "ffn_norm.weight", [dim], [rng.uniform(0.8, 1.2) for _ in range(dim)])

        is_moe_l = not (mixed_dense_l0 and l == 0)
        if not is_moe_l:
            add_q4k(p + "ffn_gate.weight", hid, dim)
            add_q4k(p + "ffn_up.weight", hid, dim)
            add_q4k(p + "ffn_down.weight", dim, hid)
        else:
            add_f32(p + "ffn_gate_inp.weight", [dim, exp_cnt], [rng.uniform(-0.3, 0.3) for _ in range(exp_cnt * dim)])
            if with_bias:
                add_f32(p + "ffn_exp_probs_b.bias", [exp_cnt], [(e - 2.5) * 0.08 for e in range(exp_cnt)])
            if packed_3d:
                add_q4k_3d(p + "ffn_gate_exps.weight", exp_cnt, exp_h, dim)
                add_q4k_3d(p + "ffn_up_exps.weight", exp_cnt, exp_h, dim)
                add_q4k_3d(p + "ffn_down_exps.weight", exp_cnt, dim, exp_h)
            else:
                for e in range(exp_cnt):
                    add_q4k(p + f"ffn_gate.{e}.weight", exp_h, dim)
                    add_q4k(p + f"ffn_up.{e}.weight", exp_h, dim)
                    add_q4k(p + f"ffn_down.{e}.weight", dim, exp_h)
            if with_shared:
                add_q4k(p + "ffn_gate_shexp.weight", sh_h, dim)
                add_q4k(p + "ffn_up_shexp.weight", sh_h, dim)
                add_q4k(p + "ffn_down_shexp.weight", dim, sh_h)
                if with_sh_gate:
                    add_f32(p + "ffn_gate_inp_shexp.weight", [dim, 1], [rng.uniform(-0.2, 0.2) for _ in range(dim)])

    add_f32("output_norm.weight", [dim], [rng.uniform(0.8, 1.2) for _ in range(dim)])

    tok_arr = struct.pack("<IQ", 8, vocab) + b"".join(tx.pack_gguf_str(f"t{i}") for i in range(vocab))
    kvs = [
        ("general.architecture", 8, tx.pack_gguf_str(arch)),
        ("general.alignment", 4, struct.pack("<I", 32)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", dim)),
        (f"{arch}.feed_forward_length", 4, struct.pack("<I", hid)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", n_heads)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", n_kv_heads)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", hd)),
        (f"{arch}.attention.value_length", 4, struct.pack("<I", hd)),
        (f"{arch}.rope.dimension_count", 4, struct.pack("<I", hd)),
        (f"{arch}.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        (f"{arch}.context_length", 4, struct.pack("<I", 64)),
        (f"{arch}.expert_count", 4, struct.pack("<I", exp_cnt)),
        (f"{arch}.expert_used_count", 4, struct.pack("<I", k_used)),
        (f"{arch}.expert_feed_forward_length", 4, struct.pack("<I", exp_h)),
        (f"{arch}.expert_gating_func", 4, struct.pack("<I", 2 if use_sigmoid else 1)),
        (f"{arch}.expert_weights_norm", 7, b"\x01"),
        (f"{arch}.expert_weights_scale", 6, struct.pack("<f", 1.5 if use_sigmoid else 1.0)),
        ("tokenizer.ggml.model", 8, tx.pack_gguf_str("gpt2")),
        ("tokenizer.ggml.tokens", 9, tok_arr),
    ]
    if with_shared:
        kvs.append((f"{arch}.expert_shared_count", 4, struct.pack("<I", 1)))
        kvs.append((f"{arch}.expert_shared_feed_forward_length", 4, struct.pack("<I", sh_h)))
    tg4.write_gguf(path, kvs, blobs)


def verify_case(exe: str, model_path: Path, name: str, cache_slots_list):
    # 1. Verify (seq == cb) on CPU and GPU resident
    cpu_v_out, _ = run_cmd([exe, "verify", str(model_path)])
    gpu_v_out, _ = run_cmd([exe, "verify", str(model_path), "--gpu"])
    cpu_seq, cpu_cb, _ = tx.parse_verify(cpu_v_out)
    gpu_seq, gpu_cb, gpu_v = tx.parse_verify(gpu_v_out)
    assert cpu_seq == cpu_cb, f"{name}: CPU verify seq != cb"
    assert gpu_seq == gpu_cb, f"{name}: GPU verify seq != cb"
    assert gpu_v.get("metal_layers") == "2", f"{name}: GPU verify did not offload all layers: {gpu_v}"

    # 2. Generate 12 tokens from a 10-token prompt (exercises prefill MM + decode MV)
    prompt = "ids:1,7,15,23,31,45,59,73,88,101"
    cpu_g_out, _ = run_cmd([exe, "generate", str(model_path), prompt, "12", "0", "--ctx", "64", "--ignore-eos"])
    gpu_g_out, _ = run_cmd([exe, "generate", str(model_path), prompt, "12", "0", "--ctx", "64", "--ignore-eos", "--gpu"])
    cpu_g = parse_kv(cpu_g_out)
    gpu_g = parse_kv(gpu_g_out)
    assert gpu_g.get("metal_layers") == "2", f"{name}: Metal inactive on generate: {gpu_g}"
    assert cpu_g.get("generated_ids") == gpu_g.get("generated_ids"), (
        f"{name} CPU vs Metal resident mismatch:\n  CPU={cpu_g.get('generated_ids')}\n  GPU={gpu_g.get('generated_ids')}"
    )

    # 3. Verify bounded LRU expert cache across slot counts
    for slots in cache_slots_list:
        c_g_out, _ = run_cmd([
            exe, "generate", str(model_path), prompt, "12", "0",
            "--ctx", "64", "--ignore-eos", "--gpu", "--moe-cache-slots", str(slots),
        ])
        c_g = parse_kv(c_g_out)
        assert c_g.get("metal_layers") == "2", f"{name} slots={slots}: Metal inactive: {c_g}"
        assert c_g.get("metal_moe_cache_slots") == str(slots), f"{name}: unexpected cache slots: {c_g}"
        assert c_g.get("generated_ids") == gpu_g.get("generated_ids"), (
            f"{name} LRU cache (slots={slots}) mismatch:\n  RES={gpu_g.get('generated_ids')}\n  LRU={c_g.get('generated_ids')}"
        )
        hits = int(c_g.get("metal_moe_cache_hits", "0"))
        misses = int(c_g.get("metal_moe_cache_misses", "0"))
        assert hits > 0 and misses > 0, f"{name} slots={slots}: expected hits>0 & misses>0, got hits={hits} misses={misses}"

        # Also check bench mode with cache hits/misses reporting
        b_out, _ = run_cmd([
            exe, "bench", str(model_path), "1", "single", "12",
            "--ctx", "64", "--gpu", "--moe-cache-slots", str(slots),
        ])
        b_kv = parse_kv(b_out)
        assert int(b_kv.get("metal_moe_cache_hits", "0")) >= 0
        print(f"[PASS] {name} slots={slots}: tokens_match=True hits={hits} misses={misses}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build/xllm")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="xllm_moe_metal_") as td:
        tmp = Path(td)
        m1 = tmp / "qwen2moe_q4k.gguf"
        build_synth_moe_gguf(
            m1, seed=20261218, arch="qwen2moe", mixed_dense_l0=False,
            packed_3d=True, use_sigmoid=False, with_bias=False,
            with_shared=True, with_sh_gate=True,
        )
        verify_case(args.exe, m1, "qwen2moe_3d_q4k_shared", [4, 2])

        m2 = tmp / "deepseek_mixed_q4k.gguf"
        build_synth_moe_gguf(
            m2, seed=20261219, arch="deepseek2", mixed_dense_l0=True,
            packed_3d=False, use_sigmoid=True, with_bias=True,
            with_shared=True, with_sh_gate=False,
        )
        verify_case(args.exe, m2, "deepseek_mixed_split_q4k", [3, 2])


if __name__ == "__main__":
    main()
