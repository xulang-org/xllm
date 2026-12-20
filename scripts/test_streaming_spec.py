#!/usr/bin/env python3
"""Verify bounded 3-tier Metal weight streaming and Metal speculative decoding."""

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


def build_synth_31b_model(path: Path, seed: int, flip_out_norm: bool = False):
    rng = random.Random(seed)
    dim = 256
    n_layers = 4
    n_heads = 4
    hd_swa, hd_full = 64, 128
    vocab = 64
    pattern = [True, False, True, False]
    kv_heads = [4, 2, 4, 2]
    hid = 512
    sw = 4
    rms_eps = 1e-6

    blobs = []

    def add_f32(name, dims, vals):
        blobs.append((name, dims, 0, struct.pack(f"<{len(vals)}f", *vals)))

    def add_q4k(name, rows, cols):
        raw, _ = tg4.make_rand_q4k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 12, raw))

    def add_q6k(name, rows, cols):
        raw, _ = tg4.make_rand_q6k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 14, raw))

    add_q6k("token_embd.weight", vocab, dim)
    rf = [1.0] * 16 + [1e30] * (hd_full // 2 - 16)
    add_f32("rope_freqs.weight", [hd_full // 2], rf)
    for l in range(n_layers):
        is_swa = pattern[l]
        hd = hd_swa if is_swa else hd_full
        n_kvh = kv_heads[l]
        p = f"blk.{l}."
        add_f32(p + "attn_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        add_q4k(p + "attn_q.weight", n_heads * hd, dim)
        add_q4k(p + "attn_k.weight", n_kvh * hd, dim)
        if is_swa:
            add_q4k(p + "attn_v.weight", n_kvh * hd, dim)
        add_q4k(p + "attn_output.weight", dim, n_heads * hd)
        add_f32(p + "attn_q_norm.weight", [hd], [rng.uniform(0.7, 1.3) for _ in range(hd)])
        add_f32(p + "attn_k_norm.weight", [hd], [rng.uniform(0.7, 1.3) for _ in range(hd)])
        add_f32(p + "post_attention_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        add_f32(p + "ffn_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        add_q4k(p + "ffn_gate.weight", hid, dim)
        add_q4k(p + "ffn_up.weight", hid, dim)
        add_q6k(p + "ffn_down.weight", dim, hid)
        add_f32(p + "post_ffw_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
    out_sign = -1.0 if flip_out_norm else 1.0
    add_f32("output_norm.weight", [dim], [out_sign * rng.uniform(0.7, 1.3) for _ in range(dim)])

    tok_arr = struct.pack("<IQ", 8, vocab) + b"".join(tx.pack_gguf_str(f"t{i}") for i in range(vocab))
    kvs = [
        ("general.architecture", 8, tx.pack_gguf_str("gemma4")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("gemma4.embedding_length", 4, struct.pack("<I", dim)),
        ("gemma4.feed_forward_length", 4, struct.pack("<I", hid)),
        ("gemma4.block_count", 4, struct.pack("<I", n_layers)),
        ("gemma4.attention.head_count", 4, struct.pack("<I", n_heads)),
        ("gemma4.attention.head_count_kv", 9, tg4.pack_arr_i32(kv_heads)),
        ("gemma4.attention.key_length", 4, struct.pack("<I", hd_full)),
        ("gemma4.attention.value_length", 4, struct.pack("<I", hd_full)),
        ("gemma4.attention.key_length_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.attention.value_length_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.attention.sliding_window", 4, struct.pack("<I", sw)),
        ("gemma4.attention.sliding_window_pattern", 9, tg4.pack_arr_bool(pattern)),
        ("gemma4.rope.dimension_count", 4, struct.pack("<I", hd_full)),
        ("gemma4.rope.dimension_count_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.rope.freq_base", 6, struct.pack("<f", 1000000.0)),
        ("gemma4.rope.freq_base_swa", 6, struct.pack("<f", 10000.0)),
        ("gemma4.final_logit_softcapping", 6, struct.pack("<f", 30.0)),
        ("gemma4.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", rms_eps)),
        ("gemma4.context_length", 4, struct.pack("<I", 64)),
        ("tokenizer.ggml.model", 8, tx.pack_gguf_str("gemma4")),
        ("tokenizer.ggml.tokens", 9, tok_arr),
    ]
    tg4.write_gguf(path, kvs, blobs)


def parse_kv(stdout: str) -> dict:
    return dict(line.split(":", 1) for line in stdout.splitlines() if ":" in line)


def run_cmd(cmd):
    proc = subprocess.run(cmd, text=True, capture_output=True)
    assert proc.returncode == 0, f"cmd={cmd}\nrc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "falling back to CPU" not in proc.stderr, proc.stderr
    return proc.stdout, proc.stderr


def test_streaming_and_spec(exe: str):
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "target_31b.gguf"
        draft_diff = Path(tmpdir) / "draft_diff.gguf"
        build_synth_31b_model(target, 3131)
        build_synth_31b_model(draft_diff, 4242, flip_out_norm=True)

        # 1. Verify bit-exact parity across non-streaming, partial-resident, and 0-resident streaming.
        base_out, _ = run_cmd([exe, "verify", str(target), "--gpu", "--kv-dtype", "f16"])
        base_seq, base_cb, base_meta = tx.parse_verify(base_out)
        assert base_seq == base_cb
        assert int(base_meta.get("metal_layers", -1)) == 4

        for res_n in (2, 0):
            st_out, st_err = run_cmd([
                exe, "verify", str(target), "--gpu", "--kv-dtype", "f16", "--stream-resident", str(res_n)
            ])
            seq, cb, meta = tx.parse_verify(st_out)
            assert seq == cb, f"stream_resident={res_n}: seq != cb"
            assert meta.get("metal_stream_resident") == f"{res_n}/4", meta
            assert "streaming enabled" in st_err, st_err
            max_diff = 0.0
            for r in range(len(base_seq)):
                assert len(seq[r]) == len(base_seq[r])
                for c in range(len(base_seq[r])):
                    xt, xb = seq[r][c]
                    bt, bb = base_seq[r][c]
                    assert xt == bt, f"stream_resident={res_n} req={r} step={c}: {xt} != {bt}"
                    max_diff = max(max_diff, abs(tx.bits_to_f32(xb) - tx.bits_to_f32(bb)))
            assert max_diff < 1e-5, f"stream_resident={res_n} diff={max_diff}"
            print(f"[PASS] synth streaming verify resident={res_n}/4 seq==cb max_diff={max_diff:.2e}")

        # 2. Baseline generate on target (GPU, non-streaming).
        gen_base_out, _ = run_cmd([
            exe, "generate", str(target), "ids:1,7,42", "12", "0", "--gpu", "--kv-dtype", "f16", "--ignore-eos"
        ])
        gen_base = parse_kv(gen_base_out)
        want_ids = gen_base["generated_ids"]

        # Verify generate with --stream-resident 1 matches non-streaming bit-for-bit.
        gen_st_out, _ = run_cmd([
            exe, "generate", str(target), "ids:1,7,42", "12", "0", "--gpu", "--kv-dtype", "f16", "--stream-resident", "1", "--ignore-eos"
        ])
        gen_st = parse_kv(gen_st_out)
        assert gen_st["metal_stream_resident"] == "1/4", gen_st
        assert gen_st["generated_ids"] == want_ids, (gen_st["generated_ids"], want_ids)
        print(f"[PASS] synth streaming generate resident=1/4 ids={want_ids}")

        # 3. Same draft & target Metal speculative decoding (non-streaming and streaming target).
        for label, extra in [
            ("metal-spec-nonstream", []),
            ("metal-spec-stream-r1", ["--stream-resident", "1"]),
        ]:
            sout, _ = run_cmd([
                exe, "generate", str(target), "ids:1,7,42", "12", "0", "--gpu", "--kv-dtype", "f16",
                "--draft", str(target), "--draft-k", "4", "--ignore-eos", *extra
            ])
            skv = parse_kv(sout)
            assert int(skv.get("draft_metal_layers", -1)) == 4, skv
            assert skv["generated_ids"] == want_ids, (label, skv["generated_ids"], want_ids)
            drafted = int(skv["spec_drafted"])
            accepted = int(skv["spec_accepted"])
            assert drafted > 0 and accepted == drafted, (label, accepted, drafted)
            print(f"[PASS] {label} accept={accepted}/{drafted} (100%) ids match")

        # 4. Mismatched draft vs target (tests rejection + KV rewind) in greedy & sampled modes.
        for label, extra in [
            ("metal-spec-mismatch-nonstream", []),
            ("metal-spec-mismatch-stream-r1", ["--stream-resident", "1"]),
        ]:
            sout, _ = run_cmd([
                exe, "generate", str(target), "ids:1,7,42", "12", "0", "--gpu", "--kv-dtype", "f16",
                "--draft", str(draft_diff), "--draft-k", "4", "--ignore-eos", *extra
            ])
            skv = parse_kv(sout)
            assert int(skv.get("draft_metal_layers", -1)) == 4, skv
            assert skv["generated_ids"] == want_ids, (label, skv["generated_ids"], want_ids)
            drafted = int(skv["spec_drafted"])
            accepted = int(skv["spec_accepted"])
            assert accepted < drafted, (label, accepted, drafted)
            print(f"[PASS] {label} accept={accepted}/{drafted} greedy rewind exact match")

        # Sampled mode with mismatched draft + streaming target.
        sout_s, _ = run_cmd([
            exe, "generate", str(target), "ids:1,7,42", "8", "800", "--gpu", "--kv-dtype", "f16",
            "--draft", str(draft_diff), "--draft-k", "3", "--stream-resident", "1", "--ignore-eos"
        ])
        skv_s = parse_kv(sout_s)
        assert len(skv_s["generated_ids"].split(",")) == 8, skv_s
        print(f"[PASS] metal-spec-sampled-stream accept={skv_s['spec_accepted']}/{skv_s['spec_drafted']}")

    print("ALL STREAMING & SPECULATIVE TESTS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(Path(__file__).resolve().parents[1] / "build" / "xllm"))
    args = ap.parse_args()
    test_streaming_and_spec(args.exe)
