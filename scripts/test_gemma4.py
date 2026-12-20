#!/usr/bin/env python3
"""Verify IQ3_S, BF16, and Gemma-4 architecture parity (synthetic + Gemma-4-E2B)."""

import argparse
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_xllm as tx

IQ3S_GRID = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
]
assert len(IQ3S_GRID) == 512


def dequant_iq3s_row(raw, cols):
    assert cols % 256 == 0
    nb = cols // 256
    out = [0.0] * cols
    for b in range(nb):
        blk = raw[b * 110 : (b + 1) * 110]
        d = struct.unpack("<e", blk[0:2])[0]
        qs = blk[2:66]
        qh = blk[66:74]
        signs = blk[74:106]
        scales = blk[106:110]
        for ib in range(4):
            sc = scales[ib]
            db1 = d * (1 + 2 * (sc & 0xF))
            db2 = d * (1 + 2 * ((sc >> 4) & 0xF))
            for sub, db, qoff, qhi, soff in (
                (0, db1, ib * 16, qh[ib * 2], ib * 8),
                (32, db2, ib * 16 + 8, qh[ib * 2 + 1], ib * 8 + 4),
            ):
                base = b * 256 + ib * 64 + sub
                for l in range(4):
                    g1 = IQ3S_GRID[qs[qoff + 2 * l] | ((qhi << (8 - 2 * l)) & 256)]
                    g2 = IQ3S_GRID[qs[qoff + 2 * l + 1] | ((qhi << (7 - 2 * l)) & 256)]
                    s = signs[soff + l]
                    for j in range(4):
                        v1 = db * ((g1 >> (8 * j)) & 0xFF)
                        if s & (1 << j):
                            v1 = -v1
                        out[base + l * 8 + j] = v1
                        v2 = db * ((g2 >> (8 * j)) & 0xFF)
                        if s & (1 << (j + 4)):
                            v2 = -v2
                        out[base + l * 8 + 4 + j] = v2
    return out


def dequant_q4k_row(raw, cols):
    nb = cols // 256
    out = []
    for b in range(nb):
        blk = raw[b * 144 : (b + 1) * 144]
        d, dmin = struct.unpack("<ee", blk[0:4])
        sc = blk[4:16]
        qs = blk[16:144]
        for j in range(4):
            is0, is1 = 2 * j, 2 * j + 1
            def get_sm(k):
                if k < 4:
                    return sc[k] & 63, sc[k + 4] & 63
                return ((sc[k + 4] & 0xF) | ((sc[k - 4] >> 6) << 4)), ((sc[k + 4] >> 4) | ((sc[k] >> 6) << 4))
            s1, m1 = get_sm(is0)
            s2, m2 = get_sm(is1)
            q = qs[j * 32 : (j + 1) * 32]
            out.extend([d * s1 * (v & 0xF) - dmin * m1 for v in q])
            out.extend([d * s2 * (v >> 4) - dmin * m2 for v in q])
    return out


def dequant_q6k_row(raw, cols):
    nb = cols // 256
    out = [0.0] * cols
    for b in range(nb):
        blk = raw[b * 210 : (b + 1) * 210]
        ql = blk[0:128]
        qh = blk[128:192]
        sc = struct.unpack("<16b", blk[192:208])
        d = struct.unpack("<e", blk[208:210])[0]
        for n in range(2):
            yb = b * 256 + n * 128
            qlp = n * 64
            qhp = n * 32
            scp = n * 8
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql[qlp + l] & 0xF) | (((qh[qhp + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[qlp + l + 32] & 0xF) | (((qh[qhp + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[qlp + l] >> 4) | (((qh[qhp + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[qlp + l + 32] >> 4) | (((qh[qhp + l] >> 6) & 3) << 4)) - 32
                out[yb + l + 0] = d * sc[scp + is_idx + 0] * q1
                out[yb + l + 32] = d * sc[scp + is_idx + 2] * q2
                out[yb + l + 64] = d * sc[scp + is_idx + 4] * q3
                out[yb + l + 96] = d * sc[scp + is_idx + 6] * q4
    return out


def dequant_bf16_row(raw, cols):
    vals = struct.unpack(f"<{cols}H", raw)
    return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in vals]


def make_rand_iq3s_matrix(rng, rows, cols):
    nb = cols // 256
    buf = bytearray()
    mat = []
    for _ in range(rows):
        row_bytes = bytearray()
        for _ in range(nb):
            row_bytes.extend(struct.pack("<e", rng.uniform(0.004, 0.012)))
            row_bytes.extend(rng.randbytes(64 + 8 + 32))
            row_bytes.extend(bytes(rng.randrange(0, 48) for _ in range(4)))
        buf.extend(row_bytes)
        mat.append(dequant_iq3s_row(row_bytes, cols))
    return bytes(buf), mat


def make_rand_q4k_matrix(rng, rows, cols):
    nb = cols // 256
    buf = bytearray()
    mat = []
    for _ in range(rows):
        row_bytes = bytearray()
        for _ in range(nb):
            row_bytes.extend(struct.pack("<ee", rng.uniform(0.003, 0.008), rng.uniform(0.001, 0.004)))
            row_bytes.extend(bytes(rng.randrange(1, 10) for _ in range(12)))
            row_bytes.extend(rng.randbytes(128))
        buf.extend(row_bytes)
        mat.append(dequant_q4k_row(row_bytes, cols))
    return bytes(buf), mat


def make_rand_q6k_matrix(rng, rows, cols):
    nb = cols // 256
    buf = bytearray()
    mat = []
    for _ in range(rows):
        row_bytes = bytearray()
        for _ in range(nb):
            row_bytes.extend(rng.randbytes(128 + 64))
            row_bytes.extend(bytes(rng.randrange(1, 12) for _ in range(16)))
            row_bytes.extend(struct.pack("<e", rng.uniform(0.002, 0.006)))
        buf.extend(row_bytes)
        mat.append(dequant_q6k_row(row_bytes, cols))
    return bytes(buf), mat


def make_rand_bf16_matrix(rng, rows, cols):
    buf = bytearray()
    mat = []
    for _ in range(rows):
        raw = bytearray()
        for _ in range(cols):
            v = rng.uniform(-0.15, 0.15)
            u32 = struct.unpack("<I", struct.pack("<f", v))[0]
            raw.extend(struct.pack("<H", (u32 >> 16) & 0xFFFF))
        buf.extend(raw)
        mat.append(dequant_bf16_row(raw, cols))
    return bytes(buf), mat


def rmsnorm(x, w, eps):
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * inv * wi for v, wi in zip(x, w)]


def head_rmsnorm(x, n_heads, hd, w, eps):
    out = list(x)
    for h in range(n_heads):
        s = h * hd
        inv = 1.0 / math.sqrt(sum(out[s + j] ** 2 for j in range(hd)) / hd + eps)
        for j in range(hd):
            out[s + j] *= inv * (w[j] if w is not None else 1.0)
    return out


def rope_neox(vec, n_heads, hd, rd, pos, theta, rope_freqs=None):
    out = list(vec)
    half = rd // 2
    for j in range(half):
        ff = rope_freqs[j] if (rope_freqs is not None and j < len(rope_freqs)) else 1.0
        if ff >= 1e20 or ff <= 0.0:
            c, s = 1.0, 0.0
        else:
            ang = pos * (theta ** (-2.0 * j / rd)) / ff
            c, s = math.cos(ang), math.sin(ang)
        for h in range(n_heads):
            b = h * hd
            v0, v1 = out[b + j], out[b + half + j]
            out[b + j] = v0 * c - v1 * s
            out[b + half + j] = v0 * s + v1 * c
    return out


def matvec(mat, x):
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in mat]


def gelu_tanh(x):
    c = 0.7978845608028654
    return [0.5 * v * (1.0 + math.tanh(c * (v + 0.044715 * v * v * v))) for v in x]


def run_gemma4_py(cfg, W, prompt):
    dim = cfg["dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    eps = cfg["rms_eps"]
    d_ple = cfg["n_embd_per_layer"]
    n_kv_layers = cfg["n_kv_layers"]
    sw = cfg["sliding_window"]
    k_cache = [[[] for _ in range(n_kv_layers)] for _ in range(1)]
    v_cache = [[[] for _ in range(n_kv_layers)] for _ in range(1)]

    def step(tok, pos):
        x = [v * math.sqrt(dim) for v in W["embed"][tok]]
        ple = None
        if d_ple > 0:
            proj = matvec(W["ple_proj"], x)
            inv_sd = 1.0 / math.sqrt(dim)
            proj = [v * inv_sd for v in proj]
            tok_ple = [v * math.sqrt(d_ple) for v in W["ple_tok"][tok]]
            ple = []
            for l in range(n_layers):
                sl = rmsnorm(proj[l * d_ple : (l + 1) * d_ple], W["ple_proj_norm"], eps)
                tl = tok_ple[l * d_ple : (l + 1) * d_ple]
                ple.append([(a + b) * (1.0 / math.sqrt(2.0)) for a, b in zip(sl, tl)])
        for l in range(n_layers):
            is_swa = cfg["swa_pattern"][l]
            hd = cfg["hd_swa"] if is_swa else cfg["hd_full"]
            n_kvh = cfg["kv_heads"][l]
            has_kv = l < n_kv_layers
            kv_src = cfg["kv_source"][l]
            xb = rmsnorm(x, W[f"l{l}.an"], eps)
            q = head_rmsnorm(matvec(W[f"l{l}.wq"], xb), n_heads, hd, W[f"l{l}.qn"], eps)
            rd = cfg["rd_swa"] if is_swa else cfg["rd_full"]
            th = cfg["theta_swa"] if is_swa else cfg["theta_full"]
            rf = None if is_swa else W.get("rope_freqs")
            q = rope_neox(q, n_heads, hd, rd, pos, th, rf)
            if has_kv:
                k = matvec(W[f"l{l}.wk"], xb)
                if f"l{l}.wv" in W:
                    v = matvec(W[f"l{l}.wv"], xb)
                else:
                    v = list(k)
                k = head_rmsnorm(k, n_kvh, hd, W[f"l{l}.kn"], eps)
                v = head_rmsnorm(v, n_kvh, hd, None, eps)
                k = rope_neox(k, n_kvh, hd, rd, pos, th, rf)
                k_cache[0][l].append(k)
                v_cache[0][l].append(v)
            ks = k_cache[0][kv_src]
            vs = v_cache[0][kv_src]
            t0 = max(0, pos - sw + 1) if (is_swa and sw > 0) else 0
            kv_mul = n_heads // n_kvh
            attn_out = []
            for h in range(n_heads):
                kh = h // kv_mul
                qh = q[h * hd : (h + 1) * hd]
                scores = [sum(qh[d] * ks[ti][kh * hd + d] for d in range(hd)) for ti in range(t0, pos + 1)]
                mx = max(scores)
                exps = [math.exp(s - mx) for s in scores]
                sm = sum(exps)
                w_attn = [e / sm for e in exps]
                for d in range(hd):
                    attn_out.append(sum(w_attn[idx] * vs[t0 + idx][kh * hd + d] for idx in range(len(w_attn))))
            xb2 = rmsnorm(matvec(W[f"l{l}.wo"], attn_out), W[f"l{l}.pan"], eps)
            x = [a + b for a, b in zip(x, xb2)]
            xb = rmsnorm(x, W[f"l{l}.fn"], eps)
            g = gelu_tanh(matvec(W[f"l{l}.w1"], xb))
            u = matvec(W[f"l{l}.w3"], xb)
            hb = [gi * ui for gi, ui in zip(g, u)]
            xb2 = rmsnorm(matvec(W[f"l{l}.w2"], hb), W[f"l{l}.pfn"], eps)
            x = [a + b for a, b in zip(x, xb2)]
            if d_ple > 0:
                gp = gelu_tanh(matvec(W[f"l{l}.ig"], x))
                gp = [a * b for a, b in zip(gp, ple[l])]
                po = rmsnorm(matvec(W[f"l{l}.pr"], gp), W[f"l{l}.pn"], eps)
                x = [a + b for a, b in zip(x, po)]
            sc = W.get(f"l{l}.los", 1.0)
            if sc != 1.0:
                x = [v * sc for v in x]
        xf = rmsnorm(x, W["out_norm"], eps)
        logits = matvec(W["embed"], xf)
        cap = cfg["logit_softcap"]
        if cap > 0.0:
            logits = [cap * math.tanh(v / cap) for v in logits]
        best = max(range(len(logits)), key=lambda i: logits[i])
        return best, logits[best]

    for p, tok in enumerate(prompt[:-1]):
        step(tok, p)
    pos = len(prompt) - 1
    tok = prompt[-1]
    out = []
    for _ in range(3):
        nt, nl = step(tok, pos)
        out.append((nt, nl))
        tok = nt
        pos += 1
    return out


def pack_arr_i32(vals):
    return struct.pack(f"<IQ{len(vals)}I", 4, len(vals), *vals)


def pack_arr_bool(vals):
    return struct.pack(f"<IQ{len(vals)}?", 7, len(vals), *vals)


def write_gguf(path, kvs, tensor_blobs):
    header = bytearray(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensor_blobs), len(kvs)))
    for k, vtype, payload in kvs:
        header.extend(tx.pack_gguf_str(k))
        header.extend(struct.pack("<I", vtype))
        header.extend(payload)
    rel = 0
    for name, dims, gt, raw in tensor_blobs:
        header.extend(tx.pack_gguf_str(name))
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", gt, rel))
        rel += ((len(raw) + 31) // 32) * 32
    header.extend(b"\x00" * ((32 - len(header) % 32) % 32))
    with open(path, "wb") as f:
        f.write(header)
        for _, _, _, raw in tensor_blobs:
            f.write(raw)
            pad = (32 - len(raw) % 32) % 32
            if pad:
                f.write(b"\x00" * pad)


def test_synthetic_e2b(exe, tmpdir):
    rng = random.Random(4242)
    dim = 256
    n_layers = 6
    n_heads = 4
    hd_swa, hd_full = 64, 128
    vocab = 64
    d_ple = 256
    pattern = [True, True, False, True, True, False]
    ffn_lens = [256, 256, 256, 512, 512, 512]
    n_kv_layers = 3
    kv_src = [0, 1, 2, 1, 1, 2]
    sw = 4
    rms_eps = 1e-6

    W = {}
    blobs = []
    def add_f32(name, dims, vals):
        raw = struct.pack(f"<{len(vals)}f", *vals)
        blobs.append((name, dims, 0, raw))
        return vals
    def add_iq3s(name, rows, cols):
        raw, mat = make_rand_iq3s_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 21, raw))
        return mat
    def add_q4k(name, rows, cols):
        raw, mat = make_rand_q4k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 12, raw))
        return mat
    def add_q6k(name, rows, cols):
        raw, mat = make_rand_q6k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 14, raw))
        return mat
    def add_bf16(name, rows, cols):
        raw, mat = make_rand_bf16_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 30, raw))
        return mat

    W["embed"] = add_q6k("token_embd.weight", vocab, dim)
    W["ple_tok"] = add_q6k("per_layer_token_embd.weight", vocab, n_layers * d_ple)
    W["ple_proj"] = add_bf16("per_layer_model_proj.weight", n_layers * d_ple, dim)
    W["ple_proj_norm"] = add_f32("per_layer_proj_norm.weight", [d_ple], [rng.uniform(0.6, 1.4) for _ in range(d_ple)])
    rf = [1.0] * 16 + [1e30] * (hd_full // 2 - 16)
    W["rope_freqs"] = add_f32("rope_freqs.weight", [hd_full // 2], rf)

    for l in range(n_layers):
        is_swa = pattern[l]
        hd = hd_swa if is_swa else hd_full
        hid = ffn_lens[l]
        p = f"blk.{l}."
        W[f"l{l}.an"] = add_f32(p + "attn_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.wq"] = add_iq3s(p + "attn_q.weight", n_heads * hd, dim)
        W[f"l{l}.wk"] = add_iq3s(p + "attn_k.weight", hd, dim)
        W[f"l{l}.wv"] = add_q4k(p + "attn_v.weight", hd, dim)
        W[f"l{l}.wo"] = add_q4k(p + "attn_output.weight", dim, n_heads * hd)
        W[f"l{l}.qn"] = add_f32(p + "attn_q_norm.weight", [hd], [rng.uniform(0.7, 1.3) for _ in range(hd)])
        W[f"l{l}.kn"] = add_f32(p + "attn_k_norm.weight", [hd], [rng.uniform(0.7, 1.3) for _ in range(hd)])
        W[f"l{l}.pan"] = add_f32(p + "post_attention_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.fn"] = add_f32(p + "ffn_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.w1"] = add_iq3s(p + "ffn_gate.weight", hid, dim)
        W[f"l{l}.w3"] = add_iq3s(p + "ffn_up.weight", hid, dim)
        W[f"l{l}.w2"] = add_q4k(p + "ffn_down.weight", dim, hid)
        W[f"l{l}.pfn"] = add_f32(p + "post_ffw_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.ig"] = add_iq3s(p + "inp_gate.weight", d_ple, dim)
        W[f"l{l}.pr"] = add_iq3s(p + "proj.weight", dim, d_ple)
        W[f"l{l}.pn"] = add_f32(p + "post_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        sc = rng.uniform(0.2, 0.8)
        W[f"l{l}.los"] = sc
        add_f32(p + "layer_output_scale.weight", [1], [sc])
    W["out_norm"] = add_f32("output_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])

    tok_arr = struct.pack("<IQ", 8, vocab) + b"".join(tx.pack_gguf_str(f"t{i}") for i in range(vocab))
    kvs = [
        ("general.architecture", 8, tx.pack_gguf_str("gemma4")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("gemma4.embedding_length", 4, struct.pack("<I", dim)),
        ("gemma4.feed_forward_length", 9, pack_arr_i32(ffn_lens)),
        ("gemma4.block_count", 4, struct.pack("<I", n_layers)),
        ("gemma4.attention.head_count", 4, struct.pack("<I", n_heads)),
        ("gemma4.attention.head_count_kv", 4, struct.pack("<I", 1)),
        ("gemma4.attention.key_length", 4, struct.pack("<I", hd_full)),
        ("gemma4.attention.value_length", 4, struct.pack("<I", hd_full)),
        ("gemma4.attention.key_length_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.attention.value_length_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.attention.sliding_window", 4, struct.pack("<I", sw)),
        ("gemma4.attention.sliding_window_pattern", 9, pack_arr_bool(pattern)),
        ("gemma4.attention.shared_kv_layers", 4, struct.pack("<I", n_layers - n_kv_layers)),
        ("gemma4.embedding_length_per_layer_input", 4, struct.pack("<I", d_ple)),
        ("gemma4.rope.dimension_count", 4, struct.pack("<I", hd_full)),
        ("gemma4.rope.dimension_count_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.rope.freq_base", 6, struct.pack("<f", 1000000.0)),
        ("gemma4.rope.freq_base_swa", 6, struct.pack("<f", 10000.0)),
        ("gemma4.final_logit_softcapping", 6, struct.pack("<f", 30.0)),
        ("gemma4.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", rms_eps)),
        ("gemma4.context_length", 4, struct.pack("<I", 262144)),
        ("tokenizer.ggml.model", 8, tx.pack_gguf_str("gemma4")),
        ("tokenizer.ggml.tokens", 9, tok_arr),
    ]
    gpath = Path(tmpdir) / "syn_gemma4_e2b.gguf"
    write_gguf(gpath, kvs, blobs)

    cfg = {
        "dim": dim, "n_layers": n_layers, "n_heads": n_heads, "rms_eps": rms_eps,
        "n_embd_per_layer": d_ple, "n_kv_layers": n_kv_layers, "sliding_window": sw,
        "swa_pattern": pattern, "hd_swa": hd_swa, "hd_full": hd_full,
        "kv_heads": [1] * n_layers, "kv_source": kv_src, "rd_swa": hd_swa, "rd_full": hd_full,
        "theta_swa": 10000.0, "theta_full": 1000000.0, "logit_softcap": 30.0,
    }
    py_req0 = run_gemma4_py(cfg, W, [1, 7, 42])

    for th in (1, 4):
        out = tx.run([exe, "verify", str(gpath), "--threads", str(th)])
        seq, cb, meta = tx.parse_verify(out)
        assert seq == cb, f"E2B synth T={th}: seq != cb"
        assert meta.get("format") == "iq3_s", meta
        assert meta.get("is_gemma4") == "true", meta
        max_diff = 0.0
        for step_i, ((xt, xb), (pt, pl)) in enumerate(zip(seq[0], py_req0)):
            xl = tx.bits_to_f32(xb)
            assert xt == pt, f"T={th} step {step_i}: xllm tok {xt} ({xl}) != py tok {pt} ({pl})"
            max_diff = max(max_diff, abs(xl - pl))
        assert max_diff < 2e-4, f"E2B synth T={th} diff={max_diff}"
        print(f"[PASS] synth gemma4-e2b T={th} (IQ3_S+BF16+Q4_K+Q6_K+PLE+shared_kv) seq==cb max_diff={max_diff:.2e}")

    for label, extra, tol in [
        ("gpu-f32kv", ["--gpu"], 2e-4),
        ("gpu-f16kv", ["--gpu", "--kv-dtype", "f16"], 2e-3),
    ]:
        out = tx.run([exe, "verify", str(gpath), *extra])
        seq, cb, meta = tx.parse_verify(out)
        assert seq == cb, f"E2B synth {label}: seq != cb"
        assert int(meta.get("metal_layers", -1)) == n_layers, (label, meta)
        assert meta.get("metal_zero_copy") == "true", (label, meta)
        max_diff = 0.0
        for step_i, ((xt, xb), (pt, pl)) in enumerate(zip(seq[0], py_req0)):
            xl = tx.bits_to_f32(xb)
            assert xt == pt, f"{label} step {step_i}: xllm tok {xt} ({xl}) != py tok {pt} ({pl})"
            max_diff = max(max_diff, abs(xl - pl))
        assert max_diff < tol, f"E2B synth {label} diff={max_diff}"
        print(f"[PASS] synth gemma4-e2b {label} ngl={meta['metal_layers']} zcopy={meta['metal_zero_copy']} seq==cb max_diff={max_diff:.2e}")

    # Verify default KV clamp when --ctx 0 is passed on 262k context_length.
    proc = subprocess.run([exe, "generate", str(gpath), "ids:1,7,42", "1", "0", "--ctx", "0", "--threads", "1"], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert "clamping default context length" in proc.stderr, proc.stderr
    print("[PASS] synth gemma4-e2b --ctx 0 auto-clamped 262k context safely")


def test_synthetic_31b(exe, tmpdir):
    rng = random.Random(3131)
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

    W = {}
    blobs = []
    def add_f32(name, dims, vals):
        blobs.append((name, dims, 0, struct.pack(f"<{len(vals)}f", *vals)))
        return vals
    def add_q4k(name, rows, cols):
        raw, mat = make_rand_q4k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 12, raw))
        return mat
    def add_q6k(name, rows, cols):
        raw, mat = make_rand_q6k_matrix(rng, rows, cols)
        blobs.append((name, [cols, rows], 14, raw))
        return mat

    W["embed"] = add_q6k("token_embd.weight", vocab, dim)
    rf = [1.0] * 16 + [1e30] * (hd_full // 2 - 16)
    W["rope_freqs"] = add_f32("rope_freqs.weight", [hd_full // 2], rf)
    for l in range(n_layers):
        is_swa = pattern[l]
        hd = hd_swa if is_swa else hd_full
        n_kvh = kv_heads[l]
        p = f"blk.{l}."
        W[f"l{l}.an"] = add_f32(p + "attn_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.wq"] = add_q4k(p + "attn_q.weight", n_heads * hd, dim)
        W[f"l{l}.wk"] = add_q4k(p + "attn_k.weight", n_kvh * hd, dim)
        if is_swa:
            W[f"l{l}.wv"] = add_q4k(p + "attn_v.weight", n_kvh * hd, dim)
        W[f"l{l}.wo"] = add_q4k(p + "attn_output.weight", dim, n_heads * hd)
        W[f"l{l}.qn"] = add_f32(p + "attn_q_norm.weight", [hd], [rng.uniform(0.7, 1.3) for _ in range(hd)])
        W[f"l{l}.kn"] = add_f32(p + "attn_k_norm.weight", [hd], [rng.uniform(0.7, 1.3) for _ in range(hd)])
        W[f"l{l}.pan"] = add_f32(p + "post_attention_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.fn"] = add_f32(p + "ffn_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
        W[f"l{l}.w1"] = add_q4k(p + "ffn_gate.weight", hid, dim)
        W[f"l{l}.w3"] = add_q4k(p + "ffn_up.weight", hid, dim)
        W[f"l{l}.w2"] = add_q6k(p + "ffn_down.weight", dim, hid)
        W[f"l{l}.pfn"] = add_f32(p + "post_ffw_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])
    W["out_norm"] = add_f32("output_norm.weight", [dim], [rng.uniform(0.7, 1.3) for _ in range(dim)])

    tok_arr = struct.pack("<IQ", 8, vocab) + b"".join(tx.pack_gguf_str(f"t{i}") for i in range(vocab))
    kvs = [
        ("general.architecture", 8, tx.pack_gguf_str("gemma4")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("gemma4.embedding_length", 4, struct.pack("<I", dim)),
        ("gemma4.feed_forward_length", 4, struct.pack("<I", hid)),
        ("gemma4.block_count", 4, struct.pack("<I", n_layers)),
        ("gemma4.attention.head_count", 4, struct.pack("<I", n_heads)),
        ("gemma4.attention.head_count_kv", 9, pack_arr_i32(kv_heads)),
        ("gemma4.attention.key_length", 4, struct.pack("<I", hd_full)),
        ("gemma4.attention.value_length", 4, struct.pack("<I", hd_full)),
        ("gemma4.attention.key_length_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.attention.value_length_swa", 4, struct.pack("<I", hd_swa)),
        ("gemma4.attention.sliding_window", 4, struct.pack("<I", sw)),
        ("gemma4.attention.sliding_window_pattern", 9, pack_arr_bool(pattern)),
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
    gpath = Path(tmpdir) / "syn_gemma4_31b.gguf"
    write_gguf(gpath, kvs, blobs)

    cfg = {
        "dim": dim, "n_layers": n_layers, "n_heads": n_heads, "rms_eps": rms_eps,
        "n_embd_per_layer": 0, "n_kv_layers": n_layers, "sliding_window": sw,
        "swa_pattern": pattern, "hd_swa": hd_swa, "hd_full": hd_full,
        "kv_heads": kv_heads, "kv_source": list(range(n_layers)), "rd_swa": hd_swa, "rd_full": hd_full,
        "theta_swa": 10000.0, "theta_full": 1000000.0, "logit_softcap": 30.0,
    }
    py_req0 = run_gemma4_py(cfg, W, [1, 7, 42])

    for th in (1, 4):
        out = tx.run([exe, "verify", str(gpath), "--threads", str(th)])
        seq, cb, meta = tx.parse_verify(out)
        assert seq == cb, f"31B synth T={th}: seq != cb"
        max_diff = 0.0
        for step_i, ((xt, xb), (pt, pl)) in enumerate(zip(seq[0], py_req0)):
            xl = tx.bits_to_f32(xb)
            assert xt == pt, f"T={th} step {step_i}: xllm tok {xt} != py tok {pt}"
            max_diff = max(max_diff, abs(xl - pl))
        assert max_diff < 2e-4, f"31B synth T={th} diff={max_diff}"
        print(f"[PASS] synth gemma4-31b T={th} (per-layer kvh + k_eq_v + v_norm) seq==cb max_diff={max_diff:.2e}")

    for label, extra, tol in [
        ("gpu-f32kv", ["--gpu"], 2e-4),
        ("gpu-f16kv", ["--gpu", "--kv-dtype", "f16"], 2e-3),
    ]:
        out = tx.run([exe, "verify", str(gpath), *extra])
        seq, cb, meta = tx.parse_verify(out)
        assert seq == cb, f"31B synth {label}: seq != cb"
        assert int(meta.get("metal_layers", -1)) == n_layers, (label, meta)
        assert meta.get("metal_zero_copy") == "true", (label, meta)
        max_diff = 0.0
        for step_i, ((xt, xb), (pt, pl)) in enumerate(zip(seq[0], py_req0)):
            xl = tx.bits_to_f32(xb)
            assert xt == pt, f"{label} step {step_i}: xllm tok {xt} ({xl}) != py tok {pt} ({pl})"
            max_diff = max(max_diff, abs(xl - pl))
        assert max_diff < tol, f"31B synth {label} diff={max_diff}"
        print(f"[PASS] synth gemma4-31b {label} ngl={meta['metal_layers']} zcopy={meta['metal_zero_copy']} seq==cb max_diff={max_diff:.2e}")


def test_real_e2b(exe, model_path):
    llama_comp = "/opt/homebrew/bin/llama-completion"
    cases = [
        ("The capital of France is", "2,818,5279,529,7001,563", 12, " Paris."),
        ("Once upon a time,", "2,14946,3324,496,990,236764", 16, " in a world teeming with life, there lived a little girl named Lily. Lily"),
    ]
    for mode_label, extra in [
        ("cpu-4t", ["--threads", "4"]),
        ("gpu-f32kv", ["--gpu"]),
        ("gpu-f16kv", ["--gpu", "--kv-dtype", "f16"]),
    ]:
        for prompt, want_ids, max_gen, want_text in cases:
            proc = subprocess.run(
                [exe, "generate", str(model_path), prompt, str(max_gen), "0", "--ctx", "512", *extra],
                text=True, capture_output=True,
            )
            assert proc.returncode == 0, (mode_label, prompt, proc.stderr)
            assert "falling back to CPU" not in proc.stderr, (mode_label, proc.stderr)
            kv = dict(line.split(":", 1) for line in proc.stdout.splitlines() if ":" in line)
            assert kv["prompt_ids"] == want_ids, (mode_label, prompt, kv)
            gen_text = kv["generated_text"]
            assert gen_text == want_text, (mode_label, prompt, gen_text, want_text)
            f0, f1 = map(int, kv["kv_free_after"].split("/"))
            assert f0 == f1 and f1 > 0, kv
            if mode_label == "cpu-4t" and os.path.exists(llama_comp):
                ref = tx.run([
                    llama_comp, "-m", str(model_path), "-ngl", "99", "-c", "512",
                    "--temp", "0", "-n", str(max_gen), "--no-warmup", "-no-cnv", "-p", prompt
                ])
                ref_clean = ref.replace(" [end of text]", "").strip()
                assert ref_clean == (prompt + want_text).strip(), (prompt, ref_clean)
            print(f"[PASS] real Gemma-4-E2B {mode_label:9} prompt={prompt!r} gen={gen_text!r} load_ms={kv['load_ms']} prefill_ms={int(kv['prefill_ns'])//1000000} decode_ms={int(kv['decode_total_ns'])//1000000}")
    for b_label, b_extra in [("f32kv", []), ("f16kv", ["--kv-dtype", "f16"])]:
        bout = tx.run([exe, "bench", str(model_path), "4", "single", "8", "--gpu", "--ctx", "512", *b_extra])
        bkv = dict(line.split(":", 1) for line in bout.splitlines() if ":" in line)
        assert int(bkv.get("metal_layers", -1)) == 35, (b_label, bkv)
        assert bkv.get("metal_zero_copy") == "true", (b_label, bkv)
        pp8 = int(bkv["prefill_tokens"]) * 1e9 / max(1, int(bkv["prefill_ns"]))
        tg4 = int(bkv["decode_steps"]) * 1e9 / max(1, int(bkv["decode_total_ns"]))
        print(f"[PASS] real Gemma-4-E2B bench-{b_label} ngl={bkv['metal_layers']} zcopy={bkv['metal_zero_copy']} pp8={pp8:.1f} tg4={tg4:.1f} tok/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(Path(__file__).resolve().parents[1] / "build" / "xllm"))
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmpdir:
        test_synthetic_e2b(args.exe, tmpdir)
        test_synthetic_31b(args.exe, tmpdir)

    e2b = Path(os.path.expanduser("~/ai/models/gemma-4/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive.gguf"))
    if not args.skip_real and e2b.exists():
        test_real_e2b(args.exe, e2b)
    print("ALL GEMMA4 TESTS PASSED")


if __name__ == "__main__":
    main()
