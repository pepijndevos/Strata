#!/usr/bin/env python3
"""NumPy reference for the v3 adaptive-loop sidecar kernels (Gate 2 unit check).

Recomputes `loop_workspace_entry`, `loop_cross_pass_mixer` (all sparse layers), and
`loop_hc_syndrome_l27` across all extra passes (p_idx = 0..T-2) against a CUDA dump
produced with `STRATA_LOOP_SELFTEST=<file>`. Uses norm weight `w` directly (decision A1).

usage: loop_sidecar_ref.py <loop_sidecar.safetensors> <dump.bin> [--tol 1e-5]
"""
import json
import struct
import sys

import numpy as np

HC, D, EPS = 4, 2048, 1e-6


def load_safetensors(path):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = v["data_offsets"]
            f.seek(base + off0)
            raw = f.read(off1 - off0)
            dt, shape = v["dtype"], v["shape"]
            if dt == "F32":
                a = np.frombuffer(raw, dtype="<f4").reshape(shape)
            elif dt == "BF16":
                a = (np.frombuffer(raw, dtype="<u2").reshape(shape).astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                a = np.frombuffer(raw, dtype="<f2").reshape(shape)
            else:
                raise ValueError(f"{k}: unsupported dtype {dt}")
            out[k] = a.astype(np.float64)
    return out


def grouped_rmsnorm(x4, w):
    return x4 * (1.0 / np.sqrt(np.mean(x4 * x4, axis=-1, keepdims=True) + EPS)) * w


def rms_match(src, ref):
    return src * np.sqrt(np.mean(ref * ref, axis=-1, keepdims=True) + EPS) / np.sqrt(
        np.mean(src * src, axis=-1, keepdims=True) + EPS)


def fold(base, per_pass, rem, p_idx, rem_idx):
    return base + per_pass[p_idx] + rem[rem_idx]


def workspace_entry(t, anchor, s_prev, p_idx, rem_idx):
    n = anchor.shape[0]
    af, sf = anchor.reshape(n, HC, D), s_prev.reshape(n, HC, D)
    ns = grouped_rmsnorm(sf, t["workspace_entry.norm_s.weight"])
    na = grouped_rmsnorm(af, t["workspace_entry.norm_a.weight"])
    s_hat = rms_match(ns, af)
    cat = np.concatenate([ns.reshape(n, HC * D), na.reshape(n, HC * D)], axis=-1)
    delta = ((cat @ t["workspace_entry.entry_a"].T) @ t["workspace_entry.entry_b"].T).reshape(n, HC, D)
    delta = rms_match(delta, af)
    gs = np.tanh(fold(t["workspace_entry.g_state_base"], t["workspace_entry.g_state_pass"],
                      t["workspace_entry.g_state_rem"], p_idx, rem_idx))
    gm = np.tanh(fold(t["workspace_entry.g_mix_base"], t["workspace_entry.g_mix_pass"],
                      t["workspace_entry.g_mix_rem"], p_idx, rem_idx))
    return (af + gs * (s_hat - af) + gm * delta).reshape(n, HC * D)


def cross_pass_mixer(t, x, m_prev, lid, p_idx, rem_idx):
    n = x.shape[0]
    pfx = f"cross_pass_mixers.{lid}."
    m4, x4 = m_prev.reshape(n, HC, D), x.reshape(n, HC, D)
    u = grouped_rmsnorm(m4, t[pfx + "norm.weight"]).reshape(n, HC * D)
    delta = ((u @ t[pfx + "mix_a"].T) @ t[pfx + "mix_b"].T).reshape(n, HC, D)
    delta = rms_match(delta, x4)
    g = np.tanh(fold(t[pfx + "gamma"], t[pfx + "gamma_pass"], t[pfx + "gamma_rem"], p_idx, rem_idx))
    dk = np.tanh(fold(t[pfx + "delta_kappa"], t[pfx + "dkappa_pass"], t[pfx + "dkappa_rem"], p_idx, rem_idx))
    return (x4 + dk * x4 + g * delta).reshape(n, HC * D)


def syndrome(h):
    x = h.reshape(-1, HC, D)
    u = x / (np.sqrt(np.sum(x * x, axis=-1, keepdims=True)) + 1e-8)
    return HC - np.sum(np.sum(u, axis=1) ** 2, axis=-1) / HC


def main():
    sidecar, dump = sys.argv[1], sys.argv[2]
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1e-5
    t = load_safetensors(sidecar)
    worst_we, worst_syn, worst_mix = 0.0, 0.0, 0.0
    with open(dump, "rb") as f:
        magic, ver, n_cases, n_passes = struct.unpack("<4i", f.read(16))
        assert magic == 0x4B43534C and ver == 2, f"bad LSCK header: {magic:#x} v{ver}"
        T = n_passes + 1
        for _ in range(n_cases):
            n, n_mix = struct.unpack("<2i", f.read(8))
            rd = lambda k: np.frombuffer(f.read(k * 4), dtype="<f4").astype(np.float64)  # noqa: E731
            a, s, x, mp = (rd(n * HC * D).reshape(n, HC * D) for _ in range(4))
            for pi in range(n_passes):
                ri = T - 1 - (pi + 1)
                we_out, syn_out = rd(n * HC * D).reshape(n, HC * D), rd(n)
                we_ref = workspace_entry(t, a, s, pi, ri)
                worst_we = max(worst_we, float(np.max(np.abs(we_out - we_ref))))
                worst_syn = max(worst_syn, float(np.max(np.abs(syn_out - syndrome(we_ref)))))
                for _m in range(n_mix):
                    lid = struct.unpack("<i", f.read(4))[0]
                    mix_out = rd(n * HC * D).reshape(n, HC * D)
                    mix_ref = cross_pass_mixer(t, x, mp, lid, pi, ri)
                    worst_mix = max(worst_mix, float(np.max(np.abs(mix_out - mix_ref))))
            print(f"case n_tok={n} passes={n_passes} mixers={n_mix}: checked")
    worst = max(worst_we, worst_syn, worst_mix)
    verdict = "PASS" if worst < tol else "FAIL"
    print(f"max_abs_diff: we={worst_we:.3e} syn={worst_syn:.3e} mix={worst_mix:.3e} overall={worst:.3e} (tol {tol:g}) -> {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
