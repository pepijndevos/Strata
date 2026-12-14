# Adaptive Layer Looping for Qwen4-35B-A3B in Strata (Design)

Design for porting [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) (24 MB zero-drift sidecar, `L12..27` macro-loop, `T_max=3`, `commit_p1` 1× cache, per-token 4-stream HC syndrome early exit) into Strata's GGUF engine (`engine/src/core/` + `engine/src/prefill/` + `engine/src/kernels/cuda/loop_adapter.cu`) for Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS on an RTX 5000 (16 GB, CUDA).

> **Key codebase finding:** Strata's `q4_lite` build (`-DSTRATA_GEOMETRY=q4_lite`) **already compiles `STRATA_WITH_LOOP=1`** (`engine/src/kernels/cuda/loop_adapter.cu`, wired into `Verifier`, `Prefill`, `SessionState`, `generate.cpp`, and `terminal/serve/server.py`) for an earlier dense-mixer + LoRA + 3×-cache loop format. (A separate `.q4`-pack binary in `engine/src/q4lite/q4_loop.cu` is unrelated to GGUF IQ3_XXS.) Porting `Adaptive-Looped-Qwen4` therefore reduces to **4 targeted extensions** of `STRATA_WITH_LOOP`: v3/sparse-mixer loading, `rms_match` math, `commit_p1` 1× cache, and split-phase adaptive early-exit graphs.

---

## 1. Exact Algorithm & Reference Parity

Reference sources inspected (commit `ca472ca0`):
- Sidecar math: `vllm_looped_qwen4_exp/layers.py` (`GroupedOnePlusRMSNorm`, `PreFoldedFourStreamEntry`, `PreFoldedGroupedCrossPassMixer`, `rms_match_fp32`)
- Syndrome & config: `vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py` (`_hc_syndrome_l27`, `_normalize_vllm_ckpt_tensors`, `resolve_vllm_loop_config`)
- `commit_p1` + true early exit: `sglang_looped_qwen4/modeling_sglang_looped_qwen4.py` (`LoopedQwen4ExpVLModel.forward`, `_snapshot_core_cache`, `_restore_core_cache`)

### 1.1 Sidecar Primitives (all in FP32, `hc = 4`, `D = 2048`, `hc_dim = 8192`, `eps = 1e-6`)

```python
# vllm_looped_qwen4_exp/layers.py:rms_match_fp32 (per stream [N, 4, 2048])
def rms_match_fp32(src, ref, eps=1e-6):
    return src * sqrt(mean(ref**2, dim=-1, keepdim=True) + eps) \
               / sqrt(mean(src**2, dim=-1, keepdim=True) + eps)

# layers.py:GroupedOnePlusRMSNorm.forward (see Ambiguity A1 below on w vs 1+w)
def grouped_rmsnorm(x4, w_eff, eps=1e-6):  # x4: [N, 4, 2048], w_eff: [4, 2048]
    return x4 * rsqrt(mean(x4**2, dim=-1, keepdim=True) + eps) * w_eff

# layers.py:PreFoldedFourStreamEntry.forward (p_idx = p - 1 in {0, 1}, rem_idx = T - 1 - p in {1, 0})
# Load-time fold: gs = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])
#                 gm = tanh(g_mix_base   + g_mix_pass[p_idx]   + g_mix_rem[rem_idx])   # delta_rms_match=True
def workspace_entry(anchor, s_prev, p_idx):
    af, sf = anchor.view(N, 4, 2048), s_prev.view(N, 4, 2048)
    ns, na = grouped_rmsnorm(sf, norm_s_w), grouped_rmsnorm(af, norm_a_w)
    s_hat  = rms_match_fp32(ns, af)                        # s_hat_mode == "rms_match"
    delta4 = ((cat([ns.flat, na.flat], -1) @ entry_a.T) @ entry_b.T).view(N, 4, 2048)
    delta4 = rms_match_fp32(delta4, af)                    # delta_rms_match == True
    return (af + gs[p_idx] * (s_hat - af) + gm[p_idx] * delta4).view(N, 8192)

# layers.py:PreFoldedGroupedCrossPassMixer.forward (ONLY at layers L15, 19, 23, 27)
# Load-time fold: g  = tanh(gamma       + gamma_pass[p_idx]  + gamma_rem[rem_idx])
#                 dk = tanh(delta_kappa + dkappa_pass[p_idx] + dkappa_rem[rem_idx])
def cross_pass_mixer(x, m_prev, lid, p_idx):               # m_prev == s_prev (mixer_source="core_exit")
    x4, m4 = x.view(N, 4, 2048), m_prev.view(N, 4, 2048)
    u_flat = grouped_rmsnorm(m4, norm_w[lid]).view(N, 8192)
    delta4 = ((u_flat @ mix_a[lid].T) @ mix_b[lid].T).view(N, 4, 2048)
    delta4 = rms_match_fp32(delta4, x4)                    # delta_rms_match == True
    return (x4 + dk[lid, p_idx] * x4 + g[lid, p_idx] * delta4).view(N, 8192)

# modeling_looped_qwen4_exp.py:_hc_syndrome_l27 (zero-parameter, range [0, 4])
def hc_syndrome_l27(h):                                    # h: [N, 8192] materialized post-L27 residual
    x = h.view(N, 4, 2048).float()
    u = x / (norm2(x, dim=-1, keepdim=True) + 1e-8)
    return 4.0 - sum(sum(u, dim=1)**2, dim=-1) / 4.0       # [N]
```

### 1.2 Forward Pass — Decode Window (`N = 1..12`) and Prefill Chunk (`N <= 4096`)

**Prefill:** Yes — both `sglang_looped_qwen4` (`modeling_sglang_looped_qwen4.py:forward`) and `vllm_looped_qwen4_exp` (`patched_trunk_forward`) execute the **exact same looped forward** on prefill/extend chunks as on decode tokens. Skipping the loop at prefill would corrupt the Coda (`L28..39`) KV and GDN states read by all later decode tokens.

```python
# Matches sglang_looped_qwen4/modeling_sglang_looped_qwen4.py:LoopedQwen4ExpVLModel.forward
# Core [12, 28), mixer_layers = {15, 19, 23, 27}, tau_p1 = 2.536153, tau_p2 = 2.607781, loop_cd_omega = 0.0
R = run_layers(0..11, embed(tokens))           # materialize 4-stream R [N, 8192] (PLE at L1, pass 0 only)
anchor = copy(R)

pre_snap = snapshot_core_pre(L12..27)          # GDN states+conv (prefill only; Verifier never mutates!), QSA idx_tail/block
s_0 = run_layers(12..27, R)                    # Pass 0: unmodified base weights, writes Pass-0 KV/GDN
out_adapt = copy(s_0)
if adaptive:
    done1 = (hc_syndrome_l27(s_0) <= tau_p1)   # [N] bool
    if all(done1): goto coda                   # TRUE early exit: skip p=1, p=2, and p1_snap restore!

p1_snap = snapshot_core_post_p0(L12..27)       # Pass-0 GDN (prefill) + Pass-0 QSA KV cells [pos..pos+N) + indexer
s_prev = s_0
for p in (1, 2):                               # p_idx = p - 1 in {0, 1}
    restore_core(pre_snap)                     # rewind core L12..27 state to pre-window / pre-chunk
    R = workspace_entry(anchor, s_prev, p - 1) # materialized 4-stream input to L12
    for l in 12..27:
        if l in {15, 19, 23, 27}:              # materialize R before mixer (no deferred FFN write across mixer)
            R = cross_pass_mixer(R, s_prev, l, p - 1)
        R = run_layer(l, R)                    # identical frozen base weights; writes temporary pass-p KV/GDN
    s_prev = R                                 # NOTE: raw pass-p exit feeds next pass, NOT out_adapt!
    if adaptive and p == 1:
        done2 = (~done1) & (hc_syndrome_l27(s_prev) <= tau_p2)
        out_adapt = where(done2, s_prev, out_adapt)
        if all(done1 | done2): break           # TRUE early exit after Pass 2!
    elif adaptive and p == 2:
        out_adapt = where((~done1) & (~done2), s_prev, out_adapt)
    elif not adaptive and p == 2:
        out_adapt = s_prev

restore_core(p1_snap)                          # commit_p1: commit ONLY Pass-0 KV/GDN/indexer for L12..27
coda:
R = run_layers(28..39, out_adapt)              # Coda sees per-token adaptive exit hidden states
logits = lm_head(final_hc_mix(R))              # strictly 1.000 lm_head evaluation per token
```

### 1.3 Explicit Ambiguities Found in Upstream Reference Code

1. **A1 (`norm.weight`: `w` vs `1 + w` bug in upstream vLLM/SGLang):** Inspecting `loop_sidecar.safetensors` directly shows `workspace_entry.norm_{a,s}.weight` and `cross_pass_mixers.{15,19,23,27}.norm.weight` are **1-centered** (`[0.9952, 1.0043]`, mean `1.0000`). However, `_normalize_vllm_ckpt_tensors` (`modeling_looped_qwen4_exp.py:126`) only subtracts `1.0` when keys start with `core_steps.`/`coda.`, so for `loop_sidecar.safetensors` (`cross_pass_mixers.*` keys) `GroupedOnePlusRMSNorm.load_weight_` (`layers.py:130`) evaluates `1.0 + w ≈ 2.0 + δ`. Because `rms_match_fp32` is scale-invariant, the `2×` factor cancels completely and only halves the `±0.003` per-channel deviation (`~0.15%` on a `~0.007`-gated delta). **Design choice:** use `w` directly (matching Strata's existing `loop_adapter.cu:374`, PyTorch, and MLX), with an internal test toggle (`STRATA_LOOP_NORM_PLUS1=1`) if exact SGLang bit-parity is ever needed.
2. **A2 (`vLLM` 3× cache vs `SGLang`/`MLX` `commit_p1`):** `vllm_looped_qwen4_exp` allocates 3× distinct KV/GDN caches (`share_qwen4_decoder_layer_weights`) and always executes all 3 passes, whereas `sglang_looped_qwen4` and `loop_adapter_mlx.json` (`"cache_policy": "commit_p1"`) enforce 1× cache + true early exit. We implement **`commit_p1`** (matches README's stated calibration and saves ~970 MiB VRAM on the 16 GB RTX 5000).
3. **A3 (Prefill chunk-boundary semantics under `commit_p1`):** During prefill Pass `p >= 1`, token `j` in a chunk attends to earlier tokens *in the same chunk* using their Pass-`p` KV/GDN states, but to *previous chunks* using Pass-0 (`commit_p1`) states — identical to SGLang chunked prefill. For LCB prompts (~400–850 tok < `--prefill 4096`), every prompt is a single chunk, so there is zero boundary effect.

---

## 2. Sidecar Format & Strata Loading

`loop_sidecar.safetensors` (24.90 MB on disk, 46 tensors, 11.99M params) + sibling `loop_sidecar.json` (`version: 3`, `T_max: 3`, nested `loop_config`). (The repo also ships `loop_sidecar_pt.safetensors`, 23.92 MB, 26 tensors with pre-folded `*_t3` gates and `core_steps.{3,7,11,15}` keys — numerically identical to `0.0` diff before `tanh`; we load `loop_sidecar.safetensors` as primary.)

| Tensor Group | Names (`lid ∈ {15,19,23,27}`) | File Dtype | Shape | Notes |
|---|---|---|---|---|
| Entry proj | `workspace_entry.entry_a`, `entry_b` | `BF16` | `[128, 16384]`, `[8192, 128]` | Widened to `FP32` on load (matches `layers.py` & `loop_adapter.cu`) |
| Entry norms | `workspace_entry.norm_{a,s}.weight` | `F32` | `[4, 2048]` | 1-centered (`~1.000 ± 0.004`); flattened to `[8192]` |
| Entry gates | `workspace_entry.g_{state,mix}_{base,pass,rem}` | `F32` | `[4, 2048]` / `[2, 4, 2048]` | Folded per pass `p ∈ {1,2}` via `tanh(base + pass[p-1] + rem[2-p])` (`base`/`rem` are 0 in this ckpt; `g_state_pass ∈ [-0.036,0.036]`, `g_mix_pass ∈ [-0.008,0.008]`) |
| Mixer proj | `cross_pass_mixers.<lid>.mix_{a,b}` | `BF16` | `[128, 8192]`, `[8192, 128]` | Sparse: 4 QSA layers only (`L15, 19, 23, 27`); widened to `FP32` |
| Mixer norms | `cross_pass_mixers.<lid>.norm.weight` | `F32` | `[4, 2048]` | 1-centered; flattened to `[8192]` |
| Mixer gates | `cross_pass_mixers.<lid>.{gamma,delta_kappa}` + `_{pass,rem}` | `F32` | `[4, 2048]` / `[2, 4, 2048]` | Folded per pass via `tanh(...)` when `delta_rms_match=true` (`∈ [-0.008, 0.007]`) |

**Loading in `engine/src/kernels/cuda/loop_adapter.cu` (`loop_adapter_load` + `upload_to_store`):**
- Keep weights in **FP32** on GPU (**44.8 MiB** total weights + 16.5 MiB existing fixed scratch = **61.3 MiB**; widening `BF16`→`FP32` on CPU at load matches `layers.py:178,242` and reuses existing `cublasSgemm` / `workspace_proj_a_kernel` / `lora_proj_a_f32_kernel` without adding BF16 paths).
- Extend `loop_adapter_load` JSON parsing to descend into `jroot.obj["loop_config"]` when present and read `T_max`, `mixer_layers`, `delta_rms_match`, `s_hat_mode`, `coda_lora_layers` (`0`), `lora_rank` (`0`).
- Accept sparse `cross_pass_mixers.<lid>.*` keys (allocating `st.mixers[core_len]` with null slots for non-mixer layers; `build_loop_schedule` sets `stp.run_cross_pass_mixer = la.has_mixer(l)` instead of unconditional `true`).
- Apply `std::tanh` to `gm`, `gamma`, `delta_kappa` when `delta_rms_match == true`.

---

## 3. Integration Into Strata's Qwen4 Forward Path

With `--native` (all GGUF packs, `generate.cpp:11388`), **all decode tokens** run through `Verifier` (`engine/src/core/verify.cpp`) and **all prefill chunks** run through `Prefill::run` (`engine/src/prefill/prefill.cpp`); `session_loop` is unused.

### 3.1 Functions Touched

| Component | File & Symbols | Change |
|---|---|---|
| Sidecar kernels & schedule | `include/strata/kernels/loop_adapter.hpp`, `src/kernels/cuda/loop_adapter.cu`, `src/kernels/loop_adapter_stub.cpp` | Add `delta_rms_match`, `s_hat_mode`, `commit_p1`, `adaptive`, `tau_p1/p2`, `mixer_mask` to `LoopAdapter`; add `rms_match_per_stream_kernel`, `loop_hc_syndrome_l27`, `loop_adaptive_select`; return `0` from `loop_extra_{gdn,qsa}_slots` when `commit_p1=true`. |
| Decode / Speculative Verify | `src/core/verify.cpp` (`Verifier::init`, `record_window`, `capture`, `run`, `commit`, `set_loop_request`) | Disable `self_commit` for `T=1` under `commit_p1`; capture 4 split-phase graphs per width `T` (`g_p0`, `g_p1`, `g_p2`, `g_coda`); add 4-layer QSA KV/indexer `p1_snap` (<1 MiB); host checks mapped `h_exit_flag` between phases to skip `g_p1`/`g_p2`. |
| Prefill | `src/prefill/prefill.cpp` (`Prefill::init`, `Prefill::run`) | Allocate temporary `commit_p1` snapshot buffers (~69 MiB for `T=4096`: 12 GDN states + 4 QSA chunk KV/indexer slices); snapshot `pre_snap` before Pass 0 and `p1_snap` after Pass 0; restore `pre_snap` before Passes 1–2 and `p1_snap` before Coda; run per-token `loop_hc_syndrome_l27` + `loop_adaptive_select` (plus early `break` when all `T` tokens exit). |
| State & Conversation Cache | `src/core/session.cpp`, `include/strata/kernels/loop_adapter.hpp` (`loop_cache_key_for`) | `session_bytes`/`session_init` automatically allocate 1× state (40 layers) when `loop_extra_*_slots == 0`; include `(commit_p1, adaptive, tau_p1, tau_p2)` in `loop_cache_key_for` so cached `L28..39` Coda states never collide with `T=1` or fixed `T=3`. |
| CLI & Server | `src/program/generate.cpp`, `terminal/serve/server.py`, `terminal/serve/server_parts/http_api.py` | Add CLI/protocol flags (Section 4) and pass `loop_adaptive` through `Verifier::set_loop_request` and `Prefill::set_loop_request`. |

### 3.2 Subsystem Interactions

- **KV Cache & GDN State (`commit_p1`):**
  - **Decode (`Verifier`):** When `self_commit == false`, `gdn_conv_l2_multi` and `gdn_step_norm_multi` (`verify.cpp:2424,2569`) **never mutate `ss.gdn_state` or `conv`** during the window! Routing Pass `p >= 1` temporary GDN outputs (`qkv/h/gate/beta`) to 1 reusable scratch slot leaves Pass 0's `qkv_L_[gi]/h_L_[gi]/gate_L_[gi]/beta_L_[gi]` intact so `Verifier::commit()` commits **only Pass 0** with **zero GDN snapshot copies**. For the 4 core QSA layers (`L15,19,23,27`), save Pass 0's written `T` KV cells (`4 × 12 × 2 × 260 × 2 ≈ 50 KiB` at int8 KV) + partial `idx_pooled` block (`~2 KiB`), restore `tail_snap_[qi]` before Passes 1–2, and restore the `50 KiB` Pass-0 KV cells before Coda (`Verifier::commit()` already replays Pass 0's `idx_raw_L_[qi]` for the `keep` accepted tokens). **Total decode `commit_p1` scratch: <1 MiB** (vs **~970 MiB** saved vs Strata's existing 3× cache at 96k int8 KV!).
  - **Prefill (`Prefill::run`):** Mutates `ss.gdn_state` and `ss.qsa_states` in place per chunk, so snapshot `pre_snap` (12 GDN × 2.09 MiB = 25.1 MiB + <10 KiB QSA tail) before Pass 0, and `p1_snap` (25.1 MiB GDN + 17.0 MiB int8 KV for `T=4096` + 2.1 MiB `idx_pooled`) after Pass 0; restore `pre_snap` before Passes 1–2 and `p1_snap` before Coda. **Total prefill scratch: ~69 MiB** (freed or borrowed from the prefill pool).
- **MoE Expert Routing & Spill (RTX 5000, 16 GB):**
  - From `cuda-S1.engine.log`: RTX 5000 holds **9,320 / 10,240 experts (91.0%)** in 10.26 GiB VRAM with **99.8–100.0% decode hit rate** (`decode waited 0.007 ms/tok` on 14k–80k runs).
  - Re-executing `L12..27` up to 3× increases expert lookups per token from `40×8 = 320` to `59×8 = 472` (at `T̄=2.19`) or `72×8 = 576` (at `T=3`). Because 99.9% hit VRAM, spill I/O remains `<0.02 ms/tok` — **provided `commit_p1` is used!** Without `commit_p1`, 3× KV cache (~970 MiB) would evict ~900 expert cache slots (residency `91% → 82%`) and noticeably raise miss rate on a 3.2 GB/s PCIe 3.0 x4 link.
- **CUDA Graphs & `--spec 4` (MTP Speculation):**
  - Replacing `Verifier`'s single monolithic 72-step graph `exec_[T]` with **4 static captured graphs per width `T`** (`g_p0[T]`, `g_p1[T]`, `g_p2[T]`, `g_coda[T]`) preserves full graph speed (~10 µs for 1–3 extra graph launches) AND enables true early exit via a single 4-byte mapped-memory flag `h_exit_flag` (the same doorbell mechanism `Verifier::run` already spins on!).
  - **Subtle `--spec 4` interaction:** A `T`-token verify window can only skip Pass `p` when **all `T` tokens** in the window exited early. At LCB's per-token distribution (`30.3%` P1, `20.3%` P2, `49.4%` P3): at `T=1`, `E[passes] = 2.19`; at `T=4`, `P(all 4 ≤ P1) = 0.8%` and `P(all 4 ≤ P2) = 6.6%`, so `E[window passes] ≈ 2.93` (per-token `out_adapt` masking is still exact!). Even at 2.93 passes, `--spec 4` remains faster than `--spec 0` (`T=1`) because verifying 4 tokens costs `~1.4×` a 1-token window while accepting `~2.3–2.6` tokens (Section 7). MTP (`blk.40`) continues reading post-`L39` `R` unchanged; if acceptance rate degrades unexpectedly, `--spec 0` works out of the box.
- **Batching (`--batch > 0`):** Out of scope; `generate.cpp:6340` already rejects `--loop-adapter` with `--batch > 0`.
- **HIP Build (RX 7600 XT, `gfx1102`):** `engine/cmake/strata_gpu_engine.cmake:125-128` already compiles `loop_adapter.cu` on both CUDA and HIP via `include/strata/hip_compat/cublas_v2.h`. Using 4 static split-phase graphs avoids CUDA-12.4-only `cudaGraphNodeTypeConditional` (absent on ROCm), so the design is 100% HIP-portable. New kernels (`rms_match`, `hc_syndrome_l27`, `adaptive_select`) must use `warpSize`-safe reductions (avoid hardcoding 32 if Wave64 is ever targeted), and every new symbol in `loop_adapter.hpp` must be stubbed in `src/kernels/loop_adapter_stub.cpp` for SYCL builds.

---

## 4. Opt-In Mechanism & Default Invariance

Following `dc2a20d` (`STRATA_Q4_K16`), `2fb5719` (`think_temperature`), and existing `STRATA_WITH_LOOP`:
- **Build flag:** No new CMake option required — `STRATA_WITH_LOOP` is already restricted to `-DSTRATA_GEOMETRY=q4_lite` (`cmake/strata_geometry.cmake:38-43`), leaving Flash-Next, Qwen3.6, Ling, etc. untouched.
- **Engine CLI (`generate.cpp`):** Reuse `--loop-adapter <path/to/loop_sidecar.safetensors> --loop-passes 3` and add:
  - `--loop-commit-p1` (auto-enabled for v3 `loop_sidecar.safetensors` with `lora_rank == 0`, overridable with `--no-loop-commit-p1`)
  - `--loop-adaptive` (default ON when `commit_p1` & `T == 3`, off with `--no-loop-adaptive`)
  - `--loop-tau-p1 <float>` (default `2.536153`), `--loop-tau-p2 <float>` (default `2.607781`)
- **Per-request (`server.py`, `http_api.py`, `generate.cpp` `--serve`):**
  - Existing `loop_passes`: `1` (stock 40-layer single-pass bypass) or `3` (loaded max passes).
  - New `loop_adaptive` (`bool`, validated like `think_temperature` in `check_request_sampling`): lets one running server serve **both** Adaptive Gear (`loop_adaptive: true`) and Max-Depth `T=3` (`loop_adaptive: false`) plus stock `T=1` (`loop_passes: 1`) without restarting or recapturing graphs!
- **Default invariance:** Without `--loop-adapter`, `loop_adapter().loaded()` is `false` — `Verifier`, `Prefill`, `SessionState`, and `server.py` execute the exact existing code paths, byte-identical to `overthink-bench`.

---

## 5. Design Alternatives Considered

| Option | Summary | Pros | Cons |
|---|---|---|---|
| **Recommended: `commit_p1` + 4 Split-Phase Graphs** | Extend existing `STRATA_WITH_LOOP` with v3/`rms_match`, 1× `commit_p1` state, and 4 static CUDA/HIP graphs (`g_p0`, `g_p1`, `g_p2`, `g_coda`) per width `T`. | Saves ~970 MiB VRAM (keeps 9,320 expert slots on 16 GB RTX 5000); true early exit at `T=1`; 100% CUDA + HIP portable; one server runs `T=1`, `Auto`, and `T=3`. | ~480 SLOC across `loop_adapter.cu`, `verify.cpp`, `prefill.cpp`. |
| **Alt A: Fixed `T=3` / Monolithic Masked Graph (3× cache)** | Keep Strata's existing monolithic 72-step graph and 3× KV/GDN cache; only add v3 JSON + sparse mixers + `rms_match` + `where` mask at `L27`. | Minimal diff (~150 SLOC); zero changes to `Verifier` capture/commit or `Prefill` snapshots. | Loses ~970 MiB VRAM (~900 expert slots evicted at 96k ctx); mismatches `commit_p1` calibration (attends to Pass-2/3 KV instead of Pass-1 anchor KV); zero early-exit speedup at `T=1`. |
| **Alt B: CUDA 12.4 Conditional Graph (`WHILE` / `IF` nodes)** | Capture Pass 1 & Pass 2 inside CUDA graph `IF` nodes predicated on device `all(done)` without host round-trip. | Saves ~10 µs host sync between phases. | Unsupported on HIP/ROCm (`gfx1102`) and requires CUDA 12.4+ driver/toolkit; negligible gain over 10 µs on a ~15 ms step. |

**Why Recommended wins:** On a 16 GB RTX 5000 at 96k context, preserving the 970 MiB expert-cache budget and matching the sidecar's `commit_p1` calibration are non-negotiable; 4 static split-phase graphs are simple, fast, and HIP-clean. *(Note: Alt A's ~80-SLOC `loop_adapter.cu` subset IS used as Gate 2 of our Go/No-Go check at 16k context before building `commit_p1`!)*

---

## 6. Correctness Verification Plan (Proposed, Not Built)

1. **Bit-identity (`T=1` bypass & forced early exit):**
   - Run 32 greedy tokens on a fixed prompt comparing (a) stock binary without `--loop-adapter`, (b) `--loop-adapter ... --loop-passes 3` with per-request `loop_passes=1`, and (c) `--loop-adaptive --loop-tau-p1 4.01` (every token guaranteed `syn1 <= 4.01`, exercising `g_p0 → g_coda`). Assert **bit-identical** FP32 logits (`max_abs_diff == 0.0f`) across all 3 runs.
2. **Sidecar math parity vs Python reference:**
   - Dump FP32 `(anchor, s_0, s_1)` `[4, 8192]` from a 4-token verify window and compare Strata's `loop_workspace_entry`, `loop_cross_pass_mixer` (`L15,19,23,27`), `loop_hc_syndrome_l27`, and `out_adapt` against a 40-line NumPy/PyTorch reference running `vllm_looped_qwen4_exp/layers.py` on `loop_sidecar.safetensors`. Acceptance threshold: `max_abs_diff < 1e-5` (FP32 GEMM/reduction tolerance).
3. **Host unit tests (`engine/src/kernels/loop_adapter_test.cpp`):**
   - Add test cases for `loop_sidecar.json` v3 nested parsing, sparse `mixer_layers = {15,19,23,27}` schedule (`run_cross_pass_mixer` true on 4/16 steps only), `commit_p1` returning `loop_extra_{gdn,qsa}_slots == 0`, and `loop_cache_key_for` isolation across `(T=1, Auto, T=3)`.

---

## 7. Risks & Cheap Go/No-Go Check (Before Full Build)

### Risks (FP8 Calibration → 3-bit IQ3_XXS)
1. **Syndrome threshold drift:** `tau_p1=2.536153` and `tau_p2=2.607781` were calibrated on FP8 `L27` 4-stream cosine dispersion. 3-bit IQ3_XXS quantization noise could shift `syn1`/`syn2` systematically, causing degenerate exit rates (all P1 or all P3).
2. **Gate-to-noise ratio:** Sidecar mixer gates are tiny (`|g| <= 0.008`, `|g_state| <= 0.036`). Just as ThinkingCap's small weight deltas vanished under 3-bit quantization (S6 vs S6b in `RESULTS.md`), IQ3_XXS activation noise could swamp or destabilize the sidecar's cross-pass delta.
3. **MTP draft acceptance drop:** `blk.40` was trained on unlooped base states; if looped `L39` residuals shift token probabilities too far, `--spec 4` acceptance could drop below break-even.

### Two-Gate Go/No-Go Check (~15 minutes, before implementing `commit_p1` or split-phase graphs)
- **Gate 1 — Base `L27` Syndrome Histogram (30 sec, ~30 SLOC probe):**
  - Tap materialized `R [T, 4, 2048]` after `L27` in unmodified `T=1` `verify.cpp` on 3 LCB hard prompts (~2,000 generated tokens on RTX 5000); print `(p10, p30, p50, p70, p90)` and `% <= 2.536153`.
  - **Go:** `15%–60%` of tokens satisfy `syn1 <= 2.536153`, OR distribution has healthy spread (`IQR > 0.15`) allowing quantile-matched `tau_p1` (`p30`). **No-Go:** collapsed variance (`IQR < 0.03`) or NaN/outlier explosion.
- **Gate 2 — Fixed-`T=3` Coherence & Signal Smoke Test (~10 min, ~80 SLOC in `loop_adapter.cu` only):**
  - Patch ONLY `loop_adapter.cu` (v3 JSON + sparse `cross_pass_mixers.*` + `rms_match` + `tanh` gates) and reuse Strata's existing 3×-cache `Verifier` at `--max-context 16384` (fits comfortably in 16 GB). Run 4 hard LCB items (`seed 0`, `max_tokens=8192`) at fixed `T=3` and log `(syn1, syn2)`, coherence, MTP acceptance, and think-token delta vs S1.
  - **Go:** coherent reasoning, no repetition/`</think>` collapse, `syn2` separates from `syn1`, and either fewer think tokens or ≥ equal accuracy on the 4-item check. **No-Go:** garbled/repetitive output or clear accuracy/length regression → stop before writing `commit_p1` or split-phase graphs.

---

## 8. Expected Cost (RTX 5000, 16 GB, IQ3_XXS)

Baseline S1 (`cuda-S1.engine.log`): `--spec 4`, `9,320` resident experts (99.9% hit), `677 MiB` VRAM free, prefill `640–850 tok/s`, decode `~70 tok/s` aggregate across 36 hard LCB runs (window times: `T=1: 13 ms`, `T=4: 18 ms`, `T=5: 22 ms`).

| Resource | Base S1 (`T=1`, 40L) | Adaptive `Auto` (`T̄=2.19`, 59L eff.) | Max-Depth (`T=3`, 72L eff.) |
|---|---|---|---|
| **VRAM (weights + scratch)** | 0 MiB extra (`677 MiB` free) | **+45 MiB** FP32 weights + **<1 MiB** decode `commit_p1` + **~69 MiB** prefill scratch (freed/borrowed); **0 MiB** permanent KV bloat | Same (+45 MiB permanent) |
| **Decode tok/s (`--spec 0`, `T=1`)** | ~77 tok/s (13 ms/tok) | **~52 tok/s** (`1.48×` layer compute, true early exit) | ~44 tok/s (`1.75×` compute) |
| **Decode tok/s (`--spec 4`, `T≈4`)** | ~70 tok/s agg. (80–120 short) | **~42–50 tok/s** (`~1.65×` window time; `E[win passes]≈2.93`, assuming 5–15% MTP acceptance drop) | **~41–49 tok/s** |
| **Net wall-time per LCB item** | 1.00× | **~1.25–1.45×** if think tokens drop 12–22% (vs ~1.65× without shortening) | **~1.30–1.55×** |
| **Prefill (700-tok LCB prompt)** | ~0.9 s | ~1.6 s (`1.75×`, negligible vs 200–450 s decode) | ~1.6 s |
| **Code size (SLOC)** | — | **~490 SLOC total**: `loop_adapter.{hpp,cu,stub}` (~190), `verify.cpp` (~180), `prefill.cpp` (~70), `generate.cpp` + `serve/` (~50) | Included |

---

## 9. Benchmark Plan ("S9")

Use the existing harness at `~/code/llms/overthink-research/harness/run_strata_chain.sh` (`hard_ids.txt`: 18 hard LiveCodeBench v6 items × 2 seeds = 36 runs, `max_tokens=81920`, `reasoning_effort=xhigh`, `T=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`, `answer_room=false`) paired against RTX 5000 base **S1** (`21/36 = 58.3%`, median think `14.2k`).

- **Config `S9a` (Adaptive Auto — primary):** `strata-bench-base.json` + `--loop-adapter <path>/loop_sidecar.safetensors --loop-passes 3 --loop-commit-p1 --loop-adaptive` (with `tau_p1/tau_p2` from sidecar, or quantile-matched from Gate 1 if shifted); `XBODY='{"reasoning_effort":"xhigh","loop_adaptive":true}'`.
- **Config `S9b` (Max-Depth `T=3` — optional follow-up on same server):** identical binary/config with `XBODY='{"reasoning_effort":"xhigh","loop_adaptive":false}'` (motivated by README's `+15.0 pp` on LCB-Hard at `T=3` vs `+0 pp` on Hard in `Auto`).
- **Validation run first:** `DRY=1 run_strata_chain.sh cuda S9a` (1 item, seed 0, `max_tokens=2048`) checking VRAM (`< 15.6 GiB`), pass histogram `(p1%, p2%, p3%, T̄)`, MTP acceptance, and zero errors.
- **Full run & decision rule (`PLAN.md`):** `run_strata_chain.sh cuda S9a` (~6–7 h at ~45 tok/s). Report via `report.py --baseline runs/cuda-S1.jsonl`: paired Wilcoxon on think tokens, McNemar exact on accuracy, cap-hit rate, mean wall time, `T̄`, and MTP acceptance. **Adopt** if median think drops `≥ 15%` (`p < 0.05`) with accuracy within CI or improved (or if accuracy gains `≥ +4/36` without lengthening wall time >1.5×).

---

## 10. Out of Scope & Follow-Ups

- **Out of scope:** Recalibrating/training the sidecar on IQ3_XXS; other models (Qwen3.8-Flash-Next, Qwen3.6); Metal (`engine/metal/src/engine/loop.inc`) and SYCL backends; multi-GPU cyclic splits (`--layer-split`); `--batch > 0` multi-slot batching.
- **Follow-ups (if S9 succeeds):**
  1. Combine `S9a` with `S6b` (ThinkingCap-Q8) or `S2` (Swift) if gains compose orthogonally.
  2. Port `commit_p1` + adaptive exit to HIP (`RX 7600 XT`) and verify parity.
  3. Investigate **dynamic window shrinking** under `--spec 4` (if `T=1` early exit beats `T=4` when `P(P1)` is high on non-coding prompts).
  4. Optional FP16/BF16 weight storage in `loop_adapter.cu` (saves ~22 MiB VRAM if needed on 12 GB cards).
