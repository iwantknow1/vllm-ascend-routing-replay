---
name: vllm-ascend-moe-scaling
description: >-
  Use this skill when estimating or validating large-cluster MoE LLM inference
  throughput on Ascend NPUs (e.g., 16 / 32 / 64 cards) using fewer local cards
  (e.g., 4->16, 4->32, 8->16, 8->32, 8->64) in vLLM-Ascend. Covers load-conserving
  nested expert cropping, full-model routing recording via native precision,
  8-bit/4-bit quantization, or CPU offload, structure-preserving Routing Replay,
  model-agnostic automatic b_shape extraction from Profiling CSVs, and
  extreme-value + linear-shape throughput extrapolation.
---

# vLLM-Ascend MoE Small-to-Large Scaling (`以小验大`)

Predict target-cluster MoE decode throughput (`N_target = 16 / 32 / 64` cards in the same high-speed interconnect domain, such as an Ascend A5 supernode rack) using only a single small node (`N_avail = 4` or `8` cards), without hardcoding model architecture, quantization format, or operator names.

Core scaling law:
```text
T(N) = T_0 + a * sqrt(ln N) + b_shape * N
```
- `a * sqrt(ln N)`: cross-card EP synchronization straggler wait (`E[max(X_1..X_N)] ~ sqrt(2 ln N)`), empirically absorbing sublinear `DispatchV3`/collective sync overhead; solved live from two local Routing Replay scales `(N_prev, N_max)`.
- `b_shape * N`: local linear-shape compute/buffer overhead (e.g., static MC2 `expand_x` buffer ops, Router Gate projection, TopK), auto-extracted from single-node 20-step Profiling CSVs with zero hardcoded op names.

See [scaling_methodology.md](./references/scaling_methodology.md) for theoretical derivations, boundary conditions, and empirical validation on `DeepSeek-V4.0-Flash` (`8->16`: `+0.57%`) and `GLM-5.3` 744B (`W4A8_MXFP` recording, `4k->16k`, `8->32`: `-0.28%`). *(Single-node 4-card `4->16` / `4->32` proxies are also supported below; note 4-card hosts have higher extrapolation leverage and should use 3-point `DP2/3/4` Profiling + 3 seeds.)*

---

## Step 0: Conservation Parameters & Scale Plan

Given target cluster `(N_target, E_target, B_target)` (under `DP = EP = N`, `TP = 1, PP = 1`):

1. Lock **per-card conservation invariants**:
   - `E_local = E_target / N_target` (must divide evenly)
   - `B_local = B_target / N_target`
   - Identical input/output lengths, `FULL_DECODE_ONLY`, `--no-enable-prefix-caching`, no MTP.
2. Select proxy scales from your available local cards `N_avail`:

| Local Cards `N_avail` | Supported Targets | Replay Proxy Runs `(N_prev, N_max)` | Cropped Expert Counts to Build | 20-Step Profiling Scales (`b_shape`) |
|---|---|---|---|---|
| **8 cards** *(recommended)* | `8->16`, `8->32`, `8->64` *(must satisfy `4*E_local > top_k`)* | **`R4`, `R8`** | `8*E_local`, `4*E_local`, `2*E_local` | **`DP2`, `DP4`, `DP8`** |
| **4 cards** | `4->16`, `4->32` *(must satisfy `2*E_local > top_k`; e.g., `256e/Top-8` at `4->64` degenerates because `2*4 == 8`)* | **`R2`, `R4`** | `4*E_local`, `3*E_local` *(opt)*, `2*E_local` | **`DP2`, `DP3`, `DP4`** *(3-pt fit preferred; `DP2/DP4` also supported)* |

> **Per-target conservation rule**: for a fixed model (`E_target`), each `N_target` has its own `E_local = E_target / N_target` (e.g., `256e`: `16e/card` for 16 cards vs `8e/card` for 32 cards). Build separate cropped weights & replay runs per `N_target` — do NOT extrapolate across multiple `N_target` values for the same fixed model from a single `E_local`.
>
> **Never skip Routing Replay.** Unreplayed cropped models distort `GroupedMatmul` HBM reads in either direction (routing collapse on high-`E_local` models like `DS-V4`, or expert over-activation on low-`E_local` / high-`top_k` models like `GLM-5.3`).

---

## Step 1: Nested Proxy Weight Cropping

Generate all required proxy expert sizes in one pass using a single seed so `E_small ⊂ E_mid ⊂ E_large ⊂ E_full` per layer (hard-links dense shards to save NVMe space):

```bash
python3 scripts/crop_moe_weights.py \
  --src <FULL_TARGET_PRECISION_MODEL_DIR> \
  --out-root <WORK_DIR>/weights \
  --sizes <COMMA_SEPARATED_SIZES> \
  --seed 2026
```
- Example (`8->32`, `E_local=8`): `--sizes 64,32,16`
- Example (`4->32`, `E_local=8`): `--sizes 32,24,16` (or `32,16`)

Verify `[CROP]` prints the expected `E`, GiB, and rewritten shard count, and confirm each `E<N>/config.json` has the updated expert count.

---

## Step 2: Install 2 Single-Line Hooks & Record Full-Model Routing

### 2.1 Hook Installation (no-op when env vars are unset)
1. Copy [routing_replay_hook.py](./scripts/routing_replay_hook.py) into `vllm_ascend/ops/fused_moe/routing_replay_hook.py`.
2. In `vllm_ascend/ops/fused_moe/routed_experts.py` (`_select_experts`, line before `return topk_weights, topk_ids`):
   ```python
   from vllm_ascend.ops.fused_moe.routing_replay_hook import maybe_apply_routing_replay_hook
   topk_ids = maybe_apply_routing_replay_hook(self, topk_ids, num_logical_experts)
   ```
3. In `vllm_ascend/worker/v2/aclgraph_utils.py` (`run_fullgraph`, line before `if use_updatable_graph(attn_backend):`, preserving exact indentation):
   ```python
   from vllm_ascend.ops.fused_moe.routing_replay_hook import advance_routing_replay_step
   advance_routing_replay_step(num_tokens)
   ```
4. Verify syntax with `python3 -m py_compile` on both edited files.

### 2.2 Choose Recording Strategy (Any Model Size on 4 or 8 Cards)
Recording does **not** measure speed; it only needs the **full expert set `E_target`** running at **total concurrency `B_target = N_target * B_local`** with `--enforce-eager` (saves ACLGraph HBM). Pick the first strategy that fits `N_avail * HBM_per_card`:

| Priority | When to Use | Strategy | Mandatory Pre-Check |
|---|---|---|---|
| **1. Native Eager** | Full model weights `<= 0.78 * HBM_avail` | `--enforce-eager`, `DP = N_avail` (or `DP = 1, TP = N_avail`) | None |
| **2. 8-bit Quantized** | Native OOM; `W8A8 / MXFP8` fits | Load full 8-bit model with `--enforce-eager` | Run `scripts/check_quant_router.py` |
| **3. 4-bit Quantized** | 500B–1T+ model; high-quality `W4A8 / FP4 / MXFP4` fits on 4 or 8 cards | Load full 4-bit model with `--enforce-eager` | Run `scripts/check_quant_router.py` (router `gate` MUST be BF16/FP16/FP32) |
| **4. CPU Offload / Hybrid** | Even 8-bit/4-bit exceeds `HBM_avail` (common on 4-card hosts) | Add `--cpu-offload-gb <GB>` (alone or combined with 8-bit/4-bit); works with `DP = N_avail` or `DP = 1, TP = N_avail` | Hook automatically records only on `tp_rank == 0` indexed by `dp_rank` |

When using Strategy 2 or 3, always run the router safety check first:
```bash
python3 scripts/check_quant_router.py \
  --quant-dir <QUANT_FULL_MODEL_DIR> \
  --target-dir <TARGET_FULL_MODEL_DIR>
```
Proceed only if it prints `[PASS]`.

### 2.3 Settled Recording Window (Never Run Full Long Output)
Set `VLLM_ASCEND_RECORD_TARGET_TOKENS = B_target / DP_rec` (exact decode tokens per DP rank) and stop ONLY once `ALL ranks (<DP_rec>/<DP_rec>) record DONE` prints (ensures every DP rank has flushed all 300 steps cleanly):

- `1k->4k`: `VLLM_ASCEND_RECORD_SKIP_STEPS=1200`, `VLLM_ASCEND_RECORD_MAX_STEPS=300` (under slow CPU Offload, `500–800` skip is acceptable with `< 1%` error).
- `4k->16k` / `4k->32k`: `VLLM_ASCEND_RECORD_SKIP_STEPS=4500`, `VLLM_ASCEND_RECORD_MAX_STEPS=300` (avoids `<1500`-step prompt-transition skew).
- General rule: skip `~25%–30%` of target output length (clamped to `[500, 4500]`), record `250–300` settled steps, then terminate the recording server.

```bash
export VLLM_ASCEND_RECORD_ROUTING_DIR=<WORK_DIR>/traces
export VLLM_ASCEND_RECORD_TARGET_TOKENS=<B_target / DP_rec>
export VLLM_ASCEND_RECORD_SKIP_STEPS=<SKIP_STEPS>
export VLLM_ASCEND_RECORD_MAX_STEPS=300
export VLLM_ASCEND_RECORD_FLUSH_EVERY=150
# Launch vllm serve <REC_MODEL> --enforce-eager --api-server-count 1 --no-enable-prefix-caching ...
# Send 1 batch of B_target distinct prompts with max_tokens = SKIP_STEPS + MAX_STEPS + 40.
```

---

## Step 3: Build Structure-Preserving Replay Tables

Run [build_replay_tables.py](./scripts/build_replay_tables.py) (uses fixed-per-layer block selection + active-preserving adjustment to lock `K_active` and unbiased `card_std`):

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/build_replay_tables.py \
  --trace-dir <WORK_DIR>/traces \
  --out-dir <WORK_DIR>/replay \
  --rec-ranks <DP_rec> \
  --nt-rec <B_target / DP_rec> \
  --full-experts <E_target> \
  --b-local <B_local> \
  --e-local <E_local> \
  --top-k <TOP_K> \
  --skip-steps 0 --max-steps 300 \
  --ep-sizes <N_max>,<N_prev>
```

**Verify output before benchmarking:**
1. `TRACE HEALTH`: `unique_patterns >= 0.5 * B_target` and `exact_same_t+1 < 25%` (catches collapsed quantized recordings).
2. Generated `K_active` for every proxy `ep` matches `FULL MODEL STATS` within `±0.05`.

---

## Step 4: Single-Node Replay Benchmarks + 20-Step Profiling

### 4.1 Replay Throughput Runs (`R_prev` and `R_max`)
Run **both** `R_prev` and `R_max` with target-precision cropped weights (`E_prev`, `E_max`), `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`, `--no-enable-prefix-caching`, and **mandatory `--api-server-count 1`** (prevents `SO_REUSEPORT` multi-API DP load imbalance when `B_local` is small):

```bash
unset VLLM_ASCEND_RECORD_ROUTING_DIR
export VLLM_ASCEND_REPLAY_ROUTING_DIR=<WORK_DIR>/replay
# Launch vllm serve <WORK_DIR>/weights/E<E_sub> \
#   --api-server-count 1 --data-parallel-size <N> --tensor-parallel-size 1 \
#   --enable-expert-parallel --max-num-seqs <B_local> --no-enable-prefix-caching \
#   --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' ...
```
- Confirm logs show `[ROUTING_REPLAY] Persistent HBM buffers allocated (0-kernel-in-graph)` and `advance_step call=1000`.
- Warm up once (`bs = N * B_local, nt = 64–128`), then run **3 seeds** at target input/output lengths with `B = N * B_local`.
- Parse every run with [parse_steady_tps.py](./scripts/parse_steady_tps.py):
  ```bash
  python3 scripts/parse_steady_tps.py \
    --server-log <WORK_DIR>/runs/R<N>/server.log \
    --client-log <WORK_DIR>/runs/R<N>/client.log \
    --b-local <B_local> --num-cards <N>
  ```
- **Acceptance gates (must PASS)**: `0` failures, `0` KV preemptions, `0` prefix cache hits, `max_tail < 5%`, `CV < 1.5%`. Record the pure-decode `Q_steady` for `R_prev` and `R_max`.

### 4.2 Single-Node 20-Step Profiling (Separate from Formal Runs!)
Never enable profiler during formal throughput benchmarks. For each Profiling scale (`DP2 / DP4 / DP8` on 8-card hosts, or `DP2 / DP3 / DP4` on 4-card hosts):
- Launch cropped `E = DP * E_local` in `FULL_DECODE_ONLY` mode with `--profiler-config` pointing to `<WORK_DIR>/prof/DP<N>`.
- Warm up briefly, call `/start_profile`, run ~20 steady decode steps at full `B = DP * B_local` (short output like `nt = 64` is sufficient because linear-shape ops are context-length independent), call `/stop_profile`.
- If `ASCEND_PROFILER_OUTPUT/kernel_details.csv` is not yet generated on disk, export offline:
  ```bash
  python3 -c "import torch_npu; torch_npu.profiler.profiler.analyse('<WORK_DIR>/prof/DP<N>')"
  ```

---

## Step 5: Auto-Extract `b_shape` & Predict Target Cluster

Run [extract_b_shape.py](./scripts/extract_b_shape.py) — zero hardcoded op names, auto-detects every local operator whose tensor shape scales linearly with `N`:

```bash
# Example: 8-card host predicting a specific N_target (e.g. 32 cards, where E_local = E_target / 32)
python3 scripts/extract_b_shape.py \
  --dp 2=<WORK_DIR>/prof/DP2 \
  --dp 4=<WORK_DIR>/prof/DP4 \
  --dp 8=<WORK_DIR>/prof/DP8 \
  --steps 20 --show-excluded \
  --b-local <B_local> \
  --q-prev 4=<Q_steady_R4> \
  --q-max 8=<Q_steady_R8> \
  --target-dp <N_TARGET>

# Example: 4-card host predicting a specific N_target (e.g. 32 cards, where 2*E_local > top_k)
python3 scripts/extract_b_shape.py \
  --dp 2=<WORK_DIR>/prof/DP2 \
  --dp 3=<WORK_DIR>/prof/DP3 \
  --dp 4=<WORK_DIR>/prof/DP4 \
  --steps 20 --show-excluded \
  --b-local <B_local> \
  --q-prev 2=<Q_steady_R2> \
  --q-max 4=<Q_steady_R4> \
  --target-dp <N_TARGET>
```

### Final Report Checklist
Always report to the user:
1. Conservation setup (`N_avail -> N_target`, `E_local`, `B_local`, sequence lengths, recording method & router check status).
2. Auto-detected `LOCAL_LINEAR` operator list, `b_shape (us/card)`, `R^2(N)`, and `CombineV3` `R^2(sqrt(ln N))` (from `--show-excluded`).
3. Measured `R_prev` / `R_max` steady `Q_steady` (with CV% and 0-preempt/0-cache verification) and solved `a`.
4. Predicted `T_pred (us/step)`, per-card `Q_pred (tok/s/card)`, and cluster `TPS_pred (tok/s)` for `N_target`.
5. **Domain boundary note**: valid within the same high-speed interconnect domain (e.g., same-rack Ascend A5 UB supernode + MC2) under latency-dominated decode concurrency (`B_local = 4–16`, `0.4–1.6 MB/layer`). If crossing into a slower inter-rack/RoCE/IB fabric, or entering bandwidth-bound regimes (per-card `B_local >= 64–128` or Prefill where per-layer traffic reaches `10 MB+`), check `min(CombineV3)` at the smallest cross-node/cross-rack scale and add any fixed network floor jump `Δ_net` to `T_pred`.

---

## Common Pitfalls & Guardrails
- **Ascend env sourcing**: use `set -eo pipefail` (never `set -u`) when sourcing `atb/set_env.sh` (`ZSH_VERSION` unbound error).
- **Large-`EP` prefill OOM on 32+ cards**: if 4k+ prefill OOMs at `--gpu-memory-utilization 0.90`, lower to `0.80` and cap `--max-num-batched-tokens 4096`.
- **Multi-node DP launch (when verifying ground truth)**: never pass `--data-parallel-start-rank` on Node 0 (head); pass `--headless --data-parallel-start-rank <offset>` only on worker nodes.
- **Process cleanup**: never use `pkill -f` inside a subshell matching its own command string; filter PIDs excluding `os.getpid()` and `os.getppid()`.
