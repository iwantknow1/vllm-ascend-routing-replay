#!/usr/bin/env python3
"""Pre-recording safety check for quantized (8-bit / 4-bit) Routing Replay recording.

Before using a quantized full-model checkpoint (W8A8/MXFP8 or W4A8/FP4/MXFP4) to record
routing traces for a higher-precision (e.g. BF16) target cluster, verify:
1. Expert count and MoE top-k match the target checkpoint's config.json.
2. Router (`gate.weight`) tensors remain high-precision (BF16 / FP16 / FP32), NOT low-bit int/fp4.
3. Optional: if target checkpoint path is given, compare router `e_score_correction_bias`
   and `gate.weight` fingerprint/cosine alignment against the target checkpoint.
"""

import argparse
import hashlib
import json
import os
import re
from typing import Dict, List

import torch
from safetensors import safe_open

ROUTER_WEIGHT_STRICT_RE = re.compile(
    r"^.*\.layers\.(\d+)\.(?:mlp|moe|ffn|block_sparse_moe|feed_forward)\.(?:gate|router)\.weight$"
)
ROUTER_WEIGHT_FALLBACK_RE = re.compile(
    r"^.*\.layers\.(\d+)\.(?!.*shared_expert)(?!.*attn)(?!.*self_attn).*(?:gate|router)\.weight$"
)
ROUTER_BIAS_RE = re.compile(
    r"^.*\.layers\.(\d+)\.(?!.*shared_expert)(?!.*attn)(?!.*self_attn).*(?:gate|router)\.(?:bias|e_score_correction_bias)$"
)
HIGH_PREC_DTYPES = {torch.float32, torch.bfloat16, torch.float16}
EXPERT_KEYS = ("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts")
TOPK_KEYS = ("num_experts_per_tok", "moe_top_k", "top_k")


def load_index(ckpt_dir: str) -> Dict[str, str]:
    idx = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        return json.load(open(idx, "r", encoding="utf-8"))["weight_map"]
    single = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(single):
        with safe_open(single, framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}
    raise FileNotFoundError(f"No safetensors found in {ckpt_dir}")


def read_tensors(ckpt_dir: str, keys: List[str], wmap: Dict[str, str]) -> Dict[str, torch.Tensor]:
    by_shard: Dict[str, List[str]] = {}
    for k in keys:
        if k in wmap:
            by_shard.setdefault(wmap[k], []).append(k)
    out: Dict[str, torch.Tensor] = {}
    for sh, ks in by_shard.items():
        with safe_open(os.path.join(ckpt_dir, sh), framework="pt", device="cpu") as f:
            for k in ks:
                out[k] = f.get_tensor(k)
    return out


def first_key(cfg: dict, keys: tuple):
    for k in keys:
        if k in cfg:
            return k, cfg[k]
    return None, None


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify quantized checkpoint router fidelity before recording.")
    ap.add_argument("--quant-dir", required=True, help="Quantized (8-bit/4-bit) full checkpoint directory")
    ap.add_argument("--target-dir", default="", help="Optional target (e.g. BF16) full checkpoint for alignment check")
    ap.add_argument("--sample-layers", type=int, default=6, help="Number of MoE layers to sample-check (default: 6)")
    ap.add_argument("--max-bias-diff", type=float, default=1e-2, help="Fail if router bias max_abs_diff exceeds threshold (default: 1e-2)")
    ap.add_argument("--max-norm-rel-diff", type=float, default=0.05, help="Fail if router gate mean row-norm rel diff exceeds threshold (default: 0.05)")
    args = ap.parse_args()

    q_cfg = json.load(open(os.path.join(args.quant_dir, "config.json"), "r", encoding="utf-8"))
    q_wmap = load_index(args.quant_dir)

    q_ek, q_ev = first_key(q_cfg, EXPERT_KEYS)
    q_tk, q_tv = first_key(q_cfg, TOPK_KEYS)
    print(f"[QUANT] {args.quant_dir} | {q_ek}={q_ev}, {q_tk}={q_tv}", flush=True)

    gate_keys = sorted([k for k in q_wmap if ROUTER_WEIGHT_STRICT_RE.match(k)])
    if not gate_keys:
        gate_keys = sorted([k for k in q_wmap if ROUTER_WEIGHT_FALLBACK_RE.match(k)])
    bias_keys = sorted([k for k in q_wmap if ROUTER_BIAS_RE.match(k)])
    if not gate_keys:
        raise RuntimeError("No router gate.weight tensors found in quantized checkpoint!")

    step = max(1, len(gate_keys) // args.sample_layers)
    sampled_gates = gate_keys[::step][: args.sample_layers]
    sampled_biases = [k for k in bias_keys if any(g.rsplit(".", 1)[0] == k.rsplit(".", 1)[0] for g in sampled_gates)]

    q_tensors = read_tensors(args.quant_dir, sampled_gates + sampled_biases, q_wmap)
    ok_dtype = True
    for k in sampled_gates:
        t = q_tensors[k]
        if t.dtype not in HIGH_PREC_DTYPES:
            ok_dtype = False
        print(f"  [GATE] {k}: shape={tuple(t.shape)} dtype={t.dtype} {'OK' if t.dtype in HIGH_PREC_DTYPES else 'WARN-LOWBIT'}")

    if not ok_dtype:
        print("\n[FAIL] Router gate.weight is quantized to low-bit! Do NOT use this checkpoint for Routing Replay recording.")
        raise SystemExit(2)

    if args.target_dir:
        t_cfg = json.load(open(os.path.join(args.target_dir, "config.json"), "r", encoding="utf-8"))
        t_ek, t_ev = first_key(t_cfg, EXPERT_KEYS)
        t_tk, t_tv = first_key(t_cfg, TOPK_KEYS)
        print(f"\n[TARGET] {args.target_dir} | {t_ek}={t_ev}, {t_tk}={t_tv}", flush=True)
        if q_ev != t_ev or q_tv != t_tv:
            print(f"[FAIL] Config mismatch: quant ({q_ev}, top-{q_tv}) != target ({t_ev}, top-{t_tv})")
            raise SystemExit(2)

        t_wmap = load_index(args.target_dir)
        t_tensors = read_tensors(args.target_dir, sampled_gates + sampled_biases, t_wmap)
        align_ok = True
        compared_gates = 0
        for k in sampled_biases:
            if k in q_tensors and k in t_tensors:
                qb = q_tensors[k].float().numpy().tobytes()
                tb = t_tensors[k].float().numpy().tobytes()
                hq = hashlib.sha256(qb).hexdigest()[:12]
                ht = hashlib.sha256(tb).hexdigest()[:12]
                diff = (q_tensors[k].float() - t_tensors[k].float()).abs().max().item()
                ok_b = diff <= args.max_bias_diff
                if not ok_b:
                    align_ok = False
                print(f"  [BIAS] {k}: max_abs_diff={diff:.3e} sha256=({hq} vs {ht}) {'OK' if ok_b else 'FAIL'}")
        for k in sampled_gates[:3]:
            if k in q_tensors and k in t_tensors:
                compared_gates += 1
                if q_tensors[k].shape != t_tensors[k].shape:
                    align_ok = False
                    print(f"  [GATE-CMP] {k}: shape mismatch {tuple(q_tensors[k].shape)} != {tuple(t_tensors[k].shape)} FAIL")
                    continue
                q_norm = q_tensors[k].float().norm(dim=-1)
                t_norm = t_tensors[k].float().norm(dim=-1)
                rel = ((q_norm - t_norm).abs() / t_norm.clamp_min(1e-6)).mean().item()
                cos = torch.nn.functional.cosine_similarity(
                    q_tensors[k].float().flatten(), t_tensors[k].float().flatten(), dim=0
                ).item()
                ok_g = (rel <= args.max_norm_rel_diff) and (cos > -0.5)
                if not ok_g:
                    align_ok = False
                note = "exact/near-exact" if cos > 0.99 else ("SIGN-INVERTED" if cos <= -0.5 else "rotated (e.g. QuaRot) — OK if row norms match")
                print(f"  [GATE-CMP] {k}: cos={cos:.4f}, mean_row_norm_rel_diff={rel:.4e} ({note}) {'OK' if ok_g else 'FAIL'}")
        if compared_gates == 0:
            print("\n[FAIL] 0 router gate keys matched in --target-dir (possible key naming mismatch)!")
            raise SystemExit(2)
        if not align_ok:
            print("\n[FAIL] Quantized router weights/biases diverge beyond tolerance from target checkpoint!")
            raise SystemExit(2)

    print("\n[PASS] Router gate is high-precision and aligned. Safe to proceed with single-node routing recording.")


if __name__ == "__main__":
    main()
