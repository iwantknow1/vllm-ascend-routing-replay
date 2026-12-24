#!/usr/bin/env python3
"""Model-agnostic nested MoE expert weight cropper with hard-link shard deduplication.

Generates smaller-expert proxy checkpoints (e.g. E64, E32, E16 from E256) while keeping
per-card expert count constant for small-to-large scaling experiments.

Guarantees:
1. Nested deterministic sampling: with one --seed and --sizes 64,32,16, every layer
   satisfies E16 subset E32 subset E64 subset E_full (zero cross-scale expert churn).
2. Auto-detects config expert-count field and both per-expert (`experts.<id>.`) and
   stacked 3D expert tensor layouts, slicing router gate weights, biases, correction
   biases (`e_score_correction_bias`), and quantization scales consistently.
3. Hard-links untouched safetensors shards (falling back to symlinks) to save disk space.
"""

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

EXPERT_COUNT_KEYS = (
    "n_routed_experts",
    "num_local_experts",
    "num_experts",
    "moe_num_experts",
)

PER_EXPERT_RE = re.compile(r"^(.*\.layers\.(\d+)\..*\.experts)\.(\d+)\.(.+)$")
ROUTER_KEY_RE = re.compile(
    r"^.*\.layers\.(\d+)\.(?!.*self_attn)(?!.*attn)(?!.*shared_expert).*(?:gate|router)\.(?:weight|bias|e_score_correction_bias|weight_scale|weight_scale_inv)$"
)
STACKED_EXPERT_RE = re.compile(
    r"^.*\.layers\.(\d+)\..*\.experts\.(?:[A-Za-z0-9_]+(?:\.(?:weight|bias|weight_scale|weight_scale_inv|scale))?)$"
)


def detect_expert_key_and_count(cfg: dict) -> Tuple[str, int]:
    for k in EXPERT_COUNT_KEYS:
        if k in cfg and isinstance(cfg[k], int) and cfg[k] > 0:
            return k, int(cfg[k])
    raise KeyError(
        f"Could not detect MoE expert count key in config.json (checked {EXPERT_COUNT_KEYS})."
    )


def link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst) or os.path.islink(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(os.path.abspath(src), dst)
        except OSError:
            shutil.copy2(src, dst)


def load_weight_map(src_dir: str) -> Tuple[Dict[str, str], Optional[dict]]:
    idx_path = os.path.join(src_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path, "r", encoding="utf-8"))
        return dict(idx["weight_map"]), idx
    single = os.path.join(src_dir, "model.safetensors")
    if os.path.exists(single):
        tensors = load_file(single, device="cpu")
        return {k: "model.safetensors" for k in tensors.keys()}, None
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {src_dir}"
    )


def build_nested_selection(
    layer_ids: List[int],
    orig_experts: int,
    sizes_desc: List[int],
    seed: int,
) -> Dict[int, Dict[int, List[int]]]:
    """Return keep[target_size][layer_id] = sorted list of original expert IDs."""
    rng = np.random.default_rng(seed)
    perms = {lid: rng.permutation(orig_experts).tolist() for lid in layer_ids}
    keep: Dict[int, Dict[int, List[int]]] = {}
    for sz in sizes_desc:
        if sz <= 0 or sz > orig_experts:
            raise ValueError(f"Invalid target expert size {sz} for orig_experts={orig_experts}")
        keep[sz] = {lid: sorted(perms[lid][:sz]) for lid in layer_ids}
    return keep


def crop_single_size(
    src_dir: str,
    out_dir: str,
    cfg: dict,
    exp_key: str,
    orig_experts: int,
    target_experts: int,
    keep_by_layer: Dict[int, List[int]],
    weight_map: Dict[str, str],
    orig_index: Optional[dict],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # Copy lightweight metadata / tokenizer files; rewrite config.json
    for fname in os.listdir(src_dir):
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json":
            continue
        src_p = os.path.join(src_dir, fname)
        dst_p = os.path.join(out_dir, fname)
        if fname == "config.json":
            new_cfg = dict(cfg)
            new_cfg[exp_key] = target_experts
            with open(dst_p, "w", encoding="utf-8") as f:
                json.dump(new_cfg, f, indent=2, ensure_ascii=False)
        elif os.path.isfile(src_p):
            shutil.copy2(src_p, dst_p)

    # Group keys by shard
    shard_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k, sh in weight_map.items():
        shard_to_keys[sh].append(k)

    new_weight_map: Dict[str, str] = {}
    total_bytes = 0
    relinked_shards = 0
    rewritten_shards = 0

    for sh, keys in sorted(shard_to_keys.items()):
        needs_modify = False
        for k in keys:
            if PER_EXPERT_RE.match(k) or ROUTER_KEY_RE.match(k) or STACKED_EXPERT_RE.match(k):
                needs_modify = True
                break
        src_sh = os.path.join(src_dir, sh)
        dst_sh = os.path.join(out_dir, sh)

        if not needs_modify:
            link_or_copy(src_sh, dst_sh)
            for k in keys:
                new_weight_map[k] = sh
            total_bytes += os.path.getsize(src_sh)
            relinked_shards += 1
            continue

        tensors = load_file(src_sh, device="cpu")
        out_tensors: Dict[str, torch.Tensor] = {}
        for k, t in tensors.items():
            m_exp = PER_EXPERT_RE.match(k)
            if m_exp:
                prefix, lid_s, eid_s, suffix = m_exp.groups()
                lid, eid = int(lid_s), int(eid_s)
                keep = keep_by_layer[lid]
                if eid in keep:
                    new_eid = keep.index(eid)
                    new_k = f"{prefix}.{new_eid}.{suffix}"
                    out_tensors[new_k] = t
                continue

            m_rt = ROUTER_KEY_RE.match(k)
            if m_rt and t.ndim >= 1 and int(t.shape[0]) == orig_experts:
                lid = int(m_rt.group(1))
                idx = torch.tensor(keep_by_layer[lid], dtype=torch.long)
                out_tensors[k] = t.index_select(0, idx).contiguous()
                continue

            m_st = STACKED_EXPERT_RE.match(k)
            if m_st and t.ndim >= 1 and int(t.shape[0]) == orig_experts:
                lid = int(m_st.group(1))
                idx = torch.tensor(keep_by_layer[lid], dtype=torch.long)
                out_tensors[k] = t.index_select(0, idx).contiguous()
                continue

            out_tensors[k] = t

        if out_tensors:
            save_file(out_tensors, dst_sh)
            for k in out_tensors:
                new_weight_map[k] = sh
            total_bytes += os.path.getsize(dst_sh)
            rewritten_shards += 1

    if orig_index is not None:
        new_index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": new_weight_map,
        }
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(new_index, f, indent=2, sort_keys=True)

    # Save exact expert ID mapping for reproducibility
    with open(os.path.join(out_dir, "crop_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_dir": os.path.abspath(src_dir),
                "expert_count_key": exp_key,
                "orig_experts": orig_experts,
                "target_experts": target_experts,
                "keep_by_layer": {str(k): v for k, v in sorted(keep_by_layer.items())},
            },
            f,
            indent=2,
        )

    print(
        f"[CROP] E={target_experts:<4d} -> {out_dir} | {total_bytes / (1024**3):.1f} GiB "
        f"(hardlinked={relinked_shards}, rewritten={rewritten_shards} shards, keys={len(new_weight_map)})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Nested MoE expert weight cropper with hard-link deduplication."
    )
    ap.add_argument("--src", required=True, help="Full-model checkpoint directory")
    ap.add_argument("--out-root", required=True, help="Output root directory (creates E<N> subdirs)")
    ap.add_argument(
        "--sizes",
        required=True,
        help="Comma-separated target expert counts, e.g. 128,64,32 or 64,32,16",
    )
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic nested sampling seed")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.src, "config.json"), "r", encoding="utf-8"))
    exp_key, orig_experts = detect_expert_key_and_count(cfg)
    weight_map, orig_index = load_weight_map(args.src)

    layer_ids = sorted(
        {
            int(m.group(2))
            for k in weight_map
            for m in [PER_EXPERT_RE.match(k)]
            if m is not None
        }
        | {
            int(m.group(1))
            for k in weight_map
            for m in [STACKED_EXPERT_RE.match(k)]
            if m is not None
        }
        | {
            int(m.group(1))
            for k in weight_map
            for m in [ROUTER_KEY_RE.match(k)]
            if m is not None
        }
    )
    if not layer_ids:
        raise RuntimeError("No MoE expert or router layers detected in safetensors index.")

    sizes_desc = sorted({int(x.strip()) for x in args.sizes.split(",") if x.strip()}, reverse=True)
    print(
        f"[INIT] src={args.src} | {exp_key}={orig_experts} | detected {len(layer_ids)} MoE layers "
        f"({layer_ids[0]}..{layer_ids[-1]}) | nested targets={sizes_desc} | seed={args.seed}",
        flush=True,
    )

    keep = build_nested_selection(layer_ids, orig_experts, sizes_desc, args.seed)
    for sz in sizes_desc:
        out_dir = os.path.join(args.out_root, f"E{sz}")
        crop_single_size(
            src_dir=args.src,
            out_dir=out_dir,
            cfg=cfg,
            exp_key=exp_key,
            orig_experts=orig_experts,
            target_experts=sz,
            keep_by_layer=keep[sz],
            weight_map=weight_map,
            orig_index=orig_index,
        )


if __name__ == "__main__":
    main()
