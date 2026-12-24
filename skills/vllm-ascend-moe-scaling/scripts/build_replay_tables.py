#!/usr/bin/env python3
"""Build structure-preserving Routing Replay tables from full-model real traces.

Supports ANY recording topology (rec_ranks = 1, 2, 4, 8 — e.g. DP=1+TP=4 CPU Offload,
DP=4 4-bit, DP=8 8-bit/BF16) and ANY proxy EP scale list (e.g. --ep-sizes 4,2 for 4->32
or --ep-sizes 8,4,2 for 8->16 / 8->32).

Key design guarantees:
1. Fixed-per-layer block selection (preserves temporal L2 cache locality across decode steps).
2. Unbiased sample std matching (ddof=1) so K_active and cross-card load variance match the full model
   across all target proxy sizes.
3. Active-preserving count adjustment (never alters 0-token cold expert count) + exact Gale-Ryser
   min-degree packing guaranteeing strictly unique top_k expert IDs per token.
4. Built-in trace health check detecting degenerate/collapsed quantized recordings.
"""
import argparse
import os
import time
import numpy as np
import torch


def pack_counts_to_tokens(sub_cnt: np.ndarray, m_tokens: int, top_k: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty((m_tokens, top_k), dtype=np.int32)
    deg = np.zeros(m_tokens, dtype=np.int32)
    active_experts = np.flatnonzero(sub_cnt > 0)
    order = active_experts[np.argsort(-sub_cnt[active_experts], kind="stable")]
    for e in order:
        c = int(sub_cnt[e])
        noise = rng.random(m_tokens)
        chosen = np.lexsort((noise, deg))[:c]
        out[chosen, deg[chosen]] = int(e)
        deg[chosen] += 1
    assert np.all(deg == top_k), f"Packing failed: min={deg.min()} max={deg.max()}"
    return out


def adjust_counts_preserve_active(
    sub_cnt: np.ndarray, target_sum: int, max_per_expert: int, rng: np.random.Generator
) -> np.ndarray:
    c = sub_cnt.copy()
    np.minimum(c, max_per_expert, out=c)
    cur = int(c.sum())
    while cur > target_sum:
        cand = np.flatnonzero(c >= 2)
        if cand.size == 0:
            cand = np.flatnonzero(c >= 1)
        idx = int(rng.choice(cand))
        c[idx] -= 1
        cur -= 1
    while cur < target_sum:
        cand = np.flatnonzero((c >= 1) & (c < max_per_expert))
        if cand.size == 0:
            cand = np.flatnonzero(c < max_per_expert)
        idx = int(rng.choice(cand))
        c[idx] += 1
        cur += 1
    return c


def build_force_check(
    out_dir: str,
    ep: int,
    e_local: int,
    b_local: int,
    top_k: int,
    num_steps: int,
    layer_ids: list[int],
) -> None:
    """Exact copy of force_eplb._build_round_robin_topk tiled to T steps for zero-overhead verification."""
    os.makedirs(out_dir, exist_ok=True)
    e_sub = ep * e_local
    expanded_tokens = b_local * top_k
    for r in range(ep):
        expanded_offset = expanded_tokens * r + r
        idx = torch.arange(expanded_tokens, dtype=torch.int64)
        cursor = idx + expanded_offset
        col = torch.remainder(cursor, ep)
        row = torch.remainder(torch.div(cursor, ep, rounding_mode="floor"), e_local)
        one_step = (row + col * e_local).to(torch.int32).view(b_local, top_k)
        tiled = one_step.unsqueeze(0).repeat(num_steps, 1, 1).contiguous()
        layers = {l: tiled.clone() for l in layer_ids}
        torch.save(
            {
                "ep_size": ep,
                "ep_rank": r,
                "num_experts": e_sub,
                "num_tokens": b_local,
                "top_k": top_k,
                "num_steps": num_steps,
                "layers": layers,
            },
            os.path.join(out_dir, f"ep{ep}_e{e_sub}_rank{r}.pt"),
        )
    print(f"Built force_check ep={ep} E={e_sub} T={num_steps} -> {out_dir}", flush=True)


def select_best_fixed_blocks(
    layer_blocks: np.ndarray, ep: int, rng: np.random.Generator, n_trials: int = 200
) -> np.ndarray:
    """Choose a FIXED subset of `ep` expert blocks per layer across all T steps."""
    _, n_blocks, _ = layer_blocks.shape
    if ep == n_blocks:
        return np.arange(n_blocks)
    full_k = (layer_blocks > 0).sum(axis=2).mean()
    full_sums = layer_blocks.sum(axis=2)  # (T, n_blocks)
    full_std = full_sums.std(axis=1, ddof=1).mean()
    full_mean_sum = full_sums.mean()

    best_blocks = None
    best_score = 1e18
    for _ in range(n_trials):
        cand = np.sort(rng.choice(n_blocks, size=ep, replace=False))
        sub = layer_blocks[:, cand, :]
        k_sub = (sub > 0).sum(axis=2).mean()
        s_sub = sub.sum(axis=2)
        std_sub = s_sub.std(axis=1, ddof=1).mean()
        mean_sub = s_sub.mean()
        score = (
            3.0 * abs(k_sub - full_k) / max(full_k, 1e-6)
            + 2.0 * abs(std_sub - full_std) / max(full_std, 1e-6)
            + 2.0 * abs(mean_sub - full_mean_sum) / max(full_mean_sum, 1e-6)
        )
        if score < best_score:
            best_score = score
            best_blocks = cand
    return best_blocks


def check_trace_health(mid_cat: np.ndarray, layer_id: int) -> None:
    """Check token routing diversity and step-to-step repetition to catch collapsed quantized runs."""
    t_steps, b_total, _ = mid_cat.shape
    uniq_counts = []
    repeat_rates = []
    for t in range(t_steps):
        rows = {tuple(sorted(r.tolist())) for r in mid_cat[t]}
        uniq_counts.append(len(rows))
        if t + 1 < t_steps:
            same = sum(
                1
                for i in range(b_total)
                if np.array_equal(np.sort(mid_cat[t, i]), np.sort(mid_cat[t + 1, i]))
            )
            repeat_rates.append(same / b_total)
    mean_uniq = float(np.mean(uniq_counts))
    mean_rep = float(np.mean(repeat_rates)) * 100.0 if repeat_rates else 0.0
    print(
        f"TRACE HEALTH (mid layer={layer_id}): unique_patterns={mean_uniq:.1f}/{b_total}, "
        f"exact_same_t+1={mean_rep:.2f}%",
        flush=True,
    )
    if mean_uniq < 0.5 * b_total or mean_rep > 25.0:
        print(
            "[WARN] Recorded routing shows low diversity or high repetition — "
            "check whether quantized generation collapsed or prompts were identical!",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build structure-preserving MoE Routing Replay tables.")
    ap.add_argument("--trace-dir", required=True, help="Directory with nt<N>_rank<R>.pt recorded from full model")
    ap.add_argument("--out-dir", required=True, help="Output directory for ep<N>_e<E>_rank<R>.pt replay tables")
    ap.add_argument("--force-check-dir", default="", help="Optional output dir for force_eplb zero-overhead control")
    ap.add_argument("--rec-ranks", type=int, default=8, help="Number of DP ranks used during recording (1, 2, 4, or 8)")
    ap.add_argument("--nt-rec", type=int, default=16, help="Tokens per DP rank recorded on full model (rec_ranks * nt_rec = B_target)")
    ap.add_argument("--full-experts", type=int, default=256, help="Total routed experts in full model")
    ap.add_argument("--b-local", type=int, default=8, help="Per-card decode batch size of target / proxy runs")
    ap.add_argument("--e-local", type=int, default=16, help="Per-card routed experts of target / proxy runs")
    ap.add_argument("--top-k", type=int, default=6, help="MoE top-k")
    ap.add_argument("--skip-steps", type=int, default=0, help="Additional initial steps to skip inside saved trace")
    ap.add_argument("--max-steps", type=int, default=300, help="Required replay steps to pack (default: 300)")
    ap.add_argument("--allow-short", action="store_true", help="Allow building fewer than --max-steps when traces are short")
    ap.add_argument("--ep-sizes", default="8,4,2", help="Comma-separated proxy EP sizes (e.g. 4,2 for 4->32 or 8,4,2 for 8->32)")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    args = ap.parse_args()

    assert args.full_experts % args.e_local == 0, "full_experts must be divisible by e_local"
    n_blocks = args.full_experts // args.e_local
    expected_b_target = n_blocks * args.b_local
    if args.rec_ranks * args.nt_rec != expected_b_target:
        raise ValueError(
            f"Conservation mismatch: rec_ranks*nt_rec ({args.rec_ranks}*{args.nt_rec}={args.rec_ranks*args.nt_rec}) "
            f"!= N_target*b_local ({n_blocks}*{args.b_local}={expected_b_target})"
        )

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    rank_data = [
        torch.load(os.path.join(args.trace_dir, f"nt{args.nt_rec}_rank{r}.pt"), map_location="cpu", weights_only=True)[
            "layers"
        ]
        for r in range(args.rec_ranks)
    ]
    layer_ids = sorted(rank_data[0].keys())
    num_layers = len(layer_ids)
    min_steps = min(rank_data[r][l].shape[0] for r in range(args.rec_ranks) for l in layer_ids)
    start = min(args.skip_steps, max(0, min_steps - 16))
    avail_steps = min_steps - start
    if avail_steps < args.max_steps and not args.allow_short:
        raise RuntimeError(
            f"Short trace detected: min_steps={min_steps} (available={avail_steps}) < requested --max-steps={args.max_steps}. "
            f"Check whether all {args.rec_ranks} recording ranks finished cleanly, or pass --allow-short to override."
        )
    steps_to_use = min(args.max_steps, avail_steps)
    print(
        f"Loaded {num_layers} layers across {args.rec_ranks} rank(s), min_steps={min_steps}, "
        f"using settled window [{start}, {start + steps_to_use}) => T={steps_to_use}",
        flush=True,
    )

    ep_sizes = [int(x) for x in args.ep_sizes.split(",") if x.strip()]
    for ep in ep_sizes:
        if ep * args.e_local <= args.top_k:
            raise ValueError(
                f"Degenerate proxy scale ep={ep}: E_sub={ep*args.e_local} <= top_k={args.top_k}. "
                f"Proxy must satisfy ep * e_local > top_k so routing does not degenerate to 100% activation."
            )
    if args.force_check_dir:
        build_force_check(
            args.force_check_dir,
            ep=max(ep_sizes),
            e_local=args.e_local,
            b_local=args.b_local,
            top_k=args.top_k,
            num_steps=min(256, steps_to_use),
            layer_ids=layer_ids,
        )

    all_hists = np.zeros((num_layers, steps_to_use, args.full_experts), dtype=np.int32)
    full_k_list, full_std_list, full_max_list = [], [], []
    mid_li = num_layers // 2

    for li, l in enumerate(layer_ids):
        cat = torch.cat([rank_data[r][l][start : start + steps_to_use] for r in range(args.rec_ranks)], dim=1).numpy()
        if li == mid_li:
            check_trace_health(cat, l)
        for t in range(steps_to_use):
            h = np.bincount(cat[t].ravel(), minlength=args.full_experts)
            all_hists[li, t] = h
            hb = h.reshape(n_blocks, args.e_local)
            full_k_list.append((hb > 0).sum(axis=1).mean())
            bs = hb.sum(axis=1)
            full_std_list.append(bs.std(ddof=1))
            full_max_list.append(bs.max())

    print(
        f"FULL MODEL STATS (E={args.full_experts}, {args.e_local}e/card, N_target={n_blocks}): "
        f"K_active={np.mean(full_k_list):.2f}/{args.e_local}, "
        f"card_std(ddof=1)={np.mean(full_std_list):.2f}, max_card={np.mean(full_max_list):.2f}",
        flush=True,
    )

    for ep in ep_sizes:
        e_sub = ep * args.e_local
        m_tokens = ep * args.b_local
        target_sum = m_tokens * args.top_k
        rng = np.random.default_rng(args.seed + ep * 1000)

        per_rank_layers = [
            {l: torch.empty((steps_to_use, args.b_local, args.top_k), dtype=torch.int32) for l in layer_ids}
            for _ in range(ep)
        ]
        gen_k, gen_std, gen_max = [], [], []

        for li, l in enumerate(layer_ids):
            layer_blocks = all_hists[li].reshape(steps_to_use, n_blocks, args.e_local)
            chosen_blocks = select_best_fixed_blocks(layer_blocks, ep, rng)
            for t in range(steps_to_use):
                sub_cnt = layer_blocks[t, chosen_blocks, :].reshape(e_sub)
                adj_cnt = adjust_counts_preserve_active(sub_cnt, target_sum, m_tokens, rng)
                mat = pack_counts_to_tokens(adj_cnt, m_tokens, args.top_k, rng)
                rng.shuffle(mat, axis=0)
                for r in range(ep):
                    per_rank_layers[r][l][t] = torch.from_numpy(mat[r * args.b_local : (r + 1) * args.b_local])
                ab = adj_cnt.reshape(ep, args.e_local)
                gen_k.append((ab > 0).sum(axis=1).mean())
                bs = ab.sum(axis=1)
                gen_std.append(bs.std(ddof=1))
                gen_max.append(bs.max())

        for r in range(ep):
            torch.save(
                {
                    "ep_size": ep,
                    "ep_rank": r,
                    "num_experts": e_sub,
                    "num_tokens": args.b_local,
                    "top_k": args.top_k,
                    "num_steps": steps_to_use,
                    "layers": per_rank_layers[r],
                },
                os.path.join(args.out_dir, f"ep{ep}_e{e_sub}_rank{r}.pt"),
            )
        print(
            f"Built FIXED-BLOCK ep={ep} (E={e_sub}, T={steps_to_use}): K_active={np.mean(gen_k):.2f}/{args.e_local}, "
            f"card_std(ddof=1)={np.mean(gen_std):.2f}, max_card={np.mean(gen_max):.2f}",
            flush=True,
        )

    print(f"Done in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
