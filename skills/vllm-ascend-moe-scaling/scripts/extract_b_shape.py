#!/usr/bin/env python3
"""
Model-agnostic linear-shape slope (b_shape) extractor and scaling predictor
for vLLM-Ascend MoE "Small-to-Large" throughput evaluation.

How it works (zero hardcoded model/activation/quantization op names):
  1. Reads Ascend Profiler `kernel_details.csv` across >=2 single-node DP scales
     (e.g., DP2, DP4, DP8) captured under constant per-card load (fixed E_local, B_local).
  2. Automatically scans `Input Shapes` and `Output Shapes` across scales and isolates
     every operator having >=1 tensor dimension strictly proportional to N (card count).
  3. Excludes only two framework-level non-local-linear categories:
       - Collective / EP communication primitives (Hcom*, MoeDistributeCombine*,
         MoeDistributeDispatch*, etc.), whose scaling belongs to a * sqrt(ln N).
       - Capacity-buffered sparse expert GEMMs (GroupedMatmul*), whose first tensor dim
         is only a static preallocated capacity bound while real compute/HBM is locked
         per card by Routing Replay via `group_list`.
  4. Sums all remaining local linear-shape operators per step per rank and fits OLS
     slope `b_shape` (us/card).
  5. Optionally computes the extreme-value straggler coefficient `a` and predicts
     steady throughput at any in-domain target cluster scale `N_target`:
         T(N) = T_0 + a * sqrt(ln N) + b_shape * N
"""

import argparse
import csv
import glob
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

DEFAULT_COMM_KEYWORDS = (
    "moedistributecombine",
    "moedistributedispatch",
    "hcom",
    "alltoall",
    "allreduce",
    "allgather",
    "reducescatter",
    "mc2",
)

DEFAULT_SPARSE_EXPERT_KEYWORDS = (
    "groupedmatmul",
    "moegmm",
    "fusedmoe",
)


def parse_shape_str(s: str) -> Tuple[Tuple, ...]:
    s = (s or "").strip().strip('"')
    if not s:
        return ()
    tensors = []
    for t in s.split(";"):
        dims = []
        for d in t.split(","):
            d = d.strip()
            if d.isdigit():
                dims.append(int(d))
            elif d:
                dims.append(d)
        tensors.append(tuple(dims))
    return tuple(tensors)


def format_shape_tuple(parts: Tuple[Tuple[str, ...], ...]) -> str:
    return ";".join(",".join(t) for t in parts) if parts else "-"


def resolve_csvs(path_spec: str) -> List[str]:
    if os.path.isfile(path_spec):
        return [path_spec]
    if os.path.isdir(path_spec):
        for pat in (
            os.path.join(path_spec, "**", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv"),
            os.path.join(path_spec, "**", "kernel_details.csv"),
            os.path.join(path_spec, "**", "mindstudio_profiler_output", "op_summary_*.csv"),
            os.path.join(path_spec, "**", "op_summary_*.csv"),
        ):
            found = sorted(glob.glob(pat, recursive=True))
            if found:
                return found
        return []
    return sorted(glob.glob(path_spec, recursive=True))


def match_linear_shape(
    sig0: Tuple[Tuple, Tuple],
    sigk: Tuple[Tuple, Tuple],
    dp0: int,
    dpk: int,
) -> Optional[Tuple[Tuple, Tuple]]:
    if len(sig0) != len(sigk):
        return None
    out_parts = []
    has_scaled = False
    for part0, partk in zip(sig0, sigk):
        if len(part0) != len(partk):
            return None
        p_out = []
        for t0, tk in zip(part0, partk):
            if len(t0) != len(tk):
                return None
            t_out = []
            for x0, xk in zip(t0, tk):
                if x0 == xk:
                    t_out.append(str(x0))
                elif (
                    isinstance(x0, int)
                    and isinstance(xk, int)
                    and x0 > 0
                    and xk * dp0 == x0 * dpk
                ):
                    has_scaled = True
                    if x0 % dp0 == 0:
                        t_out.append(f"{x0 // dp0}*N")
                    else:
                        t_out.append(f"({x0}/{dp0})*N")
                else:
                    return None
            p_out.append(tuple(t_out))
        out_parts.append(tuple(p_out))
    return tuple(out_parts) if has_scaled else None


def ols_fit(xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = cov / vx if vx > 0 else 0.0
    intercept = my - slope * mx
    r2 = (cov * cov) / (vx * vy) if (vx > 0 and vy > 0) else float("nan")
    return slope, intercept, r2


def extract_b_shape(
    dp_specs: Dict[int, str],
    steps: int,
    comm_keywords: Tuple[str, ...],
    sparse_keywords: Tuple[str, ...],
    show_excluded: bool = False,
) -> float:
    dps = sorted(dp_specs.keys())
    if len(dps) < 2:
        raise ValueError("Need at least 2 DP scales (recommended: DP2, DP4, DP8).")

    raw_per_rank: Dict[int, Dict[Tuple[str, Tuple], Tuple[float, float]]] = {}
    csv_counts: Dict[int, int] = {}
    for dp in dps:
        csvs = resolve_csvs(dp_specs[dp])
        if not csvs:
            raise FileNotFoundError(
                f"No kernel_details.csv or op_summary_*.csv found for DP={dp}: {dp_specs[dp]}"
            )
        agg: Dict[Tuple[str, Tuple], List[float]] = {}
        for fp in csvs:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                cols = set(reader.fieldnames or [])
                op_col = "Type" if "Type" in cols else ("OP Type" if "OP Type" in cols else None)
                dur_col = "Duration(us)" if "Duration(us)" in cols else ("Task Duration(us)" if "Task Duration(us)" in cols else None)
                if not op_col or not dur_col or "Input Shapes" not in cols or "Output Shapes" not in cols:
                    raise ValueError(
                        f"Missing required Profiling CSV columns in {fp} (found: {sorted(cols)})."
                    )
                for row in reader:
                    op = (row.get(op_col) or "").strip()
                    if not op:
                        continue
                    try:
                        dur = float(row.get(dur_col) or 0.0)
                    except ValueError:
                        continue
                    sig = (
                        parse_shape_str(row.get("Input Shapes", "")),
                        parse_shape_str(row.get("Output Shapes", "")),
                    )
                    key = (op, sig)
                    if key not in agg:
                        agg[key] = [0.0, 0.0]
                    agg[key][0] += dur
                    agg[key][1] += 1.0
        nr = float(len(csvs))
        csv_counts[dp] = len(csvs)
        if not agg:
            raise ValueError(f"0 valid operator rows parsed from DP={dp} CSVs: {csvs}")
        raw_per_rank[dp] = {k: (v[0] / nr, v[1] / nr) for k, v in agg.items()}

    # Auto-normalize relative step counts across DP scales using shape-invariant ops
    dp0 = dps[0]
    eff_steps: Dict[int, float] = {dp0: float(steps)}
    shared_keys = set(raw_per_rank[dp0].keys())
    for dp in dps[1:]:
        shared_keys &= set(raw_per_rank[dp].keys())
    for dp in dps[1:]:
        ratios = []
        for k in shared_keys:
            c0 = raw_per_rank[dp0][k][1]
            ck = raw_per_rank[dp][k][1]
            if c0 >= steps and ck > 0:
                ratios.append(ck / c0)
        if ratios:
            ratios.sort()
            med_ratio = ratios[len(ratios) // 2]
            inferred = steps * med_ratio
            if abs(med_ratio - 1.0) > 0.03:
                print(
                    f"[WARN] DP{dp} recorded ~{inferred:.1f} steps vs DP{dp0}={steps} steps "
                    f"(median invariant-op count ratio={med_ratio:.3f}); normalizing DP{dp} by {inferred:.2f} steps.",
                    flush=True,
                )
                eff_steps[dp] = inferred
            else:
                eff_steps[dp] = float(steps)
        else:
            eff_steps[dp] = float(steps)

    stats: Dict[int, Dict[Tuple[str, Tuple], Tuple[float, float]]] = {}
    for dp in dps:
        st = eff_steps[dp]
        stats[dp] = {k: (v[0] / st, v[1] / st) for k, v in raw_per_rank[dp].items()}
        print(
            f"[PROF] DP{dp:<2d}: {csv_counts[dp]:2d} rank CSV(s), eff_steps={st:5.1f}, "
            f"{len(stats[dp]):3d} unique (op, shape) signatures",
            flush=True,
        )

    by_op: Dict[int, Dict[str, List[Tuple[Tuple, Tuple[float, float]]]]] = {
        dp: {} for dp in dps
    }
    for dp in dps:
        for (op, sig), val in stats[dp].items():
            by_op[dp].setdefault(op, []).append((sig, val))

    detected = []
    for op, entries0 in sorted(by_op[dp0].items()):
        for sig0, (dur0, cnt0) in entries0:
            # Skip shape-invariant ops (identical shape across all DP scales)
            if all((op, sig0) in stats[dp] for dp in dps[1:]):
                continue
            matched = {dp0: (sig0, dur0, cnt0)}
            tmpl = None
            ok = True
            for dp in dps[1:]:
                cands = []
                for sigk, (durk, cntk) in by_op[dp].get(op, []):
                    t = match_linear_shape(sig0, sigk, dp0, dp)
                    if t is not None and (tmpl is None or t == tmpl):
                        cands.append((t, sigk, durk, cntk))
                if not cands:
                    ok = False
                    break
                cands.sort(key=lambda x: abs(x[3] - cnt0))
                best = cands[0]
                if abs(best[3] - cnt0) > max(1.5, 0.12 * cnt0):
                    print(
                        f"[INFO] Skipping {op} at DP{dp} due to call-count mismatch "
                        f"(DP{dp0}={cnt0:.1f} vs DP{dp}={best[3]:.1f}; possible shape collision with another layer).",
                        flush=True,
                    )
                    ok = False
                    break
                tmpl = best[0]
                matched[dp] = best[1:]
            if ok and tmpl is not None:
                durs = [matched[dp][1] for dp in dps]
                cnts = [matched[dp][2] for dp in dps]
                slope, _, r2 = ols_fit([float(d) for d in dps], durs)
                op_low = op.lower()
                if any(k.lower() in op_low for k in comm_keywords):
                    cat = "COMM"
                elif any(k.lower() in op_low for k in sparse_keywords):
                    cat = "SPARSE_EXPERT"
                else:
                    cat = "LOCAL_LINEAR"
                detected.append((cat, op, tmpl, durs, cnts, slope, r2))

    local_ops = [x for x in detected if x[0] == "LOCAL_LINEAR"]
    excl_ops = [x for x in detected if x[0] != "LOCAL_LINEAR"]
    local_ops.sort(key=lambda x: -abs(x[5]))
    excl_ops.sort(key=lambda x: -abs(x[5]))

    dp_hdr = " -> ".join(f"DP{d}" for d in dps)
    print(f"\n=== Auto-detected LOCAL_LINEAR ops ({len(local_ops)} matched, zero hardcoded op names) ===")
    print(f"{'Op Type':30s} | {'Calls':>5s} | {dp_hdr + ' (us/step)':>28s} | {'Slope':>11s} | Shape (in -> out)")
    print("-" * 112)
    totals = [0.0] * len(dps)
    for _, op, tmpl, durs, cnts, slope, _ in local_ops:
        for i, d in enumerate(durs):
            totals[i] += d
        d_str = " -> ".join(f"{d:7.1f}" for d in durs)
        s_in = format_shape_tuple(tmpl[0])
        s_out = format_shape_tuple(tmpl[1])
        print(f"{op:30s} | {cnts[0]:5.1f} | {d_str:>28s} | {slope:+7.2f} us/c | {s_in} -> {s_out}")

    if not local_ops:
        raise RuntimeError(
            "0 LOCAL_LINEAR operators matched across DP scales; check CSV shapes, step counts, or --extra-exclude."
        )
    b_shape, _, r2_tot = ols_fit([float(d) for d in dps], totals)
    print("-" * 112)
    t_str = " -> ".join(f"{t:7.1f}" for t in totals)
    print(f"{'TOTAL LOCAL_LINEAR':30s} |       | {t_str:>28s} | {b_shape:+7.2f} us/c | R^2(N)={r2_tot:.4f}")
    if b_shape < 0:
        print(
            "[WARN] Extracted b_shape < 0! Check Profiling step counts, thermal jitter, or shape collisions.",
            flush=True,
        )

    if show_excluded and excl_ops:
        print(f"\n=== Excluded non-local-linear ops ({len(excl_ops)} matched) ===")
        for cat, op, tmpl, durs, cnts, slope, _ in excl_ops:
            d_str = " -> ".join(f"{d:7.1f}" for d in durs)
            extra = ""
            if "Combine" in op and len(dps) >= 3:
                _, _, r2_sqrt = ols_fit([math.sqrt(math.log(d)) for d in dps], durs)
                extra = f" | R^2(sqrt(ln N))={r2_sqrt:.4f}"
            print(f"[{cat:13s}] {op:28s} | {cnts[0]:5.1f} | {d_str} us | slope={slope:+7.2f}{extra}")

    return b_shape


def parse_kv_pair(spec: str) -> Tuple[int, float]:
    k, v = spec.split("=", 1)
    return int(k.strip()), float(v.strip())


def run_prediction(
    b_shape: float,
    b_local: float,
    n_prev: int,
    q_prev: float,
    n_max: int,
    q_max: float,
    targets: List[int],
    cv_prev: float = 0.0,
    cv_max: float = 0.0,
    seeds: int = 3,
) -> None:
    if not (n_prev < n_max and q_prev > 0 and q_max > 0 and b_local > 0):
        raise ValueError(f"Invalid prediction inputs: n_prev={n_prev}, n_max={n_max}, q_prev={q_prev}, q_max={q_max}, b_local={b_local}")
    t_prev = b_local * 1e6 / q_prev
    t_max = b_local * 1e6 / q_max
    f = lambda n: math.sqrt(math.log(n))
    df_fit = f(n_max) - f(n_prev)
    a = ((t_max - t_prev) - b_shape * (n_max - n_prev)) / df_fit

    print("\n=== Extreme-Value + Linear-Shape Scaling Prediction ===")
    print(f"  Model : T(N) = T_0 + a * sqrt(ln N) + b_shape * N")
    print(f"  Inputs: B_local={b_local}, R{n_prev}={q_prev:.2f} tok/s/card (T={t_prev:.1f} us), "
          f"R{n_max}={q_max:.2f} tok/s/card (T={t_max:.1f} us)")
    print(f"  Params: b_shape = {b_shape:.2f} us/card | a = {a:.1f} us/unit-sqrt(ln N)")
    has_band = (cv_prev > 0.0 or cv_max > 0.0) and seeds > 0
    print(f"\n  {'Target N':>8s} | {'dT_straggler':>13s} | {'dT_linear':>11s} | {'T_pred (us)':>12s} | {'Q_pred (tok/s/c)':>16s} | {'Cluster TPS':>12s}" + (" |  1-SE (indep)" if has_band else ""))
    print("  " + "-" * (102 if has_band else 86))
    se_prev = (cv_prev / 100.0) / math.sqrt(seeds) if has_band else 0.0
    se_max = (cv_max / 100.0) / math.sqrt(seeds) if has_band else 0.0
    for nt in targets:
        if nt <= n_max:
            raise ValueError(f"Target N={nt} must be larger than n_max={n_max}")
        lam = (f(nt) - f(n_max)) / df_fit
        d_str = a * (f(nt) - f(n_max))
        d_lin = b_shape * (nt - n_max)
        t_pred = t_max + d_str + d_lin
        if t_pred <= 0:
            raise ValueError(f"Non-physical predicted step time T_pred={t_pred:.1f} us for N={nt}")
        q_pred = b_local * 1e6 / t_pred
        tps = nt * q_pred
        band_str = ""
        if has_band:
            se_t = math.sqrt(((1.0 + lam) * t_max * se_max) ** 2 + (lam * t_prev * se_prev) ** 2)
            se_pct = (se_t / t_pred) * 100.0
            band_str = f" |    ±{se_pct:5.2f}%"
        print(f"  {nt:8d} | {d_str:+10.1f} us | {d_lin:+8.1f} us | {t_pred:12.1f} | {q_pred:16.2f} | {tps:12.1f}{band_str}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Auto-extract b_shape from Ascend Profiling CSVs and predict MoE cluster scaling."
    )
    p.add_argument(
        "--dp",
        action="append",
        default=[],
        help="Repeatable DP=PATH mapping to profiling dir or kernel_details.csv / op_summary_*.csv",
    )
    p.add_argument("--steps", type=int, default=20, help="Expected profiled decode steps at smallest DP (default: 20)")
    p.add_argument("--b-shape", type=float, default=None, help="Skip CSV scan and use a known b_shape (us/card)")
    p.add_argument("--show-excluded", action="store_true", help="Also print excluded COMM and SPARSE_EXPERT ops")
    p.add_argument("--extra-exclude", type=str, default="", help="Comma-separated extra case-insensitive op substrings to exclude from LOCAL_LINEAR")
    p.add_argument("--b-local", type=float, default=None, help="Per-card decode batch size B_local for prediction")
    p.add_argument("--q-prev", type=str, default=None, help="Smaller replay point as N=Q_steady (e.g. 4=100.46)")
    p.add_argument("--q-max", type=str, default=None, help="Largest single-node replay point as N=Q_steady (e.g. 8=98.01)")
    p.add_argument("--cv-prev", type=float, default=0.0, help="Optional multi-seed CV%% of q-prev for 1-SE uncertainty band")
    p.add_argument("--cv-max", type=float, default=0.0, help="Optional multi-seed CV%% of q-max for 1-SE uncertainty band")
    p.add_argument("--seeds", type=int, default=3, help="Number of benchmark seeds for 1-SE band (default: 3)")
    p.add_argument("--target-dp", type=str, default=None, help="Comma-separated target card counts (e.g. 16,32,64)")
    args = p.parse_args()

    extra_excl = tuple(x.strip().lower() for x in args.extra_exclude.split(",") if x.strip())
    if args.b_shape is not None:
        b_shape = args.b_shape
    elif args.dp:
        dp_specs = {}
        for item in args.dp:
            k, v = item.split("=", 1)
            dp_specs[int(k.strip())] = v.strip()
        b_shape = extract_b_shape(
            dp_specs,
            steps=args.steps,
            comm_keywords=DEFAULT_COMM_KEYWORDS + extra_excl,
            sparse_keywords=DEFAULT_SPARSE_EXPERT_KEYWORDS,
            show_excluded=args.show_excluded,
        )
    else:
        p.error("Provide either --dp mappings (at least 2 scales) or --b-shape.")

    if args.target_dp:
        if args.b_local is None or not args.q_prev or not args.q_max:
            p.error("Prediction requires --b-local, --q-prev N=Q, --q-max N=Q, and --target-dp.")
        n_prev, q_prev = parse_kv_pair(args.q_prev)
        n_max, q_max = parse_kv_pair(args.q_max)
        targets = [int(x.strip()) for x in args.target_dp.split(",") if x.strip()]
        run_prediction(
            b_shape, args.b_local, n_prev, q_prev, n_max, q_max, targets,
            cv_prev=args.cv_prev, cv_max=args.cv_max, seeds=args.seeds,
        )


if __name__ == "__main__":
    main()
