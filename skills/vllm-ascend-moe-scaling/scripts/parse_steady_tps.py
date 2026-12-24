#!/usr/bin/env python3
"""Parse vLLM-Ascend server logs and client benchmark logs for steady-state Q_steady,
end-to-end Q_E2E, multi-seed CV%, and scaling quality gates.

Extracts ONLY pure full-batch decode windows:
  Avg prompt throughput == 0.0, Running == b_local, Waiting == 0
(trims the first/last 5% of matched ticks to exclude prefill/drain transitions).
"""

import argparse
import json
import math
import re
import statistics
from typing import List, Optional, Tuple

ENGINE_RE = re.compile(
    r"(?:Engine\s+(\d+):\s*)?"
    r"Avg prompt throughput:\s*([0-9.]+)\s*tokens/s,\s*"
    r"Avg generation throughput:\s*([0-9.]+)\s*tokens/s,\s*"
    r"Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs"
)
CLIENT_END_RE = re.compile(r"\bEND\s+(\{.*\})")


def parse_server_log(path: str, b_local: int, trim_frac: float = 0.05) -> Tuple[List[float], dict]:
    vals: List[float] = []
    running_counts = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = ENGINE_RE.search(line)
            if not m:
                continue
            _, prompt_tps, gen_tps, running, waiting = (
                m.group(1),
                float(m.group(2)),
                float(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
            )
            running_counts[running] = running_counts.get(running, 0) + 1
            if prompt_tps == 0.0 and running == b_local and waiting == 0 and gen_tps > 0.0:
                vals.append(gen_tps)

    if len(vals) >= 20:
        trim = max(1, int(len(vals) * trim_frac))
        core = vals[trim:-trim]
    else:
        core = vals

    info = {
        "n_raw": len(vals),
        "n_core": len(core),
        "running_hist": dict(sorted(running_counts.items())),
    }
    if core:
        mid = len(core) // 2
        info.update(
            {
                "mean": statistics.mean(core),
                "median": statistics.median(core),
                "std": statistics.pstdev(core) if len(core) > 1 else 0.0,
                "early_mean": statistics.mean(core[:mid]) if mid > 0 else core[0],
                "late_mean": statistics.mean(core[mid:]) if mid > 0 else core[-1],
            }
        )
    return core, info


def parse_client_log(path: str, min_nt: int = 256, num_cards: int = 1) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # Support standard `vllm bench serve --save-result` JSON files as well as END {...} logs
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if "output_throughput" in obj:
                out_toks = int(obj.get("total_output_tokens", 0))
                comp = max(1, int(obj.get("completed", 1)))
                nt_est = out_toks // comp if out_toks else min_nt
                if nt_est >= min_nt:
                    records.append({
                        "Q": float(obj["output_throughput"]) / max(1, num_cards),
                        "nt": nt_est,
                        "tail": None,
                        "failed": int(obj.get("failed", 0)),
                        "preemptions_delta": None,
                        "prefix_cache_hits_delta": None,
                    })
                return records
        except json.JSONDecodeError:
            pass
    for line in text.splitlines():
        m = CLIENT_END_RE.search(line)
        if not m:
            continue
        try:
            rec = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if int(rec.get("nt", 0)) >= min_nt:
            records.append(rec)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract steady decode throughput Q_steady and quality gates.")
    ap.add_argument("--server-log", action="append", default=[], help="vLLM server log path (repeatable)")
    ap.add_argument("--client-log", action="append", default=[], help="Optional client log (END {...}) or vllm bench serve JSON (repeatable)")
    ap.add_argument("--b-local", type=int, required=True, help="Expected per-card decode concurrency B_local")
    ap.add_argument("--num-cards", type=int, default=1, help="Card count N (used to convert total output_throughput from vllm bench JSON to per-card Q)")
    ap.add_argument("--min-nt", type=int, default=256, help="Minimum output tokens to exclude warmup runs (default: 256)")
    ap.add_argument("--max-cv", type=float, default=1.5, help="Maximum allowed multi-seed CV%% gate (default: 1.5)")
    args = ap.parse_args()

    if not args.server_log and not args.client_log:
        ap.error("Provide at least one --server-log or --client-log.")

    all_steady: List[float] = []
    per_log_steady: List[float] = []
    gates_ok = True
    for sp in args.server_log:
        core, info = parse_server_log(sp, args.b_local)
        all_steady.extend(core)
        if core:
            per_log_steady.append(info["mean"])
            t_step = args.b_local * 1e6 / info["mean"]
            print(
                f"[SERVER] {sp} | Q_steady={info['mean']:.2f} tok/s/card (median={info['median']:.2f}, "
                f"std={info['std']:.2f}, n={info['n_core']}, T_step={t_step:.1f} us, "
                f"early={info['early_mean']:.2f} -> late={info['late_mean']:.2f})"
            )
        else:
            print(
                f"[SERVER] {sp} | [GATE FAIL] 0 steady ticks matched (b_local={args.b_local}, running_hist={info['running_hist']})"
            )
            gates_ok = False

    if len(per_log_steady) > 1:
        mean_all = statistics.mean(per_log_steady)
        steady_cv = statistics.stdev(per_log_steady) / mean_all * 100.0
        print(
            f"[COMBINED STEADY] logs={len(per_log_steady)} | Q_steady={mean_all:.2f} tok/s/card "
            f"(CV={steady_cv:.2f}%, T_step={args.b_local * 1e6 / mean_all:.1f} us)"
        )
        if steady_cv > args.max_cv:
            print(f"  [GATE FAIL] Multi-log Q_steady CV ({steady_cv:.2f}%) > {args.max_cv:.2f}%!")
            gates_ok = False

    if args.client_log:
        recs = []
        for cp in args.client_log:
            recs.extend(parse_client_log(cp, min_nt=args.min_nt, num_cards=args.num_cards))
        if not recs:
            print(f"[CLIENT] {args.client_log} | [GATE FAIL] no formal runs parsed with nt>={args.min_nt}")
            gates_ok = False
        else:
            qs = [float(r["Q"]) for r in recs]
            tails = [float(r["tail"]) for r in recs if r.get("tail") is not None]
            fails = sum(int(r.get("failed", 0)) for r in recs)
            preempt_vals = [float(r["preemptions_delta"]) for r in recs if r.get("preemptions_delta") is not None]
            cache_vals = [float(r["prefix_cache_hits_delta"]) for r in recs if r.get("prefix_cache_hits_delta") is not None]
            mean_q = statistics.mean(qs)
            cv = (statistics.stdev(qs) / mean_q * 100.0) if len(qs) > 1 else 0.0
            tail_str = f"{max(tails) * 100.0:.3f}%" if tails else "UNKNOWN"
            preempt_str = f"{sum(preempt_vals):.0f}" if preempt_vals else "UNKNOWN"
            cache_str = f"{sum(cache_vals):.0f}" if cache_vals else "UNKNOWN"
            print(
                f"[CLIENT] seeds={len(recs)} | Q_E2E={mean_q:.2f} tok/s/card "
                f"({[round(x, 2) for x in qs]}, CV={cv:.2f}%) | max_tail={tail_str} | "
                f"failed={fails} | preempt={preempt_str} | cache_hits={cache_str}"
            )
            if fails > 0:
                print("  [GATE FAIL] Non-zero failed requests detected!")
                gates_ok = False
            if preempt_vals and sum(preempt_vals) > 0:
                print("  [GATE FAIL] Non-zero KV preemptions detected! Lower --gpu-memory-utilization / check KV headroom.")
                gates_ok = False
            if cache_vals and sum(cache_vals) > 0:
                print("  [GATE FAIL] Prefix cache hits detected! Pass --no-enable-prefix-caching.")
                gates_ok = False
            if tails and max(tails) * 100.0 > 5.0:
                print(
                    "  [GATE FAIL] Severe tail spread (>5%)! Likely SO_REUSEPORT multi-API-server DP imbalance. "
                    "Re-run with --api-server-count 1."
                )
                gates_ok = False
            if cv > args.max_cv:
                print(f"  [GATE FAIL] Multi-seed E2E CV ({cv:.2f}%) > {args.max_cv:.2f}%; check background NPU contention or thermal throttling.")
                gates_ok = False

    if gates_ok:
        print("[GATES] PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
