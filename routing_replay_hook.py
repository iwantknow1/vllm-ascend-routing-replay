"""Zero-kernel-in-graph Routing Record & Replay hook for vLLM-Ascend MoE scaling evaluation.

Completely no-op when neither VLLM_ASCEND_RECORD_ROUTING_DIR nor
VLLM_ASCEND_REPLAY_ROUTING_DIR is set. Supports arbitrary MoE layer IDs
(including models with dense prefix layers such as layers 3..77) and both
DP+EP recording and TP+CPU-Offload single/few-card recording.

Integration (2 single-line hooks):
1. vllm_ascend/ops/fused_moe/routed_experts.py (_select_experts, right before return):
       topk_ids = maybe_apply_routing_replay_hook(self, topk_ids, num_logical_experts)
2. vllm_ascend/worker/v2/aclgraph_utils.py (run_fullgraph, right before graph replay):
       advance_routing_replay_step(num_tokens)
"""
import atexit
import os
import re
import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

_RECORD_DIR = os.environ.get("VLLM_ASCEND_RECORD_ROUTING_DIR", "").strip()
_RECORD_TOKENS = {
    int(x)
    for x in os.environ.get("VLLM_ASCEND_RECORD_TARGET_TOKENS", "16,8,32,64,128").split(",")
    if x.strip()
}
_RECORD_SKIP_STEPS = int(os.environ.get("VLLM_ASCEND_RECORD_SKIP_STEPS", "0"))
_RECORD_MAX_STEPS = int(os.environ.get("VLLM_ASCEND_RECORD_MAX_STEPS", "300"))
_RECORD_FLUSH_EVERY = int(os.environ.get("VLLM_ASCEND_RECORD_FLUSH_EVERY", "150"))

_REPLAY_DIR = os.environ.get("VLLM_ASCEND_REPLAY_ROUTING_DIR", "").strip()
_REPLAY_STRICT = os.environ.get("VLLM_ASCEND_REPLAY_STRICT", "0").strip().lower() in ("1", "true", "yes")

_LAYER_RE = re.compile(r"(?:layers|blocks|h)\.(\d+)\.")
_LAYER_ID_MAP: dict[int, int] = {}

# Recording state (supports arbitrary MoE layer IDs, e.g. 0..42 or 3..77)
_REC_SEEN: dict[tuple[int, int], int] = {}
_REC_BUF: dict[tuple[int, int], list[torch.Tensor]] = {}
_REC_META: dict[str, int] = {}
_ATEXIT_REGISTERED = False
_REC_DONE_LOGGED = False

# Persistent NPU HBM buffers for zero-kernel-in-graph replay (allocated outside ACLGraph capture)
_REPLAY_INITIALIZED = False
_REPLAY_NT: int = -1
_REPLAY_TOP_K: int = -1
_REPLAY_NUM_STEPS: int = 0
_REPLAY_EP_RANK: int = -1
_ALL_STEPS_GPU: torch.Tensor | None = None          # shape: (T, num_layers, nt, top_k)
_ACTIVE_STEP_BUF: torch.Tensor | None = None        # shape: (num_layers, nt, top_k)
_ACTIVE_LAYER_VIEWS: dict[int, torch.Tensor] = {}   # layer_id -> pre-sliced view (nt, top_k)
_STEP_PTR: int = 0
_ADVANCE_CALLS: int = 0
_LOGGED_NTS: set[int] = set()


def _get_layer_idx(module) -> int:
    mid = id(module)
    idx = _LAYER_ID_MAP.get(mid)
    if idx is not None:
        return idx
    for attr in ("prefix", "layer_name"):
        val = getattr(module, attr, None)
        if isinstance(val, str):
            m = _LAYER_RE.search(val)
            if m:
                idx = int(m.group(1))
                _LAYER_ID_MAP[mid] = idx
                return idx
    idx = max(_LAYER_ID_MAP.values(), default=-1) + 1
    _LAYER_ID_MAP[mid] = idx
    return idx


def _resolve_record_rank_info() -> tuple[int, int, int]:
    """Return (tp_rank, rec_rank, rec_size) safely for DP+EP, TP+Offload, or 1-card runs."""
    tp_rank = 0
    rec_rank = 0
    rec_size = 1
    try:
        from vllm.distributed import (
            get_dp_group,
            get_tensor_model_parallel_rank,
        )
        tp_rank = int(get_tensor_model_parallel_rank())
        dp_grp = get_dp_group()
        if dp_grp is not None:
            rec_rank = int(dp_grp.rank_in_group)
            rec_size = int(dp_grp.world_size)
            return tp_rank, rec_rank, rec_size
    except Exception:
        pass
    moe_comm_method = _EXTRA_CTX.moe_comm_method
    if moe_comm_method is not None:
        cfg = getattr(moe_comm_method, "moe_config", None)
        if cfg is not None:
            tp_rank = int(getattr(cfg, "tp_rank", 0))
            rec_rank = int(getattr(cfg, "dp_rank", getattr(cfg, "ep_rank", 0)))
            rec_size = int(getattr(cfg, "dp_size", getattr(cfg, "ep_size", 1)))
    return tp_rank, rec_rank, rec_size


def _flush_recorded() -> None:
    if not _RECORD_DIR or not _REC_BUF:
        return
    rec_rank = _REC_META.get("rec_rank", 0)
    rec_size = _REC_META.get("rec_size", 1)
    num_experts = _REC_META.get("num_experts", -1)
    os.makedirs(_RECORD_DIR, exist_ok=True)

    by_nt: dict[int, dict[int, torch.Tensor]] = {}
    for (nt, layer_idx), chunks in list(_REC_BUF.items()):
        if not chunks:
            continue
        by_nt.setdefault(nt, {})[layer_idx] = torch.stack(chunks, dim=0)

    for nt, layer_dict in by_nt.items():
        out_path = os.path.join(_RECORD_DIR, f"nt{nt}_rank{rec_rank}.pt")
        tmp_path = f"{out_path}.tmp.{os.getpid()}"
        payload = {
            "ep_rank": rec_rank,
            "ep_size": rec_size,
            "dp_rank": rec_rank,
            "dp_size": rec_size,
            "num_experts": num_experts,
            "num_tokens": nt,
            "skip_steps": _RECORD_SKIP_STEPS,
            "layers": layer_dict,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)


def _record_topk(module, topk_ids: torch.Tensor, num_logical_experts: int) -> None:
    global _ATEXIT_REGISTERED, _REC_DONE_LOGGED
    if _EXTRA_CTX.in_profile_run:
        return

    if "tp_rank" not in _REC_META:
        tp_rank, rec_rank, rec_size = _resolve_record_rank_info()
        _REC_META["tp_rank"] = tp_rank
        _REC_META["rec_rank"] = rec_rank
        _REC_META["rec_size"] = rec_size
        _REC_META["num_experts"] = int(num_logical_experts)

    # Under TP > 1 (e.g., TP=4/8 + CPU Offload), all TP ranks see identical topk_ids;
    # record only on tp_rank == 0 to avoid duplicate writers racing on the same file.
    if _REC_META["tp_rank"] != 0:
        return

    nt = int(topk_ids.shape[0])
    if nt not in _RECORD_TOKENS:
        return
    layer_idx = _get_layer_idx(module)
    key = (nt, layer_idx)

    seen = _REC_SEEN.get(key, 0)
    _REC_SEEN[key] = seen + 1
    if seen < _RECORD_SKIP_STEPS:
        return

    buf = _REC_BUF.get(key)
    if buf is None:
        buf = []
        _REC_BUF[key] = buf
    if len(buf) >= _RECORD_MAX_STEPS:
        return

    if not _ATEXIT_REGISTERED:
        atexit.register(_flush_recorded)
        _ATEXIT_REGISTERED = True

    buf.append(topk_ids.detach().to("cpu", dtype=torch.int16, non_blocking=False))
    nt_layers = [k[1] for k in _REC_BUF if k[0] == nt]
    min_l, max_l = min(nt_layers), max(nt_layers)
    if layer_idx == min_l and len(buf) % _RECORD_FLUSH_EVERY == 0:
        _flush_recorded()
    elif len(buf) == _RECORD_MAX_STEPS and layer_idx == max_l:
        if all(len(_REC_BUF.get((nt, l), [])) >= _RECORD_MAX_STEPS for l in nt_layers):
            _flush_recorded()
            rec_rank = _REC_META.get("rec_rank", 0)
            rec_size = _REC_META.get("rec_size", 1)
            done_marker = os.path.join(_RECORD_DIR, f"nt{nt}_rank{rec_rank}.done")
            try:
                with open(done_marker, "w", encoding="utf-8") as mf:
                    mf.write(f"rank={rec_rank} steps={_RECORD_MAX_STEPS} layers={len(nt_layers)}\n")
            except OSError:
                pass
            if not _REC_DONE_LOGGED:
                _REC_DONE_LOGGED = True
                print(
                    f"[ROUTING_REPLAY] rank={rec_rank}/{rec_size} record DONE nt={nt} "
                    f"skip={_RECORD_SKIP_STEPS} recorded={_RECORD_MAX_STEPS} layers={len(nt_layers)} ({min_l}..{max_l})",
                    flush=True,
                )
                done_ranks = [
                    r for r in range(rec_size)
                    if os.path.exists(os.path.join(_RECORD_DIR, f"nt{nt}_rank{r}.done"))
                ]
                if len(done_ranks) == rec_size:
                    print(
                        f"[ROUTING_REPLAY] ALL ranks ({rec_size}/{rec_size}) record DONE nt={nt} — safe to stop server.",
                        flush=True,
                    )


def _init_replay_buffers(
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Allocate persistent NPU replay buffers outside ACLGraph capture (during profile/dummy run)."""
    global _REPLAY_INITIALIZED, _REPLAY_NT, _REPLAY_TOP_K, _REPLAY_NUM_STEPS
    global _REPLAY_EP_RANK, _ALL_STEPS_GPU, _ACTIVE_STEP_BUF
    global _ACTIVE_LAYER_VIEWS, _STEP_PTR

    if _REPLAY_INITIALIZED:
        return

    path = os.path.join(_REPLAY_DIR, f"ep{ep_size}_e{num_experts}_rank{ep_rank}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"VLLM_ASCEND_REPLAY_ROUTING_DIR missing replay file: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    layers_dict = {int(k): v for k, v in data["layers"].items()}
    layer_ids = sorted(layers_dict.keys())

    stacked = torch.stack([layers_dict[l] for l in layer_ids], dim=1).to(
        device=device, dtype=dtype
    ).contiguous()
    _ALL_STEPS_GPU = stacked
    _ACTIVE_STEP_BUF = stacked[0].clone().contiguous()
    _ACTIVE_LAYER_VIEWS = {lid: _ACTIVE_STEP_BUF[i] for i, lid in enumerate(layer_ids)}
    _REPLAY_NUM_STEPS = int(stacked.shape[0])
    _REPLAY_NT = int(stacked.shape[2])
    _REPLAY_TOP_K = int(stacked.shape[3])
    _REPLAY_EP_RANK = ep_rank
    _STEP_PTR = 0
    _REPLAY_INITIALIZED = True

    if ep_rank == 0:
        print(
            f"[ROUTING_REPLAY] Persistent HBM buffers allocated (0-kernel-in-graph): "
            f"path={path} shape={tuple(stacked.shape)} dtype={dtype} layers={layer_ids[0]}..{layer_ids[-1]}",
            flush=True,
        )


def advance_routing_replay_step(num_tokens: int) -> None:
    """Called once per ACLGraph replay right before run_fullgraph (single D2D copy)."""
    global _STEP_PTR, _ADVANCE_CALLS
    if not _REPLAY_INITIALIZED or _ALL_STEPS_GPU is None or _ACTIVE_STEP_BUF is None:
        return
    if int(num_tokens) != _REPLAY_NT:
        return
    _STEP_PTR = (_STEP_PTR + 1) % _REPLAY_NUM_STEPS
    _ACTIVE_STEP_BUF.copy_(_ALL_STEPS_GPU[_STEP_PTR], non_blocking=True)
    _ADVANCE_CALLS += 1
    if _REPLAY_EP_RANK == 0 and _ADVANCE_CALLS in (1, 100, 1000):
        print(
            f"[ROUTING_REPLAY] advance_step call={_ADVANCE_CALLS} step_ptr={_STEP_PTR}/{_REPLAY_NUM_STEPS} nt={num_tokens}",
            flush=True,
        )


def _replay_topk(module, topk_ids: torch.Tensor, num_logical_experts: int) -> torch.Tensor:
    moe_comm_method = _EXTRA_CTX.moe_comm_method
    if moe_comm_method is None:
        return topk_ids
    ep_size = int(moe_comm_method.moe_config.ep_size)
    ep_rank = int(moe_comm_method.moe_config.ep_rank)

    if not _REPLAY_INITIALIZED:
        _init_replay_buffers(
            ep_size=ep_size,
            ep_rank=ep_rank,
            num_experts=int(num_logical_experts),
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )

    if _EXTRA_CTX.in_profile_run:
        return topk_ids

    nt = int(topk_ids.shape[0])
    top_k = int(topk_ids.shape[1])
    layer_idx = _get_layer_idx(module)
    view = _ACTIVE_LAYER_VIEWS.get(layer_idx)

    if ep_rank == 0 and nt not in _LOGGED_NTS:
        _LOGGED_NTS.add(nt)
        hit = nt == _REPLAY_NT and top_k == _REPLAY_TOP_K and view is not None
        print(
            f"[ROUTING_REPLAY] rank=0 layer={layer_idx} seen nt={nt} top_k={top_k} dtype={topk_ids.dtype} hit={hit}",
            flush=True,
        )
        if not hit and (view is None or nt <= max(16, 2 * _REPLAY_NT)):
            print(
                f"[ROUTING_REPLAY][WARN] Replay MISS at layer={layer_idx}: seen (nt={nt}, top_k={top_k}, "
                f"layer_present={view is not None}) vs table (nt={_REPLAY_NT}, top_k={_REPLAY_TOP_K}). "
                f"Check ACLGraph batch padding or layer numbering!",
                flush=True,
            )

    if nt == _REPLAY_NT and top_k == _REPLAY_TOP_K and view is not None:
        return view
    if _REPLAY_STRICT and nt == _REPLAY_NT:
        raise RuntimeError(
            f"[ROUTING_REPLAY] Strict mode mismatch at layer={layer_idx}: "
            f"seen (nt={nt}, top_k={top_k}, layer_present={view is not None}) "
            f"vs table (nt={_REPLAY_NT}, top_k={_REPLAY_TOP_K})."
        )
    return topk_ids


def maybe_apply_routing_replay_hook(
    module,
    topk_ids: torch.Tensor,
    num_logical_experts: int,
) -> torch.Tensor:
    if _REPLAY_DIR:
        return _replay_topk(module, topk_ids, num_logical_experts)
    if _RECORD_DIR:
        _record_topk(module, topk_ids, num_logical_experts)
    return topk_ids
