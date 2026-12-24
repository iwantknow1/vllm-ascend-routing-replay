# vLLM-Ascend MoE 动态路由回放与「以小验大」工具集（Routing Replay）

配套方法指南：[vLLM-Ascend MoE 模型「以小验大」推理性能评估与方法指南](./vllm_ascend_moe_small_to_large_scaling_guide.md)

本仓库提供完整的 MoE「以小验大」方法指南、独立工具脚本，以及**开箱即用的 Agent Skill（[`skills/vllm-ascend-moe-scaling/`](./skills/vllm-ascend-moe-scaling/SKILL.md)）**，支持任意新 MoE 模型在单机少卡（`4→16`、`4→32`、`8→16`、`8→32`、`8→64` 等）上使用原生权重、8-bit/4-bit 量化权重或 CPU Offload 录轨，自动标定 `b_shape` 并盲推大集群稳态吞吐（默认不设置环境变量时 100% 无副作用）：

- `skills/vllm-ascend-moe-scaling/`：完整自包含的 Agent Skill 包（含 `SKILL.md`、6 个通用自动化脚本与参考方法论文档）；
- `vllm_ascend_moe_small_to_large_scaling_guide.md`：Ascend A5 实测验证（`DeepSeek-V4.0-Flash` `8→16` 与 `GLM-5.3` 744B `8→32`）与同柜「以小验大」完整方法指南；
- `routing_replay_hook.py`：图内 0 额外算子的动态路由录轨与回放钩子（支持零拷贝跳过开头步数、带稠密前导层模型以及 `TP > 1` + CPU Offload 录轨）；
- `build_replay_tables.py`：从满血录轨结果构造结构保真的小卡回放表与空载标定表（支持 `rec_ranks = 1/2/4/8` 及自动坍塌体检）；
- `extract_b_shape.py`：零硬编码算子名的通用 `b_shape` 自动提取与 `T(N) = T_0 + a * sqrt(ln N) + b_shape * N` 外推预测工具；
- `launch_dual_node_dp16.sh`：Ascend A5 同柜双机 `DP=16, TP=1, EP=16` 通用启动脚本。

## 1. 作为 Agent Skill 一键复用（推荐）

`skills/vllm-ascend-moe-scaling/` 遵循标准 `SKILL.md` 规范，可直接拷贝到团队成员的 Agent 配置目录复用：

```bash
git clone https://github.com/iwantknow1/vllm-ascend-routing-replay.git

# Antigravity（全局安装，所有工作区生效）
mkdir -p ~/.gemini/config/skills
cp -r vllm-ascend-routing-replay/skills/vllm-ascend-moe-scaling ~/.gemini/config/skills/

# 或安装到单个项目仓库内供团队共享（Antigravity / Codex / Claude Code 通用目录约定）
mkdir -p <YOUR_REPO>/.agents/skills
cp -r vllm-ascend-routing-replay/skills/vllm-ascend-moe-scaling <YOUR_REPO>/.agents/skills/
```

安装后直接对 Agent 说明需求即可触发全流程，例如：
> 「用当前 4 卡（或 8 卡）机器，按 `4k->16k`、每卡并发 4，使用 4-bit 量化（或 CPU Offload）录轨，以小验大评估模型 X 在同柜 32 卡 BF16 下的稳态吞吐。」

## 2. 钩子接入方式（仅 2 处单行钩子）

1. 将 `routing_replay_hook.py` 复制到 `vllm_ascend/ops/fused_moe/routing_replay_hook.py`。
2. 在 `vllm_ascend/ops/fused_moe/routed_experts.py` 的 `AscendRoutedExperts._select_experts` 返回前追加：
   ```python
   from vllm_ascend.ops.fused_moe.routing_replay_hook import maybe_apply_routing_replay_hook

   # 在 _select_experts() 的 return topk_weights, topk_ids 前一行加入：
   topk_ids = maybe_apply_routing_replay_hook(self, topk_ids, num_logical_experts)
   ```
3. 在 `vllm_ascend/worker/v2/aclgraph_utils.py` 的 `run_fullgraph` 调用图重放前追加：
   ```python
   from vllm_ascend.ops.fused_moe.routing_replay_hook import advance_routing_replay_step

   # 在 if use_updatable_graph(attn_backend): 前一行加入：
   advance_routing_replay_step(num_tokens)
   ```

## 3. 手动命令行使用流程

### 第一步：少卡离线录制满血中段真实路由轨迹
以目标总并发 `B_target = N_target * B_local` 用 `--enforce-eager` 启动满血模型（显存紧张时配合 8-bit / 高质量 4-bit 量化或 `--cpu-offload-gb`；支持 `DP = N_avail` 或 `DP = 1, TP = N_avail`）：

```bash
# 如使用 8-bit / 4-bit 权重录轨，先校验 router 保持高精度（BF16/FP16/FP32）
python3 skills/vllm-ascend-moe-scaling/scripts/check_quant_router.py \
  --quant-dir <QUANT_FULL_MODEL> --target-dir <TARGET_FULL_MODEL>

export VLLM_ASCEND_RECORD_ROUTING_DIR=/path/to/raw_traces
export VLLM_ASCEND_RECORD_TARGET_TOKENS=16  # 等于 B_target / DP_rec
export VLLM_ASCEND_RECORD_SKIP_STEPS=1200   # 1k->4k 推荐 1200；4k->16k 长序列推荐 4500
export VLLM_ASCEND_RECORD_MAX_STEPS=300     # 采够连续 300 步即停
export VLLM_ASCEND_RECORD_FLUSH_EVERY=150
```

### 第二步：嵌套裁剪小卡权重并构建结构保真回放表
```bash
# 嵌套裁剪小卡权重（硬链接去重，8->32 用 64,32,16；4->32 用 32,24,16）
python3 skills/vllm-ascend-moe-scaling/scripts/crop_moe_weights.py \
  --src <TARGET_FULL_MODEL> --out-root /path/to/weights --sizes 64,32,16 --seed 2026

# 生成小卡回放表（8 卡机用 --ep-sizes 8,4；4 卡机用 --ep-sizes 4,2）
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 build_replay_tables.py \
  --trace-dir /path/to/raw_traces \
  --out-dir /path/to/replay_tables \
  --rec-ranks 8 --nt-rec 16 --full-experts 256 \
  --b-local 4 --e-local 8 --top-k 8 \
  --skip-steps 0 --max-steps 300 --ep-sizes 8,4
```

### 第三步：单机路由回放压测与 20 步 Profiling
以 `FULL_DECODE_ONLY` 图模式和 `--api-server-count 1` 跑完 `R_prev / R_max`（8 卡机测 `R4 / R8`，4 卡机测 `R2 / R4`），并用 `parse_steady_tps.py` 提取稳态 `Q_steady`：

```bash
export VLLM_ASCEND_REPLAY_ROUTING_DIR=/path/to/replay_tables
python3 skills/vllm-ascend-moe-scaling/scripts/parse_steady_tps.py \
  --server-log /path/to/server.log --client-log /path/to/client.log --b-local 4
```

### 第四步：免硬编码自动提取 `b_shape` 并外推目标集群稳态吞吐
```bash
# 8 卡机（DP2 / DP4 / DP8；4 卡机改传 DP2 / DP3 / DP4 与 --q-prev 2=... --q-max 4=...）
python3 extract_b_shape.py \
  --dp 2=/path/to/prof/DP2 \
  --dp 4=/path/to/prof/DP4 \
  --dp 8=/path/to/prof/DP8 \
  --steps 20 --show-excluded \
  --b-local 4 --q-prev 4=100.46 --q-max 8=98.01 \
  --target-dp 16,32,64
```

## 4. 双机 `DP=16` 参考启动示例

```bash
# Node 0 (Head)
NIC_NAME=<NIC> LOCAL_IP=<NODE0_IP> NODE0_IP=<NODE0_IP> MODEL_PATH=<MODEL_DIR> \
  bash launch_dual_node_dp16.sh head

# Node 1 (Headless)
NIC_NAME=<NIC> LOCAL_IP=<NODE1_IP> NODE0_IP=<NODE0_IP> MODEL_PATH=<MODEL_DIR> \
  bash launch_dual_node_dp16.sh headless
```
