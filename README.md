# vLLM-Ascend MoE 动态路由回放与「以小验大」工具集（Routing Replay）

配套方法指南：[vLLM-Ascend MoE 模型「以小验大」推理性能评估与方法指南](./vllm_ascend_moe_small_to_large_scaling_guide.md)

本仓库包含方法指南、动态路由录轨/回放钩子、回放表构建脚本、通用 `b_shape` 自动标定与外推脚本及同柜参考启动脚本，默认不设置环境变量时 100% 无副作用：
- `vllm_ascend_moe_small_to_large_scaling_guide.md`：Ascend A5 实测验证（`DeepSeek-V4.0-Flash` 8→16 卡与 `GLM-5.3` 744B 8→32 卡）与同柜「以小验大」完整方法指南；
- `routing_replay_hook.py`：图内 0 额外算子的动态路由录轨与回放钩子（支持零拷贝跳过开头步数与任意带稠密前导层的 MoE 模型）；
- `build_replay_tables.py`：从满血录轨结果构造结构保真的小卡回放表与空载标定表；
- `extract_b_shape.py`：零硬编码算子名的通用 `b_shape` 自动提取与 `T(N) = T_0 + a * sqrt(ln N) + b_shape * N` 外推预测工具；
- `launch_dual_node_dp16.sh`：Ascend A5 同柜双机 `DP=16, TP=1, EP=16` 通用启动脚本。

## 1. 接入方式（仅 2 处单行钩子）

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

## 2. 使用流程

### 第一步：少卡离线录制满血中段真实路由轨迹
以目标总并发 `B_target = N_target * B_local`（例如目标 16 卡 × 8 = 128 并发，在 8 卡上即为每卡 `16` token）用 `--enforce-eager` 启动满血模型（显存紧张时配合 8-bit / 高质量 4-bit 量化或 CPU Offload）：

```bash
export VLLM_ASCEND_RECORD_ROUTING_DIR=/path/to/raw_traces
export VLLM_ASCEND_RECORD_TARGET_TOKENS=16
export VLLM_ASCEND_RECORD_SKIP_STEPS=1200   # 1k->4k 推荐 1200；4k->16k 长序列推荐 4500
export VLLM_ASCEND_RECORD_MAX_STEPS=300     # 采够连续 300 步即停
export VLLM_ASCEND_RECORD_FLUSH_EVERY=150
# 启动 vllm serve <FULL_MODEL> --enforce-eager --max-num-seqs 32 ...
# 发送 1 组总并发 B_target 的请求，采完即停服务落盘 nt16_rank0..7.pt
```

### 第二步：构建结构保真小卡回放表
```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 build_replay_tables.py \
  --trace-dir /path/to/raw_traces \
  --out-dir /path/to/replay_tables \
  --force-check-dir /path/to/force_check \
  --rec-ranks 8 --nt-rec 16 --full-experts 256 \
  --b-local 8 --e-local 16 --top-k 6 \
  --skip-steps 0 --max-steps 300 --ep-sizes 8,4,2
```

### 第三步：单机路由回放压测与 20 步 Profiling
正常以 `FULL_DECODE_ONLY` 图模式启动小卡裁剪模型（如 4 / 8 卡，建议 `--api-server-count 1` 保证每卡严格满额对齐，从日志读取稳态吞吐 `Q_steady`），仅需多传 1 个环境变量：

```bash
export VLLM_ASCEND_REPLAY_ROUTING_DIR=/path/to/replay_tables
# 启动 vllm serve <CROPPED_MODEL> --api-server-count 1 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' ...
```

启动后在服务端日志中看到如下两类信息即表示动态路由回放已正常生效：
```text
[ROUTING_REPLAY] Persistent HBM buffers allocated (0-kernel-in-graph): ...
[ROUTING_REPLAY] advance_step call=1000 step_ptr=... nt=8
```

### 第四步：免硬编码自动提取 `b_shape` 并外推大集群稳态吞吐
在单机 `DP2 / DP4 / DP8` 上各采 20 步稳态 Profiling（导出 `kernel_details.csv`）后，一行命令即可自动识别新模型的本地线性形状算子并预测同柜 16 / 32 / 64 卡吞吐：

```bash
python3 extract_b_shape.py \
  --dp 2=/path/to/prof/DP2 \
  --dp 4=/path/to/prof/DP4 \
  --dp 8=/path/to/prof/DP8 \
  --steps 20 --show-excluded \
  --b-local 4 --q-prev 4=100.46 --q-max 8=98.01 \
  --target-dp 16,32,64
```

## 3. 双机 `DP=16` 参考启动示例

```bash
# Node 0 (Head)
NIC_NAME=<NIC> LOCAL_IP=<NODE0_IP> NODE0_IP=<NODE0_IP> MODEL_PATH=<MODEL_DIR> \
  bash launch_dual_node_dp16.sh head

# Node 1 (Headless)
NIC_NAME=<NIC> LOCAL_IP=<NODE1_IP> NODE0_IP=<NODE0_IP> MODEL_PATH=<MODEL_DIR> \
  bash launch_dual_node_dp16.sh headless
```
