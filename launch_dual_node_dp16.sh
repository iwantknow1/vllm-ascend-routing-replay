#!/usr/bin/env bash
# Generic Ascend A5 same-rack dual-node DP=16 / TP=1 / EP=16 launch script for vLLM-Ascend.
#
# Usage:
#   # On Node 0 (Head):
#   NIC_NAME=<NIC> LOCAL_IP=<NODE0_IP> NODE0_IP=<NODE0_IP> MODEL_PATH=<MODEL_DIR> \
#     bash launch_dual_node_dp16.sh head
#
#   # On Node 1 (Headless):
#   NIC_NAME=<NIC> LOCAL_IP=<NODE1_IP> NODE0_IP=<NODE0_IP> MODEL_PATH=<MODEL_DIR> \
#     bash launch_dual_node_dp16.sh headless
#
# Optional env vars:
#   DP_TOTAL=16 DP_LOCAL=8 DP_START_RANK=8 MAX_SEQS=8 API_SERVER_COUNT=4 PORT=8300 RPC_PORT=13345
#   VLLM_ASCEND_REPLAY_ROUTING_DIR=/path/to/replay_tables   # enable zero-overhead Routing Replay
set -euo pipefail

ROLE="${1:?Usage: $0 <head|headless>}"
NIC_NAME="${NIC_NAME:?Set NIC_NAME (e.g. eth0 / enp...)}"
LOCAL_IP="${LOCAL_IP:?Set LOCAL_IP}"
NODE0_IP="${NODE0_IP:?Set NODE0_IP}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH}"

DP_TOTAL="${DP_TOTAL:-16}"
DP_LOCAL="${DP_LOCAL:-8}"
DP_START_RANK="${DP_START_RANK:-8}"
MAX_SEQS="${MAX_SEQS:-8}"
API_SERVER_COUNT="${API_SERVER_COUNT:-4}"
PORT="${PORT:-8300}"
RPC_PORT="${RPC_PORT:-13345}"

export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_IF_IP="${LOCAL_IP}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-CCU_SCHED}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1600}"

COMMON_ARGS=(
  serve "${MODEL_PATH}"
  --data-parallel-size "${DP_TOTAL}"
  --data-parallel-size-local "${DP_LOCAL}"
  --data-parallel-address "${NODE0_IP}"
  --data-parallel-rpc-port "${RPC_PORT}"
  --tensor-parallel-size 1
  --enable-expert-parallel
  --block-size 128
  --max-model-len 8192
  --max-num-batched-tokens 4096
  --max-num-seqs "${MAX_SEQS}"
  --gpu-memory-utilization 0.90
  --no-enable-prefix-caching
  --no-swa-bounded-replay
  --trust-remote-code
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
)

if [ "${ROLE}" = "head" ]; then
  # Head node MUST NOT pass --data-parallel-start-rank (otherwise falls back to local hybrid LB)
  exec vllm "${COMMON_ARGS[@]}" \
    --host 127.0.0.1 --port "${PORT}" --api-server-count "${API_SERVER_COUNT}"
elif [ "${ROLE}" = "headless" ]; then
  exec vllm "${COMMON_ARGS[@]}" \
    --headless --data-parallel-start-rank "${DP_START_RANK}"
else
  echo "Invalid role: ${ROLE} (expected 'head' or 'headless')" >&2
  exit 2
fi
