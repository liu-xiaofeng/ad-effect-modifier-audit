#!/bin/bash
#SBATCH --job-name=p4ann
#SBATCH --account=<account>
#SBATCH --partition=gpu_h200,gpu_rtx6000
#SBATCH --gpus=1
#SBATCH --constraint=gpu:h200|gpu:rtx_pro_6000_blackwell
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log
# P4 WP2 annotation (main/): one open-weight model served locally, one abstract per request.
# Serving profiles copied exactly from an earlier serving script (xg_worker.sbatch, read-only source):
#   q38    = Qwen3.8-27B BF16, thinking on with reasoning_effort medium, MTP speculative decoding (Qwen v1 run, failed gate)
#   gemma4 = gemma-4-31B-it, reasoning / tool parser gemma4, enable_thinking true (F1, addendum_WP2_annotator.txt)
# FlashInfer sampler off (no nvcc on nodes). GPU restricted to H200 / RTX PRO 6000 (gpu_devel also has 32 GB RTX 5000
# Ada nodes, too small). Restartable (the client skips abstracts with a result file).
# Change log: 2026-11-21 (F1) added the model key and the guideline argument; the q38 profile is unchanged.
# usage: sbatch -J p4ann_<run> annot_worker.sbatch <key q38|gemma4> <input pilot300|corpus_S1P> <run_name>
#               <guideline file in lit/> [limit] [workers] [only a-list]
set -u
KEY=${1:?model key}; INPUT=${2:?input}; RUN=${3:?run name}; GUIDE=${4:?guideline file}
LIMIT=${5:-0}; WORKERS=${6:-32}; ONLY=${7:-}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
E=/path/to/envs; W=/path/to/llm_weights
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
TPL=''; RP=''; TP=''; MM='{"image":0}'; SPEC=''; DT=auto
case $KEY in
  q38)     MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b; RP=qwen3; TP=qwen3_coder; DT=bfloat16
           TPL='{"enable_thinking": true, "reasoning_effort": "medium"}'; SPEC='{"method":"mtp","num_speculative_tokens":3}'; MM='{"image":0,"video":0}' ;;
  gemma4)  MODEL=$W/gemma-4-31B-it;   NAME=local-gemma4;  RP=gemma4;       TP=gemma4;       TPL='{"enable_thinking": true}' ;;
  *) echo "unknown key $KEY"; exit 1 ;;
esac
[ -f $M/lit/$GUIDE ] || { echo "no guideline $M/lit/$GUIDE"; exit 1; }
mkdir -p $M/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} $KEY on $(hostname), port $PORT, input $INPUT, run $RUN, guideline $GUIDE, limit $LIMIT, workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
VLOG=$M/logs/vllm_${RUN}_${SLURM_JOB_ID:-x}.log
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype $DT --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 --max-num-seqs 64 --enable-prefix-caching \
  ${RP:+--reasoning-parser $RP} ${TP:+--enable-auto-tool-choice --tool-call-parser $TP} ${MM:+--limit-mm-per-prompt "$MM"} \
  ${TPL:+--default-chat-template-kwargs "$TPL"} ${SPEC:+--speculative-config "$SPEC"} > $VLOG 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died; see $VLOG"; tail -5 $VLOG; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready"; exit 1; }
echo "[$(date)] vLLM ready"
cd $M
$E/annot/bin/python -B scripts/annotate_local.py --input $INPUT --run $RUN --port $PORT --model $NAME \
  --guideline $M/lit/$GUIDE --workers $WORKERS --limit $LIMIT ${ONLY:+--only $ONLY}
echo "[$(date)] done"
