#!/bin/bash
#SBATCH --job-name=p4ann_q4
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log
# Plan NM (provenance/posthoc_NM_newer_model_20261209.txt): Qwen4 as a fourth annotator of the 2,567 corpus abstracts.
# Serving profile = the q38 profile of scripts/annot_worker.sbatch, adapted to Qwen4 only where the model requires it:
#   BF16 weights as released, thinking on with reasoning_effort "high" (Qwen4 has no "medium"), reasoning and tool
#   parsers of the model (qwen4), MTP speculative decoding with 3 tokens (switched off, and logged, only if the build
#   cannot start with it), --trust-remote-code (the tokenizer is distributed as code), text only, development build of
#   vLLM in envs/vllm_q4 (the 0.33.0 release has no Qwen4 support).
# The client (scripts/annotate_local.py) and the repair pass (scripts/repair_consistency.py) are the unchanged files.
# Steps in one job (one vLLM start): (1) smoke = the first 40 corpus abstracts, (2) the format gate of the plan
# (scripts/posthoc/nm_smoke_gate.py; at least 38 valid and no final reply cut off at max_tokens), (3) if it passes, the
# full run continues in the same run folder, (4) when all 2,567 files exist, the consistency repair pass -> <run>_r2.
# The GPU count sets the tensor parallelism: one H200 (141 GB) or two RTX PRO 6000 (96 GB each); 106 GB of BF16 weights.
# Restartable: the client skips abstracts that already have a result file; the repair pass refuses to redo a finished _r2.
# usage: sbatch -p gpu_h200 --gpus=1 annot_worker_q4.sbatch <run name> [effort high|low]
#        sbatch -p gpu_rtx6000 --gpus=2 annot_worker_q4.sbatch <run name> [effort high|low]
set -u
RUN=${1:?run name}; EFFORT=${2:-high}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
E=/path/to/envs; W=/path/to/llm_weights
MODEL=$W/Qwen4-35B-A3B; NAME=local-qwen4-35b-a3b
GUIDE=GUIDELINE_P4_v1.1.md; INPUT=corpus_S1P; NSMOKE=40; NCORPUS=2567
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
NGPU=$(nvidia-smi -L | wc -l)
TPL="{\"reasoning_effort\": \"$EFFORT\"}"
SPEC='{"method":"mtp","num_speculative_tokens":3}'
case $EFFORT in high|low) ;; *) echo "effort must be high or low"; exit 1 ;; esac
mkdir -p $M/logs
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname); run $RUN; effort $EFFORT; GPUs $NGPU (tensor parallel $NGPU); port $PORT"
echo "model revision $(cat $MODEL/REVISION.txt 2>/dev/null); $($E/vllm_q4/bin/python -I -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__)' 2>/dev/null)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache_p4q4 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

start_vllm() {  # $1 = speculative config ('' = none)
  VLOG=$M/logs/vllm_${RUN}_${SLURM_JOB_ID:-x}${1:+_mtp}.log
  $E/vllm_q4/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT --trust-remote-code \
    --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size $NGPU --max-num-seqs 64 \
    --enable-prefix-caching --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
    --limit-mm-per-prompt '{"image":0,"video":0}' --default-chat-template-kwargs "$TPL" ${1:+--speculative-config "$1"} \
    > $VLOG 2>&1 &
  VPID=$!
  for i in $(seq 1 360); do
    curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && return 0
    kill -0 $VPID 2>/dev/null || { echo "vLLM exited during start; see $VLOG"; tail -5 $VLOG; return 1; }
    sleep 10
  done
  echo "vLLM not ready after 60 min"; kill $VPID 2>/dev/null; wait $VPID 2>/dev/null; return 1
}
trap 'kill ${VPID:-0} 2>/dev/null; wait ${VPID:-0} 2>/dev/null' EXIT
if start_vllm "$SPEC"; then
  echo "[$(date)] vLLM ready with MTP speculative decoding"
else
  echo "[$(date)] MTP start failed; starting without speculative decoding (plan NM: noted, decoding target unchanged)"
  start_vllm "" || exit 1
  echo "[$(date)] vLLM ready without speculative decoding"
fi
cd $M
PY=$E/annot/bin/python
CLIENT="scripts/annotate_local.py --input $INPUT --run $RUN --port $PORT --model $NAME --guideline $M/lit/$GUIDE --workers 32"
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
if [ "$NDONE" -lt "$NSMOKE" ]; then
  $PY -B $CLIENT --limit $((NSMOKE - NDONE)) || exit 1
fi
$E/ana/bin/python -I -B scripts/posthoc/nm_smoke_gate.py $RUN $NSMOKE || { echo "[$(date)] SMOKE GATE FAILED: stop (plan NM)"; exit 2; }
$PY -B $CLIENT
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
echo "[$(date)] result files $NDONE of $NCORPUS"
[ "$NDONE" -eq "$NCORPUS" ] || { echo "run incomplete; resubmit to continue"; exit 3; }
if [ -d $M/runs/${RUN}_r2 ] && [ -f $M/runs/${RUN}_r2/_repair_summary.json ]; then
  echo "repair pass already done ($M/runs/${RUN}_r2)"
else
  $PY -B scripts/repair_consistency.py --run $RUN --backend local --port $PORT --model $NAME --workers 8 || exit 4
fi
echo "[$(date)] done"
