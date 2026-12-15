#!/bin/bash
#SBATCH --job-name=p4rep_q4
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log
# Plan NM (provenance/posthoc_NM_newer_model_20261209.txt): the consistency repair pass ALONE for the Qwen4 run, for use
# if scripts/annot_worker_q4.sbatch finished the annotation but not the repair. Serving profile identical to
# scripts/annot_worker_q4.sbatch (copied; only the commands after the server start differ). The repair script is the
# unchanged scripts/repair_consistency.py; it refuses to redo a finished _r2 folder.
# usage: sbatch -p gpu_h200 --gpus=1 repair_worker_q4.sbatch <source run name> [effort high|low]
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
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
[ "$NDONE" -eq "$NCORPUS" ] || { echo "source run incomplete ($NDONE of $NCORPUS)"; exit 3; }
$E/annot/bin/python -B scripts/repair_consistency.py --run $RUN --backend local --port $PORT --model $NAME --workers 8 || exit 4
echo "[$(date)] done"
