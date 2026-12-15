#!/bin/bash
#SBATCH --job-name=p4nf_gem
#SBATCH --account=<account>
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.log
# Plan NF (provenance/posthoc_NF_frontier_models_20261211.txt): Gemini 4 (gemini-4-carbon, Vertex AI) as an annotator of
# the 2,567 corpus abstracts. CPU only; the key is read by the client from the environment or from the key file
# named by ADAGENT_KEY_FILE (project id: GOOGLE_CLOUD_PROJECT) and is never passed here or logged.
# Steps in one job, as for Qwen4 (plan NM): (1) smoke = the first 40 corpus abstracts, (2) the format gate of plan NM
# (scripts/posthoc/nm_smoke_gate.py, unchanged: at least 38 valid and no final reply cut at the output limit), (3) if it
# passes, the full run continues in the same run folder, (4) when all 2,567 files exist, the consistency repair pass
# (scripts/nf_repair.py, definitions imported from scripts/repair_consistency.py) -> <run>_r2.
# On a failed gate the job stops; the plan's one change (thinking level HIGH -> MEDIUM, new run name) is submitted by hand.
# Restartable: the client skips abstracts that already have a result file; the repair pass skips repaired abstracts.
# usage: sbatch nf_gemini_cpu.sbatch <run name> [level HIGH|MEDIUM] [workers]
set -u
RUN=${1:?run name}; LEVEL=${2:-HIGH}; WORKERS=${3:-16}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
E=/path/to/envs
NSMOKE=40; NCORPUS=2567
case $LEVEL in HIGH|MEDIUM) ;; *) echo "level must be HIGH or MEDIUM"; exit 1 ;; esac
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname); run $RUN; level $LEVEL; workers $WORKERS"
cd $M
PY=$E/annot/bin/python
CLIENT="scripts/annotate_api_nf.py --backend gemini --input corpus_S1P --run $RUN --level $LEVEL --guideline $M/lit/GUIDELINE_P4_v1.1.md --workers $WORKERS"
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
if [ "$NDONE" -lt "$NSMOKE" ]; then
  $PY -B $CLIENT --limit $((NSMOKE - NDONE)) || exit 1
fi
$E/ana/bin/python -I -B scripts/posthoc/nm_smoke_gate.py $RUN $NSMOKE || { echo "[$(date)] SMOKE GATE FAILED: stop (plan NF)"; exit 2; }
$PY -B $CLIENT
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
echo "[$(date)] result files $NDONE of $NCORPUS"
[ "$NDONE" -eq "$NCORPUS" ] || { echo "run incomplete; resubmit to continue"; exit 3; }
if [ -f $M/runs/${RUN}_r2/_repair_summary.json ]; then
  echo "repair pass already done ($M/runs/${RUN}_r2)"
else
  $PY -B scripts/nf_repair.py --run $RUN --backend gemini --workers 8 || exit 4
fi
echo "[$(date)] done"
