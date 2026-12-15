#!/bin/bash
#SBATCH --job-name=p4nf_gpt
#SBATCH --account=<account>
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.log
# Plan NF, amendment NF-A2: GPT 6 (gpt-6.2-sol) as an annotator of the 2,567 corpus abstracts through the author's
# Codex client (ChatGPT sign-in; scripts/annotate_codex_nf.py), one fresh Codex session per abstract. CPU only.
# Steps, as for Gemini 4 (scripts/nf_gemini_cpu.sbatch): (1) smoke = the first 40 corpus abstracts, (2) the format gate
# of plan NM (scripts/posthoc/nm_smoke_gate.py, unchanged), (3) if it passes, the full run in the same folder,
# (4) when all 2,567 files exist, the consistency repair pass: nf_repair.py --export -> the repair turns sent by
# resuming each abstract's own session (annotate_codex_nf.py --repair-requests) -> nf_repair.py --import -> <run>_r2.
# On a failed gate the job stops; the plan's one change (effort high -> medium, new run name) is started by hand.
# Restartable at every step (a ChatGPT usage limit stops the client with exit 3; run the same command again later).
# usage: sbatch scripts/nf_codex_run.sh <run name> [effort high|medium] [workers]     (or: bash scripts/nf_codex_run.sh ...)
set -u
RUN=${1:?run name}; LEVEL=${2:-high}; WORKERS=${3:-8}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
E=/path/to/envs
NSMOKE=40; NCORPUS=2567
case $LEVEL in high|medium) ;; *) echo "effort must be high or medium"; exit 1 ;; esac
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
echo "[$(date)] job ${SLURM_JOB_ID:-interactive} on $(hostname); run $RUN; effort $LEVEL; workers $WORKERS"
cd $M
PY=$E/annot/bin/python
CLIENT="scripts/annotate_codex_nf.py --input corpus_S1P --run $RUN --level $LEVEL --guideline $M/lit/GUIDELINE_P4_v1.1.md --workers $WORKERS"
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
if [ "$NDONE" -lt "$NSMOKE" ]; then
  $PY -B $CLIENT --limit $((NSMOKE - NDONE)) || exit $?
fi
$E/ana/bin/python -I -B scripts/posthoc/nm_smoke_gate.py $RUN $NSMOKE || { echo "[$(date)] SMOKE GATE FAILED: stop (plan NF)"; exit 2; }
$PY -B $CLIENT || exit $?
NDONE=$(ls $M/runs/$RUN/a*.json 2>/dev/null | wc -l)
echo "[$(date)] result files $NDONE of $NCORPUS"
[ "$NDONE" -eq "$NCORPUS" ] || { echo "run incomplete; run again to continue"; exit 3; }
if [ -f $M/runs/${RUN}_r2/_repair_summary.json ]; then
  echo "repair pass already done ($M/runs/${RUN}_r2)"
else
  REQ=$M/runs/$RUN/_repair_requests.jsonl; REP=$M/runs/$RUN/_repair_replies.jsonl
  [ -f $REQ ] || $PY -B scripts/nf_repair.py --run $RUN --export $REQ || exit 4
  touch $REP
  $PY -B scripts/annotate_codex_nf.py --run $RUN --repair-requests $REQ --repair-out $REP --workers $WORKERS || exit $?
  NREQ=$(wc -l < $REQ); NREP=$(wc -l < $REP 2>/dev/null || echo 0)
  [ "$NREQ" -eq "$NREP" ] || { echo "repair replies $NREP of $NREQ; run again to continue"; exit 3; }
  $PY -B scripts/nf_repair.py --run $RUN --import $REP || exit 4
fi
echo "[$(date)] done"
