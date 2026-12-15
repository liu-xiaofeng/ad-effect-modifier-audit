#!/bin/bash
#SBATCH --job-name=p4relay
#SBATCH --account=<account>
#SBATCH --partition=scavenge,day
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
# P4 WP2 F2 (addendum_WP2_annotator.txt section 6): Claude annotation through a commercial API gateway (relay), CPU only.
# The client reads the relay URL and token from the environment or the key file named by ADAGENT_KEY_FILE; nothing
# secret is passed here or logged.
# Restartable (abstracts with a result file are skipped); --requeue so a scavenge preemption resumes the run.
# usage: sbatch -J p4relay_<run> relay_cpu.sbatch <input pilot300|corpus_S1P> <run_name> [workers] [only a-list]
set -u
INPUT=${1:?input}; RUN=${2:?run name}; WORKERS=${3:-8}; ONLY=${4:-}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), input $INPUT, run $RUN, workers $WORKERS"
cd $M
python3 -B scripts/annotate_claude_relay.py --input $INPUT --run $RUN \
  --guideline $M/lit/GUIDELINE_P4_v1.1.md --workers $WORKERS ${ONLY:+--only $ONLY}
rc=$?
echo "[$(date)] exit $rc"
exit $rc
