#!/bin/bash
#SBATCH --job-name=p4rep_relay
#SBATCH --account=<account>
#SBATCH --partition=scavenge,day
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
# P4 WP2 consistency repair pass (addendum_WP2_annotator.txt section 8) for the RELAY run: CPU only; the client reads the
# relay URL and token from the environment or the key file named by ADAGENT_KEY_FILE (nothing secret here or in logs).
# Restartable.
# usage: sbatch repair_relay_cpu.sbatch [source run name, default full_claude_relay_v1.1]
set -u
RUN=${1:-full_claude_relay_v1.1}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), repair of run $RUN"
cd $M
python3 -B scripts/repair_consistency.py --run $RUN --backend relay --workers 8
rc=$?
echo "[$(date)] exit $rc"
exit $rc
