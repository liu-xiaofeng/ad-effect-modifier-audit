#!/bin/bash
#SBATCH --job-name=p4_wp5
#SBATCH --account=<account>
#SBATCH --partition=scavenge,day
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cpu_%j.log
# usage: sbatch scripts/run_cpu.sbatch <script.py> [args...]   (CPU only; aggregates only in the log)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
echo "[$(date)] $(hostname) $*"
python3 -B "$@"
rc=$?
echo "[$(date)] exit $rc"
exit $rc
