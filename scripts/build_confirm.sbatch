#!/bin/bash
#SBATCH --job-name=p4_confirm
#SBATCH --account=<account>
#SBATCH --partition=scavenge,day
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/confirm_%x_%j.log
# P4 confirmation build (prespecified_P4_main.txt section 3; FROZEN 2026-11-21 11:53). Each build passes the freeze gate
# (freeze_p4.verify) inside build_tables_p4.py before any data is read. Aggregates only in the log.
# usage: sbatch -J p4_conf_<role> build_confirm.sbatch <role C1|C2|E> <cohort> [<cohort> ...]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ROLE=${1:?role}; shift
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
PY="python3 -B"
cd $M/engine/fig3
echo "[$(date)] $(hostname) role $ROLE cohorts $*; prespecification sha256 $(sha256sum $M/provenance/prespecified_P4_main.txt | cut -c1-16); builder sha256 $(sha256sum $M/scripts/build_tables_p4.py | cut -c1-16)"
rc=0
for c in "$@"; do
  echo "=== $c $ROLE"
  $PY $M/scripts/build_tables_p4.py --cohort $c --roles $ROLE --confirm --workers 6 2>&1 \
    | grep -E "^\[|^rows|^built|^ext|^ +[A-Z0-9]|Error|refus|not allowed|changed|Traceback" || rc=1
  [ -f $M/engine/fig3/data/$ROLE/${c}_p4ext2.csv ] || { echo "!!! $c $ROLE: tables not written"; rc=1; }
done
echo "[$(date)] exit $rc"
exit $rc
