#!/bin/bash
#SBATCH --job-name=p4_buildD
#SBATCH --account=<account>
#SBATCH --partition=scavenge,day
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/buildD_%j.log
# P4 WP4: build the D tables of every internal cohort with the P4 engine snapshot (main/engine/fig3). D ONLY.
# usage: sbatch build_D.sbatch [builder]   builder = base (snapshot build_tables.py, reproduction) | p4 (main/scripts/build_tables_p4.py) | ext2 (p4 builder --ext2-only)
# Aggregates only in the log.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=${1:-base}
M="${SLURM_SUBMIT_DIR:-$PWD}"   # repository root (main/): submit from there
F3=$M/engine/fig3
cd $F3
PY="python3 -B"
X=""
if [ "$B" = base ]; then S=scripts/harmonise/build_tables.py; else S=$M/scripts/build_tables_p4.py; fi
[ "$B" = ext2 ] && X="--ext2-only"      # round 4: writes only <cohort>_p4ext2.csv after the in-memory pinned check
echo "[$(date)] $(hostname) builder $B; engine code sha: $(cat scripts/harmonise/*.py | sha256sum | cut -c1-16)"
rc=0
for c in ADNI SCAN HABS_HD MCSA POINTER A4LEARN HABS ADNI_DOD; do
  echo "=== $c"; $PY $S --cohort $c --workers ${W:-6} $X 2>&1 | grep -E "^\[|^rows|^built|^ext|^ +[A-Z0-9]|tau_choroid|Error|differs" || rc=1
done
echo "[$(date)] exit $rc"
exit $rc
