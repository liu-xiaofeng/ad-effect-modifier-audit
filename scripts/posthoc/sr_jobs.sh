#!/bin/bash
# Plan SR jobs (provenance/posthoc_SR_submission_review_20261205.txt). usage: sr_jobs.sh c1_ens | c1_q38 | c1p_ens | c1p_q38 | low_ens | low_q38
# c1_* write confirm/<label>/ (confirmation mode); the files are then moved to confirm/<label>/SEALED/ (the layout of the
# original runs) before the power stage c1p_* runs.
set -e
cd "$(dirname "$0")/../.."   # repository root (main/)
PY="python3 -B"
W=${SLURM_CPUS_PER_TASK:-32}
case "$1" in
  c1_ens)  $PY scripts/run_confirm.py --roles C1 --claims ensemble_v1 --label confirm_ensemble_v1_C1 --stages exec,ebh --workers $W
           $PY scripts/run_power_A1.py --roles C1 --claims ensemble_v1 --name confirm_ensemble_v1_C1 --workers $W ;;
  c1_q38)  $PY scripts/run_confirm.py --roles C1 --claims full_q38_v1.1_r2 --label confirm_q38_r2_C1 --stages exec,ebh --workers $W
           $PY scripts/run_power_A1.py --roles C1 --claims full_q38_v1.1_r2 --name confirm_q38_r2_C1 --workers $W ;;
  c1p_ens) $PY scripts/run_power_A1.py --roles C1 --claims ensemble_v1 --name confirm_ensemble_v1_C1 --workers $W ;;
  c1p_q38) $PY scripts/run_power_A1.py --roles C1 --claims full_q38_v1.1_r2 --name confirm_q38_r2_C1 --workers $W ;;
  low_ens) $PY scripts/posthoc/sr_lowgrid.py --roles C1,C2,E --claims ensemble_v1 --name confirm_ensemble_v1 --tag ens --workers $W ;;
  low_q38) $PY scripts/posthoc/sr_lowgrid.py --roles C1,C2,E --claims full_q38_v1.1_r2 --name confirm_q38_r2 --tag q38 --workers $W ;;
esac
