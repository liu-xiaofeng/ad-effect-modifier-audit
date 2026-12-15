#!/usr/bin/env python3
"""Fig 3 phase A driver: build one harmonised cohort table for the given roles.

usage: build_tables.py --cohort ADNI [--roles D] [--workers 16] [--labels-only-check]
Phase A runs --roles D only. C2 / E tables are built by the frozen pipeline in phase D (prereg).
Outputs (individual level, local disk only):
  data/<roles>/<cohort>.csv          one row per person, harmonised columns (common.OUT_COLS)
  data/<roles>/<cohort>_key.csv      person_code <-> registry person (kept apart from the analysis table)
Aggregates (no individual values):
  results/build/<roles>_<cohort>_summary.txt
"""
import argparse
import hashlib
import importlib
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

E_COHORTS = {"OASIS", "AIBL", "HABS_MK"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--roles", default="D")
    ap.add_argument("--workers", type=int, default=int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--phase-d", action="store_true", help="confirmatory build (C2 / E); needs the frozen prereg")
    a = ap.parse_args()
    roles = tuple(a.roles.split(","))
    if roles != ("D",):
        if not a.phase_d or roles not in (("C2",), ("E",)):
            raise SystemExit("C2 / E tables are built only with --phase-d and roles C2 or E")
        sys.path.insert(0, str(cm.ROOT / "scripts"))
        import freeze_fig3  # noqa: E402
        freeze_fig3.verify(require_gold_final=True)        # stops unless the prereg is frozen and every hash matches
        if (roles == ("E",)) != (a.cohort in E_COHORTS):
            raise SystemExit(f"{a.cohort}: role {roles[0]} does not apply")
    elif a.cohort in E_COHORTS:
        raise SystemExit(f"{a.cohort} is an E cohort (no D people)")
    t0 = time.time()
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    h = cm.check_registry()
    log(f"registry sha256 {h}")
    sids = cm.people(a.cohort, roles)
    log(f"[{a.cohort}] registry people with roles {roles}: {len(sids)}")
    mod = importlib.import_module(f"labels_{a.cohort.lower()}")
    assert mod.COHORT == a.cohort
    t = cm.imaging_table(a.cohort, sids, workers=a.workers, log=log, date_fn=getattr(mod, "scan_dates", None))
    lab = mod.load(set(t.index))
    if getattr(mod, "INTEGRITY", None):
        log(f"[{a.cohort}] adapter integrity counts: {mod.INTEGRITY}")
    v = lab["visits"]
    log(f"[{a.cohort}] label visits: {len(v)} rows, {v.subject_id.nunique()} people; diagnosis codes "
        f"{v.diagnosis.value_counts(dropna=False).to_dict() if 'diagnosis' in v else {}}")
    t = cm.add_labels(t, lab, log=log)
    seed = int(hashlib.sha256(f"fig3-{a.cohort}-{a.roles}".encode()).hexdigest()[:8], 16)
    out, key = cm.finalize(t, a.cohort, seed)
    od = cm.DATA / "_".join(roles)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / f"{a.cohort}.csv", index=False)
    key.to_csv(od / f"{a.cohort}_key.csv", index=False)
    rd = cm.ROOT / "results/build"
    rd.mkdir(parents=True, exist_ok=True)
    s = cm.summary(out)
    with open(rd / f"{'_'.join(roles)}_{a.cohort}_summary.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n\nlabel adapter notes:\n" + "\n".join(f"  - {n}" for n in mod.NOTES) +
                f"\n\nvolume note: {cm.VOLUME_NOTE}\n\n" + s + f"\n\nbuilt in {time.time() - t0:.0f} s\n")
    print(s)
    print(f"built in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
