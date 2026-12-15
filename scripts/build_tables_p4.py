#!/usr/bin/env python3
"""P4 WP4 table builder (D; confirmation roles only behind the freeze gate).

Steps 1-7 copy the snapshot's harmonise/build_tables.py exactly: same people, same imaging, same labels, same
finalize and seed formula (sha256 'fig3-<cohort>-<role>'). So D <cohort>.csv / <cohort>_key.csv equal the base build,
and compare_D_repro.py --ext checks this.
Step 8 is new: it writes <cohort>_p4ext.csv (p4ext.EXT_COLS, keyed by person_code) plus an aggregate summary.
Roles (registry addendum main/provenance/addendum_registry_P4.txt):
  D   internal cohorts, no gate (development).
  C1 / C2   internal cohorts; E   E cohorts OASIS / AIBL (HABS_MK excluded). These need --confirm, and
      freeze_p4.verify() must pass first. It checks the frozen main/provenance/prespecified_P4_main.txt, its recorded
      sha256 and every file hash listed in it, and requires this builder's own code files to be among them. The gate
      runs BEFORE any data file, registry row or count is read. C1 is allowed here; the snapshot builder allowed only C2 / E.
Extension 2 (round 4): <cohort>_p4ext2.csv = choroid-plexus SUVR of the baseline tau scan (p4ext.EXT2_COLS), written by
every build. --ext2-only (D only) writes ONLY <cohort>_p4ext2.csv. It first checks in memory that the base table and
key it would write are byte-identical to the pinned files on disk, and that the extension table matches them column by
column (A4LEARN executive_score excepted: D14, pinned round-1 table). If not, it stops and writes nothing.
usage: build_tables_p4.py --cohort ADNI [--roles D] [--workers 8] [--ext2-only]
       build_tables_p4.py --cohort OASIS --roles E --confirm     (only after the freeze)
"""
import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
H = MAIN / "engine/fig3/scripts/harmonise"
sys.path.insert(0, str(H))
import common as cm  # noqa: E402
import p4ext  # noqa: E402
import p4ext_labels as pl  # noqa: E402

E_COHORTS = {"OASIS", "AIBL", "HABS_MK"}
E_ALLOWED = {"OASIS", "AIBL"}                    # HABS_MK excluded (addendum section 2)
ROLES = ("D", "C1", "C2", "E")
# files that must be among the frozen hashes for a confirmation build (relative to the project folder, the parent of main/)
FROZEN_REQUIRED = ["main/scripts/build_tables_p4.py", "main/scripts/freeze_p4.py",
                   "main/engine/fig3/scripts/harmonise/common.py", "main/engine/fig3/scripts/harmonise/p4ext.py",
                   "main/engine/fig3/scripts/harmonise/p4ext_labels.py"]


def gate(cohort: str, role: str, confirm: bool) -> None:
    """Role / cohort / freeze checks; reads no data. Raises SystemExit on refusal."""
    if role not in ROLES:
        raise SystemExit(f"unknown role {role!r} (one of {ROLES})")
    if role == "D":
        if cohort in E_COHORTS:
            raise SystemExit(f"{cohort} is an E cohort (no D people)")
        return
    if not confirm:
        raise SystemExit(f"role {role} is a confirmation role: it needs --confirm and the frozen P4 prespecification")
    if role == "E" and cohort not in E_ALLOWED:
        raise SystemExit(f"role E applies only to {sorted(E_ALLOWED)} (HABS_MK excluded)")
    if role != "E" and cohort in E_COHORTS:
        raise SystemExit(f"{cohort} is an E cohort: role {role} does not apply")
    sys.path.insert(0, str(MAIN / "scripts"))
    import freeze_p4  # noqa: E402
    req = FROZEN_REQUIRED + [f"main/engine/fig3/scripts/harmonise/labels_{cohort.lower()}.py"]
    freeze_p4.verify(required=req)              # SystemExit unless frozen and every hash matches


def pinned_check(od: Path, cohort: str, out, key, e, log) -> None:
    """--ext2-only: the base table and key must equal the pinned files byte for byte; the extension table must equal
    the pinned one column by column (declared D14 exception)."""
    def sha_bytes(b):
        return hashlib.sha256(b).hexdigest()
    for df, name in ((out, f"{cohort}.csv"), (key, f"{cohort}_key.csv")):
        disk = (od / name).read_bytes()
        mem = df.to_csv(index=False).encode()
        if sha_bytes(mem) != sha_bytes(disk):
            raise SystemExit(f"[{cohort}] {name}: rebuilt table differs from the pinned file; nothing written")
    import pandas as pd
    pe = pd.read_csv(od / f"{cohort}_p4ext.csv", low_memory=False)
    ne = pd.read_csv(__import__("io").StringIO(e.to_csv(index=False)), low_memory=False)
    allowed = {("A4LEARN", "executive_score")}
    bad = []
    if list(pe.person_code) != list(ne.person_code):
        bad.append("person_code order")
    for c in pe.columns:
        if (cohort, c) in allowed:
            continue
        if c not in ne or not (pe[c].equals(ne[c]) or (pe[c].isna().equals(ne[c].isna()) and
                                                     (pe[c].dropna() == ne[c].dropna()).all())):
            bad.append(c)
    extra = [c for c in ne.columns if c not in pe.columns]
    if bad or extra:
        raise SystemExit(f"[{cohort}] p4ext differs from the pinned file in {bad + extra}; nothing written")
    log(f"[{cohort}] pinned check: base + key byte-identical, p4ext identical column by column"
        + (" (A4LEARN executive_score excepted, D14)" if cohort == "A4LEARN" else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--roles", default="D")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confirm", action="store_true", help="confirmation build (C1 / C2 / E); needs the P4 freeze")
    ap.add_argument("--ext2-only", action="store_true", help="D only: write <cohort>_p4ext2.csv, leave pinned files untouched")
    a = ap.parse_args()
    role = a.roles
    gate(a.cohort, role, a.confirm)
    if a.ext2_only and role != "D":
        raise SystemExit("--ext2-only applies to D only (confirmation builds write all three tables)")
    t0 = time.time()
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    p4ext.install()                                              # records label-map paths; feature values unchanged
    h = cm.check_registry()
    log(f"registry sha256 {h}")
    sids = cm.people(a.cohort, (role,))
    log(f"[{a.cohort}] registry people with roles ('{role}',): {len(sids)}")
    mod = importlib.import_module(f"labels_{a.cohort.lower()}")
    assert mod.COHORT == a.cohort
    t = cm.imaging_table(a.cohort, sids, workers=a.workers, log=log, date_fn=getattr(mod, "scan_dates", None))
    lab = mod.load(set(t.index))
    t = cm.add_labels(t, lab, log=log)
    if getattr(mod, "INTEGRITY", None):
        log(f"[{a.cohort}] adapter integrity counts: {mod.INTEGRITY}")
    seed = int(hashlib.sha256(f"fig3-{a.cohort}-{role}".encode()).hexdigest()[:8], 16)
    # ---- P4 extension (computed before finalize, on the same index / anchor)
    vol = p4ext.volume_columns(t, a.cohort, set(t.index), a.workers, log=log,
                               date_fn=getattr(mod, "scan_dates", None))
    pet = p4ext.pet_slope_columns(t, a.cohort, set(t.index), a.workers, log=log,
                                  date_fn=getattr(mod, "scan_dates", None))
    ext = pl.LOADERS[a.cohort](set(t.index))
    labx = p4ext.label_columns(t, ext, log=log, cohort=a.cohort)
    ext_t = labx.join(vol).join(pet)
    ext2_t = p4ext.ext2_columns(t, a.cohort, a.workers, log=log)
    out, key = cm.finalize(t, a.cohort, seed)
    od = cm.DATA / role
    od.mkdir(parents=True, exist_ok=True)
    e = p4ext.finalize_ext(ext_t, key, a.cohort)
    e2 = p4ext.finalize_ext2(ext2_t, key)
    if a.ext2_only:
        pinned_check(od, a.cohort, out, key, e, log)               # SystemExit (nothing written) on any mismatch
    else:
        out.to_csv(od / f"{a.cohort}.csv", index=False)
        key.to_csv(od / f"{a.cohort}_key.csv", index=False)
        e.to_csv(od / f"{a.cohort}_p4ext.csv", index=False)
    e2.to_csv(od / f"{a.cohort}_p4ext2.csv", index=False)
    rd = MAIN / "results/build"
    rd.mkdir(parents=True, exist_ok=True)
    s = p4ext.summary(e)
    (rd / f"{role}_{a.cohort}_p4ext_summary.txt").write_text(
        "\n".join(log_lines) + "\n\nP4 extension notes:\n" + "\n".join(f"  - {n}" for n in pl.NOTES[a.cohort]) +
        f"\n\ninstruments: {json.dumps(pl.MEASURE[a.cohort])}\n\n" + s + f"\n\nbuilt in {time.time() - t0:.0f} s\n")
    if e2.tau_choroid_plexus_suvr.notna().any():
        s2 = e2.groupby("tau_choroid_plexus_tracer").tau_choroid_plexus_suvr.describe()[["count", "25%", "50%", "75%"]]
        log(f"[{a.cohort}] ext2 choroid-plexus SUVR by tracer (n, quartiles):\n" + s2.round(3).to_string())
    else:
        log(f"[{a.cohort}] ext2 choroid-plexus SUVR: none (no baseline tau scan)")
    nn = e.notna().sum()
    log("ext non-missing: " + ", ".join(f"{c} {int(nn[c])}" for c in e.columns if c != "person_code" and nn[c] > 0))
    log(f"built in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
