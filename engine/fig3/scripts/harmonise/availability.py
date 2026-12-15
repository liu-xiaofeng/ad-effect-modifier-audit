#!/usr/bin/env python3
"""Fig 3 phase A availability on D (counts only; no test is fitted, no value of any person is shown).
1. Availability matrix: for every cohort x PET-family tracer group, non-missing counts of every dictionary column.
2. Claim eligibility projection: every reading of every gold-T claim (lit/t_claim_readings.jsonl) in every chunk of the
   D tables, with exec_core.sample() (complete-case n and the eligibility rule); source cohorts of the claim's paper
   (lit/t_claims_sources.csv) are excluded. D is used here only as a projection of what C2 / E will allow; the real
   eligibility is recomputed by the frozen pipeline on C2 / E in phase D.
Writes results/availability_D_matrix.csv, results/eligibility_D_readings.csv, results/eligibility_D_summary.txt."""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exec_core as ec  # noqa: E402

F3 = ec.F3


def main():
    frames = [pd.read_csv(f, low_memory=False) for f in sorted((F3 / "data/D").glob("*.csv"))
              if not f.name.endswith("_key.csv")]
    D = pd.concat(frames, ignore_index=True)
    cols = [c for c in D.columns if c not in ("person_code", "cohort")]
    # 1. availability matrix by cohort x amyloid tracer and cohort x tau tracer
    rows = []
    for (coh, fam, tr), g in pd.concat([
            D.assign(fam="amyloid", tr=D.amyloid_tracer), D.assign(fam="tau", tr=D.tau_tracer),
            D.assign(fam="fdg", tr=D.fdg_metaroi_suvr.notna().map({True: "FDG", False: None})),
            D.assign(fam="any", tr="all")]).dropna(subset=["tr"]).groupby(["cohort", "fam", "tr"]):
        rows.append({"cohort": coh, "family": fam, "tracer": tr, "people": len(g), **g[cols].notna().sum().to_dict()})
    A = pd.DataFrame(rows)
    A.to_csv(F3 / "results/availability_D_matrix.csv", index=False)

    # 2. claim readings x chunks
    src = pd.read_csv(F3 / "lit/t_claims_sources.csv", dtype=str).fillna("")
    srcmap = dict(zip(src.claim_id, src.source_cohorts.str.split(";")))
    claims = [json.loads(l) for l in open(F3 / "lit/t_claim_readings.jsonl")]
    out = []
    for c in claims:
        seen = set()
        for r in c["readings"]:
            if "spec_key" not in r or r["spec_key"] in seen:
                continue
            seen.add(r["spec_key"])
            spec = ec.tc.compile_record(r["record"], "A1", list(D.columns))
            lab = ec.chunk(spec, D)
            for ch, g in D.groupby(lab):
                coh = ch.split("|")[0]
                s = ec.sample(spec, g)
                out.append({"claim_id": c["claim_id"], "set": c["set"], "reading": r["k"], "chunk": ch, "cohort": coh,
                            "source": coh in srcmap.get(c["claim_id"], []), **s})
    E = pd.DataFrame(out)
    E.to_csv(F3 / "results/eligibility_D_readings.csv", index=False)
    ok = E[E.eligible & ~E.source]
    per_read = ok.groupby(["claim_id", "reading"]).chunk.nunique()
    reads = E.groupby("claim_id").reading.nunique()
    testable_reads = per_read.groupby("claim_id").size().reindex(reads.index, fill_value=0)
    any_ok = (testable_reads > 0)
    all_ok = (testable_reads == reads)
    lines = [f"D tables: {len(D)} people, cohorts {D.cohort.value_counts().to_dict()}",
             f"claims {len(reads)}; readings {int(reads.sum())}",
             f"claims with >= 1 reading testable in >= 1 eligible non-source chunk: {int(any_ok.sum())}",
             f"claims with every reading testable: {int(all_ok.sum())}",
             f"narrowing rule (< 60 claims with >= 1 eligible non-source chunk): {'TRIGGERED' if any_ok.sum() < 60 else 'not triggered'}",
             "eligible non-source chunks per testable reading (median, IQR): "
             f"{per_read.median():.0f} ({per_read.quantile(.25):.0f}-{per_read.quantile(.75):.0f})",
             f"why not eligible (reading x chunk, non-source): {Counter(E[~E.eligible & ~E.source].why).most_common(8)}",
             "claims testable by set: " + str(any_ok.groupby(E.drop_duplicates('claim_id').set_index('claim_id').set).agg(['sum', 'size']).to_dict()),
             "eligible non-source (reading x chunk) by cohort: " + str(ok.cohort.value_counts().to_dict())]
    (F3 / "results/eligibility_D_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
