#!/usr/bin/env python3
"""Hash of the compiled records of every gate template (A-N) and its M-null variant, on the 04 D table columns.
Used to show that a p4_core parser change leaves the gate templates' compilation identical (D24d).
usage: template_compile_hash.py [out.json]   (column names only; no data values are read)"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "engine"))
sys.path.insert(0, str(MAIN / "scripts"))
import p4_core as pc  # noqa: E402
import compile_corpus as cc  # noqa: E402
os.environ.setdefault("P4_D_SOURCE", "04")
import p4_gates as G  # noqa: E402

cols = cc.table_columns(MAIN / "engine/fig3/data/D")
out = {}
for tk, ann in G.TEMPLATES.items():
    for var, a in (("claim", ann), ("mnull", dict(ann, form="M-null", stronger_in=None))):
        rec = pc.compile_claim(a, cols)
        out[f"{tk}|{var}"] = hashlib.sha256(json.dumps(rec, sort_keys=True, default=list).encode()).hexdigest()
tot = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
print("templates", len(out), "combined", tot)
if len(sys.argv) > 1:
    json.dump(dict(per_template=out, combined=tot), open(sys.argv[1], "w"), indent=1)
