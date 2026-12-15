#!/usr/bin/env python3
"""Fig 3 multi-cohort dictionary (metadata only): the 48 columns of dictionary c1d1559108a5 with their frozen names and
meanings, plus 'cohort' and 'tau_tracer'; descriptions updated where the multi-cohort build differs (tracer levels,
MNI-space volumes). Writes grammar/fig3_columns.json."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

F3 = cm.ROOT
OLD = json.load(open(F3.parent / "reference_adni_build/data/null_tables/perm_01/metadata.json"))["datasets"][0]["columns"]["raw"]
desc = {c["name"]: c["description"] for c in OLD}
desc["person_code"] = "Pseudonymous participant code (one row per participant; prefix = cohort)"
desc["cohort"] = "Study cohort of the participant (one harmonised table per cohort; tests run within cohort x tracer chunks)"
desc["amyloid_tracer"] = ("Amyloid PET tracer of the baseline amyloid scan: AV45 = florbetapir, FBB = florbetaben, PIB = "
                          "Pittsburgh compound B, FMM = flutemetamol, NAV4694 = flutafuranol")
desc["amyloid_cortical_composite_suvr"] = ("Baseline amyloid PET cortical composite SUVR (frontal, cingulate, lateral parietal, "
                                           "lateral temporal; whole-cerebellum reference, HABS PIB cerebellar grey); tracer-specific scale")
desc["tau_tracer"] = "Tau PET tracer of the baseline tau scan: AV1451 = flortaucipir, MK6240, PI2620"
desc["tau_temporal_metaroi_suvr"] = ("Baseline tau PET temporal meta-ROI SUVR (entorhinal, amygdala, parahippocampal, fusiform, "
                                     "inferior and middle temporal; inferior cerebellar grey reference); tracer-specific scale")
desc["hippocampus_volume_mm3"] = ("Bilateral hippocampal volume (mm^3) of the FastSurfer label map of the T1 matched to the anchor "
                                  "PET, measured in MNI152 space (approximately head-size normalised by the registration)")
desc["apoe4_carrier"] = "APOE e4 carrier (1 = at least one e4 allele, 0 = none); from apoe4_count, or from released carrier status where no genotype count exists (MCSA)"
desc["brain_mask_volume_mm3"] = "FastSurfer brain-mask volume (mm^3) in the same MNI-space label map (head-size proxy)"
for c in cm.OUT_COLS:
    assert c in desc, c
json.dump({"_doc": __doc__.strip(), "columns": [{"name": c, "description": desc[c]} for c in cm.OUT_COLS],
           "categorical": {"sex": ["Female", "Male"], "diagnosis": ["CN", "MCI", "Dementia"],
                           "amyloid_tracer": ["AV45", "FBB", "PIB", "FMM", "NAV4694"],
                           "tau_tracer": ["AV1451", "MK6240", "PI2620"]},
           "volume_note": cm.VOLUME_NOTE}, open(F3 / "grammar/fig3_columns.json", "w"), indent=1)
print(len(cm.OUT_COLS), "columns written")
