# WP4 engine change log (2026-11-20)

**No snapshot file was modified.** All 26 files listed in `SNAPSHOT.txt` still have their copy-time sha256
(re-verified after WP4). WP4 only **adds** files.

| File (new) | Purpose |
|---|---|
| `fig3/scripts/harmonise/p4ext.py` | Extension machinery: records label-map paths (wrapper around `common.scan_features`; feature values unchanged); regional label-map volumes; longitudinal hippocampus / brain-mask ratio; PET composite SUVR slopes (same tracer as baseline); nearest-to-anchor, slope and history-by-anchor rules; the `<cohort>_p4ext.csv` layout (`EXT_COLS`) |
| `fig3/scripts/harmonise/p4ext_labels.py` | Per-cohort loaders for race / ethnicity, memory and executive scores, vascular history, BMI, depression, NPI-Q, physical activity, sleep, WMH and signature thickness (`NOTES`, `MEASURE` give sources and instruments) |
| `../scripts/build_tables_p4.py` | D-only builder. Steps 1–7 are identical to the snapshot `build_tables.py` (same base table and person_code); then it writes `<cohort>_p4ext.csv`. Confirmation roles are refused |
| `../scripts/build_D.sbatch` | Slurm wrapper (`base` = snapshot builder, used for reproduction; `p4` = P4 builder) |
| `../scripts/compare_D_repro.py` | Aggregate reproduction check against the reference D tables (read-only) |
| `../scripts/write_availability_p4.py` | `main/grammar/availability_P4_main.json` and `main/results/WP4_availability.txt` |

Final sha256 of the new files are listed at the end of `main/results/WP4_availability.txt`.

Monkey-patch note: `p4ext.install()` replaces `common.scan_features` in the running process with
`p4ext.scan_features_rec`. That function returns the original feature dict plus one extra key, `_dkt_<fam>`, which
holds the label-map path. `imaging_table` copies the key into the person row, and `common.finalize` drops it, because
it keeps only `OUT_COLS`. The base table is therefore byte-identical to the snapshot build: ADNI_DOD was checked by
sha256 in a scratch smoke run, and every cohort by `compare_D_repro.py --ext`.

## Round 2 (2026-11-21): E-cohort loaders, confirmation-role gate, D13–D16

Still **no snapshot file modified** (re-verified against `SNAPSHOT.txt`).

| File | Old sha256 | New sha256 | Change |
|---|---|---|---|
| `fig3/scripts/harmonise/p4ext.py` | c7f0a65af77c1e65aa603427b89a617f864842a26a98a3f238b40bafdfa59008 | c7f0a65af77c1e65aa603427b89a617f864842a26a98a3f238b40bafdfa59008 | unchanged |
| `fig3/scripts/harmonise/p4ext_labels.py` | fe1b89e9ddbc7fce776e60052663328c86587b41d9eb36f0f47c0b40dc9a99b9 | 527dc7a5da04b703f21da1cb85eb6ec2ea107f1aba8c21ab837b8f14344a10fe | D14: A4 `executive_score` removed (Digit Symbol = processing speed). New `load_oasis` / `load_aibl` (D17: written from headers and dictionary only, never run). `COLUMN_INSTRUMENT_EQUIVALENT` (D13 at column level). D15 note on the ADNI text-mined history |
| `../scripts/build_tables_p4.py` | 92bfef83efcce4e135935bf68d0ad028ad15201a9a0dbd9a4ea4938ba3b480ab | 2ca6ee80bd2aa1ff278b45aa4efced87dbbc9bb52cc802367d2f9093e21f17e5 | Roles D / C1 / C2 / E. Confirmation roles need `--confirm` and `freeze_p4.verify()`, which checks the frozen prespecification's own sha256, every listed file hash, and that the builder's code files are among them. The gate runs before any data read. Output in `data/<role>/`. Seed formula `fig3-<cohort>-<role>` (the snapshot's) |
| `../scripts/freeze_p4.py` | (new) | bfec0fb765bd7d937cb796c3b1b15d5efdeff55a9ad3145043a1ddbc7c813983 | Freeze / verify of `main/provenance/prespecified_P4_main.txt`. The hash list is read from that file; its own sha256 goes in `prespecified_P4_main.sha256` |
| `../scripts/write_availability_p4.py` | (round 1) | 425bfdf3132ac4a435c206121c0056648953435882515f3278c0c5e71f972ca1 | E coverage by header from the new loaders; column-level D13 tags |
| `../scripts/build_D.sbatch` | (round 1) | 8399e89bf9ec6d50975f089d72f53f3eec36a756cb4404ded1c4ecf18652ba44 | 64 GB, 3 h |

Tests (2026-11-21):
- **Refusal.** All confirmation calls exit 1 with a message and read no data:
  - ADNI C1, without and with `--confirm`;
  - SCAN C2 `--confirm`;
  - OASIS E `--confirm` and AIBL E `--confirm`;
  - OASIS as D, HABS_MK E, ADNI E, OASIS C1, unknown role C3;
  - `freeze_p4.py --verify`.
  - `engine/fig3/data/` still holds only `D/`.
- **Sandbox.** Prespecification, draft and sha256 files were redirected to `main/scratch/freeze_test`; the real provenance was untouched and the folder was deleted afterwards. Results:
  - before freeze → refuse; freeze → pass;
  - a required file missing from the frozen list → refuse;
  - a listed file edited → refuse; edit reverted → pass;
  - prespecification edited after freeze → refuse; second freeze → refuse.

Round-2 D rebuild (Slurm 34088371) was **cancelled by job id** at the coordinator's request, because the D tables of
record are pinned in prespecified_WP5_gates_record.txt Amendment 1. Before the cancel it had rewritten ADNI and SCAN
(base, key and p4ext). All 16 pinned D tables were re-checked afterwards: every sha256 matches Amendment 1, and no table
changed. The D tables of record were therefore built with the round-1 code (p4ext_labels.py
fe1b89e9ddbc7fce776e60052663328c86587b41d9eb36f0f47c0b40dc9a99b9, build_tables_p4.py
92bfef83efcce4e135935bf68d0ad028ad15201a9a0dbd9a4ea4938ba3b480ab). For the 8 internal cohorts, round-2 code gives the
same D output except one column: A4LEARN_p4ext.csv executive_score (D14), which is present in the pinned table and must
be ignored by the grammar. write_availability_p4.py counts it as excluded.

## Round 3 (2026-11-21): D23d, OASIS education and APOE ε4 as extension columns

| File | Old sha256 (round 2) | New sha256 | Change |
|---|---|---|---|
| `fig3/scripts/harmonise/p4ext.py` | c7f0a65af77c1e65aa603427b89a617f864842a26a98a3f238b40bafdfa59008 | efaf2291b802058cbf26e142addbaf06d3eb5654b6907497d335a319f9904188 | `OVERLAY = (education_years, apoe4_count, apoe4_carrier)`. `label_columns` takes them from a loader's "demo" only when that loader supplies them; `finalize_ext` emits them only for those cohorts. New `merge_base_ext(base, ext)`: one-to-one merge in which an OVERLAY column fills the base column only where the base value is missing (base wins where present, no _x / _y duplicates) |
| `fig3/scripts/harmonise/p4ext_labels.py` | 527dc7a5da04b703f21da1cb85eb6ec2ea107f1aba8c21ab837b8f14344a10fe | 1eeabf745ef5ec8ad8545c0c08e7bcf4e6bc32cfcf7a6088144e0973c3e635ca | `load_oasis` returns education_years (EDUC 0–30; 99 → missing) and apoe4_count (APOE genotype digits → number of ε4 alleles; e.g. 34 → 1), plus apoe4_carrier (count ≥ 1). Written from header and dictionary only; the dictionary documents neither code, so the mapping is checked by the post-freeze integrity counts. Column tags added (D13: true) |
| `../scripts/write_availability_p4.py` | 56d156b0c6a695680a52e9cf5de57b4133ad34b7a4748a4330c867f4b53dd127 | 57175fbfbad9d82be03bbe2a34dd67517c424b011eee31d072e45a0d9e73a679 | OASIS E notes: education_reserve and apoe4 via the extension overlay |
| `../grammar/availability_P4_main.json` | – | ec4eae6729e5fbf922ced1c9b768bd6ff86679eef24b296626fe17401655e40b | regenerated |

Checks:
- Synthetic unit tests (no E data):
  - APOE parsing of '34', '3/4', 'E3/E4', 'e4e4', '24.0' and numeric forms works; malformed values → missing.
  - `merge_base_ext`: the base value wins, ext fills only the missing values; for a D-type extension table (no overlay column) the result equals the plain merge.
- D unchanged: a scratch rebuild of ADNI_DOD and HABS with the new code gave base and ext tables byte-identical to the pinned ones; the scratch folder was deleted. All 16 pinned D tables were re-verified against Amendment 1.
- Freeze-gate refusal tests were re-run: all exit 1, `data/` holds only `D/`, and there is no prespecification file.

**For the confirmation loader:** merge base and extension tables with `p4ext.merge_base_ext`, not a plain merge. Otherwise the OASIS overlay columns would duplicate as _x / _y. `p4_gates.load()` (D only) uses a plain merge, which is still correct for D because the D extension tables have no overlay column.

## Round 4 (2026-11-21): choroid-plexus SUVR of the baseline tau scan (Fig 4 defeater F4c), in <cohort>_p4ext2.csv

| File | Old sha256 (round 3) | New sha256 | Change |
|---|---|---|---|
| `fig3/scripts/harmonise/p4ext.py` | efaf2291b802058cbf26e142addbaf06d3eb5654b6907497d335a319f9904188 | 482578a2f42e90653cc0d61a09e171df4c37bab2297fb9789e22b8f2f419a485 | The wrapper also records `_suvr_<fam>` (dropped by finalize). `CHOROID = (31, 63)`, `choroid_suvr` (exactly common.scan_features' regional mean: first frame, finite voxels, same label map, NaN below 50 voxels), `ext2_columns`, `finalize_ext2`, `EXT2_COLS`, `merge_ext2`; `merge_base_ext(base, ext, ext2=None)` |
| `../scripts/build_tables_p4.py` | 2ca6ee80bd2aa1ff278b45aa4efced87dbbc9bb52cc802367d2f9093e21f17e5 | f1f3f3fef04eec64be6215c9cef84683fa513a7cfb4f854290db737e22267a22 | Every build writes `<cohort>_p4ext2.csv` (so C1 / C2 / E get it too). `--ext2-only` (D only) writes only ext2, after an in-memory check that base and key are byte-identical to the pinned files and that p4ext matches column by column (A4LEARN executive_score excepted, D14). Any mismatch: nothing is written. Fixed the log summary for cohorts without tau (MCSA); the tables are unaffected |
| `../scripts/build_D.sbatch` | 8399e89bf9ec6d50975f089d72f53f3eec36a756cb4404ded1c4ecf18652ba44 | 15cd4701868cba9c5fe189d85fc61189f08955a7ff9726a3ac480bac704c95cc | builder 'ext2' = `--ext2-only` |
| `../scripts/test_wp4_pinned.py` | (new) | 15c0433aa350864292d40e6009d080b36259d6a73cc2e70e66d1f5db2fabe8a8 | T1 16 pinned D tables (Amendment 1) unchanged; T2 ext2 layout and person_code order; T3 ext2 tracer = base tau_tracer, choroid present exactly where the tau SUVR is; T4 merge = plain merge + ext2; T5 synthetic. ALL PASS |
| `../scripts/summ_choroid_D.py` | (new) | bad3b92a8bc83309cf5aee35bc438ec505342ae4194b3eaadb31e23fe71b6db5 | aggregate summary -> results/WP4_choroid_plexus_D.txt |

Runs:
- D ext2 build: Slurm 34097008 (scavenge, 64 GB; exit 0). MCSA was re-run (34099134) after the log fix; its ext2 file is byte-identical (939b2c939be50f9f…).
- Every cohort passed the in-memory pinned check.
- All 16 pinned tables are re-verified (T1).
- Freeze-gate refusal tests re-run: 10 of 10 exit 1, plus `freeze_p4 --verify`.

New D files (not pinned; sha256):
    6f810f3a4ef980742e4f97dabdb3699b891a48ec64a966da8e69556b47ade3f4  A4LEARN_p4ext2.csv
    242216524051935c446f73860fddb00d60a47ae3dd5ab40f51383f226d01d43e  ADNI_DOD_p4ext2.csv
    e99e1b316e4c06008aa6d9274bb97d4a08befe9ea51db27d4576133c03cc03b5  ADNI_p4ext2.csv
    20610a71aa4c8b6615ebab6115440d23e59deaf045b16ab7297e7112143e285e  HABS_HD_p4ext2.csv
    16eb20ed7f54a23168ba6c5c2f34a6909f03d23bd3de3a7d0e1545523a0e515d  HABS_p4ext2.csv
    939b2c939be50f9fef3c22955a73ace3880213a0cedcc8034ff30615c71ebe3e  MCSA_p4ext2.csv
    794d62fa93d3d9037c15a52fcda4e3873a0819a06008f463ecf7c926f009b0f5  POINTER_p4ext2.csv
    0b035898f7f87165c28c71abaf419a901de6aa06891f6e0ee37513b77be3cd05  SCAN_p4ext2.csv

## Confirmation build (2026-11-21, after the freeze of prespecified_P4_main.txt, sha256 76b91d50a77c35db…)

No engine file changed; freeze_p4.verify is still True after the build.

New files:
- `scripts/build_confirm.sbatch`: 75f615b2580ea2adf285afd59ec633a5491b69f9721e46152acb7628d1e1eac8
- `scripts/integrity_confirm_p4.py`: 2bc18548f72ffa6596e0be7b8e13cd71059b5f281bb85ec2acfffae7bb75e9ab

Builds: Slurm 34130173 (C1), 34130174 (C2), 34130175 (E); all COMPLETED 0:0, and every build passed the gate.
- Table hashes: `results/confirm_tables_sha256.txt` (72 files).
- Integrity checks: `results/integrity_confirm_P4.txt` and `provenance/integrity_note_P4_20261121.txt`.
  - D23f: 20 of 20 files match.
  - D23a: no mapping fix was needed.
