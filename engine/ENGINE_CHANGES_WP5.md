# Engine changes by WP5 (2026-11-20)

No snapshot file was changed. WP5 added `engine/p4_core.py`, a new module that imports the snapshot read-only:
- `exec_core`, which patches `typed_core.indicator` exactly as in the snapshot;
- `evalues`.

On import, p4_core asserts that every engine module it loads lives under `main/engine/`.
`sha256sum` of the 26 snapshot files still matches `SNAPSHOT.txt` (checked when the gate run was submitted).

## Update, 2026-11-21 (D1 / D5 / D6)

Still no snapshot file has changed: the 26 hashes match `SNAPSHOT.txt`. `p4_core.py` was revised:
- HC3 is now the default (`CONFIG["cov"]`), and `fast_ols()` was added;
- new functions `std_spec()` (standardised companions), `pool()`, `ebh_flags()`, `verdicts()` and `margin()`;
- the R2pm (either-direction) and EQ readings for M-null claims now include the log-scale reading;
- the adjustment set for the D3 sensitivity analysis is `_adjust_set()`, with `ADJUST_SENS`.

The new sha256 is recorded in `provenance/prespecified_WP5_gates_record.txt`.

## Update, 2026-11-21 (D18, record Amendment 3)

`p4_core.pool()` now pools with sample-size weights. The per-chunk HC3 variances are propagated as
Σ w² v / (Σ w)². `weights="iv"` keeps the previous inverse-variance pooling; D7's own-ME reference size uses it.
No e-value or e-BH code changed. This is verified against a fixture frozen before the change
(`scripts/fixtures/evalues_before_D18.json`). The snapshot is unchanged.
