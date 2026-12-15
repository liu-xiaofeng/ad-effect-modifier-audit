#!/usr/bin/env python3
"""Formatting only (no new analysis): re-runs the prespecified analysis of analyze_main_A1.py (imported unchanged; same
seed, inputs and variants as the sealed reports) and prints r* with six decimals, so that Supplementary Tables 5 and 7
round each r* once (the sealed analysis.txt prints three decimals, and rounding those again to two can differ by 0.01).
The F4 part is skipped (it does not enter r*). Each value, rounded to three decimals, must equal the sealed report
(checked here). Aggregates only. Output: results/posthoc/T5_fullprec/<label>.txt
usage: t5_fullprec.py [label ...]"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts"))
import analyze_main_A1 as AM  # noqa: E402

OUT = MAIN / "results/posthoc/T5_fullprec"
JOBS = {
    "confirm_ensemble_v1": ("ensemble_v1", {"modelbased": "confirm_ensemble_v1_modelbased",
                                            "adjusted": "confirm_ensemble_v1_adjusted", "proxy": "confirm_ensemble_v1_proxy"}),
    "confirm_q38_r2": ("full_q38_v1.1_r2", {"modelbased": "confirm_q38_r2_modelbased", "adjusted": "confirm_q38_r2_adjusted",
                                           "proxy": "confirm_q38_r2_proxy", "annotation_r1": "confirm_q38_r1"}),
    "confirm_gemma_r2": ("full_gemma4_v1.1_r2", {"modelbased": "confirm_gemma_r2_modelbased",
                                                 "adjusted": "confirm_gemma_r2_adjusted", "proxy": "confirm_gemma_r2_proxy",
                                                 "annotation_r1": "confirm_gemma_r1"}),
    "confirm_relay_r2": ("full_claude_relay_v1.1_r2", {"modelbased": "confirm_relay_r2_modelbased",
                                                       "adjusted": "confirm_relay_r2_adjusted", "proxy": "confirm_relay_r2_proxy",
                                                       "annotation_r1": "confirm_relay_r1"}),
    # plan NM (2026-12-09): Qwen4, the arguments of its sealed analysis (no uncorrected list was run for it)
    "confirm_q4_r2": ("full_q4_v1.1_r2", {"modelbased": "confirm_q4_r2_modelbased", "adjusted": "confirm_q4_r2_adjusted",
                                         "proxy": "confirm_q4_r2_proxy", "annotator_relay": "confirm_relay_r2",
                                         "annotator_q38": "confirm_q38_r2"}),
    # plan NF (2026-12-11): Gemini 4 and GPT 6, the arguments of their sealed analyses (logs/nf_cpu_submit.sh)
    "confirm_gem4_r2": ("full_gem4_v1.1_r2", {"modelbased": "confirm_gem4_r2_modelbased",
                                             "adjusted": "confirm_gem4_r2_adjusted", "proxy": "confirm_gem4_r2_proxy",
                                             "annotator_relay": "confirm_relay_r2", "annotator_q38": "confirm_q38_r2"}),
    "confirm_gpt6_r2": ("full_gpt6_codex_v1.1_r2", {"modelbased": "confirm_gpt6_r2_modelbased",
                                                   "adjusted": "confirm_gpt6_r2_adjusted", "proxy": "confirm_gpt6_r2_proxy",
                                                   "annotator_relay": "confirm_relay_r2", "annotator_q38": "confirm_q38_r2"}),
}
ORIG_FMT = AM.fmt_r


def fmt6(bs):
    pt = bs["point"]
    r = f"{pt['rstar']:.6f}" if pt["rstar"] is not None else pt["bound"]
    lo, hi = bs["ci95"]
    f = lambda v: ("<0.25" if v == -np.inf else ">1.5" if v == np.inf else f"{v:.6f}")  # noqa: E731
    return f"r* = {r}  95% CI [{f(lo)}, {f(hi)}]  (sum O {pt['O']:.0f})"


def main():
    _load = AM.load

    def load_nof4(label):
        d = _load(label)
        d["f4"] = None
        return d

    AM.load = load_nof4
    OUT.mkdir(parents=True, exist_ok=True)
    for lab in sys.argv[1:] or list(JOBS):
        cr, var = JOBS[lab]
        AM.fmt_r = fmt6
        txt6, _ = AM.analyze(lab, cr, var)
        AM.fmt_r = ORIG_FMT
        sealed = (MAIN / "confirm" / lab / "SEALED_A1/analysis.txt").read_text().splitlines()
        keep6 = [ln for ln in txt6.splitlines() if "r* =" in ln]
        keep3 = [ln for ln in sealed if "r* =" in ln]
        # consistency: same lines, and every number rounds to the sealed three-decimal value
        k3 = {ln.strip().split(":")[0]: ln for ln in keep3}
        bad = []
        for ln in keep6:
            key = ln.strip().split(":")[0]
            if key not in k3:
                continue
            import re
            n6 = re.findall(r"(?<![\w.])\d+\.\d{6}", ln)
            n3 = re.findall(r"(?<![\w.])\d+\.\d{3}(?!\d)", k3[key])
            if [f"{float(x):.3f}" for x in n6] != n3[:len(n6)]:
                bad.append((key, n6, n3))
        (OUT / f"{lab}.txt").write_text("\n".join(keep6) + "\n")
        print(lab, "lines", len(keep6), "sealed lines", len(keep3), "mismatches", len(bad), flush=True)
        for b in bad:
            print("  MISMATCH", b)


if __name__ == "__main__":
    main()
