"""Apply the optic-lobe QC gate (common.qc_gate) to step-4 runs and record the result in the README.

    python qc_gate.py --config config_local.json [--run withOL_fx1_Otsu_s2 ...]   (default: every Composite_<run>.h5)

Gate: each pulled-back MED and LP (per side) must have >= 0.5 of its voxels inside the Li brain mask
(meanbrain_brainmask_2um_withOL, which contains the optic lobes). Runs that fail converged with the optic lobes
off the tissue. finalise_bridge.py refuses runs that fail. Labels are pulled back with the run's
InverseComposite (genericLabel, as step 5) if not present yet.
Outputs: qc_gate.csv (one row per run), manifest step step17_qc_gate.
"""
import argparse
import csv
import glob
import os
import sys

import ants

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", action="append", default=None)
    a = ap.parse_args()
    out = C.load_config(a.config)["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    runs = a.run or sorted(os.path.basename(p)[len("Composite_"):-3] for p in glob.glob(o("Composite_*.h5")))
    chosen = C.chosen_run(out, default=None)
    movc, lab_img = None, None
    rows = []
    for run in runs:
        p = o(f"jrc_labels_in_meanbrain_{run}.nii.gz")
        if not os.path.exists(p):
            if movc is None:
                movc = ants.image_read(o("meanbrain_2um_clahe.nii.gz"))
                lab_img = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz"))
            C.write(ants.apply_transforms(movc, lab_img, [o(f"InverseComposite_{run}.h5")],
                                          interpolator="genericLabel"), p)
        g = C.qc_gate(out, run)
        rows.append({"run": run, "pass": g["pass"], **g["inside"], "failed": " ".join(g["failed"])})
        print(run, "PASS" if g["pass"] else "FAIL", g["inside"], flush=True)
    with open(o("qc_gate.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    regs = C.QC_GATE["regions"]
    table = ["| run | gate | " + " | ".join(regs) + " |", "|---|---|" + "---|" * len(regs)]
    for r in rows:
        mark = " (chosen)" if r["run"] == chosen else ""
        table.append(f"| `{r['run']}`{mark} | {'PASS' if r['pass'] else '**FAIL**'} | "
                     + " | ".join(str(r[k]) for k in regs) + " |")
    C.update_manifest(out, "step17_qc_gate",
                      params={"gate": C.QC_GATE, "results": rows},
                      files={"qc_gate.csv": "Optic-lobe QC gate per step-4 run: fraction of MED/LP (per side) inside "
                                            "the Li brain mask; pass = all >= 0.5."},
                      notes=[f"**Optic-lobe QC gate**: a run passes if every pulled-back {', '.join(regs)} has >= "
                             f"{C.QC_GATE['min_inside']} of its voxels inside `{C.QC_GATE['mask']}` (Li mask, includes "
                             "the optic lobes). finalise_bridge.py refuses failing runs. Reason: 2 of 6 seeded re-runs "
                             "of the withOL_fx1 chain converged with the optic lobes 35-50 um off the tissue; their "
                             "Jacobian looked normal and the peak scores did not reliably flag them.",
                             "Fractions per run:\n\n" + "\n".join(table)])


if __name__ == "__main__":
    main()
