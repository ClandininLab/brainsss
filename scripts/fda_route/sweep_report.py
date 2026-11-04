"""Phase 1, step 3: run table and contact sheets for the meanbrain -> FDA sweep.

    python sweep_report.py --config config_local.json

Reads <outdir>/<run>/run_summary.json and meanbrain_depthnorm_in_fda.nii.gz of every finished run. Writes:
- sweep_table.csv / sweep_table.md: one row per run (prep, init, stages, SyN, LNCC affine/SyN, Jacobian,
  FOV coverage, per-region NCC offset distance in um)
- contact_<level>.png: one per display level (AL, MB lobes, EB, FB, PB, LO/LP coronal; one horizontal; one
  sagittal): FDA reference panel + the green/magenta overlay of every run, identical contrast.
"""
import argparse
import csv
import json
import os
import sys

import ants
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
import sweep_runs as SR  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def short_spec(spec):
    p = spec["prep"]
    bits = []
    if p.get("thr"):
        t = p["thr"]
        bits.append(f"thr {t[0]} {'-'.join(str(x) for x in t[1:])}")
    if p.get("dim"):
        bits.append(f"dim last {p['dim'][0]} /{p['dim'][1]}")
    if p.get("trim_ant"):
        bits.append(f"trim ant {p['trim_ant']}")
    if p.get("trim_post"):
        bits.append(f"trim post {p['trim_post']}")
    if p.get("no_ol"):
        bits.append("no OL")
    if p.get("clahe"):
        bits.append("CLAHE")
    if spec["crop_syn"]:
        bits.append("SyN mask=overlap")
    s = spec["syn"]
    return {"prep": ", ".join(bits) or "Li mask only", "init": spec["init"], "aff_stages": spec["affine_stages"],
            "syn": f"CC{s['cc_radius']} f{s['flow_sigma']:g} t{s['total_sigma']:g} {'x'.join(map(str, s['iterations']))}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    out = cfg["outdir"]
    runs = [r for r in SR.RUNS if os.path.exists(os.path.join(out, r, "run_summary.json"))]
    S = {r: json.load(open(os.path.join(out, r, "run_summary.json"))) for r in runs}
    regs = [(o["region"], o["side"]) for o in S[runs[0]]["offsets"]]
    rows = []
    for r in runs:
        s = S[r]
        row = {"run": r, **short_spec(s["spec"]), "lncc_affine": s["lncc_affine"], "lncc_syn": s["lncc_syn"],
               "jac_min": s["jac_min"], "jac_frac<0.5": s["jac_frac_below_0.5"],
               "fov_cover": s["fda_mask_covered_by_meanbrain_fov"], "aff_det": s["affine_det"],
               "off_median_um": s["offset_median_dist_um"]}
        for o in s["offsets"]:
            row[f"{o['region']}_{o['side']}"] = f"{o['dist_um']:.0f}{'*' if o['at_edge'] else ''}"
        rows.append(row)
    with open(os.path.join(out, "sweep_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    open(os.path.join(out, "sweep_table.md"), "w").write(
        "Per-region columns: NCC offset distance (um) of the meanbrain structure from the FDA patch "
        "(* = at the +/-16 um search edge).\n\n" + "\n".join(md) + "\n")

    fda = F.fda_2um(cfg).numpy()
    sc = SR.display_scales(cfg)
    cor, hor, sag = SR.levels(cfg)
    views = [("coronal", nm, z) for nm, z in cor] + [("horizontal", "EB level", hor[1]), ("sagittal", "AL-MB_ML L", sag[1])]
    W = {r: ants.image_read(os.path.join(out, r, "meanbrain_depthnorm_in_fda.nii.gz")).numpy() for r in runs}
    n = len(runs) + 1
    ncol = 5 if views[0][0] else 5
    nrow = int(np.ceil(n / ncol))
    for kind, nm, i in views:
        f2 = SR.scale(SR.view(fda, kind, i), sc["fda"])
        h, w = f2.shape
        fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 4.2, nrow * 4.2 * h / w + 0.9), facecolor="black")
        axs = axs.ravel()
        axs[0].imshow(f2, cmap="gray", vmin=0, vmax=1)
        axs[0].set_title("FDA (published, 2 um)", color="white", fontsize=10)
        for k, r in enumerate(runs, start=1):
            m2 = SR.scale(SR.view(W[r], kind, i), sc["mb"])
            axs[k].imshow(np.stack([m2, f2, m2], -1), interpolation="bilinear")
            axs[k].set_title(f"{r}  LNCC {S[r]['lncc_syn']:.3f}", color="white", fontsize=10)
        for k, ax in enumerate(axs):
            if kind != "sagittal" and k <= len(runs):
                ax.text(0.01, 0.98, "L", transform=ax.transAxes, color="yellow", va="top", fontweight="bold")
                ax.text(0.99, 0.98, "R", transform=ax.transAxes, color="yellow", va="top", ha="right",
                        fontweight="bold")
            elif k <= len(runs):
                ax.text(0.01, 0.98, "A", transform=ax.transAxes, color="yellow", va="top", fontweight="bold")
            ax.axis("off")
        fig.suptitle(f"{nm}: {kind} plane {i} (FDA space). FDA green / meanbrain magenta, identical contrast; "
                     f"L/R = fly's left/right", color="white", fontsize=13)
        fig.tight_layout()
        tag = nm.replace("/", "").replace(" ", "_").replace("-", "_")
        fig.savefig(os.path.join(out, f"contact_{kind}_{tag}.png"), dpi=70, facecolor="black")
        plt.close(fig)
    print("\n".join(open(os.path.join(out, "sweep_table.md")).read().splitlines()))


if __name__ == "__main__":
    main()
