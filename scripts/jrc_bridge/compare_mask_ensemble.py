"""Compare the withOL_fx1 seed ensembles for the two meanbrain brain masks (run_mask_ensemble.py) with each other
and with the current (unseeded) withOL_fx1 bridge.

    python compare_mask_ensemble.py --config config_local.json [--seeds 1 2 3]

Per run, in native meanbrain space (labels pulled back with InverseComposite, genericLabel, as step 5):
  MED/LO/LP per side and PB: fraction inside the Li brain mask (meanbrain_brainmask_2um_withOL), median / p90
  distance of the voxels outside it (overshoot), Dice with the current withOL_fx1 labels;
  per region (as native_regions_table): shift-peak edge control on the raw meanbrain, brain = Li mask;
  Jacobian determinant of the SyN field: in the run's own metric mask, and inside the JRC MED/LO/LP labels.
Outputs: mask_ensemble_compare.csv (one row per run), mask_ensemble_compare.json (+ group summaries),
mask_ensemble_outlines.png/.pdf (MED/LO/LP of every seed, Otsu row vs Li row, on the raw meanbrain).
Nothing is chosen or finalised here.
"""
import argparse
import csv
import json
import os
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from old_fda_compare import REGIONS, edge_peak  # noqa: E402
from slide_figure import GROUPS, bbox2, tags  # noqa: E402
from step5_qc import jacobian_stats, split_composite  # noqa: E402

SIDED = ["MED_L", "MED_R", "LO_L", "LO_R", "LP_L", "LP_R", "PB"]
OL_IDS = GROUPS["MED"][0] + GROUPS["LO"][0] + GROUPS["LP"][0]
LI = "meanbrain_brainmask_2um_withOL.nii.gz"


def labels_for(o, run, movc, lab_img):
    p = o(f"jrc_labels_in_meanbrain_{run}.nii.gz")
    if not os.path.exists(p):
        C.write(ants.apply_transforms(movc, lab_img, [o(f"InverseComposite_{run}.h5")], interpolator="genericLabel"), p)
    return np.rint(ants.image_read(p).numpy()).astype(np.int32)


def dice(a, b):
    s = a.sum() + b.sum()
    return round(float(2 * (a & b).sum() / s), 3) if s else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    names = {int(r["id"]): r["name"] for r in csv.DictReader(open(o("jrc2018f_neuropil_label_names.csv")))}
    inv = {n: i for i, n in names.items()}
    movc = ants.image_read(o("meanbrain_2um_clahe.nii.gz"))
    raw = ants.image_read(o("meanbrain_2um_stripped.nii.gz")).numpy()
    lab_img = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz"))
    li = ants.image_read(o(LI)).numpy() > 0
    dist_out = ndi.distance_transform_edt(~li, sampling=movc.spacing)
    runs = {"current": ("withOL_fx1", "fx1")}
    for m in ("Otsu", "Limask"):
        for k in a.seeds:
            runs[f"{m}_s{k}"] = (f"withOL_fx1_{m}_s{k}", f"fx1_{m}_s{k}")
    ref = labels_for(o, "withOL_fx1", movc, lab_img)
    rows, labs = [], {}
    for key, (run, fx) in runs.items():
        lab = labels_for(o, run, movc, lab_img)
        labs[key] = lab
        row = {"run": key, "run_name": run}
        for nm in SIDED:
            r = lab == inv[nm]
            row[f"{nm}_inside_li"] = round(float((r & li).sum() / r.sum()), 3)
            d = dist_out[r & ~li]
            row[f"{nm}_over_med_um"] = round(float(np.median(d)), 1) if d.size else 0.0
            row[f"{nm}_over_p90_um"] = round(float(np.percentile(d, 90)), 1) if d.size else 0.0
            row[f"{nm}_dice_vs_current"] = dice(r, ref == inv[nm])
        pk = edge_peak(raw, raw > 0, lab, li)
        for nm in list(REGIONS) + ["central", "optic"]:
            row[f"peak_{nm}"] = float(pk[nm]) if pk[nm] is not None else None
        field, _, _ = split_composite(o(f"Composite_{run}.h5"))
        cm = ants.image_read(o(f"jrc_mask_crop_withOL_{fx}.nii.gz"))
        jac, det = jacobian_stats(field, cm)
        jl = np.isin(np.rint(ants.resample_image_to_target(lab_img, cm, interp_type="nearestNeighbor").numpy()), OL_IDS)
        v = det[jl]
        for k2 in ("median", "p1", "p99", "pct_le0", "pct_lt0.5", "pct_gt2"):
            row[f"jac_mask_{k2}"] = jac["det_in_mask"][k2]
        row.update({"jac_OL_median": round(float(np.median(v)), 4), "jac_OL_p1": round(float(np.percentile(v, 1)), 4),
                    "jac_OL_p99": round(float(np.percentile(v, 99)), 4),
                    "jac_OL_pct_lt0.5": round(100 * float((v < 0.5).mean()), 3),
                    "jac_OL_pct_le0": round(100 * float((v <= 0).mean()), 4)})
        p4 = o(f"params_step4_{run}.json")
        row["affine_det"] = round(json.load(open(p4))["affine_det"], 4) if os.path.exists(p4) else None
        rows.append(row)
        print(key, {k: row[k] for k in row if k.endswith(("inside_li", "over_med_um")) or k.startswith(("peak_LP",
              "peak_LO", "peak_MED", "peak_central", "peak_optic", "jac_mask_median", "jac_mask_pct_le0",
              "jac_OL_median"))}, flush=True)
    with open(o("mask_ensemble_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for m in ("Otsu", "Limask"):
        g = [r for r in rows if r["run"].startswith(m + "_")]
        groups[m] = {k: {"mean": round(float(np.mean([r[k] for r in g])), 3), "min": min(r[k] for r in g),
                         "max": max(r[k] for r in g)}
                     for k in rows[0] if k not in ("run", "run_name") and all(r[k] is not None for r in g)}
    # seed-to-seed Dice within each mask group vs between groups (MED/LO/LP pooled per side)
    agree = {}
    keys = [k for k in labs if k != "current"]
    for nm in SIDED[:-1]:
        i = inv[nm]
        pair = lambda x, y: dice(labs[x] == i, labs[y] == i)  # noqa: E731
        within = [pair(x, y) for n, x in enumerate(keys) for y in keys[n + 1:] if x.split("_")[0] == y.split("_")[0]]
        between = [pair(x, y) for x in keys for y in keys if x.startswith("Otsu") and y.startswith("Limask")]
        agree[nm] = {"within_mask_mean": round(float(np.mean(within)), 3), "between_masks_mean": round(float(np.mean(between)), 3)}
    print("agreement", agree)
    json.dump({"runs": rows, "groups": groups, "dice_agreement": agree}, open(o("mask_ensemble_compare.json"), "w"),
              indent=2, default=str)

    # ---- figure: rows = Otsu seeds / Li seeds; 3 optic-lobe levels; every seed's MED/LO/LP outline (thin)
    ol = np.isin(ref, OL_IDS)
    zz = np.nonzero(ol.any((0, 1)))[0]
    zs = [int(round(zz.max() - f * (zz.max() - zz.min()))) for f in (0.25, 0.5, 0.75)]
    bb = bbox2((raw > 0) & (li | ol), pad=6)
    w_, h_ = bb[0].stop - bb[0].start, bb[1].stop - bb[1].start
    W = 24
    ph = (W * 0.97 / 3) * h_ / w_
    H = 2 * ph + 3.0
    fig = plt.figure(figsize=(W, H), facecolor="black")
    gs = fig.add_gridspec(2, 3, wspace=0.03, hspace=0.12, left=0.03, right=0.995, top=1 - 1.15 / H, bottom=1.0 / H)
    styles = ["-", "--", ":"]
    for r_, m in enumerate(("Otsu", "Limask")):
        for c, z in enumerate(zs):
            ax = fig.add_subplot(gs[r_, c])
            s = raw[bb[0], bb[1], z].T
            lo, hi = np.percentile(s, (1, 99.5))
            ax.imshow(np.clip((s - lo) / (hi - lo + 1e-12), 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            for n, k in enumerate(a.seeds):
                lab = labs[f"{m}_s{k}"]
                for g in ("MED", "LO", "LP"):
                    ax.contour(np.isin(lab[bb[0], bb[1], z], GROUPS[g][0]).T, [0.5], colors=GROUPS[g][1],
                               linewidths=1.6, linestyles=styles[n % 3])
            ax.contour(li[bb[0], bb[1], z].T, [0.5], colors="#ffffff", linewidths=1.0, linestyles=":")
            tags(ax, "L", "R")
            if r_ == 0:
                ax.set_title(["anterior", "middle", "posterior"][c] + f" optic-lobe level (axis2 = {z})", color="white",
                             fontsize=17, pad=5)
            if c == 0:
                ax.text(-0.02, 0.5, {"Otsu": "step-1 mask (Otsu)", "Limask": "Li mask"}[m], transform=ax.transAxes,
                        rotation=90, color="white", fontsize=16, ha="right", va="center")
            ax.axis("off")
    L2 = plt.matplotlib.lines.Line2D
    handles = [L2([], [], color=GROUPS[g][1], lw=4, label=g) for g in ("MED", "LO", "LP")] + \
              [L2([], [], color="#bbbbbb", lw=2, ls=styles[n % 3], label=f"seed {k}") for n, k in enumerate(a.seeds)] + \
              [L2([], [], color="#ffffff", lw=1.5, ls=":", label="Li brain mask")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor="white", fontsize=14,
               bbox_to_anchor=(0.5, 0.2 / H))
    fig.suptitle("withOL_fx1 chain re-run with seeds: step-1 (Otsu) vs Li meanbrain mask", color="white", fontsize=22,
                 y=1 - 0.3 / H)
    fig.text(0.995, 0.005, "raw meanbrain, per-panel 1-99.5 percentile; labels via each run's InverseComposite; "
             "seeded, single-threaded runs", color="#aaaaaa", fontsize=11, ha="right", va="bottom")
    fig.savefig(o("mask_ensemble_outlines.png"), dpi=170, facecolor="black")
    fig.savefig(o("mask_ensemble_outlines.pdf"), facecolor="black")
    plt.close(fig)

    C.update_manifest(out, "step16_mask_ensemble",
                      params={"seeds": a.seeds, "groups": groups, "dice_agreement": agree, "planes_axis2": zs},
                      files={"mask_ensemble_compare.csv": "One row per run (current withOL_fx1, Otsu_s<k>, Limask_s<k>): "
                                                          "OL coverage / overshoot vs the Li mask, Dice vs current, peak "
                                                          "edge controls, Jacobian (metric mask, JRC OL labels), affine det.",
                             "mask_ensemble_compare.json": "Same + group mean/min/max and within- vs between-mask Dice.",
                             "mask_ensemble_outlines.png": "MED/LO/LP of every seed, Otsu row vs Li row, 3 OL levels; +pdf."},
                      notes=["ANTsPy 0.6.3 ignores ants.registration(random_seed=...); all registrations before this "
                             "step ran unseeded (the current withOL_fx1 included). C.register now seeds them; "
                             "bit-reproducible only single-threaded.",
                             "Nothing chosen: the bridge in bridge_CHOSEN.json is unchanged."])


if __name__ == "__main__":
    main()
