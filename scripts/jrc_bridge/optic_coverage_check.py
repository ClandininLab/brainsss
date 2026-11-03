"""Do the low optic-lobe "inside brain mask" fractions of the new template mean missing tissue or a tight mask?

    python optic_coverage_check.py --config config_local.json [--run withOL_fx1]

For MED, LO, LP (each side) and PB, pulled back onto the native meanbrain (jrc_labels_in_meanbrain_<run>), reports
the fraction of each region inside
  (a) the image field of view: nonzero voxels of meanbrain_2um_stripped (no masking),
  (b) the step-1 brain mask (meanbrain_brainmask_2um: Otsu on the depth-normalised image),
  (c) looser masks: (b) dilated by 10 um, and a Li-threshold mask of the same depth-normalised image
      (same smoothing / closing / hole filling as step 1; written as meanbrain_brainmask_2um_withOL.nii.gz),
plus the mean raw intensity of the region inside / outside (b) and the distance of the voxels outside the Li mask
to it. Figure: raw meanbrain (no mask, per-panel 1-99.5 percentile contrast) at 3 optic-lobe levels with the
MED/LO/LP outlines unclipped and both mask outlines.
Outputs: optic_coverage_check.csv, optic_coverage_check.png/.pdf, meanbrain_brainmask_2um_withOL.nii.gz.
The step-1 mask is left unchanged (the registration runs used it).
"""
import argparse
import csv
import os
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from slide_figure import GROUPS, bbox2, tags  # noqa: E402

REGIONS = ["MED_L", "MED_R", "LO_L", "LO_R", "LP_L", "LP_R", "PB"]
NEW_MASK = "meanbrain_brainmask_2um_withOL.nii.gz"
TITLE = "Optic lobes in the raw new-line template (no mask), JRC2018F outlines unclipped"


def coverage(a, lab, ids, masks, dist_out):
    rows = []
    for nm, i in ids.items():
        m = lab == i
        row = {"region": nm, "voxels": int(m.sum())}
        for k, mk in masks.items():
            row[f"inside_{k}"] = round(float((m & mk).sum() / m.sum()), 3)
        st = masks["step1_mask"]
        row["mean_raw_inside_step1"] = round(float(a[m & st].mean()), 3) if (m & st).any() else None
        row["mean_raw_outside_step1"] = round(float(a[m & ~st].mean()), 3) if (m & ~st).any() else None
        d = dist_out[m & ~masks["li_mask"]]
        row["outside_li_median_um"] = round(float(np.median(d)), 1) if d.size else 0.0
        row["outside_li_p90_um"] = round(float(np.percentile(d, 90)), 1) if d.size else 0.0
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="step-4 run (default: the chosen bridge, bridge_CHOSEN.json)")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    a.run = a.run or C.chosen_run(out)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    names = {int(r["id"]): r["name"] for r in csv.DictReader(open(o("jrc2018f_neuropil_label_names.csv")))}
    inv = {n: i for i, n in names.items()}
    ids = {n: inv[n] for n in REGIONS}
    mb = ants.image_read(o("meanbrain_2um_stripped.nii.gz"))
    arr = mb.numpy()
    lab = np.rint(ants.image_read(o(f"jrc_labels_in_meanbrain_{a.run}.nii.gz")).numpy()).astype(int)
    step1 = ants.image_read(o("meanbrain_brainmask_2um.nii.gz")).numpy() > 0

    fov = arr > 0
    r10 = [int(round(10.0 / s)) for s in mb.spacing]
    dil = ndi.binary_dilation(np.pad(step1, max(r10)), structure=C._ellipsoid(r10))
    dil = dil[tuple(slice(max(r10), -max(r10)) for _ in r10)]
    dn = C.depth_normalise(mb)[0]                                   # same defaults as step 1's mask source
    li_img, li_thr = C.brain_mask(dn, 4.0, "li", 8.0, min_component_frac=0.05)
    li = li_img.numpy() > 0
    C.write(li_img, o(NEW_MASK))
    dist_out = ndi.distance_transform_edt(~li, sampling=mb.spacing)
    masks = {"fov": fov, "step1_mask": step1, "step1_dil10um": dil, "li_mask": li}
    rows = coverage(arr, lab, ids, masks, dist_out)
    bg = float(np.median(arr[fov & ~dil]))
    with open(o("optic_coverage_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("background median (FOV outside dilated mask)", round(bg, 4), "brain median", round(float(np.median(arr[step1])), 3),
          "| mask voxels step1", int(step1.sum()), "li", int(li.sum()), "li thr", round(li_thr, 3))

    # ---- figure: 3 optic-lobe levels (25/50/75 % of the pooled MED/LO/LP axis2 extent), anterior first
    ol = np.isin(lab, [ids[n] for n in REGIONS if n != "PB"])
    zz = np.nonzero(ol.any((0, 1)))[0]
    zs = [int(round(zz.max() - f * (zz.max() - zz.min()))) for f in (0.25, 0.5, 0.75)]   # axis2 high = anterior
    bb = bbox2(fov & (li | ol), pad=6)
    w = bb[0].stop - bb[0].start
    h = bb[1].stop - bb[1].start
    W = 24
    ph = (W * 0.99 / 3) * h / w
    H = ph + 2.4
    fig = plt.figure(figsize=(W, H), facecolor="black")
    gs = fig.add_gridspec(1, 3, wspace=0.03, left=0.005, right=0.995, top=1 - 1.15 / H, bottom=1.0 / H)
    for c, z in enumerate(zs):
        ax = fig.add_subplot(gs[0, c])
        s = arr[bb[0], bb[1], z].T
        lo, hi = np.percentile(s, (1, 99.5))
        ax.imshow(np.clip((s - lo) / (hi - lo + 1e-12), 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        for g in ("MED", "LO", "LP"):
            ax.contour(np.isin(lab[bb[0], bb[1], z], GROUPS[g][0]).T, [0.5], colors=GROUPS[g][1], linewidths=2.2)
        ax.contour(step1[bb[0], bb[1], z].T, [0.5], colors="#ffd400", linewidths=1.4, linestyles="--")
        ax.contour(li[bb[0], bb[1], z].T, [0.5], colors="#ffffff", linewidths=1.2, linestyles=":")
        tags(ax, "L", "R")
        ax.set_title(["anterior", "middle", "posterior"][c] + f" optic-lobe level (axis2 = {z})", color="white",
                     fontsize=18, pad=5)
        ax.axis("off")
    L2 = plt.matplotlib.lines.Line2D
    handles = [L2([], [], color=GROUPS[g][1], lw=4, label=g) for g in ("MED", "LO", "LP")] + \
              [L2([], [], color="#ffd400", lw=2, ls="--", label="step-1 brain mask (Otsu)"),
               L2([], [], color="#ffffff", lw=2, ls=":", label="new mask (Li)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, labelcolor="white", fontsize=15,
               bbox_to_anchor=(0.5, 0.25 / H))
    fig.suptitle(TITLE, color="white", fontsize=24, y=1 - 0.3 / H)
    fig.text(0.995, 0.005, f"meanbrain_2um_stripped, no depth normalisation, per-panel 1-99.5 percentile; labels via "
             f"{a.run} (affine+SyN); fly's L on the left", color="#aaaaaa", fontsize=11, ha="right", va="bottom")
    fig.savefig(o("optic_coverage_check.png"), dpi=200, facecolor="black")
    fig.savefig(o("optic_coverage_check.pdf"), facecolor="black")
    plt.close(fig)

    C.update_manifest(out, "step15_optic_coverage_check",
                      params={"run": a.run, "planes_axis2": zs, "li_threshold_depthnorm": round(li_thr, 4),
                              "background_median_raw": round(bg, 4), "table": rows},
                      files={"optic_coverage_check.csv": "MED/LO/LP (each side) and PB: fraction inside the image FOV, "
                                                         "the step-1 mask, the step-1 mask dilated 10 um and the Li mask; "
                                                         "raw intensity inside/outside the step-1 mask; distance of the "
                                                         "voxels outside the Li mask.",
                             "optic_coverage_check.png": "Raw meanbrain (no mask) at 3 optic-lobe levels, MED/LO/LP "
                                                         "outlines unclipped, step-1 and Li mask outlines; +pdf.",
                             NEW_MASK: "Meanbrain brain mask including the optic lobes: Li threshold of the depth-"
                                       "normalised image, 4 um smoothing, components >= 0.05 x largest, 8 um closing, "
                                       "hole filling. Used for the native-space table (step 12)."},
                      notes=["The step-1 Otsu mask cuts through the medulla and lobula plate, which are present but "
                             "dimmer than the central brain; it is kept for reproducibility of the registration runs."])


if __name__ == "__main__":
    main()
