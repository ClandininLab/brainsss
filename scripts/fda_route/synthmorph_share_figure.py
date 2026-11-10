"""Figure for sharing: FDA space, rows FDA / r18 / s07 / p01, three crops, JRC label outlines from bifrost_verify.

    python synthmorph_share_figure.py --config config_synthmorph.json

Images: fda_2um_blockavg (reference) and meanbrain_depthnorm_in_fda of each route, on the FDA 2 um grid; no overlays other than the outlines.
Crops (positions from the FDA-space labels, jrc_labels_in_fda_space_1um):
  A coronal plane at the mean z of the FDA FB_dot_L/R points (fda_landmarks_auto), box = MB_PED_L/R + FB in that plane + 16 um
  B coronal plane at the mean of the EB and FB centroid z, box = EB + FB in that plane + 44 um (compare-figure padding, 22 voxels)
  C horizontal plane at the mean of the LO_L and LP_L centroid y, box = LO_L + LP_L + MED_L in that plane + 12 um
Display: 1-99.5 percentile stretch inside each crop, pooled over the three meanbrain rows, so those rows share one scale per
column; the FDA row has its own, same rule. Writes <synthmorph_outdir>/figures/share_FDA_space_comparison.png.
"""
import argparse
import csv
import os
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from prepare_correction_fda import Labels  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
CAPTION_IN = 0.5     # extra figure height (inches) for the two caption lines; the panels keep their size
ANNOTATE = {"A": ("MB_PED_L", "MB_PED_R", "FB"), "B": ("EB", "FB"), "C": ("LO_L", "LP_L", "MED_L")}
SHORT = {"MB_PED_L": "PED", "MB_PED_R": "PED", "LO_L": "LO", "LP_L": "LP", "MED_L": "MED"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", default="r18,s07,p01", help="meanbrain rows under the FDA row")
    ap.add_argument("--name", default="share_FDA_space_comparison", help="output file name, no extension")
    ap.add_argument("--masked-labels", action="store_true", help="outlines from jrc_labels_in_fda_space_1um_lobemask; planes and crops unchanged")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    d = absp("landmarks_outdir")
    ids = F.label_ids(cfg)
    lab_pos = Labels(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um.nii.gz"), ids)   # planes and crops
    lab = (Labels(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"), ids)
           if a.masked_labels else lab_pos)                                                                 # outlines
    rd = lambda p: ants.image_read(p).numpy()  # noqa: E731
    row_names = {"r18": "r18: affine + SyN", "s07": "s07: CLAHE affine +\nSynthMorph",
                 "p01": "p01: s07 central +\nper-lobe affine +\nSynthMorph", "p02": "p02: s07 central +\nper-lobe affine +\nANTs SyN"}
    rows = [("FDA (reference)", F.fda_2um(cfg).numpy())]
    for k in a.rows.split(","):
        p = (os.path.join(cfg["outdir"], cfg["fda_route_run"], "meanbrain_depthnorm_in_fda.nii.gz") if k == "r18"
             else os.path.join(root, k, "meanbrain_depthnorm_in_fda.nii.gz"))
        rows.append((row_names[k], rd(p)))
    auto = {r["name"]: r for r in csv.DictReader(open(os.path.join(d, "fda_landmarks_auto.csv")))}
    z_a = np.mean([float(auto[n]["fda_z"]) for n in ("FB_dot_L", "FB_dot_R")])
    z_b = np.mean([lab_pos.centroid(n)[2] for n in ("EB", "FB")])
    y_c = np.mean([lab_pos.centroid(n)[1] for n in ("LO_L", "LP_L")])
    kz = lambda z: int(round((z - lab.lo[2]) / lab.sp[2]))  # noqa: E731
    ky = lambda y: int(round((y - lab.lo[1]) / lab.sp[1]))  # noqa: E731
    xs, ys, zs = (lab.lo[i] + np.arange(lab.L.shape[i]) * lab.sp[i] for i in range(3))

    def box(sl, u, v, names, pad):
        m = np.isin(sl, [ids[n] for n in names])
        i, j = np.nonzero(m)
        shape = rows[0][1].shape
        vmax = GRID_UM * (shape[1 if v is ys else 2] - 1)     # crop stays on the FDA grid
        return (max(u[i.min()] - pad, 0.0), min(u[i.max()] + pad, GRID_UM * (shape[0] - 1)),
                max(v[j.min()] - pad, 0.0), min(v[j.max()] + pad, vmax))

    sl_a, sl_b, sl_c = lab.L[:, :, kz(z_a)], lab.L[:, :, kz(z_b)], lab.L[:, ky(y_c), :]
    pos_a, pos_b, pos_c = lab_pos.L[:, :, kz(z_a)], lab_pos.L[:, :, kz(z_b)], lab_pos.L[:, ky(y_c), :]
    crops = [{"key": "A", "kind": "coronal", "pos": z_a, "sl": sl_a, "v": ys, "box": box(pos_a, xs, ys, ANNOTATE["A"], 16.0),
              "title": f"A. Coronal, MB peduncle\nFDA z = {z_a:.0f} um; dorsal up, fly's left on the left"},
             {"key": "B", "kind": "coronal", "pos": z_b, "sl": sl_b, "v": ys, "box": box(pos_b, xs, ys, ANNOTATE["B"], 44.0),
              "title": f"B. Coronal, EB / FB\nFDA z = {z_b:.0f} um; dorsal up, fly's left on the left"},
             {"key": "C", "kind": "horizontal", "pos": y_c, "sl": sl_c, "v": zs, "box": box(pos_c, xs, zs, ANNOTATE["C"], 12.0),
              "title": f"C. Horizontal, left optic lobe\nFDA y = {y_c:.0f} um; anterior up, fly's left on the left"}]

    def plane(img, c):
        if c["kind"] == "coronal":
            return img[:, :, int(round(c["pos"] / GRID_UM))]
        return img[:, int(round(c["pos"] / GRID_UM)), :]

    def cut(arr, c):
        x0, x1, v0, v1 = c["box"]
        i0, i1 = max(int(np.floor(x0 / GRID_UM)), 0), int(np.ceil(x1 / GRID_UM)) + 1
        j0, j1 = max(int(np.floor(v0 / GRID_UM)), 0), int(np.ceil(v1 / GRID_UM)) + 1
        return arr[i0:i1, j0:j1]

    widths = [c["box"][1] - c["box"][0] for c in crops]
    heights = [c["box"][3] - c["box"][2] for c in crops]
    scale = 3.4 / max(heights)                                # inches per um
    row_h = max(heights) * scale
    fig_w, fig_h = sum(widths) * scale + 3.0, (row_h + 0.12) * len(rows) + 1.75 + CAPTION_IN
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="black")
    gs = fig.add_gridspec(len(rows), 3, width_ratios=widths, left=2.3 / fig_w, right=0.99, top=1 - 1.15 / fig_h,
                          bottom=(0.5 + CAPTION_IN) / fig_h,
                          wspace=0.05, hspace=0.04)
    for c_i, c in enumerate(crops):
        pool = np.concatenate([cut(plane(img, c), c).ravel() for _, img in rows[1:]])
        pool = pool[pool > 0]
        mb_lim = np.percentile(pool, (1, 99.5))
        cf = cut(plane(rows[0][1], c), c)
        fda_lim = np.percentile(cf[cf > 0], (1, 99.5))
        ids_here = [i for i in np.unique(c["sl"]) if i > 0]
        u = xs
        for r_i, (name, img) in enumerate(rows):
            ax = fig.add_subplot(gs[r_i, c_i])
            ax.set_facecolor("black")
            arr = plane(img, c)
            lim = fda_lim if r_i == 0 else mb_lim
            ax.imshow(arr.T, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="bilinear",
                      extent=(-1, GRID_UM * arr.shape[0] - 1, GRID_UM * arr.shape[1] - 1, -1))
            for i in ids_here:
                m = c["sl"] == i
                if m.any():
                    ax.contour(u, c["v"], m.astype(float).T, levels=[0.5], colors="yellow", linewidths=0.8)
            x0, x1, v0, v1 = c["box"]
            ax.set_xlim(x1, x0)                               # fly's left on the image left
            ax.set_ylim(v1, v0)                               # dorsal (coronal) or anterior (horizontal) up
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r_i == 0:
                ax.set_title(c["title"], color="white", fontsize=12, pad=7)
                for n in ANNOTATE[c["key"]]:
                    m = c["sl"] == ids[n]
                    dt = ndi.distance_transform_edt(m)            # deepest point inside the label on this plane
                    im, jm = np.unravel_index(np.argmax(dt), dt.shape)
                    vy = c["v"][jm] - (dt.max() * lab.sp[1] + 7.0 if n in SHORT and n.startswith("MB_PED") else 0.0)
                    ax.text(u[im], vy, SHORT.get(n, n), color="yellow", fontsize=12, ha="center", va="center", fontweight="bold",
                            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.0))
                ax.plot([x1 - 6, x1 - 56], [v1 - 6, v1 - 6], color="white", lw=2.5)
                ax.text(x1 - 31, v1 - 10, "50 um", color="white", fontsize=11, ha="center", va="bottom",
                        bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.0))
            if c_i == 0:
                ax.text(-0.03, 0.5, name, color="white", fontsize=13, transform=ax.transAxes, ha="right", va="center")
    fig.suptitle("YS300YS500 meanbrain warped into published FDA space", color="white", fontsize=15, y=1 - 0.28 / fig_h)
    source = ("published bridge with the lobe mask" if a.masked_labels else "bifrost_verify labels, made without the lobe mask")
    fig.text(0.5, (0.14 + CAPTION_IN) / fig_h, f"Yellow: JRC2018F neuropil outlines in FDA space ({source}). "
             "Meanbrain rows share one display scale per column; FDA has its own.", color="white", fontsize=10.5, ha="center")
    first = "PED and FB are dark in the new line (contrast-inverted) and bright in the FDA."
    if a.rows == "r18,s07,p01":      # this sentence was written for these rows
        first += " s07 and p01 place the outlines on the dark structures; r18 misses them."
    fig.text(0.5, 0.38 / fig_h, first, color="white", fontsize=10.5, ha="center")
    if not a.masked_labels:          # describes the labels made without the lobe mask
        fig.text(0.5, 0.14 / fig_h, "Column C outlines are less certain: at optic-lobe landmarks, two ways of placing JRC landmarks in FDA space "
                 "differ by ~17 µm (median), vs ~4 µm in the central brain.", color="white", fontsize=10.5, ha="center")
    png = os.path.join(root, "figures", f"{a.name}.png")
    fig.savefig(png, dpi=170, facecolor="black")
    plt.close(fig)
    for c in crops:
        print(c["key"], c["kind"], round(float(c["pos"]), 1), "box um", np.round(c["box"], 1).tolist())
    print(png)


if __name__ == "__main__":
    main()
