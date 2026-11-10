"""Lobe-only figure, FDA space, masked outlines: rows FDA, s07, p02; left and right lobe at dorsal, middle and ventral horizontal planes.

    python synthmorph_lobe_figure.py --config config_synthmorph.json

Planes: 25, 50 and 75% of the dorso-ventral extent of LO + LP + MED in jrc_labels_in_fda_space_1um_lobemask, pooled over both sides, so both lobes
use the same three planes. Crop per lobe: bounding box of its LO + LP + MED over the three planes + 12 um, same for all rows and planes of that lobe.
Display: 1-99.5 percentile stretch per column, pooled over the meanbrain rows; the FDA row has its own, same rule. Images on the FDA 2 um grid.
Writes <synthmorph_outdir>/figures/lobes_FDA_s07_p02_masked.png.
"""
import argparse
import os
import sys

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
PAD = 12.0
NAMES = ("LO", "LP", "MED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    ids = F.label_ids(cfg)
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    us, ys, vs = (lo[i] + np.arange(L.shape[i]) * G for i in range(3))
    rd = lambda p: ants.image_read(p).numpy()  # noqa: E731
    rows = [("FDA (reference)", F.fda_2um(cfg).numpy()),
            ("s07: CLAHE affine +\nSynthMorph", rd(os.path.join(root, "s07", "meanbrain_depthnorm_in_fda.nii.gz"))),
            ("p02: s07 central +\nper-lobe affine +\nANTs SyN", rd(os.path.join(root, "p02", "meanbrain_depthnorm_in_fda.nii.gz")))]
    side_ids = {s: [ids[f"{n}_{s}"] for n in NAMES] for s in "LR"}
    union = np.isin(L, side_ids["L"] + side_ids["R"])
    yy = np.nonzero(union.any(axis=(0, 2)))[0]
    y0, y1 = ys[yy.min()], ys[yy.max()]
    planes = [("dorsal", y0 + 0.25 * (y1 - y0)), ("middle", y0 + 0.50 * (y1 - y0)), ("ventral", y0 + 0.75 * (y1 - y0))]
    ky = lambda y: int(round((y - lo[1]) / G))  # noqa: E731
    shape = rows[0][1].shape
    boxes = {}
    for s in "LR":
        m = np.isin(np.stack([L[:, ky(y), :] for _, y in planes]), side_ids[s]).any(0)
        i, j = np.nonzero(m)
        boxes[s] = (max(us[i.min()] - PAD, 0.0), min(us[i.max()] + PAD, GRID_UM * (shape[0] - 1)),
                    max(vs[j.min()] - PAD, 0.0), min(vs[j.max()] + PAD, GRID_UM * (shape[2] - 1)))
    cols = [(s, nm, y) for s in "LR" for nm, y in planes]
    widths = [boxes[s][1] - boxes[s][0] for s, _, _ in cols]
    height = max(b[3] - b[2] for b in boxes.values())
    sc = 2.7 / height
    fig_w, fig_h = sum(widths) * sc + 2.6, (height * sc + 0.1) * len(rows) + 1.55
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="black")
    gs = fig.add_gridspec(len(rows), 6, width_ratios=widths, left=2.05 / fig_w, right=0.99, top=1 - 1.05 / fig_h, bottom=0.35 / fig_h,
                          wspace=0.04, hspace=0.03)
    for c, (s, nm, y) in enumerate(cols):
        x0, x1, z0, z1 = boxes[s]
        iy = int(round(y / GRID_UM))
        i0, i1, j0, j1 = int(x0 / GRID_UM), int(x1 / GRID_UM) + 1, int(z0 / GRID_UM), int(z1 / GRID_UM) + 1
        pool = np.concatenate([img[i0:i1, iy, j0:j1].ravel() for _, img in rows[1:]])
        mb_lim = np.percentile(pool[pool > 0], (1, 99.5))
        cf = rows[0][1][i0:i1, iy, j0:j1]
        fda_lim = np.percentile(cf[cf > 0], (1, 99.5))
        sl = L[:, ky(y), :]
        for r, (name, img) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            lim = fda_lim if r == 0 else mb_lim
            arr = img[:, iy, :]
            ax.imshow(arr.T, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="bilinear",
                      extent=(-1, GRID_UM * arr.shape[0] - 1, GRID_UM * arr.shape[1] - 1, -1))
            for i in side_ids[s]:
                m = sl == i
                if m.any():
                    ax.contour(us, vs, m.astype(float).T, levels=[0.5], colors="yellow", linewidths=0.9)
            ax.set_xlim(x1, x0)
            ax.set_ylim(z1, z0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"{'Left' if s == 'L' else 'Right'} lobe, {nm}\ny = {y:.0f} um", color="white", fontsize=11, pad=5)
                for n in NAMES:
                    lb = sl == ids[f"{n}_{s}"]
                    if lb.any():
                        dt = ndi.distance_transform_edt(lb)
                        a0, a1 = np.unravel_index(np.argmax(dt), dt.shape)
                        ax.text(us[a0], vs[a1], n, color="yellow", fontsize=10, fontweight="bold", ha="center", va="center",
                                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=0.8))
                if c == 0:
                    ax.plot([x1 - 5, x1 - 55], [z1 - 5, z1 - 5], color="white", lw=2.2)
                    ax.text(x1 - 30, z1 - 9, "50 um", color="white", fontsize=9.5, ha="center", va="bottom")
            if c == 0:
                ax.text(-0.04, 0.5, name, color="white", fontsize=12, transform=ax.transAxes, ha="right", va="center")
    fig.suptitle("Optic lobes in published FDA space: horizontal planes, anterior up, fly's left on the left", color="white", fontsize=13.5,
                 y=1 - 0.22 / fig_h)
    fig.text(0.5, 0.1 / fig_h, "Yellow: JRC2018F LO, LP and MED outlines (published bridge with the lobe mask). Meanbrain rows share one display "
             "scale per column; FDA has its own.", color="white", fontsize=10, ha="center")
    png = os.path.join(root, "figures", "lobes_FDA_s07_p02_masked.png")
    fig.savefig(png, dpi=170, facecolor="black")
    print("planes", [(n, round(float(y), 1)) for n, y in planes], "extent", float(y0), float(y1))
    print("boxes", {k: np.round(v, 1).tolist() for k, v in boxes.items()})
    print(png)


if __name__ == "__main__":
    main()
