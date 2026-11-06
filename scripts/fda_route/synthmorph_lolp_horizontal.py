"""One LO-LP figure on a horizontal JRC2018F plane, fly's left optic lobe, one row per route.

    python synthmorph_lolp_horizontal.py --config config_synthmorph.json

Plane: axis1 index nearest the mean of the LO_L and LP_L label centroids. Crop: bounding box of LO_L, LP_L and MED_L in
that plane + 6 voxels, the same for every row. Images as in the compare figures' sources (old FDA via BIFROST; meanbrain
depth-normalised in JRC2018F), no local-mean division; each row's own 1-99.5 percentile stretch inside the crop.
Outlines: JRC LO_L, LP_L, MED_L. Writes <synthmorph_outdir>/figures/lolp_horizontal_left.png.
"""
import argparse
import os
import sys

import ants
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
import sweep_runs as SR  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", default="a,b,c,s01,s03", help="ref = JRC2018F, a = old FDA, b = r18, c = direct, else a run folder")
    ap.add_argument("--name", default="lolp_horizontal_left", help="output file name, no extension")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root, cdir = absp("synthmorph_outdir"), absp("compose_outdir")
    route, brun = cfg["fda_route_run"], cfg["compare_bridge_run"]
    rd = lambda p: ants.image_read(p).numpy()  # noqa: E731
    known = {"ref": ("JRC2018F (reference)", lambda: rd(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))),
             "a": ("old FDA via published BIFROST", lambda: np.asarray(nib.load(absp("old_fda_in_jrc")).dataobj, np.float32)),
             "b": (f"{route} + BIFROST", lambda: rd(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_via_fda_{route}.nii.gz"))),
             "c": (f"direct bridge ({brun})", lambda: rd(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz")))}
    rows = [(known[k][0], known[k][1]()) if k in known
            else ("d01 direct to JRC2018F" if k == "d01" else f"{k} + BIFROST",
                  rd(os.path.join(root, k, "meanbrain_depthnorm_in_jrc.nii.gz"))) for k in a.rows.split(",")]
    lab = np.rint(rd(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz"))).astype(np.int32)
    ids = F.label_ids(cfg)
    y = int(round(np.mean([np.argwhere(lab == ids[n])[:, 1].mean() for n in ("LO_L", "LP_L")])))
    lab2d = SR.view(lab, "horizontal", y)
    names = ("LO_L", "LP_L", "MED_L")
    yy, xx = np.nonzero(np.isin(lab2d, [ids[n] for n in names]))
    H, W = lab2d.shape
    pad = 6
    box = (max(yy.min() - pad, 0), min(yy.max() + pad + 1, H), max(xx.min() - pad, 0), min(xx.max() + pad + 1, W))
    y0, y1, x0, x1 = box
    w_in = 4.2
    h_in = w_in * (y1 - y0) / (x1 - x0)
    fig, axs = plt.subplots(len(rows), 1, figsize=(w_in + 0.3, (h_in + 0.3) * len(rows) + 0.7), facecolor="black")
    for ax, (title, img) in zip(axs, rows):
        ax.imshow(CF.stretch(SR.view(img, "horizontal", y), box), cmap="gray", vmin=0, vmax=1, interpolation="bilinear",
                  extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        for n in names:
            ax.contour(lab2d == ids[n], levels=[0.5], colors="yellow", linewidths=0.9)
        ax.set_xlim(x0 - 0.5, x1 - 0.5)
        ax.set_ylim(y1 - 0.5, y0 - 0.5)
        ax.set_title(title, color="white", fontsize=9, pad=3)
        ax.axis("off")
    fig.suptitle(f"Horizontal JRC2018F plane {y} ({2 * y} um), fly's left lobe.\nImage left = fly's left, top = anterior. "
                 "Outlines: LO, LP, MED.", color="white", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png = os.path.join(root, "figures", f"{a.name}.png")
    fig.savefig(png, dpi=130, facecolor="black")
    plt.close(fig)
    print(f"plane {y}, crop rows {y0}:{y1}, cols {x0}:{x1}\n{png}")


if __name__ == "__main__":
    main()
