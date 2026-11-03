"""Atlas-style overview of the new template: ALL pulled-back JRC2018F neuropils as semi-transparent fills with thin
outlines on the depth-normalised meanbrain; 6 coronal planes (anterior -> posterior), 1 horizontal, 1 sagittal.

    python atlas_overview.py --config config_local.json [--run withOL_fx1]

One colour per region, shared by its L/R pair (key regions keep the colours of the slide figures). Fills are
clipped to the meanbrain brain mask (--mask; default the Li mask that includes the optic lobes). ~12 key regions are named once each (in the coronal plane where they are
largest, both sides). Fly's left on the left (meanbrain axis0 -> R, confirmed by the template's author).
Writes atlas_overview_<run>.png/.pdf.
"""
import argparse
import csv
import os
import sys

import ants
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from skimage import segmentation  # noqa: E402
from slide_figure import bbox2, tags  # noqa: E402

TITLE = "New-line template (YS300YS500) with JRC2018F regions (provisional)"
# base name -> fixed colour (same as the slide figures for the key regions)
FIXED = {"AL": "#ff7f0e", "MB_ML": "#e377c2", "MB_VL": "#e377c2", "MB_PED": "#e377c2", "EB": "#ffff33",
         "FB": "#17becf", "MED": "#2ca02c", "LO": "#d62728", "LP": "#9467bd"}
# display name -> base names (named in the figure)
KEY = {"AL": ["AL"], "MB": ["MB_ML", "MB_VL", "MB_PED"], "CA": ["MB_CA"], "EB": ["EB"], "FB": ["FB"], "PB": ["PB"],
       "MED": ["MED"], "LO": ["LO"], "LP": ["LP"], "LH": ["LH"], "SMP": ["SMP"], "GNG": ["GNG"], "AVLP": ["AVLP"]}


def base(name):
    return name[:-2] if name.endswith(("_L", "_R")) else name


def palette(names):
    bases = sorted({base(n) for n in names.values()} - set(FIXED))
    cmap = [plt.get_cmap("tab20")(i) for i in range(20)] + [plt.get_cmap("tab20b")(i) for i in range(20)] + \
           [plt.get_cmap("Set3")(i) for i in range(12)]
    fixed_rgb = [mcolors.to_rgb(c) for c in FIXED.values()]
    cmap = [c for c in cmap if min(np.abs(np.array(c[:3]) - f).sum() for f in fixed_rgb) > 0.25]
    col = {b: mcolors.to_rgb(cmap[i % len(cmap)]) for i, b in enumerate(bases)}
    col.update({b: mcolors.to_rgb(c) for b, c in FIXED.items()})
    return {i: col[base(n)] for i, n in names.items()}


def overlay(ax, img2, lab2, cols, alpha=0.38):
    ax.imshow(img2, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    rgba = np.zeros(lab2.shape + (4,))
    for i, c in cols.items():
        m = lab2 == i
        if m.any():
            rgba[m, :3], rgba[m, 3] = c, alpha
    ax.imshow(rgba, interpolation="nearest")
    b = segmentation.find_boundaries(lab2, mode="inner") & (lab2 > 0)
    edge = np.zeros(lab2.shape + (4,))
    for i, c in cols.items():
        m = b & (lab2 == i)
        edge[m, :3], edge[m, 3] = c, 0.95
    ax.imshow(edge, interpolation="nearest")


def name_regions(ax, lab2, ids_by_key, cols, fontsize=13):
    for key, (idsets, c) in ids_by_key.items():
        for ids in idsets:
            m = np.isin(lab2, ids)
            if m.sum() < 30:
                continue
            yy, xx = np.nonzero(m)
            ax.text(xx.mean(), yy.mean(), key, color="white", fontsize=fontsize, fontweight="bold", ha="center",
                    va="center", path_effects=[pe.withStroke(linewidth=3, foreground="black")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="step-4 run (default: the chosen bridge, bridge_CHOSEN.json)")
    ap.add_argument("--mask", default="meanbrain_brainmask_2um_withOL.nii.gz",
                    help="meanbrain brain mask the fills are clipped to (default: Li mask incl. the optic lobes, from "
                         "optic_coverage_check.py; meanbrain_brainmask_2um.nii.gz = step-1 Otsu mask)")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    a.run = a.run or C.chosen_run(out)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    names = {int(r["id"]): r["name"] for r in csv.DictReader(open(o("jrc2018f_neuropil_label_names.csv")))}
    mb = C._norm(ants.image_read(o("meanbrain_2um_depthnorm.nii.gz")).numpy(), (1, 99.7))
    mask = ants.image_read(o(a.mask)).numpy() > 0
    lab = np.rint(ants.image_read(o(f"jrc_labels_in_meanbrain_{a.run}.nii.gz")).numpy()).astype(np.int32)
    lab[~mask] = 0
    cols = palette(names)
    mirror = cfg.get("step5", {}).get("moving_axis0_toward", "R") == "L"
    # key regions: id sets per side
    ids_by_key = {}
    for k, bases in KEY.items():
        sides = {}
        for i, n in names.items():
            if base(n) in bases:
                sides.setdefault(n[-1] if n.endswith(("_L", "_R")) else "M", []).append(i)
        ids_by_key[k] = (list(sides.values()), None)

    bb = bbox2(mask)
    z_any = np.nonzero((lab > 0).any((0, 1)))[0]
    z0, z1 = z_any.min(), z_any.max()
    zs = [int(round(z1 - f * (z1 - z0))) for f in (0.10, 0.25, 0.40, 0.55, 0.70, 0.85)]   # axis2 high = anterior

    def cor(arr, z):
        s = arr[bb[0], bb[1], z].T
        return s[:, ::-1] if mirror else s

    # which coronal panel names each key region (largest area among the 6)
    where = {k: int(np.argmax([np.isin(lab[:, :, z], sum(v[0], [])).sum() for z in zs])) for k, v in ids_by_key.items()}

    w = bb[0].stop - bb[0].start
    h = bb[1].stop - bb[1].start
    nz = (z1 + 4) - max(z0 - 3, 0)
    W = 26
    cor_h = (W * 0.98 / 3) * h / w           # inches per coronal row
    bot_h = (W * 0.98 / 2) * nz / w          # horizontal panel height (sagittal shrinks to fit)
    gap, top_pad, bot_pad = 0.75, 1.3, 0.45
    H = 2 * cor_h + bot_h + 3 * gap + top_pad + bot_pad
    fig = plt.figure(figsize=(W, H), facecolor="black")
    gs = fig.add_gridspec(3, 6, height_ratios=[cor_h, cor_h, bot_h], hspace=gap / ((2 * cor_h + bot_h) / 3),
                          wspace=0.04, left=0.01, right=0.99, top=1 - top_pad / H, bottom=bot_pad / H)
    for n, z in enumerate(zs):
        ax = fig.add_subplot(gs[n // 3, 2 * (n % 3):2 * (n % 3) + 2])
        overlay(ax, cor(mb, z), cor(lab, z), cols)
        name_regions(ax, cor(lab, z), {k: v for k, v in ids_by_key.items() if where[k] == n}, cols)
        tags(ax, "L", "R")
        ax.set_title(f"coronal {n + 1}/6 ({'anterior' if n == 0 else 'posterior' if n == 5 else ''})".replace(" ()", ""),
                     color="white", fontsize=18, pad=4)
        ax.axis("off")
    # horizontal through the EB/MB level (axis1), anterior up
    y = int(np.argwhere(np.isin(lab, sum(ids_by_key["EB"][0] + ids_by_key["MB"][0], [])))[:, 1].mean())
    zr = slice(max(z0 - 3, 0), z1 + 4)
    hor = lambda arr: (arr[bb[0], y, zr].T[::-1])[:, ::-1] if mirror else arr[bb[0], y, zr].T[::-1]  # noqa: E731
    ax = fig.add_subplot(gs[2, 0:3])
    overlay(ax, hor(mb), hor(lab), cols)
    name_regions(ax, hor(lab), {k: ids_by_key[k] for k in ("AL", "MB", "EB", "FB", "MED", "LO", "LH")}, cols, 12)
    tags(ax, "L", "R")
    ax.text(0.5, 0.99, "A", transform=ax.transAxes, color="white", fontsize=16, fontweight="bold", ha="center", va="top")
    ax.set_title("horizontal (anterior up)", color="white", fontsize=18, pad=4)
    ax.axis("off")
    # sagittal through the right AL / MB (axis0), anterior left, dorsal up
    xr = [i for i in ids_by_key["AL"][0] if names[i[0]].endswith("_R")][0]
    x = int(np.argwhere(np.isin(lab, xr))[:, 0].mean())
    sag = lambda arr: arr[x, bb[1], zr][:, ::-1]  # noqa: E731  (axis2 high = anterior -> left)
    ax = fig.add_subplot(gs[2, 3:6])
    overlay(ax, sag(mb), sag(lab), cols)
    name_regions(ax, sag(lab), {k: ids_by_key[k] for k in ("AL", "MB", "CA", "FB", "SMP", "GNG", "LH")}, cols, 12)
    ax.text(0.01, 0.99, "A", transform=ax.transAxes, color="white", fontsize=16, fontweight="bold", va="top")
    ax.text(0.99, 0.99, "P", transform=ax.transAxes, color="white", fontsize=16, fontweight="bold", va="top", ha="right")
    ax.set_title("sagittal through the right AL (anterior left, dorsal up)", color="white", fontsize=18, pad=4)
    ax.axis("off")
    fig.suptitle(TITLE, color="white", fontsize=28, y=0.985)
    fig.text(0.99, 0.003, f"JRC2018F neuropils pulled back via the {a.run} bridge (affine+SyN), clipped to the meanbrain "
             "brain mask (incl. optic lobes); same colour for L/R pairs", color="#aaaaaa", fontsize=12, ha="right",
             va="bottom")
    png, pdf = o(f"atlas_overview_{a.run}.png"), o(f"atlas_overview_{a.run}.pdf")
    fig.savefig(png, dpi=200, facecolor="black")
    fig.savefig(pdf, facecolor="black")
    plt.close(fig)
    C.update_manifest(out, "step14_atlas_overview", params={"run": a.run, "coronal_axis2": zs, "horizontal_axis1": y,
                                                            "sagittal_axis0": x, "named": list(KEY)},
                      files={os.path.basename(png): "Atlas overview: all pulled-back JRC2018F neuropils as fills + thin "
                                                    "outlines on the depth-normalised meanbrain; 6 coronal (A->P), 1 "
                                                    "horizontal, 1 sagittal; key regions named; +pdf."},
                      notes=[f"Fills clipped to {a.mask}. Key regions named once (coronal plane of largest "
                             "area). Colours: one per region, shared by L/R pairs; key regions as in the slide figures."])
    print(png, zs, y, x)


if __name__ == "__main__":
    main()
