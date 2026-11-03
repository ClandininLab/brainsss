"""One summary figure for a slide: pulled-back JRC2018F outlines on the meanbrain (top) and JRC2018F (green)
with the SyN-warped meanbrain (magenta) (bottom), at 4 coronal levels (AL, MB lobes, EB/FB, LO/LP).

    python slide_figure.py --config config_local.json --run withOL_fx1

Levels are the planes (axis2) of maximal cross-section of AL, MB lobes, EB and LP, computed separately in each space (pulled-back
labels for the meanbrain, JRC labels for JRC), so a column shows the same structures, not the same physical plane
(the in-vivo brain is pitched ~33 deg relative to JRC). Both rows are displayed with the fly's left on the left
(the JRC row is mirrored for display; its native axis0 runs toward the fly's left). Writes
slide_bridge_<run>.png and .pdf in the output folder.
"""
import argparse
import json
import os
import sys

import ants
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from step5_qc import GROUPS  # noqa: E402  (same colours as the QC figures)

# (column title, groups whose maximal cross-section picks the plane). EB and LP rather than EB+FB and LO+LP:
# in the pitched in-vivo brain the combined centroids land within 2 planes of each other.
LEVELS = [("AL", ["AL"]), ("MB lobes", ["MB lobes"]), ("EB / FB", ["EB"]), ("LO / LP", ["LP"])]
SHOW = ["AL", "MB lobes", "EB", "FB", "MED", "LO", "LP"]
SHORT = {"MB lobes": "MB"}
# ids per side for the in-plane text labels (one label per side for bilateral groups)
SIDES = {"AL": [[24], [70]], "MB lobes": [[17, 18, 19], [64, 65, 66]], "EB": [[23]], "FB": [[26]],
         "MED": [[25], [71]], "LO": [[3], [53]], "LP": [[22], [69]]}
TITLE = "YS300YS500 meanbrain → JRC2018F (provisional)"


def level_planes(lab, low_index_is_anterior):
    """Plane (axis2) of maximal cross-section of each level's groups."""
    zs = []
    for name, groups in LEVELS:
        ids = sum((GROUPS[g][0] for g in groups), [])
        zs.append((name, int(np.isin(lab, ids).sum((0, 1)).argmax())))
    return sorted(zs, key=lambda t: t[1], reverse=not low_index_is_anterior)   # anterior first


def bbox2(mask, pad=4):
    idx = np.argwhere(mask.any(2))
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape[:2])
    return slice(lo[0], hi[0]), slice(lo[1], hi[1])


def panel(arr, z, bb, mirror, norm=False):
    a = arr[bb[0], bb[1], z].T            # rows = axis1 (dorsal up), cols = axis0
    a = a[:, ::-1] if mirror else a
    return C._norm(a, (1, 99.7)) if norm else a   # per-panel contrast (anterior planes are dim otherwise)


def outlines(ax, sl):
    placed = []
    for g in SHOW:
        ids, col = GROUPS[g]
        for side in SIDES[g]:
            m = np.isin(sl, side)
            if m.sum() < 6:
                continue
            ax.contour(m.astype(float), [0.5], colors=[col], linewidths=2.0)
            yy, xx = np.nonzero(m)
            if m.sum() > 25:
                x, y = xx.mean(), yy.mean()
                if any(abs(x - px) < 22 and abs(y - py) < 10 for px, py in placed):
                    y = yy.max() + 7          # collides with an earlier label: put it just below this region
                placed.append((x, y))
                ax.text(x, y, SHORT.get(g, g), color=col, fontsize=13, fontweight="bold",
                        ha="center", va="center", path_effects=[pe.withStroke(linewidth=3, foreground="black")])


def tags(ax, left, right):
    kw = dict(transform=ax.transAxes, color="white", fontsize=17, fontweight="bold", va="top",
              path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    ax.text(0.015, 0.98, left, ha="left", **kw)
    ax.text(0.985, 0.98, right, ha="right", **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="step-4 run (default: the chosen bridge, bridge_CHOSEN.json)")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    a.run = a.run or C.chosen_run(out)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    rd = lambda n: ants.image_read(o(n)).numpy()  # noqa: E731

    mb = rd("meanbrain_2um_depthnorm.nii.gz")
    lab_mb = np.rint(rd(f"jrc_labels_in_meanbrain_{a.run}.nii.gz")).astype(np.uint8)
    mb_mask = rd("meanbrain_brainmask_trimmed_2um.nii.gz") > 0
    jrc = rd("jrc2018f_2um_stripped.nii.gz")
    warped = rd(f"meanbrain_in_jrc_syn_{a.run}.nii.gz")
    lab_j = rd("jrc2018f_neuropil_labels_2um.nii.gz").astype(np.uint8)
    j_mask = rd("jrc2018f_brainmask_2um.nii.gz") > 0

    # display orientation: fly's left on the left in both rows
    mov_toward = cfg.get("step5", {}).get("moving_axis0_toward", "R")
    jrc_toward = json.load(open(o("params_step1.json")))["labels"]["jrc_axis0_toward_by_labels"]
    mirror_mb, mirror_j = mov_toward == "L", jrc_toward == "L"

    # meanbrain axis2 runs P->A (higher = anterior); JRC axis2 runs A->P
    zs_mb = level_planes(lab_mb, low_index_is_anterior=False)
    zs_j = level_planes(lab_j, low_index_is_anterior=True)
    bb_mb, bb_j = bbox2(mb_mask), bbox2(j_mask)

    ncol = len(LEVELS)
    w_mb = bb_mb[0].stop - bb_mb[0].start
    h_mb = bb_mb[1].stop - bb_mb[1].start
    w_j = bb_j[0].stop - bb_j[0].start
    h_j = bb_j[1].stop - bb_j[1].start
    fig = plt.figure(figsize=(26, 26 / ncol * (h_mb / w_mb + h_j / w_j) + 2.6), facecolor="black")
    gs = fig.add_gridspec(2, ncol, height_ratios=[h_mb / w_mb, h_j / w_j], hspace=0.10, wspace=0.03,
                          left=0.045, right=0.995, top=0.88, bottom=0.10)
    for c in range(ncol):
        name, z = zs_mb[c]
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(panel(mb, z, bb_mb, mirror_mb, norm=True), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        outlines(ax, panel(lab_mb, z, bb_mb, mirror_mb))
        tags(ax, "L", "R")
        ax.set_title(f"{name} level", color="white", fontsize=20, pad=6)
        ax.axis("off")
        if c == 0:
            ax.text(-0.03, 0.5, "meanbrain +\nJRC outlines", transform=ax.transAxes, rotation=90, color="white",
                    fontsize=17, ha="right", va="center")

        name_j, zj = zs_j[c]
        assert name_j == name, (zs_mb, zs_j)
        ax = fig.add_subplot(gs[1, c])
        pw, pj = panel(warped, zj, bb_j, mirror_j, norm=True), panel(jrc, zj, bb_j, mirror_j, norm=True)
        rgb = np.stack([pw, pj, pw], -1)
        ax.imshow(rgb, interpolation="bilinear")
        tags(ax, "L", "R")
        ax.axis("off")
        if c == 0:
            ax.text(-0.03, 0.5, "JRC2018F space", transform=ax.transAxes, rotation=90, color="white",
                    fontsize=17, ha="right", va="center")

    fig.suptitle(TITLE, color="white", fontsize=28, y=0.985)
    handles = [plt.matplotlib.lines.Line2D([], [], color=GROUPS[g][1], lw=4, label=g) for g in SHOW]
    handles += [plt.matplotlib.patches.Patch(color="#00ff00", label="JRC2018F"),
                plt.matplotlib.patches.Patch(color="#ff00ff", label="meanbrain after SyN")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor="white",
               fontsize=16, handlelength=1.6, columnspacing=1.4)
    png, pdf = o(f"slide_bridge_{a.run}.png"), o(f"slide_bridge_{a.run}.pdf")
    fig.savefig(png, dpi=200, facecolor="black")
    fig.savefig(pdf, facecolor="black")
    plt.close(fig)
    print("planes meanbrain:", zs_mb, " JRC:", zs_j)
    C.update_manifest(out, "step8_slide_figure", params={"run": a.run, "planes_meanbrain_axis2": zs_mb,
                                                         "planes_jrc_axis2": zs_j},
                      files={os.path.basename(png): f"Slide figure ({a.run}): top, pulled-back AL/MB lobes/EB/FB/MED/LO/LP "
                                                    "outlines on the depth-normalised meanbrain at 4 levels; bottom, "
                                                    "JRC2018F (green) + SyN-warped meanbrain (magenta) at the matching "
                                                    "levels. Fly's left on the left in both rows.",
                             os.path.basename(pdf): "Same figure as PDF."},
                      notes=["Each column shows the same structures, not the same physical plane: levels are the "
                             "max-cross-section planes of AL, MB lobes, EB and LP, computed in each space (the in-vivo brain is pitched relative to JRC).",
                             "JRC row mirrored for display so both rows show the fly's left on the left.",
                             "Contrast is normalised per panel (1-99.7 percentile), for display only."])
    return png


if __name__ == "__main__":
    main()
