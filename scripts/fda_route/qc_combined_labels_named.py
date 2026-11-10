"""Labelled QC of meanbrain_combined_labels: the same coronal planes with each region's name at its centre, plus zoom crops (left and right side by side,
same scale). Reads the combined labels (never writes them); writes <meanbrain_combined_labels>/qc_named/.

    python qc_combined_labels_named.py --config config_synthmorph.json

Name position: on each plane, the point of the region's largest 2D piece farthest from its border (inside the region even for curved shapes).
Crops (CROPS below): a box on the fly's left and its mirror about the midline (midline_x_um from combine_report.json); the fly's right is shown on screen
left, as in Slicer. Table: regions with >= MIN_AREA_UM2 in either crop on that plane; L/R volume ratio in the combined labels (1 um grid) and in
JRC2018F (n_vox_2um of jrc2018f_neuropil_label_names.csv).
"""
import argparse
import csv
import json
import os
import sys

import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG_Z = [40, 110, 180]
# name: (z, centre x on the fly's left, centre y, half width, half height), um
CROPS = {"a_z40_lower_central": (40, 250, 150, 45, 45), "b_z110_dorsal_bright": (110, 225, 70, 50, 45)}
MIN_AREA_UM2 = 10
OUTLINE = [pe.withStroke(linewidth=2.2, foreground="black")]


def edges(sl):
    e = np.zeros(sl.shape, bool)
    d0, d1 = np.diff(sl, axis=0) != 0, np.diff(sl, axis=1) != 0
    e[:-1] |= d0
    e[1:] |= d0
    e[:, :-1] |= d1
    e[:, 1:] |= d1
    return e & ((sl > 0) | ndi.binary_dilation(sl > 0))


def centres(sl):
    out = {}
    for k in np.unique(sl):
        if k == 0:
            continue
        cc, n = ndi.label(sl == k)
        big = cc == (int(np.argmax(np.bincount(cc.ravel())[1:])) + 1)
        dt = ndi.distance_transform_edt(np.pad(big, 1))[1:-1, 1:-1]
        out[int(k)] = np.unravel_index(int(np.argmax(dt)), sl.shape)
    return out


def background(ax, nat, z, sp, box):
    img = np.asarray(nat[:, :, z]).astype(np.float32)
    x0, x1, y0, y1 = box
    sel = img[int(x0 / sp):int(x1 / sp) + 1, int(y0 / sp):int(y1 / sp) + 1]
    lo, hi = np.percentile(sel, (1, 99.8))
    ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", extent=(-sp / 2, sp * (img.shape[0] - 0.5), sp * (img.shape[1] - 0.5), -sp / 2))


def draw_labels(ax, sl, lut, drawn_col, box, fs, lw_drawn):
    nx, ny = sl.shape
    rgba = np.zeros(sl.shape + (4,), np.float32)
    cen_sl = np.where(np.isin(sl, list(drawn_col)), 0, sl)
    rgba[edges(cen_sl)] = (1, 1, 1, 0.8)
    ax.imshow(np.transpose(rgba, (1, 0, 2)), interpolation="nearest", extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
    for k, c in drawn_col.items():
        m = sl == k
        if m.any():
            ax.contour(np.arange(nx), np.arange(ny), m.astype(float).T, levels=[0.5], colors=[c], linewidths=lw_drawn)
    x0, x1, y0, y1 = box
    for k, (x, y) in centres(sl).items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            ax.text(x, y, lut[k]["name"], color=drawn_col.get(k, "white"), fontsize=fs, ha="center", va="center", path_effects=OUTLINE)
    ax.set_xlim(x1, x0)        # fly's left (low x) on screen right, as in Slicer
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    work = os.path.dirname(absp("synthmorph_outdir"))
    d = os.path.join(work, "meanbrain_combined_labels")
    out = os.path.join(d, "qc_named")
    os.makedirs(out, exist_ok=True)
    comb = np.asarray(nib.load(os.path.join(d, "meanbrain_combined_labels.nii.gz")).dataobj).astype(np.int32)
    lut = {int(r["id"]): r for r in csv.DictReader(open(os.path.join(d, "meanbrain_combined_labels_lut.csv")))}
    rep = json.load(open(os.path.join(d, "combine_report.json")))
    mid = float(rep["midline_x_um"])
    plan = json.load(open(os.path.join(work, "meanbrain_lobe_drawing", "lobe_planes.json")))
    seg_col = {s["name"]: s["colour"] for s in plan["segments"]}
    name_id = {r["name"]: k for k, r in lut.items()}
    drawn_col = {name_id[n]: c for n, c in seg_col.items()}
    nat_im = nib.load(plan["native"])
    nat, sp = nat_im.dataobj, float(nat_im.header.get_zooms()[0])
    jrc = {r["name"]: int(r["n_vox_2um"]) for r in csv.DictReader(open(F.bridge(cfg, "jrc2018f_neuropil_label_names.csv")))}
    vol = {r["name"]: int(r["volume_um3"]) for r in lut.values()}

    # ---- full planes with names
    nx, ny = comb.shape[:2]
    xs, ys = np.nonzero((comb > 0).any(2))
    box = (max(xs.min() - 10, 0), min(xs.max() + 10, nx - 1), max(ys.min() - 10, 0), min(ys.max() + 10, ny - 1))
    pw = 16.0
    ph = pw * (box[3] - box[2]) / (box[1] - box[0])
    fig_h = len(FIG_Z) * (ph + 0.35) + 1.0
    fig = plt.figure(figsize=(pw + 0.3, fig_h), facecolor="black")
    gs = fig.add_gridspec(len(FIG_Z), 1, left=0.01, right=0.99, top=1 - 0.7 / fig_h, bottom=0.2 / fig_h, hspace=0.1)
    for r, z in enumerate(FIG_Z):
        ax = fig.add_subplot(gs[r])
        background(ax, nat, z, sp, box)
        draw_labels(ax, comb[:, :, z], lut, drawn_col, box, 6.5, 1.6)
        ax.set_title(f"z = {z} um", color="white", fontsize=11, pad=3)
        for nm, (zc, cx, cy, hw, hh) in CROPS.items():
            if zc == z:
                for x in (cx, 2 * mid - cx):
                    ax.add_patch(plt.Rectangle((x - hw, cy - hh), 2 * hw, 2 * hh, fill=False, ec="cyan", lw=1.2, ls="--"))
                ax.text(2 * mid - cx, cy - hh - 3, f"({nm[0]})", color="cyan", fontsize=10, ha="center", va="bottom", path_effects=OUTLINE)
                ax.text(cx, cy - hh - 3, f"({nm[0]})", color="cyan", fontsize=10, ha="center", va="bottom", path_effects=OUTLINE)
    fig.suptitle("Combined labels with names at each region's centre on the plane (native meanbrain, 1-99.8 percentile). Coloured: drawn optic lobes; "
                 "white: JRC central labels. Fly's left on screen right. Cyan boxes: zoom crops.", color="white", fontsize=10.5, y=1 - 0.1 / fig_h, va="top")
    fig.savefig(os.path.join(out, "qc_combined_labels_named.png"), dpi=150, facecolor="black")
    plt.close(fig)

    # ---- crops
    table = []
    for nm, (z, cx, cy, hw, hh) in CROPS.items():
        fig = plt.figure(figsize=(12.6, 12.6 * hh / hw / 2 + 0.9), facecolor="black")
        gs = fig.add_gridspec(1, 2, left=0.01, right=0.99, top=0.9, bottom=0.03, wspace=0.03)
        present = set()
        for c, (side, x) in enumerate((("R", 2 * mid - cx), ("L", cx))):     # fly's right on screen left
            b = (x - hw, x + hw, cy - hh, cy + hh)
            ax = fig.add_subplot(gs[c])
            background(ax, nat, z, sp, b)
            draw_labels(ax, comb[:, :, z], lut, drawn_col, b, 10, 2.2)
            ax.set_title(f"{'Right' if side == 'R' else 'Left'} side, x {b[0]:.0f}-{b[1]:.0f}, y {b[2]:.0f}-{b[3]:.0f} um", color="white", fontsize=10.5, pad=3)
            if c == 0:
                ax.plot([b[1] - 4, b[1] - 24], [b[3] - 4, b[3] - 4], color="white", lw=2)
                ax.text(b[1] - 14, b[3] - 6, "20 um", color="white", fontsize=9, ha="center", va="bottom", path_effects=OUTLINE)
            sub = comb[int(round(b[0])):int(round(b[1])) + 1, int(round(b[2])):int(round(b[3])) + 1, z]
            for k, n in zip(*np.unique(sub, return_counts=True)):
                if k and n >= MIN_AREA_UM2:
                    present.add(lut[int(k)]["name"])
        fig.suptitle(f"({nm[0]}) z = {z} um, same scale both sides; crops mirrored about the midline x = {mid:.1f} um", color="white", fontsize=11, y=0.97)
        fig.savefig(os.path.join(out, f"zoom_{nm}.png"), dpi=150, facecolor="black")
        plt.close(fig)
        bases = sorted({p[:-2] if p[-2:] in ("_L", "_R") else p for p in present})
        for bnm in bases:
            row = {"crop": nm, "z_um": z, "region": bnm}
            if bnm + "_L" in vol:
                vl, vr = vol[bnm + "_L"], vol[bnm + "_R"]
                jl, jr = jrc[bnm + "_L"], jrc[bnm + "_R"]
                row.update({"area_in_crop_L_um2": int((comb[int(cx - hw):int(cx + hw) + 1, int(cy - hh):int(cy + hh) + 1, z] == name_id[bnm + "_L"]).sum()),
                            "area_in_crop_R_um2": int((comb[int(2 * mid - cx - hw):int(2 * mid - cx + hw) + 1, int(cy - hh):int(cy + hh) + 1, z]
                                                       == name_id[bnm + "_R"]).sum()),
                            "meanbrain_L_um3": vl, "meanbrain_R_um3": vr, "meanbrain_L_over_R": round(vl / vr, 3),
                            "jrc2018f_L_vox2um": jl, "jrc2018f_R_vox2um": jr, "jrc2018f_L_over_R": round(jl / jr, 3)})
            else:
                row["note"] = "unpaired"
            table.append(row)
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(os.path.join(out, "crop_regions_lr.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
