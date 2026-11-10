"""Follow-up on the s07 central check, FDA space, masked labels. No new registration.

    python synthmorph_central_followup.py --config config_synthmorph.json

Writes <synthmorph_outdir>/central_check_s07_followup/:
  sagittal_FDA_s07_ventral_anterior.png   rows FDA, s07; columns left AL/AVLP plane, midline, right AL/AVLP plane.
  offsets_flagged_30um.csv                the regions flagged in central_check_s07/offsets_central_regions.csv, searched to +/-30 um.

Planes. Midline: mean x centroid of EB, FB, PB and GNG, rounded to the FDA 2 um grid. AL/AVLP plane of a side: the 2 um grid plane with the largest min(area AL, area AVLP) of that side.
Crop: bounding box in (y, z) of GNG, SAD, AMMC, AL and AVLP on the three planes + 12 um, same for all panels. Display: 1-99.5 percentile per panel inside the crop.
Search. Same patch, images and gradient NCC as the +/-16 um table; the patch is read from that table, so the FDA reference is unchanged. Exhaustive integer search, +/-15 voxels per axis.
A shift that moves part of the patch off the FDA grid is scored on the part still on the grid; overlap_pct_at_best is that part. at_search_limit: any axis at +/-30 um.
best_within_16um repeats the exhaustive search inside +/-16 um as a check against the earlier table, which used the coarse (2 voxel) then fine search.
"""
import argparse
import ast
import csv
import itertools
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
R_OLD, R_NEW = 8, 15
FOCUS = ("GNG", "SAD", "AMMC_L", "AMMC_R", "AL_L", "AL_R", "AVLP_L", "AVLP_R")
MIN_NAME_UM2 = 300


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / d) if d > 0 else -2.0


def score(J, T, sel, s):
    """NCC of J[sel] with T[sel + s] on the part of the shifted patch that stays on the grid; returns NCC and the overlap fraction."""
    jsl, tsl, kept, total = [], [], 1, 1
    for q, o, n in zip(sel, s, J.shape):
        lo, hi = max(q.start + o, 0), min(q.stop + o, n)
        if hi <= lo:
            return -2.0, 0.0
        jsl.append(slice(lo - o, hi - o))
        tsl.append(slice(lo, hi))
        kept *= hi - lo
        total *= q.stop - q.start
    return ncc(J[tuple(jsl)].ravel(), T[tuple(tsl)].ravel()), kept / total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--figure-only", action="store_true", help="rebuild the figure, skip the search")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "central_check_s07_followup")
    os.makedirs(out, exist_ok=True)
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    fda = F.fda_2um(cfg).numpy()
    s07 = ants.image_read(os.path.join(root, "s07", "meanbrain_depthnorm_in_fda.nii.gz")).numpy()
    us, ys, zs = (lo[i] + np.arange(L.shape[i]) * G for i in range(3))

    # ---- figure
    def x_centroid(n):
        return float(us[np.nonzero(L == ids[n])[0]].mean())

    mid_x = np.mean([x_centroid(n) for n in ("EB", "FB", "PB", "GNG")])
    mid = float(np.rint(mid_x / GRID_UM) * GRID_UM)
    grid_x = np.arange(0, fda.shape[0]) * GRID_UM
    grid_x = grid_x[(grid_x >= us[0]) & (grid_x <= us[-1])]
    ix = lambda x: int(round((x - lo[0]) / G))  # noqa: E731

    def side_plane(s):
        al, av = (L == ids[f"AL_{s}"]).sum((1, 2)), (L == ids[f"AVLP_{s}"]).sum((1, 2))
        v = [min(al[ix(x)], av[ix(x)]) for x in grid_x]
        return float(grid_x[int(np.argmax(v))])

    cols = [(f"Fly's left, AL/AVLP plane", side_plane("L")), ("Midline", mid), ("Fly's right, AL/AVLP plane", side_plane("R"))]
    print("midline centroid x", round(mid_x, 2), "planes", cols, flush=True)
    focus_ids = [ids[n] for n in FOCUS]
    pts = np.concatenate([np.argwhere(np.isin(L[ix(x), :, :], focus_ids)) for _, x in cols])
    y0, y1 = max(ys[pts[:, 0].min()] - 12, 0.0), min(ys[pts[:, 0].max()] + 12, GRID_UM * (fda.shape[1] - 1))
    z0, z1 = max(zs[pts[:, 1].min()] - 12, 0.0), min(zs[pts[:, 1].max()] + 12, GRID_UM * (fda.shape[2] - 1))
    print("crop y", y0, y1, "z", z0, z1)
    for title, x in cols:
        sl = L[ix(x), :, :]
        print(title, "x", x, "area um2", {n: int((sl == ids[n]).sum()) for n in FOCUS + ("PRW", "FLA_L", "FLA_R", "IVLP_L", "IVLP_R")}, flush=True)
    panel_h = 6.6
    panel_w = panel_h * (z1 - z0) / (y1 - y0)
    fig_w, fig_h = panel_w * 3 + 1.0, panel_h * 2 + 1.25
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="black")
    gs = fig.add_gridspec(2, 3, left=0.8 / fig_w, right=0.995, top=1 - 1.0 / fig_h, bottom=0.2 / fig_h, wspace=0.02, hspace=0.02)
    i0, i1, j0, j1 = int(y0 / GRID_UM), int(y1 / GRID_UM) + 1, int(z0 / GRID_UM), int(z1 / GRID_UM) + 1
    for c, (title, x) in enumerate(cols):
        sl = L[ix(x), :, :]
        k = int(round(x / GRID_UM))
        for r, (label, img) in enumerate((("FDA", fda), ("s07", s07))):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            arr = img[k, :, :]
            crop = arr[i0:i1, j0:j1]
            good = crop[crop > 0]
            lim = np.percentile(good, (1, 99.5)) if good.size else (0, 1)
            ax.imshow(arr, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="bilinear", extent=(-1, GRID_UM * arr.shape[1] - 1, GRID_UM * arr.shape[0] - 1, -1))
            for i in np.unique(sl):
                if i == 0:
                    continue
                m = sl == i
                ax.contour(zs, ys, m.astype(float), levels=[0.5], colors="yellow", linewidths=0.8)
                if r == 0 and m.sum() >= MIN_NAME_UM2:
                    dt = ndi.distance_transform_edt(m)
                    a0, a1 = np.unravel_index(np.argmax(dt), dt.shape)
                    if z0 < zs[a1] < z1 and y0 < ys[a0] < y1:
                        ax.text(zs[a1], ys[a0], names[int(i)], color="yellow", fontsize=8.5, ha="center", va="center")
            ax.set_xlim(z0, z1)    # anterior on the left
            ax.set_ylim(y1, y0)    # dorsal up
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"{title}, x = {x:.0f} um", color="white", fontsize=13, pad=4)
            if c == 0:
                ax.text(-0.02, 0.5, label, color="white", fontsize=14, transform=ax.transAxes, ha="right", va="center")
                if r == 1:
                    ax.plot([z0 + 6, z0 + 56], [y1 - 6, y1 - 6], color="white", lw=2.4)
                    ax.text(z0 + 31, y1 - 10, "50 um", color="white", fontsize=10, ha="center", va="bottom")
    fig.suptitle("Ventral-anterior brain, sagittal planes in published FDA space; anterior left, dorsal up.\n"
                 "Yellow: JRC2018F outlines (published bridge with the lobe mask). 1-99.5 percentile display per panel.",
                 color="white", fontsize=12.5, y=1 - 0.1 / fig_h)
    png = os.path.join(out, "sagittal_FDA_s07_ventral_anterior.png")
    fig.savefig(png, dpi=170, facecolor="black")
    plt.close(fig)
    print(png, flush=True)
    for title, x in cols:
        k = int(round(x / GRID_UM))
        for label, img in (("FDA", fda), ("s07", s07)):
            print(title, label, "zero voxels in crop %", round(float((img[k, i0:i1, j0:j1] == 0).mean() * 100), 1), end="; ")
        sl = L[ix(x), :, :]
        yy, zz = np.nonzero(sl == ids["GNG"])
        yi, zi = np.rint(ys[yy] / GRID_UM).astype(int), np.rint(zs[zz] / GRID_UM).astype(int)
        print("inside GNG outline, zero %: FDA", round(float((fda[k, yi, zi] == 0).mean() * 100), 1), "s07", round(float((s07[k, yi, zi] == 0).mean() * 100), 1), flush=True)
    if a.figure_only:
        return

    # ---- search
    old = list(csv.DictReader(open(os.path.join(root, "central_check_s07", "offsets_central_regions.csv"))))
    flagged = [r for r in old if r["flag_gt_10um"] == "FLAG"]
    J, T = F.gradmag(fda, 1.0), F.gradmag(s07, 0.5)
    rows = []
    for r in flagged:
        name = r["region"]
        sel = tuple(slice(p, q) for p, q in ast.literal_eval(r["patch_vox"]))
        best, bs, bo = -3.0, None, 0.0
        best16, bs16 = -3.0, None
        for s in itertools.product(range(-R_NEW, R_NEW + 1), repeat=3):
            v, ov = score(J, T, sel, s)
            if v > best:
                best, bs, bo = v, s, ov
            if max(abs(q) for q in s) <= R_OLD and v > best16:
                best16, bs16 = v, s
        bs_a, bs16_a = np.array(bs), np.array(bs16)
        side = name[-1] if name[-2:] in ("_L", "_R") else "M"
        lat, ven, ant = F.anat(bs_a, side)
        dist, d16 = round(float(np.linalg.norm(bs_a * GRID_UM)), 1), round(float(np.linalg.norm(bs16_a * GRID_UM)), 1)
        rows.append({"region": name, "offset_16um_table": float(r["offset_um"]), "at_limit_16um_table": r["at_search_limit"], "offset_30um": dist, "lateral_um": lat, "ventral_um": ven, "anterior_um": ant,
                     "ncc_at_0": round(score(J, T, sel, (0, 0, 0))[0], 3), "ncc_best_16um_table": float(r["ncc_best"]), "ncc_best_30um": round(best, 3), "overlap_pct_at_best": round(bo * 100, 1),
                     "at_search_limit": bool(np.abs(bs_a).max() == R_NEW), "best_within_16um": d16, "ncc_best_within_16um": round(best16, 3), "patch_vox": r["patch_vox"]})
        print({k: v for k, v in rows[-1].items() if k != "patch_vox"}, flush=True)
    rows.sort(key=lambda r: (-r["offset_30um"], r["region"]))
    with open(os.path.join(out, "offsets_flagged_30um.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done", flush=True)


if __name__ == "__main__":
    main()
