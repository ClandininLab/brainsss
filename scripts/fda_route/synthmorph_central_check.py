"""Central-brain check of s07 in FDA space, masked labels. No new registration.

    python synthmorph_central_check.py --config config_synthmorph.json

Writes <synthmorph_outdir>/central_check_s07/:
  contact_sheet_FDA_s07_coronal.png   coronal planes every 20 um; rows FDA, s07; JRC outlines from jrc_labels_in_fda_space_1um_lobemask.
  offsets_central_regions.csv         one row per central region, sorted from largest offset to smallest.

Central regions: every label in the file except OL_SETS of synthmorph_compose (MED, LO, LP, unnamed_2, unnamed_52).
Offset: as synthmorph_fda_offsets_masked.py. Patch = bounding box of the label's largest component on the FDA 2 um grid + 5 voxels, clipped so a +/-8 voxel shift
stays on the grid; integer shift of s07's meanbrain_depthnorm_in_fda maximising NCC of gradient magnitude with fda_2um (FDA sigma 1, meanbrain sigma 0.5 voxels); search
+/-16 um per axis. flag_gt_10um: offset > 10 um. at_search_limit: any axis at +/-16 um.
Blend zone: voxels with w > 0 in p02/blend_weight (s07 has no blend of its own). blend_dist_um: smallest distance from the label's largest component to the zone, 0 if they
touch or overlap; within_30um_of_blend marks <= 30 um.
Figure: crop = bounding box of the central labels + 12 um, same for all panels; plane list = multiples of 20 um inside the central labels' z range; 1-99.5 percentile stretch per
panel; all labels on the plane are outlined; names on the FDA row only for labels with at least MIN_NAME_UM2 on the plane.
"""
import argparse
import csv
import os
import sys

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from synthmorph_compose import OL_SETS  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
R, PAD = 8, 5
STEP_UM = 20
BLEND_NEAR_UM = 30.0
FLAG_UM = 10.0
MIN_NAME_UM2 = 700


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "central_check_s07")
    os.makedirs(out, exist_ok=True)
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}
    optic = {n for v in OL_SETS.values() for n in v}
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    fda = F.fda_2um(cfg).numpy()
    s07 = ants.image_read(os.path.join(root, "s07", "meanbrain_depthnorm_in_fda.nii.gz")).numpy()
    W = ants.image_read(os.path.join(root, "p02", "blend_weight.nii.gz")).numpy()
    shape = np.array(fda.shape)
    to_blend = ndi.distance_transform_edt(W <= 0, sampling=GRID_UM)

    present = [int(i) for i in np.unique(L) if i > 0]
    central = [names[i] for i in present if names[i] not in optic]
    print("labels in file", len(present), "central", len(central), "excluded", sorted(names[i] for i in present if names[i] in optic), flush=True)

    # ---- offsets
    J, T = F.gradmag(fda, 1.0), F.gradmag(s07, 0.5)
    rows = []
    for name in central:
        m = L == ids[name]
        cc, n = ndi.label(m)
        big = m if n <= 1 else cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        idx = np.argwhere(big)
        vlo = np.floor((lo + idx.min(0) * G) / GRID_UM).astype(int)
        vhi = np.ceil((lo + idx.max(0) * G) / GRID_UM).astype(int)
        a0, a1 = np.maximum(vlo - PAD, R), np.minimum(vhi + PAD + 1, shape - R)
        sel = tuple(slice(int(x), int(y)) for x, y in zip(a0, a1))
        s, n0, nb = F.best_shift(J, T, sel, R)
        side = name[-1] if name[-2:] in ("_L", "_R") else "M"
        lat, ven, ant = F.anat(s, side)
        pts = (lo + idx * G) / GRID_UM
        blend = float(ndi.map_coordinates(to_blend, pts.T, order=1, mode="nearest").min())
        dist = round(float(np.linalg.norm(s * GRID_UM)), 1)
        rows.append({"region": name, "offset_um": dist, "flag_gt_10um": "FLAG" if dist > FLAG_UM else "", "within_30um_of_blend": "NEAR" if blend <= BLEND_NEAR_UM else "",
                     "blend_dist_um": round(blend, 1), "lateral_um": lat, "ventral_um": ven, "anterior_um": ant, "ncc_at_0": round(n0, 3), "ncc_best": round(nb, 3),
                     "at_search_limit": bool(np.abs(s).max() == R), "label_um3": int(m.sum()), "n_components": int(n), "patch_vox": str([[q.start, q.stop] for q in sel])})
        print(rows[-1]["region"], rows[-1]["offset_um"], flush=True)
    rows.sort(key=lambda r: (-r["offset_um"], r["region"]))
    with open(os.path.join(out, "offsets_central_regions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("---- sorted")
    for r in rows:
        print(r["region"], r["offset_um"], r["flag_gt_10um"], r["within_30um_of_blend"], r["blend_dist_um"], r["lateral_um"], r["ventral_um"], r["anterior_um"], r["ncc_at_0"], r["ncc_best"],
              r["at_search_limit"], r["label_um3"], r["n_components"])

    # ---- contact sheet
    cmask = np.isin(L, [ids[n] for n in central])
    xyz = [np.nonzero(cmask.any(tuple(k for k in range(3) if k != i)))[0] for i in range(3)]
    ext = [(lo[i] + xyz[i][0] * G, lo[i] + xyz[i][-1] * G) for i in range(3)]
    planes = [z for z in range(0, int(shape[2] * GRID_UM), STEP_UM) if ext[2][0] <= z <= ext[2][1]]
    x0, x1 = max(ext[0][0] - 12, 0.0), min(ext[0][1] + 12, GRID_UM * (shape[0] - 1))
    y0, y1 = max(ext[1][0] - 12, 0.0), min(ext[1][1] + 12, GRID_UM * (shape[1] - 1))
    print("central z extent um", ext[2], "planes", planes, "box x", x0, x1, "y", y0, y1)
    us, vs = lo[0] + np.arange(L.shape[0]) * G, lo[1] + np.arange(L.shape[1]) * G
    panel_w = 3.9
    panel_h = panel_w * (y1 - y0) / (x1 - x0)
    fig_w, fig_h = panel_w * len(planes) + 0.9, panel_h * 2 + 1.0
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="black")
    gs = fig.add_gridspec(2, len(planes), left=0.8 / fig_w, right=0.998, top=1 - 0.72 / fig_h, bottom=0.2 / fig_h, wspace=0.02, hspace=0.02)
    i0, i1, j0, j1 = int(x0 / GRID_UM), int(x1 / GRID_UM) + 1, int(y0 / GRID_UM), int(y1 / GRID_UM) + 1
    for c, z in enumerate(planes):
        sl = L[:, :, int(round((z - lo[2]) / G))]
        k = int(round(z / GRID_UM))
        for r, (label, img) in enumerate((("FDA", fda), ("s07", s07))):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            arr = img[:, :, k]
            crop = arr[i0:i1, j0:j1]
            good = crop[crop > 0]
            lim = np.percentile(good, (1, 99.5)) if good.size else (0, 1)
            ax.imshow(arr.T, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="bilinear", extent=(-1, GRID_UM * arr.shape[0] - 1, GRID_UM * arr.shape[1] - 1, -1))
            for i in np.unique(sl):
                if i == 0:
                    continue
                m = sl == i
                ax.contour(us, vs, m.astype(float).T, levels=[0.5], colors="yellow", linewidths=0.55)
                if r == 0 and m.sum() >= MIN_NAME_UM2:
                    dt = ndi.distance_transform_edt(m)
                    a0, a1 = np.unravel_index(np.argmax(dt), dt.shape)
                    if x0 < us[a0] < x1 and y0 < vs[a1] < y1:
                        ax.text(us[a0], vs[a1], names[int(i)], color="yellow", fontsize=4.6, ha="center", va="center")
            ax.set_xlim(x1, x0)    # fly's left on the left
            ax.set_ylim(y1, y0)    # dorsal up
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"z = {z} um", color="white", fontsize=11, pad=3)
            if c == 0:
                ax.text(-0.03, 0.5, label, color="white", fontsize=13, transform=ax.transAxes, ha="right", va="center")
                if r == 1:
                    ax.plot([x1 - 6, x1 - 56], [y1 - 6, y1 - 6], color="white", lw=2)
                    ax.text(x1 - 31, y1 - 10, "50 um", color="white", fontsize=8, ha="center", va="bottom")
    fig.suptitle("Central brain, coronal planes in published FDA space; dorsal up, fly's left on the left. z increases toward posterior. Yellow: JRC2018F outlines (published bridge with the lobe mask). "
                 "1-99.5 percentile display per panel.", color="white", fontsize=12, y=1 - 0.12 / fig_h)
    png = os.path.join(out, "contact_sheet_FDA_s07_coronal.png")
    fig.savefig(png, dpi=200, facecolor="black")
    print(png)


if __name__ == "__main__":
    main()
