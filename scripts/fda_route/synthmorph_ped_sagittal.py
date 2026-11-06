"""Left MB peduncle tube in the plain meanbrain: sagittal slice with each route's traced MB_PED_L centre.

    python synthmorph_ped_sagittal.py --config config_synthmorph.json

Needs meanbrain_coordinates.csv from synthmorph_trace_points.py. Image: meanbrain_2um_depthnorm (1 voxel = 2 um; axis0 ->
fly's right, axis1 -> ventral, axis2 -> anterior; coronal plane = axis2 index).
Tube tracking: R = (image smoothed sigma 0.5 voxel) / (image smoothed sigma 8 voxels). Starting at the dark oval seen at
plane 55, the darkest R within 3 voxels of the previous plane's centre is followed in both directions.
Tube extent: planes contiguous with the seed plane whose darkest R is below 0.8. On the posterior side the run also has
to stay compact (2-D component of R < 0.9 at most 500 um2), because the dark oval there opens into a broader dark region.
Figure: the same slice in every panel, red cross = route's traced centre (y, z), white circle = tube midpoint (y, z).
Writes <trace folder>/mb_ped_L_sagittal.png and tube_track_L.csv.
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
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
SEED_PLANE = 55
# Dark oval at plane 55, (x, y). R = the L track's plane 55 centre (242, 94) mirrored across the template's symmetry plane
# (x = 334 um; L and R tracks sum to 668 um over planes 18-43).
SEED_L_UM, SEED_R_UM = (248.6, 93.9), (426.0, 94.0)
ROUTES = ("r18", "direct", "s01", "s03", "s05", "s06", "s07")
SLICE_X_UM = 244.0
CROP_Z_UM, CROP_Y_UM = (20.0, 140.0), (60.0, 150.0)
COMPACT_UM2 = 500


def dark_ratio(dn):
    return ndi.gaussian_filter(dn, 0.5) / ndi.gaussian_filter(dn, 8.0)


def component(R, track, k, thr):
    c = track[k][0]
    lab, _ = ndi.label(R[:, :, k] < thr)
    return lab == lab[c[0], c[1]] if lab[c[0], c[1]] else np.zeros(lab.shape, bool)


def track_tube(R, seed_xy_um, seed_plane=SEED_PLANE):
    """Returns track {plane: (centre voxel (x, y), darkest R)}, darkness-only first plane, compact first plane, last."""
    def darkest(k, c, r):
        x0, y0 = int(round(c[0])), int(round(c[1]))
        sl = R[x0 - r:x0 + r + 1, y0 - r:y0 + r + 1, k]
        i, j = np.unravel_index(np.argmin(sl), sl.shape)
        return np.array([x0 - r + i, y0 - r + j]), float(sl[i, j])

    c0, v0 = darkest(seed_plane, np.array(seed_xy_um) / GRID_UM, 5)
    track = {seed_plane: (c0, v0)}
    for step in (-1, 1):
        c, k = c0, seed_plane
        while 5 < k + step < R.shape[2] - 5:
            k += step
            c, v = darkest(k, c, 3)
            track[k] = (c, v)
    raw_first = last = seed_plane
    while track[raw_first - 1][1] < 0.8:
        raw_first -= 1
    while track[last + 1][1] < 0.8:
        last += 1
    first = seed_plane
    while first - 1 >= raw_first and component(R, track, first - 1, 0.9).sum() * 4 <= COMPACT_UM2:
        first -= 1
    return track, raw_first, first, last


def write_track(path, R, track, raw_first, last):
    rows = []
    for k in range(raw_first - 4, last + 9):
        if k not in track:
            continue
        c, v = track[k]
        rows.append({"plane": k, "z_um": k * 2, "centre_x_um": int(c[0] * 2), "centre_y_um": int(c[1] * 2),
                     "R_min": round(v, 3), "area_um2_R_lt_0.85": int(component(R, track, k, 0.85).sum()) * 4,
                     "area_um2_R_lt_0.9": int(component(R, track, k, 0.9).sum()) * 4})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    out = os.path.join(absp("synthmorph_outdir"), "trace_MB_PED_L_MB_PED_R")
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz")).numpy()
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    R = dark_ratio(dn)
    track, raw_first, first, last = track_tube(R, SEED_L_UM)
    write_track(os.path.join(out, "tube_track_L.csv"), R, track, raw_first, last)
    mid = (first + last) // 2
    xs = np.array([track[k][0][0] * GRID_UM for k in range(first, last + 1)])
    mid_y, mid_z = track[mid][0][1] * GRID_UM, mid * GRID_UM

    pts = {}
    with open(os.path.join(out, "meanbrain_coordinates.csv")) as f:
        for r in csv.DictReader(f):
            if r["label"] == "MB_PED_L":
                pts[r["route"]] = tuple(float(r[f"mb_{ax}_um"]) for ax in "xyz")

    i_x = int(round(SLICE_X_UM / GRID_UM))
    sl = dn[i_x, :, :]
    vmin, vmax = np.percentile(dn[li], (1, 99.5))
    fig, axs = plt.subplots(1, len(ROUTES), figsize=(3.4 * len(ROUTES), 3.6), facecolor="black")
    for ax, r in zip(axs, ROUTES):
        ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear",
                  extent=(-1, GRID_UM * dn.shape[2] - 1, GRID_UM * dn.shape[1] - 1, -1))
        ax.plot([pts[r][2]], [pts[r][1]], "+", color="red", ms=8, mew=1.0)
        ax.plot([mid_z], [mid_y], "o", color="white", ms=5, mfc="none", mew=0.9)
        ax.set_xlim(CROP_Z_UM[1], CROP_Z_UM[0])              # anterior on the left
        ax.set_ylim(CROP_Y_UM[1], CROP_Y_UM[0])              # dorsal up
        ax.set_xticks([])
        ax.set_yticks([])
        dx = pts[r][0] - SLICE_X_UM
        ax.set_title(f"{r}\ncross x = {pts[r][0]:.1f}: {dx:+.1f} um from slice", color="white", fontsize=8)
    fig.suptitle(f"Left MB peduncle, plain meanbrain (depth-normalised), sagittal slice x = {i_x * GRID_UM:.0f} um; z "
                 f"{CROP_Z_UM[0]:.0f}-{CROP_Z_UM[1]:.0f}, y {CROP_Y_UM[0]:.0f}-{CROP_Y_UM[1]:.0f} um, one display scale. "
                 f"Left = anterior, top = dorsal.\nRed cross = route's traced MB_PED_L centre (y, z). White circle = tube "
                 f"midpoint, plane {mid} (y {mid_y:.0f}, z {mid_z:.0f} um). + x = toward the fly's right.",
                 color="white", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    png = os.path.join(out, "mb_ped_L_sagittal.png")
    fig.savefig(png, dpi=130, facecolor="black")
    plt.close(fig)
    print(f"tube planes {first}-{last}, midpoint plane {mid}: y {mid_y} z {mid_z}")
    print(f"tube centre x over planes {first}-{last}: mean {xs.mean():.1f}, min {xs.min():.0f}, max {xs.max():.0f} um")
    print(png)


if __name__ == "__main__":
    main()
