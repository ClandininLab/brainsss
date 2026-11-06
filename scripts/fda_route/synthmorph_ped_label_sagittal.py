"""Sagittal MB_PED_L figure with the JRC label outline mapped back into the meanbrain, one panel per route.

    python synthmorph_ped_label_sagittal.py --config config_synthmorph.json

Slice, crop and display scale as synthmorph_ped_sagittal.py. Yellow = the intersection of MB_PED_L with this slice, from
each route's JRC labels pulled onto the meanbrain 2 um grid (nearest neighbour; written by synthmorph_compose.py, BIFROST
inverse with the lobe mask on). White circle = tube midpoint. Writes <trace folder>/mb_ped_L_label_sagittal.png.
"""
import argparse
import os
import sys

import ants
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from synthmorph_ped_sagittal import (CROP_Y_UM, CROP_Z_UM, GRID_UM, SEED_L_UM, SLICE_X_UM, dark_ratio,  # noqa: E402
                                     track_tube)
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROUTES = ("r18", "s01", "s03", "s07")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "trace_MB_PED_L_MB_PED_R")
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz")).numpy()
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    track, _, first, last = track_tube(dark_ratio(dn), SEED_L_UM)
    mid = (first + last) // 2
    mid_y, mid_z = track[mid][0][1] * GRID_UM, mid * GRID_UM
    lid = F.label_ids(cfg)["MB_PED_L"]
    i_x = int(round(SLICE_X_UM / GRID_UM))
    vmin, vmax = np.percentile(dn[li], (1, 99.5))
    ys, zs = np.arange(dn.shape[1]) * GRID_UM, np.arange(dn.shape[2]) * GRID_UM
    fig, axs = plt.subplots(1, len(ROUTES), figsize=(3.4 * len(ROUTES), 3.6), facecolor="black")
    for ax, r in zip(axs, ROUTES):
        p = (os.path.join(root, "jrc_labels_in_meanbrain_r18_flow5.nii.gz") if r == "r18"
             else os.path.join(root, r, "jrc_labels_in_meanbrain.nii.gz"))
        m = np.rint(ants.image_read(p).numpy()).astype(int) == lid
        idx = np.argwhere(m) * GRID_UM
        on_slice = m[i_x, :, :]
        ax.imshow(dn[i_x, :, :], cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear",
                  extent=(-1, GRID_UM * dn.shape[2] - 1, GRID_UM * dn.shape[1] - 1, -1))
        if on_slice.any():
            ax.contour(zs, ys, on_slice.astype(float), levels=[0.5], colors="yellow", linewidths=0.9)
        ax.plot([mid_z], [mid_y], "o", color="white", ms=5, mfc="none", mew=0.9)
        ax.set_xlim(CROP_Z_UM[1], CROP_Z_UM[0])
        ax.set_ylim(CROP_Y_UM[1], CROP_Y_UM[0])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r}\nlabel x {idx[:, 0].min():.0f}-{idx[:, 0].max():.0f} um; {int(on_slice.sum())} voxels on slice",
                     color="white", fontsize=8)
        print(r, "voxels", int(m.sum()), "centroid_um", np.round(idx.mean(0), 1).tolist(), "x", idx[:, 0].min(), idx[:, 0].max(),
              "y", idx[:, 1].min(), idx[:, 1].max(), "z", idx[:, 2].min(), idx[:, 2].max(), "on_slice", int(on_slice.sum()))
    fig.suptitle(f"Left MB peduncle, plain meanbrain (depth-normalised), sagittal slice x = {i_x * GRID_UM:.0f} um; z "
                 f"{CROP_Z_UM[0]:.0f}-{CROP_Z_UM[1]:.0f}, y {CROP_Y_UM[0]:.0f}-{CROP_Y_UM[1]:.0f} um, one display scale. "
                 f"Left = anterior, top = dorsal.\nYellow = JRC MB_PED_L label mapped back through the route, on this slice. "
                 f"White circle = tube midpoint, plane {mid} (y {mid_y:.0f}, z {mid_z:.0f} um).", color="white", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    png = os.path.join(out, "mb_ped_L_label_sagittal.png")
    fig.savefig(png, dpi=130, facecolor="black")
    plt.close(fig)
    print(png)


if __name__ == "__main__":
    main()
