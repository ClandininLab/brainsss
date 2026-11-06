"""Distance of each route's traced MB_PED_L/R centre from the dark tube axis in the plain meanbrain, at that depth.

    python synthmorph_ped_axis.py --config config_synthmorph.json

Needs meanbrain_coordinates.csv from synthmorph_trace_points.py. Both tubes are tracked as in synthmorph_ped_sagittal.py
(same ratio, thresholds and extent rules; each from its own seed at plane 55).
Axis at the point's depth z: tracked centre per plane, smoothed along the tube (sigma 2 planes), linearly interpolated at
z. dist_axis = in-plane (x, y) distance from the point to it. Second axis for comparison: centroid of the 2-D component
of R < 0.85 per plane, planes with an area above 1000 um2 left out. dz_mid = point z - z of the tube midpoint plane
(+ = anterior). local_radius = sqrt(area / pi) of the R < 0.85 component at the nearest plane.
Writes <trace folder>/tube_track_R.csv and tube_axis_distances.csv.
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
from synthmorph_ped_sagittal import GRID_UM, SEED_L_UM, SEED_R_UM, component, dark_ratio, track_tube, write_track  # noqa: E402
from synthmorph_prepare import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    out = os.path.join(absp("synthmorph_outdir"), "trace_MB_PED_L_MB_PED_R")
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz")).numpy()
    R = dark_ratio(dn)
    pts = {}
    with open(os.path.join(out, "meanbrain_coordinates.csv")) as f:
        for r in csv.DictReader(f):
            pts[(r["route"], r["label"][-1])] = np.array([float(r[f"mb_{ax}_um"]) for ax in "xyz"])
    rows = []
    for side, seed in (("L", SEED_L_UM), ("R", SEED_R_UM)):
        track, raw_first, first, last = track_tube(R, seed)
        write_track(os.path.join(out, f"tube_track_{side}.csv"), R, track, raw_first, last)
        mid = (first + last) // 2
        ks = np.arange(first, last + 1)
        zs = ks * GRID_UM
        tracked = np.array([track[k][0] * GRID_UM for k in ks], float)
        smooth = ndi.gaussian_filter1d(tracked, 2.0, axis=0, mode="nearest")
        areas, cents = {}, {}
        for k in ks:
            comp = component(R, track, k, 0.85)
            areas[k] = int(comp.sum()) * 4
            if 0 < areas[k] <= 1000:
                cents[k] = np.argwhere(comp).mean(0) * GRID_UM
        ck = np.array(sorted(cents))
        cxy = np.array([cents[k] for k in ck])
        print(f"{side} tube: darkness-only planes {raw_first}-{last}; compact planes {first}-{last}; midpoint plane {mid} "
              f"(z {mid * GRID_UM:.0f}, centre {track[mid][0] * GRID_UM} um); centre x mean {tracked[:, 0].mean():.1f}, "
              f"range {tracked[:, 0].min():.0f}-{tracked[:, 0].max():.0f}; planes without a centroid "
              f"{sorted(set(ks.tolist()) - set(ck.tolist()))}")
        for (route, s), p in pts.items():
            if s != side:
                continue
            ax = np.array([np.interp(p[2], zs, smooth[:, i]) for i in range(2)])
            cx = np.array([np.interp(p[2], ck * GRID_UM, cxy[:, i]) for i in range(2)])
            k_near = int(np.clip(round(p[2] / GRID_UM), first, last))
            rows.append({"route": route, "side": side, "mb_x_um": p[0], "mb_y_um": p[1], "mb_z_um": p[2],
                         "plane": round(p[2] / GRID_UM, 1), "inside_tube_extent": bool(first <= p[2] / GRID_UM <= last),
                         "axis_x_um": round(ax[0], 1), "axis_y_um": round(ax[1], 1),
                         "dx_um": round(p[0] - ax[0], 1), "dy_um": round(p[1] - ax[1], 1),
                         "dist_axis_um": round(float(np.hypot(*(p[:2] - ax))), 1),
                         "dist_centroid_axis_um": round(float(np.hypot(*(p[:2] - cx))), 1),
                         "dz_mid_um": round(p[2] - mid * GRID_UM, 1),
                         "local_radius_um": round(float(np.sqrt(areas[k_near] / np.pi)), 1)})
    with open(os.path.join(out, "tube_axis_distances.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    print(", ".join(keys))
    for r in rows:
        print(", ".join(str(r[k]) for k in keys))


if __name__ == "__main__":
    main()
