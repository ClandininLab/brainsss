"""Trace JRC2018F label centroids back into the meanbrain through each route; one figure of the meanbrain at each point.

    python synthmorph_trace_points.py --config config_synthmorph.json --labels MB_PED_L,MB_PED_R

Points: centroid of each label on jrc2018f_neuropil_labels_2um (physical = 2 um x voxel).
Routes: r18_flow5 and s01-s05: JRC point -> FDA point (BifrostMap.forward, lobe mask on, as their JRC images) -> meanbrain
point through the route's FDA -> meanbrain map. Direct: JRC point -> meanbrain point through the bridge Composite.
Meanbrain frame: meanbrain_2um_stripped/depthnorm, header-stripped, physical = 2 um x voxel; axis0 -> fly's right,
axis1 -> ventral, axis2 -> anterior. Figure: meanbrain_2um_depthnorm, one display scale for all panels, nearest plane to
each point and the planes 4 away (8 um) on either side, same crop in every row, cross only on the point's own plane.
Check column: the depth-normalised meanbrain sampled at the point vs that route's JRC image sampled at the JRC point.
Outputs in <synthmorph_outdir>/trace_<labels>/.
"""
import argparse
import csv
import os
import sys

import ants
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from bifrost_map import BifrostMap  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
STEP = 4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--runs", default="s01,s02,s03,s04,s05")
    ap.add_argument("--skip-figure", action="store_true", help="only write meanbrain_coordinates.csv")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    labels = a.labels.split(",")
    runs = a.runs.split(",")
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "trace_" + "_".join(labels))
    os.makedirs(out, exist_ok=True)

    fda = F.fda_2um(cfg)
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz")).numpy()
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    lab = np.rint(ants.image_read(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(np.int32)
    ids = F.label_ids(cfg)
    p_jrc = np.array([np.argwhere(lab == ids[n]).mean(0) * GRID_UM for n in labels])
    BM = BifrostMap(absp("bifrost_h5"))
    x_fda = BM.forward(p_jrc, lobe_mask=True)
    in_lobe = BM.in_lobe_mask(x_fda)

    maps = {}
    route = cfg["fda_route_run"]
    rd = os.path.join(cfg["outdir"], route)
    f2m, _ = CF.warp_coords(fda, raw, [os.path.join(rd, "syn_1Warp.nii.gz"), os.path.join(rd, "affine_stage.mat")])
    maps["r18"] = ("fda", f2m)
    brun = cfg["compare_bridge_run"]
    j2m, _ = CF.warp_coords(jrc, raw, [F.bridge(cfg, f"Composite_{brun}.h5")])
    maps["direct"] = ("jrc", j2m)
    idx = np.moveaxis(np.indices(fda.shape).astype(np.float32), 0, -1)
    for run in runs:
        H = C.read_h(os.path.join(root, run, "affine_stage.mat"))
        _, u = warp_in_array_axes(os.path.join(root, run, "bifrost", "transform.h5"), fda.shape)
        maps[run] = ("fda", ((idx + u).astype(np.float64) * GRID_UM) @ H[:3, :3].T + H[:3, 3])

    cdir = absp("compose_outdir")
    jimg = {"r18": os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_via_fda_{route}.nii.gz"),
            "direct": os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz"),
            **{r: os.path.join(root, r, "meanbrain_depthnorm_in_jrc.nii.gz") for r in runs}}
    hi = (np.array(raw.shape) - 1) * GRID_UM
    rows, pts = [], {}
    for name, (space, field) in maps.items():
        src = x_fda if space == "fda" else p_jrc
        m = np.stack([CF.sample(field[..., k], src, GRID_UM) for k in range(3)], 1)
        pts[name] = m
        vm = CF.sample(dn, m, GRID_UM)
        vj = CF.sample(ants.image_read(jimg[name]).numpy(), p_jrc, GRID_UM)
        for i, n in enumerate(labels):
            rows.append({"route": name, "label": n, "jrc_um": " ".join(f"{v:.1f}" for v in p_jrc[i]),
                         "fda_um": " ".join(f"{v:.1f}" for v in x_fda[i]) if space == "fda" else "",
                         "in_lobe_mask": bool(in_lobe[i]) if space == "fda" else "",
                         "mb_x_um": round(float(m[i, 0]), 1), "mb_y_um": round(float(m[i, 1]), 1),
                         "mb_z_um": round(float(m[i, 2]), 1), "mb_vox_x": round(float(m[i, 0] / GRID_UM), 1),
                         "mb_vox_y": round(float(m[i, 1] / GRID_UM), 1), "mb_vox_z": round(float(m[i, 2] / GRID_UM), 1),
                         "inside_grid": bool(np.all((m[i] >= 0) & (m[i] <= hi))),
                         "dn_at_point": round(float(vm[i]), 4), "dn_jrc_image_at_jrc_point": round(float(vj[i]), 4)})
    with open(os.path.join(out, "meanbrain_coordinates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if a.skip_figure:
        return

    # ---- figure
    names = list(maps)
    all_pts = np.stack([pts[n] for n in names])                       # route, label, xyz
    half = max(40.0, float(np.max(np.ptp(all_pts[:, :, :2], axis=0))) / 2 + 25.0)
    centres = all_pts[:, :, :2].mean(0)
    lo, hi_d = np.percentile(dn[li], (1, 99.5))
    nc = 3 * len(labels)
    fig, axs = plt.subplots(len(names), nc, figsize=(2.05 * nc, 2.05 * len(names) + 0.8), facecolor="black", squeeze=False)
    for r, name in enumerate(names):
        for l_i, n in enumerate(labels):
            m = pts[name][l_i]
            k0 = int(round(m[2] / GRID_UM))
            cx, cy = centres[l_i]
            for c, dk in enumerate((-STEP, 0, STEP)):                 # axis2 -> anterior: -4 = posterior, +4 = anterior
                ax = axs[r, 3 * l_i + c]
                k = k0 + dk
                ax.set_facecolor("black")
                if 0 <= k < dn.shape[2]:
                    ax.imshow(dn[:, :, k].T, cmap="gray", vmin=lo, vmax=hi_d, interpolation="bilinear",
                              extent=(-1, GRID_UM * dn.shape[0] - 1, GRID_UM * dn.shape[1] - 1, -1))
                if dk == 0:
                    ax.plot([m[0]], [m[1]], "+", color="red", ms=7, mew=0.9)
                ax.set_xlim(cx - half, cx + half)
                ax.set_ylim(cy + half, cy - half)
                ax.set_xticks([])
                ax.set_yticks([])
                head = {-STEP: "4 posterior", 0: "point", STEP: "4 anterior"}[dk]
                ax.set_title(f"{n} {head}\nplane {k}" if r == 0 else f"plane {k}", color="white", fontsize=7, pad=2)
        axs[r, 0].text(-0.06, 0.5, name, transform=axs[r, 0].transAxes, color="white", fontsize=9, rotation=90,
                       ha="right", va="center")
    fig.suptitle(f"JRC2018F label centroids traced into the plain meanbrain (depth-normalised, 1 plane = 2 um).\nCrop "
                 f"{2 * half:.0f} um, same box per label in every row; one display scale. Crop left = fly's left, "
                 "top = dorsal.", color="white", fontsize=9)
    fig.tight_layout(rect=(0.015, 0, 1, 0.95))
    png = os.path.join(out, "meanbrain_at_traced_points.png")
    fig.savefig(png, dpi=110, facecolor="black")
    plt.close(fig)
    keys = ["route", "label", "mb_x_um", "mb_y_um", "mb_z_um", "inside_grid", "in_lobe_mask", "dn_at_point",
            "dn_jrc_image_at_jrc_point"]
    print(", ".join(keys))
    for row in rows:
        print(", ".join(str(row[k]) for k in keys))
    print(f"jrc_um: {dict(zip(labels, p_jrc.round(1).tolist()))}\ncrop_um: {2 * half:.0f}\n{png}")


if __name__ == "__main__":
    main()
