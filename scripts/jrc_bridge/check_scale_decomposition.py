"""Check: decompose the linear part of bridge affines into per-axis scales, to separate
"live vs mounted" A-P stretch from a wrong in-vivo z-spacing.

    python check_scale_decomposition.py --config config_local.json

For each affine A (JRC -> moving point map, 3x3 linear part):
- jrc_axis_scale[i]   = |A e_i|        : moving-image um per 1 um along JRC axis i (axis2 = A-P)
- moving_axis_scale[k] = 1/|A^-1 e_k|  : moving um per JRC um along moving array axis k (axis2 = imaging depth)
- principal stretch: SVD A = U S V^T; v1 (JRC dir) and u1 (moving dir) of the largest singular value, with
  their angles to JRC axis2 (A-P) and to the moving array axis2 (depth).
Mounting compression predicts the stretch aligned with JRC A-P; a z-spacing error predicts it aligned with
the moving array's depth axis (axis2). The two differ by the head pitch, so the angles discriminate.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def decompose(A):
    U, S, Vt = np.linalg.svd(A)
    v1, u1 = Vt[0], U[:, 0]
    ang = lambda v, k: float(np.degrees(np.arccos(min(1.0, abs(v[k]) / np.linalg.norm(v)))))  # noqa: E731
    Ai = np.linalg.inv(A)
    return {
        "jrc_axis_scale": [round(float(x), 3) for x in np.linalg.norm(A, axis=0)],
        "moving_axis_scale": [round(float(1 / x), 3) for x in np.linalg.norm(Ai, axis=0)],
        "singular_values": [round(float(x), 3) for x in S],
        "max_stretch_angle_to_jrc_AP_deg": round(ang(v1, 2), 1),
        "max_stretch_angle_to_moving_depth_deg": round(ang(u1, 2), 1),
        "jrc_AP_maps_to_moving_dir": [round(float(x), 3) for x in A[:, 2] / np.linalg.norm(A[:, 2])],
        "det": round(float(np.linalg.det(A)), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    items = {
        "B2 luke->JRC (Brezovec recipe; moving = z-flipped luke)": "B2_luke_zflip_to_jrc_affine_brezovec.txt",
        "B init fx1 (meanbrain)": "init_affine_B_via_luke_fx1.txt",
        "affine stage withOL_fx1 (meanbrain)": "affine_stage_withOL_fx1.txt",
        "affine stage noOL_fx1 (meanbrain)": "affine_stage_noOL_fx1.txt",
        "affine stage withOL_fx0 (meanbrain)": "affine_stage_withOL_fx0.txt",
    }
    res = {}
    for k, f in items.items():
        if os.path.exists(o(f)):
            res[k] = decompose(C.read_h(o(f))[:3, :3])
    # B1 maps luke -> meanbrain (luke = fixed); report meanbrain-vs-luke depth scale
    if os.path.exists(o("B1_meanbrain_to_luke_affine_fx1.txt")):
        A = C.read_h(o("B1_meanbrain_to_luke_affine_fx1.txt"))[:3, :3]
        res["B1 meanbrain->luke fx1 (fixed = luke, moving = meanbrain)"] = {
            "luke_axis_scale (meanbrain um per luke um)": [round(float(x), 3) for x in np.linalg.norm(A, axis=0)]}
    for k, v in res.items():
        print(f"\n{k}")
        for kk, vv in v.items():
            print(f"  {kk}: {vv}")
    with open(o("check_scale_decomposition.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
