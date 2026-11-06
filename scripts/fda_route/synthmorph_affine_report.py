"""Decompose affines A (s01/s06) and B (s03/s07), and compare meanbrain and FDA mask extents.

    python synthmorph_affine_report.py --config config_synthmorph.json

Direction: H maps an FDA point to a meanbrain point (um), so scale = meanbrain um per FDA um. The meanbrain has x -> fly's
right, z -> anterior; the FDA has x -> fly's left, z -> posterior; y -> ventral in both. The orientation flip F = diag(-1,
1, -1) is removed first: F M = Q U, Q a rotation, U upper triangular with a positive diagonal (QR). Scale = diagonal of U
(order x, y, z), shear = off-diagonal of U / its row's diagonal. Euler angles as common.euler_h: Q = Rz Ry Rx, about x, y, z.
Translation: H applied to the FDA whole-brain mask box centre, minus the meanbrain whole-brain mask box centre (meanbrain
axes). Also listed: the raw translation column of H and the singular values of M.
Masks: whole brain = fda_2um_mask, meanbrain_brainmask_2um_withOL. Central = whole-brain mask minus the optic-lobe labels
(MED, LO, LP, unnamed_2, unnamed_52) dilated 6 um, largest component. Labels: jrc_labels_in_fda_space_1um in the FDA,
the direct bridge's labels in the meanbrain. Central labels = bounding box of the non-optic-lobe labels themselves.
Expected scale = meanbrain box extent / FDA box extent, same axis order. Writes affine_decomposition.csv, mask_extents.csv.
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
from fda_common import C  # noqa: E402
from synthmorph_compose import OL_SETS, region_masks  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

GRID_UM = 2.0
FLIP = np.diag([-1.0, 1.0, -1.0])


def box(mask):
    idx = np.argwhere(mask)
    return idx.min(0) * GRID_UM, idx.max(0) * GRID_UM


def largest(mask):
    lab, n = ndi.label(mask)
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1) if n > 1 else mask


def decompose(H):
    M = H[:3, :3]
    q, u = np.linalg.qr(FLIP @ M)
    s = np.sign(np.diag(u))
    q, u = q @ np.diag(s), np.diag(s) @ u
    d = np.diag(u)
    ang = np.degrees([np.arctan2(q[2, 1], q[2, 2]), np.arcsin(-q[2, 0]), np.arctan2(q[1, 0], q[0, 0])])
    return {"det_Q": float(np.linalg.det(q)), "scale": d, "shear_xy_xz_yz": np.array([u[0, 1] / d[0], u[0, 2] / d[0], u[1, 2] / d[1]]),
            "rotation_deg_xyz": ang, "column_norms": np.linalg.norm(M, axis=0),
            "singular_values": np.linalg.svd(M, compute_uv=False), "det": float(np.linalg.det(M))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    ids = F.label_ids(cfg)
    ol_names = [n for v in OL_SETS.values() for n in v]
    ol_ids = [ids[n] for n in ol_names]

    fda = F.fda_2um(cfg)
    fmask = F.fda_mask(cfg).numpy() > 0
    mmask = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    fm = region_masks(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um.nii.gz"), ids, fda.shape)
    f_ol = fm["optic_lobe_L"] | fm["optic_lobe_R"]
    f_central_lab = fm["central_brain"]
    mlab = np.rint(ants.image_read(F.bridge(cfg, cfg["bridge_labels_in_meanbrain"])).numpy()).astype(int)
    m_ol = np.isin(mlab, ol_ids)
    m_central_lab = (mlab > 0) & ~m_ol
    ball = C._ellipsoid((3, 3, 3))
    sets = {"whole brain mask": (fmask, mmask),
            "central: mask minus optic lobes": (largest(fmask & ~ndi.binary_dilation(f_ol, ball)),
                                                 largest(mmask & ~ndi.binary_dilation(m_ol, ball))),
            "central: non-optic-lobe labels": (f_central_lab, m_central_lab)}
    rows = []
    centres = {}
    for name, (fa, ma) in sets.items():
        flo, fhi = box(fa)
        mlo, mhi = box(ma)
        centres[name] = ((flo + fhi) / 2, (mlo + mhi) / 2)
        for i, ax in enumerate("xyz"):
            rows.append({"set": name, "axis": ax, "fda_lo_um": flo[i], "fda_hi_um": fhi[i], "fda_extent_um": fhi[i] - flo[i],
                         "mb_lo_um": mlo[i], "mb_hi_um": mhi[i], "mb_extent_um": mhi[i] - mlo[i],
                         "expected_scale_mb_over_fda": round(float((mhi[i] - mlo[i]) / (fhi[i] - flo[i])), 3)})
    with open(os.path.join(root, "mask_extents.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)

    Hs = {r: C.read_h(os.path.join(root, r, "affine_stage.mat")) for r in ("s01", "s03", "s06", "s07")}
    print("s06 == s01:", np.array_equal(Hs["s06"], Hs["s01"]), " s07 == s03:", np.array_equal(Hs["s07"], Hs["s03"]))
    cf, cm = centres["whole brain mask"]
    out = []
    for name, run in (("A (s01/s06)", "s01"), ("B (s03/s07)", "s03")):
        H = Hs[run]
        d = decompose(H)
        tc = H[:3, :3] @ cf + H[:3, 3] - cm
        print(name, {k: np.round(v, 3).tolist() if hasattr(v, "__len__") else round(v, 4) for k, v in d.items()},
              "raw_t", np.round(H[:3, 3], 1).tolist(), "t_centre", np.round(tc, 1).tolist())
        out.append({"affine": name, **{f"scale_{ax}": round(float(d["scale"][i]), 3) for i, ax in enumerate("xyz")},
                    **{f"shear_{k}": round(float(d["shear_xy_xz_yz"][i]), 3) for i, k in enumerate(("xy", "xz", "yz"))},
                    **{f"rot_{ax}_deg": round(float(d["rotation_deg_xyz"][i]), 2) for i, ax in enumerate("xyz")},
                    **{f"t_centre_{ax}_um": round(float(tc[i]), 1) for i, ax in enumerate("xyz")},
                    **{f"t_raw_{ax}_um": round(float(H[i, 3]), 1) for i, ax in enumerate("xyz")},
                    **{f"column_norm_{ax}": round(float(d["column_norms"][i]), 3) for i, ax in enumerate("xyz")},
                    "singular_values": " ".join(f"{v:.3f}" for v in d["singular_values"]), "det": round(d["det"], 4)})
    with open(os.path.join(root, "affine_decomposition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
