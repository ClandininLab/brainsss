"""LO / LP / MED offsets in FDA space, patches from the lobe-mask labels: s07, p01, p02, d01.

    python synthmorph_fda_offsets_masked.py --config config_synthmorph.json

Patch: bounding box on the FDA 2 um grid of the label's largest component in jrc_labels_in_fda_space_1um_lobemask, + 5 voxels, clipped so a
+/-8 voxel shift stays on the grid. Offset: as fda_common.region_offsets, mode grad: integer shift of the route's plain meanbrain (depth-normalised)
maximising NCC of gradient magnitude with the FDA 2 um image (FDA sigma 1, meanbrain sigma 0.5 voxels), search +/-16 um.
Route images: meanbrain_depthnorm_in_fda. d01 has no FDA step, so its image is made here: FDA voxel -> JRC point (published bridge, lobe mask on, as
make_fda_labels_lobemask.py) -> d01 map -> meanbrain point -> linear sample. Writes <synthmorph_outdir>/fda_offsets_masked/.
"""
import argparse
import csv
import json
import os
import sys

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from make_fda_labels_lobemask import FullMaskMap  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

GRID_UM = 2.0
R, PAD = 8, 5
REGIONS = [(r, s) for r in ("LO", "LP", "MED") for s in "LR"]
RUNS = ("s07", "p01", "p02", "d01")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "fda_offsets_masked")
    os.makedirs(out, exist_ok=True)
    fda = F.fda_2um(cfg)
    shape = np.array(fda.shape)
    ids = F.label_ids(cfg)
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine
    lo_um, G = to_um[:3, 3], float(to_um[0, 0])
    patches = {}
    for reg, side in REGIONS:
        m = L == ids[f"{reg}_{side}"]
        cc, n = ndi.label(m)
        if n > 1:
            m = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        idx = np.argwhere(m)
        vlo = np.floor((lo_um + idx.min(0) * G) / GRID_UM).astype(int)
        vhi = np.ceil((lo_um + idx.max(0) * G) / GRID_UM).astype(int)
        a0 = np.maximum(vlo - PAD, R)
        a1 = np.minimum(vhi + PAD + 1, shape - R)
        patches[(reg, side)] = tuple(slice(int(x), int(y)) for x, y in zip(a0, a1))

    imgs = {r: ants.image_read(os.path.join(root, r, "meanbrain_depthnorm_in_fda.nii.gz")).numpy() for r in RUNS[:3]}
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    phi = np.load(os.path.join(root, "d01", "jrc_to_meanbrain_um.npy"))
    BM = FullMaskMap(absp("bifrost_h5"))
    x = np.indices(fda.shape).reshape(3, -1).T.astype(np.float64) * GRID_UM
    p, resid = BM.inverse(x, lobe_mask=True)
    m_pts = np.stack([CF.sample(phi[..., k], p, GRID_UM) for k in range(3)], 1)
    hi = (np.array(dn.shape) - 1) * GRID_UM
    ok = np.all((m_pts >= 0) & (m_pts <= hi), axis=1)
    v = np.where(ok, CF.sample(dn.numpy(), m_pts, GRID_UM), 0.0).reshape(fda.shape).astype(np.float32)
    C.write(fda.new_image_like(v), os.path.join(out, "d01_depthnorm_in_fda_via_masked_bridge.nii.gz"))
    imgs["d01"] = v

    J = F.gradmag(fda.numpy(), 1.0)
    rows = []
    for run in RUNS:
        T = F.gradmag(imgs[run], 0.5)
        for (reg, side), sel in patches.items():
            s, n0, nb = F.best_shift(J, T, sel, R)
            lat, ven, ant = F.anat(s, side)
            rows.append({"run": run, "region": reg, "side": side, "lateral_um": lat, "ventral_um": ven, "anterior_um": ant,
                         "dist_um": round(float(np.linalg.norm(s * GRID_UM)), 1), "ncc_at_0": round(n0, 3), "ncc_best": round(nb, 3),
                         "at_edge": bool(np.abs(s).max() == R), "patch_vox": str([[q.start, q.stop] for q in sel])})
    with open(os.path.join(out, "offsets_fda_space.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(json.dumps({"d01_bifrost_inverse_residual_um_max": float(resid.max())}))


if __name__ == "__main__":
    main()
