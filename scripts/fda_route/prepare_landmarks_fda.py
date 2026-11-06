"""Landmark route, step 0: display images of the meanbrain and the published FDA for 3D Slicer, and the empty
landmark table (meanbrain <-> FDA).

    python prepare_landmarks_fda.py --config config_local.json

Writes into <landmarks_outdir>/:
  meanbrain_2um_display.nii.gz      meanbrain, depth-normalised (display only), native 2 um grid (= header-stripped
                                    meanbrain_2um_stripped), uint16, NIfTI orientation RIA (axis0 -> fly's right,
                                    axis1 -> inferior/ventral, axis2 -> anterior)
  meanbrain_2um_raw_display.nii.gz  same grid, raw intensities (for checking that a structure is not a depth artefact)
  fda_2um_display.nii.gz            published thresholded_FDA block-averaged to 2 um (fda_common.fda_2um), uint16,
                                    orientation LIP (axis0 -> fly's left, axis1 -> ventral, axis2 -> posterior; the
                                    JRC2018F convention)
  display_images.json               per image: file, axes, spacing, shape, RAS affine (read by the converter)
  landmarks_template_fda.csv        one row per landmark: name, description, weight, mb_x/_y/_z, fda_x/_y/_z (filled
                                    by slicer_to_landmarks_fda.py, header-stripped physical um = voxel index * 2), notes
  SLICER_LANDMARKS.md               clicking instructions (copy of scripts/fda_route/SLICER_LANDMARKS.md)
Both images get anatomical orientations, so Slicer's L/R/A/P/S/I labels are the fly's.
"""
import argparse
import csv
import json
import os
import shutil
import sys

import ants
import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import prepare_landmarks as PL  # noqa: E402  (scripts/jrc_bridge: the 24-landmark list, anat_affine, to_u16)

EXTRA = [
    ("FB_dot_L", "bright dot lateral to the fan-shaped body (FDA coronal planes ~50-58, likely the MB peduncle "
                 "cross-section; it can look DARK in the meanbrain): centre, in the plane where the FB is largest, "
                 "fly's left"),
    ("FB_dot_R", "as FB_dot_L, fly's right"),
    ("EB_ring_L", "stalk/ring structure lateral to the ellipsoid body (FDA coronal planes ~38-46, likely the MB "
                  "peduncle/lobe junction): centre, in the plane where the EB is largest, fly's left"),
    ("EB_ring_R", "as EB_ring_L, fly's right"),
]
# optic-lobe landmarks (per side): long-axis ends of LP and LO (PCA of the label; the long axes run mostly
# dorso-ventrally, so the ends are named dorsal/ventral; "LO tip / base" = these two ends), a MED edge point, and three
# points along the LO-LP gap (the dark curved band between lobula and lobula plate)
OL = [("LP_end_dorsal", "dorsal end of the lobula plate long axis"),
      ("LP_end_ventral", "ventral end of the lobula plate long axis"),
      ("LO_end_dorsal", "dorsal end of the lobula long axis (LO tip/base)"),
      ("LO_end_ventral", "ventral end of the lobula long axis (LO tip/base)"),
      ("MED_edge_dorsal", "dorsal edge (dorsal-most point) of the medulla"),
      ("LOLP_band_dorsal", "LO-LP gap (dark curved band between lobula and lobula plate): dorsal end"),
      ("LOLP_band_mid", "LO-LP gap: middle"),
      ("LOLP_band_ventral", "LO-LP gap: ventral end")]
EXTRA += [(f"{nm}_{s}", f"{desc}, {'left' if s == 'L' else 'right'}") for nm, desc in OL for s in "LR"]
LANDMARKS = PL.LANDMARKS + EXTRA
IMAGES = ["mb", "fda"]
# landmarks on structures that run antero-posteriorly (tubes): their AP coordinate is set by a plane rule, not by
# the structure; give them a lower default weight in the fit (weights are editable in the csv)
TUBE = {"FB_dot_L", "FB_dot_R", "EB_ring_L", "EB_ring_R"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    d = os.path.normpath(os.path.join(base, cfg["landmarks_outdir"]))
    os.makedirs(d, exist_ok=True)
    mb = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    fda = F.fda_2um(cfg)
    spec = {
        "mb": (C.depth_normalise(mb)[0].numpy(), mb.spacing, "RIA", "meanbrain_2um_display.nii.gz"),
        "mb_raw": (mb.numpy(), mb.spacing, "RIA", "meanbrain_2um_raw_display.nii.gz"),
        "fda": (fda.numpy(), fda.spacing, "LIP", "fda_2um_display.nii.gz"),
    }
    info = {}
    for k, (arr, sp, axes, fn) in spec.items():
        A = PL.anat_affine(sp, axes)
        im = nib.Nifti1Image(PL.to_u16(arr), A)
        im.set_qform(A, code=1)
        im.set_sform(A, code=1)
        nib.save(im, os.path.join(d, fn))
        info[k] = {"file": fn, "axes": axes, "spacing_um": [float(s) for s in sp], "shape": list(arr.shape),
                   "affine_ras": A.tolist()}
    with open(os.path.join(d, "display_images.json"), "w") as f:
        json.dump(info, f, indent=2)
    with open(os.path.join(d, "landmarks_template_fda.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "description", "weight"] + [f"{i}_{c}" for i in IMAGES for c in "xyz"] + ["notes"])
        for nm, desc in LANDMARKS:
            w.writerow([nm, desc, 0.5 if nm in TUBE else 1.0] + [""] * 6 + [""])
    shutil.copy(os.path.join(HERE, "SLICER_LANDMARKS.md"), os.path.join(d, "SLICER_LANDMARKS.md"))
    print(f"{len(LANDMARKS)} landmarks; written to {d}")
    for k, v in info.items():
        print(f"  {v['file']}: {v['shape']} at {v['spacing_um']} um, axes {v['axes']}")


if __name__ == "__main__":
    main()
