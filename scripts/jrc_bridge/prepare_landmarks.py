"""Prepare (do not run) the landmark comparison: display-ready 2 um images for 3D Slicer and an empty landmark table.

    python prepare_landmarks.py --config config_local.json

Writes into <outdir>/landmarks/:
  luke_2um_display.nii.gz, meanbrain_2um_display.nii.gz, jrc2018f_2um_display.nii.gz
      depth-normalised (in vivo templates) / raw (JRC), scaled to uint16 0-10000, on the same 2 um grids as the
      registration images, with an ANATOMICAL NIfTI orientation so Slicer's views and L/R markers are correct:
      luke and meanbrain axis0 -> R, axis1 -> I, axis2 -> A (their headers; meanbrain confirmed by the template's
      author, luke from its header only); JRC2018F axis0 -> L, axis1 -> I, axis2 -> P (its header).
  jrc2018f_labels_2um_display.nii.gz   JRC neuropil labels on the JRC display grid (load as a label map to guide
      clicking on JRC only; do not load pulled-back labels on the templates, it biases the clicks).
  landmarks_template.csv   one row per planned landmark; columns <img>_x/_y/_z in header-stripped physical um
      (voxel index * 2 um; the frame all registration scripts use), filled by slicer_to_landmarks.py.
"""
import argparse
import csv
import json
import os
import sys

import ants
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

LANDMARKS = [
    ("AL_L", "antennal lobe centre, fly's left"), ("AL_R", "antennal lobe centre, fly's right"),
    ("MB_calyx_L", "mushroom-body calyx centre, left"), ("MB_calyx_R", "mushroom-body calyx centre, right"),
    ("MB_alpha_tip_L", "dorsal tip of the MB alpha lobe, left"), ("MB_alpha_tip_R", "dorsal tip of the MB alpha lobe, right"),
    ("MB_beta_tip_L", "medial tip of the MB beta lobe, left"), ("MB_beta_tip_R", "medial tip of the MB beta lobe, right"),
    ("MB_heel_L", "MB heel: junction of the peduncle with the lobes (where vertical and medial lobes split), left"),
    ("MB_heel_R", "MB heel: junction of the peduncle with the lobes (where vertical and medial lobes split), right"),
    ("MB_ML_mid_L", "midpoint of the MB medial lobe (between heel and medial tip), left"),
    ("MB_ML_mid_R", "midpoint of the MB medial lobe (between heel and medial tip), right"),
    ("MB_gamma_tip_L", "medial tip of the MB gamma lobe, left"),
    ("MB_gamma_tip_R", "medial tip of the MB gamma lobe, right"),
    ("EB", "ellipsoid body centre (midline)"), ("FB_dorsal_mid", "dorsal midpoint of the fan-shaped body (midline)"),
    ("PB_end_L", "lateral end of the protocerebral bridge, left"), ("PB_end_R", "lateral end of the protocerebral bridge, right"),
    ("MED_centre_L", "medulla centre, left"), ("MED_centre_R", "medulla centre, right"),
    ("LO_antventral_L", "anterior-ventral corner of the lobula, left"),
    ("LO_antventral_R", "anterior-ventral corner of the lobula, right"),
    ("LP_medpost_L", "medial-posterior corner of the lobula plate, left"),
    ("LP_medpost_R", "medial-posterior corner of the lobula plate, right"),
]
IMAGES = ["luke", "tmpl", "jrc"]       # tmpl = our meanbrain (column names read by step5_qc.py)


def anat_affine(spacing, axes):
    """NIfTI (RAS) affine for a grid whose axes point to `axes` (e.g. 'RIA'), origin 0."""
    vec = {"R": (1, 0, 0), "L": (-1, 0, 0), "A": (0, 1, 0), "P": (0, -1, 0), "S": (0, 0, 1), "I": (0, 0, -1)}
    A = np.eye(4)
    for k, (s, ax) in enumerate(zip(spacing, axes)):
        A[:3, k] = np.array(vec[ax]) * s
    return A


def to_u16(a):
    a = C._norm(a, (0.5, 99.8))
    return np.round(a * 10000).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    d = o("landmarks")
    os.makedirs(d, exist_ok=True)
    luke = ants.image_read(o("luke_2um_stripped.nii.gz"))          # from native_regions_figure.py
    mb = ants.image_read(o("meanbrain_2um_stripped.nii.gz"))
    jrc = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    lab = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz"))
    spec = {
        "luke": (C.depth_normalise(luke)[0].numpy(), luke.spacing, "RIA", "luke_2um_display.nii.gz"),
        "tmpl": (C.depth_normalise(mb)[0].numpy(), mb.spacing, "RIA", "meanbrain_2um_display.nii.gz"),
        "jrc": (jrc.numpy(), jrc.spacing, "LIP", "jrc2018f_2um_display.nii.gz"),
    }
    info = {}
    for k, (arr, sp, axes, fn) in spec.items():
        A = anat_affine(sp, axes)
        im = nib.Nifti1Image(to_u16(arr), A)
        im.set_qform(A, code=1)
        im.set_sform(A, code=1)
        nib.save(im, os.path.join(d, fn))
        info[k] = {"file": fn, "axes": axes, "spacing_um": [float(s) for s in sp], "shape": list(arr.shape),
                   "affine_ras": A.tolist()}
    A = anat_affine(jrc.spacing, "LIP")
    im = nib.Nifti1Image(np.rint(lab.numpy()).astype(np.uint8), A)
    im.set_qform(A, code=1)
    im.set_sform(A, code=1)
    nib.save(im, os.path.join(d, "jrc2018f_labels_2um_display.nii.gz"))
    with open(os.path.join(d, "display_images.json"), "w") as f:
        json.dump(info, f, indent=2)
    with open(os.path.join(d, "landmarks_template.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "description"] + [f"{i}_{c}" for i in IMAGES for c in "xyz"] + ["notes"])
        for nm, desc in LANDMARKS:
            w.writerow([nm, desc] + [""] * 9 + [""])
    files = {f"landmarks/{v['file']}": f"Display-ready {k} (2 um, uint16, anatomical NIfTI orientation {v['axes']}) "
                                       "for clicking landmarks in 3D Slicer." for k, v in info.items()}
    files.update({"landmarks/jrc2018f_labels_2um_display.nii.gz": "JRC labels on the JRC display grid (label map, "
                                                                     "guide for JRC only).",
                  "landmarks/display_images.json": "Display image orientation, spacing and RAS affines (used by "
                                                    "slicer_to_landmarks.py).",
                  "landmarks/landmarks_template.csv": f"{len(LANDMARKS)} planned landmarks; columns luke_*, tmpl_* "
                                                      "(meanbrain), jrc_* in header-stripped physical um; filled by "
                                                      "slicer_to_landmarks.py."})
    C.update_manifest(out, "step13_landmarks_prepare", params={"landmarks": [n for n, _ in LANDMARKS], "images": info},
                      files=files,
                      notes=["Click in Slicer, save one markups file per image, then run slicer_to_landmarks.py: it "
                             "converts Slicer RAS/LPS coordinates into header-stripped um and writes landmarks.csv "
                             "(read by step5_qc.py) with rows that have both tmpl and jrc points.",
                             "Luke's L/R comes from its header only (open handedness question)."])
    print("written to", d)


if __name__ == "__main__":
    main()
