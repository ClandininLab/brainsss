"""Convert the 3D Slicer point lists (meanbrain, FDA) into the landmark table in header-stripped physical um.

    python slicer_to_landmarks_fda.py --config config_local.json --mb meanbrain_points.mrk.json --fda fda_points.mrk.json

Each markups file (.mrk.json or .fcsv) holds control points labelled with names from landmarks_template_fda.csv
(e.g. AL_L). The coordinate system declared in the file (RAS or LPS) is honoured. Points go through the display
image's NIfTI affine (display_images.json) to voxel indices, then to stripped um (index * spacing), the frame of
meanbrain_2um_stripped and of the FDA 2 um target.
Checks (printed, and written to landmarks_fda_checks.txt):
  - labels not in the template, landmarks clicked in only one image, duplicate labels;
  - points outside the image or on background (display value < 2% of max);
  - side: for every _L/_R pair, the _L point must lie on the fly's left in that image (meanbrain axis0 -> fly's right,
    FDA axis0 -> fly's left), and the L-R vector must agree in the two images after the known orientation change;
  - distance from the midline for midline landmarks (EB, FB_dorsal_mid), as a sanity number.
Writes <landmarks_outdir>/landmarks_fda_filled.csv (all rows) and landmarks_fda.csv (rows with both points; read by
landmark_route.py). Existing files are overwritten (re-run after every clicking session).
"""
import argparse
import csv
import json
import os
import sys

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fda_common as F  # noqa: E402
from slicer_to_landmarks import read_markups  # noqa: E402  (scripts/jrc_bridge)

IMAGES = ["mb", "fda"]
LEFT_IS_HIGH_AXIS0 = {"mb": False, "fda": True}     # meanbrain axis0 -> fly's right; FDA axis0 -> fly's left
MIDLINE = ("EB", "FB_dorsal_mid")


def read_labels_with_duplicates(path):
    if not path.endswith(".json"):
        return []
    js = json.load(open(path))
    labs = [cp["label"] for mk in js["markups"] for cp in mk["controlPoints"]]
    return sorted({x for x in labs if labs.count(x) > 1})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mb", default=None, help="markups file clicked on meanbrain_2um_display.nii.gz")
    ap.add_argument("--fda", default=None, help="markups file clicked on fda_2um_display.nii.gz")
    ap.add_argument("--out", default=None, help="output folder (default: landmarks_outdir)")
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    d = os.path.normpath(os.path.join(base, cfg["landmarks_outdir"]))
    info = json.load(open(os.path.join(d, "display_images.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "landmarks_template_fda.csv"))))
    names = {r["name"] for r in rows}
    msgs = []
    say = lambda s: (print(s), msgs.append(s))  # noqa: E731
    for k in IMAGES:
        path = getattr(a, k)
        if not path:
            continue
        A = np.array(info[k]["affine_ras"])
        sp = np.array(info[k]["spacing_um"])
        shape = np.array(info[k]["shape"])
        vol = np.asarray(nib.load(os.path.join(d, info[k]["file"])).dataobj, np.float32)
        pts = read_markups(path)
        dup = read_labels_with_duplicates(path)
        if dup:
            say(f"{k}: DUPLICATE labels (last one kept): {dup}")
        unknown = sorted(set(pts) - names)
        if unknown:
            say(f"{k}: labels not in the template (ignored): {unknown}")
        for r in rows:
            if r["name"] not in pts:
                continue
            ijk = (np.linalg.inv(A) @ np.append(pts[r["name"]], 1))[:3]
            if np.any(ijk < -0.5) or np.any(ijk > shape - 0.5):
                say(f"{k}: {r['name']} is OUTSIDE the image (voxel {np.round(ijk, 1)})")
            else:
                v = vol[tuple(np.clip(np.rint(ijk).astype(int), 0, shape - 1))]
                if v < 0.02 * vol.max():
                    say(f"{k}: {r['name']} lies on background (display value {v:.0f})")
            for c, val in zip("xyz", ijk * sp):
                r[f"{k}_{c}"] = f"{val:.2f}"
        say(f"{k}: {sum(r['name'] in pts for r in rows)} of {len(rows)} landmarks read from {os.path.basename(path)}")
    get = {(r["name"], k): np.array([float(r[f"{k}_{c}"]) for c in "xyz"]) for r in rows for k in IMAGES
           if all(r[f"{k}_{c}"] for c in "xyz")}
    for r in rows:
        nm = r["name"]
        if nm.endswith("_L"):
            mate = nm[:-2] + "_R"
            for k in IMAGES:
                if (nm, k) in get and (mate, k) in get:
                    dx = get[(nm, k)][0] - get[(mate, k)][0]
                    if (dx > 0) != LEFT_IS_HIGH_AXIS0[k]:
                        say(f"{k}: SIDE CHECK FAILED for {nm}/{mate}: the _L point is on the fly's right "
                            f"(axis0 difference {dx:.1f} um)")
        have = [k for k in IMAGES if (nm, k) in get]
        if len(have) == 1:
            say(f"{nm}: clicked only in {have[0]}")
    for k in IMAGES:
        pairs = [(r["name"], r["name"][:-2] + "_R") for r in rows if r["name"].endswith("_L")]
        mids = [(get[(l, k)] + get[(rr, k)]) / 2 for l, rr in pairs if (l, k) in get and (rr, k) in get]
        if mids:
            mid_x = np.median([m[0] for m in mids])
            for nm in MIDLINE:
                if (nm, k) in get:
                    say(f"{k}: {nm} is {get[(nm, k)][0] - mid_x:+.1f} um from the median L/R midpoint along axis0")
    od = a.out or d
    with open(os.path.join(od, "landmarks_fda_filled.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    both = [r for r in rows if all(r[f"{i}_{c}"] for i in IMAGES for c in "xyz")]
    with open(os.path.join(od, "landmarks_fda.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(both)
    say(f"landmarks_fda.csv: {len(both)} landmarks with both a meanbrain and an FDA point")
    open(os.path.join(od, "landmarks_fda_checks.txt"), "w").write("\n".join(msgs) + "\n")


if __name__ == "__main__":
    main()
