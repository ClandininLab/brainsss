"""Convert 3D Slicer markups (one file per image) into the landmark table, in header-stripped physical um.

    python slicer_to_landmarks.py --config config_local.json \
        --luke luke_points.mrk.json --tmpl meanbrain_points.mrk.json --jrc jrc_points.mrk.json

Each markups file (.mrk.json or .fcsv) holds control points whose labels are the landmark names in
landmarks/landmarks_template.csv (e.g. AL_L). The coordinate system declared in the file (RAS or LPS) is honoured.
Points are mapped through the display image's NIfTI affine to voxel indices, then to stripped um (index * spacing).
Writes landmarks/landmarks_filled.csv (all rows) and <outdir>/landmarks.csv (rows with tmpl and jrc points: the
file step5_qc.py reads). Unknown labels are reported, not silently dropped.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

IMAGES = ["luke", "tmpl", "jrc"]


def read_markups(path):
    """-> {label: (x, y, z) in RAS}."""
    pts = {}
    if path.endswith(".json"):
        js = json.load(open(path))
        for mk in js["markups"]:
            lps = mk.get("coordinateSystem", "LPS") == "LPS"
            for cp in mk["controlPoints"]:
                p = np.array(cp["position"], float)
                pts[cp["label"]] = p * [-1, -1, 1] if lps else p
        return pts
    lps = False
    for line in open(path):
        if line.startswith("#"):
            if "CoordinateSystem" in line:
                v = line.split("=")[1].strip()
                lps = v in ("LPS", "1")
            continue
        f = line.rstrip("\n").split(",")
        p = np.array([float(f[1]), float(f[2]), float(f[3])])
        pts[f[11]] = p * [-1, -1, 1] if lps else p
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    for k in IMAGES:
        ap.add_argument(f"--{k}", default=None, help=f"markups file for {k}")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    d = os.path.join(cfg["outdir"], "landmarks")
    info = json.load(open(os.path.join(d, "display_images.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "landmarks_template.csv"))))
    names = {r["name"] for r in rows}
    for k in IMAGES:
        path = getattr(a, k)
        if not path:
            continue
        A = np.array(info[k]["affine_ras"])
        sp = np.array(info[k]["spacing_um"])
        pts = read_markups(path)
        unknown = sorted(set(pts) - names)
        if unknown:
            print(f"{k}: labels not in the template (ignored): {unknown}")
        for r in rows:
            if r["name"] in pts:
                ijk = (np.linalg.inv(A) @ np.append(pts[r["name"]], 1))[:3]
                xyz = ijk * sp
                for c, v in zip("xyz", xyz):
                    r[f"{k}_{c}"] = f"{v:.2f}"
        print(f"{k}: {sum(r['name'] in pts for r in rows)} of {len(rows)} landmarks")
    with open(os.path.join(d, "landmarks_filled.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    both = [r for r in rows if all(r[f"{i}_{c}"] for i in ("tmpl", "jrc") for c in "xyz")]
    with open(os.path.join(cfg["outdir"], "landmarks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(both)
    print(f"landmarks.csv: {len(both)} rows with meanbrain and JRC points (read by step5_qc.py)")


if __name__ == "__main__":
    main()
