"""Read back the full hand-drawn lobe file and compare it with p02's prefill, per region and side. Reads the drawing folder; writes only its new drawn_check/ subfolder.

    python check_lobe_drawing.py --config config_synthmorph.json

Inputs (unchanged): meanbrain_lobes_drawn.seg.nrrd (primary), meanbrain_lobes_drawn_labels.nii.gz (checked equal), prefill_p02_planes.nii.gz (start planes),
prefill_p02_labels.nii.gz (full guess), lobe_planes.json.
"Changed" on a plane: the drawn region differs from prefill_p02_planes on that plane (so any drawing off a start plane of that region counts as changed).
Isolated plane: a drawn plane of a region whose nearest other drawn plane of the same region is more than ISO_GAP_UM away.
Stray piece: a 2D connected piece (8-connected) on a plane that is not the largest piece of that region on that plane and has < STRAY_UM2 voxels; pieces >= STRAY_UM2 that
are not the largest are listed as extra pieces.
Writes drawn_check/readback.json, regions.csv, planes.csv (one row per region and drawn or changed plane), pieces.csv.
"""
import argparse
import csv
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_lobe_trial import read_seg_nrrd  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

ISO_GAP_UM = 10
STRAY_UM2 = 20
EIGHT = np.ones((3, 3), bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    _, absp = config(a.config)
    d = os.path.join(os.path.dirname(absp("synthmorph_outdir")), "meanbrain_lobe_drawing")
    out = os.path.join(d, "drawn_check")
    os.makedirs(out, exist_ok=True)
    plan = json.load(open(os.path.join(d, "lobe_planes.json")))
    segs = plan["segments"]
    ld = lambda n: nib.load(os.path.join(d, n))  # noqa: E731
    im_lab, im_planes, im_full = ld("meanbrain_lobes_drawn_labels.nii.gz"), ld("prefill_p02_planes.nii.gz"), ld("prefill_p02_labels.nii.gz")
    lab, start, full = (np.asarray(x.dataobj).astype(np.int16) for x in (im_lab, im_planes, im_full))
    head, seg = read_seg_nrrd(os.path.join(d, "meanbrain_lobes_drawn.seg.nrrd"))
    n_seg = sum(1 for k in head if k.startswith("Segment") and k.endswith("_Name"))
    in_file = [{"name": head[f"Segment{i}_Name"], "id": head[f"Segment{i}_ID"], "label_value": int(head[f"Segment{i}_LabelValue"]), "layer": int(head[f"Segment{i}_Layer"]),
                "extent": head.get(f"Segment{i}_Extent")} for i in range(n_seg)]
    by_name = {e["name"]: e for e in in_file}
    # drawn volume from the seg.nrrd, re-coded to the plan's values
    drawn = np.zeros(seg.shape, np.int16)
    for s in segs:
        if s["name"] in by_name:
            drawn[seg == by_name[s["name"]]["label_value"]] = s["value"]
    rb = {"seg_nrrd": {k: head[k] for k in ("sizes", "space", "space directions", "space origin")}, "segments": in_file,
          "seg_values": np.unique(seg).tolist(), "labels_file_values": np.unique(lab).tolist(), "labels_shape": list(lab.shape),
          "labels_axes": "".join(nib.aff2axcodes(im_lab.affine)), "labels_affine_same_as_prefill": bool(np.allclose(im_lab.affine, im_planes.affine)),
          "seg_equals_labels_file": bool(np.array_equal(drawn, lab)), "missing_segments": [s["name"] for s in segs if s["name"] not in by_name],
          "extra_segments": [e["name"] for e in in_file if e["name"] not in {s["name"] for s in segs}]}
    names = {s["value"]: s["name"] for s in segs}
    side_vals = {sd: [s["value"] for s in segs if s["name"].endswith(sd)] for sd in "LR"}
    rstart = {v: sorted(np.nonzero((start == v).any((0, 1)))[0].tolist()) for v in names}
    lstart = {sd: sorted(set().union(*[rstart[v] for v in side_vals[sd]])) for sd in "LR"}

    regions, planes, pieces = [], [], []
    for v, name in names.items():
        sd = name[-1]
        m, ref = drawn == v, start == v
        zd = np.nonzero(m.any((0, 1)))[0].tolist()
        zf = np.nonzero((full == v).any((0, 1)))[0].tolist()
        changed = [z for z in range(m.shape[2]) if (m[:, :, z] != ref[:, :, z]).any()]
        off_region = [z for z in zd if z not in rstart[v]]
        off_lobe = [z for z in zd if z not in lstart[sd]]
        emptied = [z for z in rstart[v] if z not in zd]
        iso = [z for i, z in enumerate(zd) if min([abs(z - y) for j, y in enumerate(zd) if j != i] or [999]) > ISO_GAP_UM]
        gaps = [[zd[i], zd[i + 1]] for i in range(len(zd) - 1) if zd[i + 1] - zd[i] > ISO_GAP_UM]
        for z in sorted(set(zd) | set(changed)):
            pl, rf = m[:, :, z], ref[:, :, z]
            cc, n = ndi.label(pl, EIGHT)
            sizes = np.bincount(cc.ravel())[1:] if n else np.array([], int)
            big = int(np.argmax(sizes)) + 1 if n else 0
            n_stray = n_extra = 0
            for k in range(1, n + 1):
                if k == big:
                    continue
                ij = np.argwhere(cc == k)
                kind = "stray" if sizes[k - 1] < STRAY_UM2 else "extra piece"
                n_stray += kind == "stray"
                n_extra += kind != "stray"
                pieces.append({"region": name, "z_um": z, "kind": kind, "voxels": int(sizes[k - 1]), "x_um": [int(ij[:, 0].min()), int(ij[:, 0].max())],
                               "y_um": [int(ij[:, 1].min()), int(ij[:, 1].max())], "largest_piece_voxels": int(sizes[big - 1]),
                               "in_p02_prefill_plane": bool(rf[cc == k].any())})
            planes.append({"region": name, "z_um": z, "start_plane_region": z in rstart[v], "start_plane_lobe": z in lstart[sd], "changed": z in changed,
                           "area_drawn_um2": int(pl.sum()), "area_prefill_plane_um2": int(rf.sum()), "area_full_guess_um2": int((full[:, :, z] == v).sum()),
                           "added": int((pl & ~rf).sum()), "removed": int((rf & ~pl).sum()), "pieces": n, "strays_lt20": n_stray, "extra_pieces_ge20": n_extra})
        regions.append({"region": name, "first_drawn": zd[0] if zd else None, "last_drawn": zd[-1] if zd else None, "n_drawn_planes": len(zd),
                        "first_prefill_start": rstart[v][0], "last_prefill_start": rstart[v][-1], "first_full_guess": zf[0], "last_full_guess": zf[-1],
                        "drawn_planes": zd, "changed_planes": changed, "n_changed": len(changed), "unchanged_start_planes": [z for z in rstart[v] if z not in changed],
                        "drawn_off_region_start": off_region, "drawn_off_lobe_start": off_lobe, "start_planes_emptied": emptied,
                        "isolated_planes_gt10": iso, "gaps_gt10": gaps, "voxels_drawn": int(m.sum()), "voxels_prefill_planes": int(ref.sum())})
    # voxels claimed by both lobes / outside the region's side
    rb["lobe_x_um"] = {names[v]: [int(x) for x in np.nonzero((drawn == v).any((1, 2)))[0][[0, -1]]] for v in names if (drawn == v).any()}
    rb["regions"] = regions
    json.dump(rb, open(os.path.join(out, "readback.json"), "w"), indent=1)
    for fn, rows in (("regions.csv", regions), ("planes.csv", planes), ("pieces.csv", pieces)):
        with open(os.path.join(out, fn), "w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(json.dumps({k: v for k, v in rb.items() if k != "regions"}, indent=1))
    for r in regions:
        print("----", r["region"])
        for k, v in r.items():
            print("  ", k, v)
    print("---- pieces (not the largest piece on the plane)")
    for p in pieces:
        print(p)


if __name__ == "__main__":
    main()
