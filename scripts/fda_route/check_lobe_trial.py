"""Compare the saved hand-drawn lobe regions with p02's prefill. Reads the drawing folder, changes nothing in it except its new trial_check/ subfolder.

    python check_lobe_trial.py --config config_synthmorph.json

Reference for each plane: prefill_p02_planes where the region has a start plane, otherwise prefill_p02_labels (full guess).
"Changed" means the drawn label differs from prefill_p02_planes on that plane, so anything drawn off a start plane counts as changed.
Writes trial_check/readback.json, planes_changed.csv, region_plane_shifts.csv, trial_outlines_vs_p02.png.

region_plane_shifts.csv, per region and plane where the drawn region differs from the reference, in um on the 1 um grid:
  centroid shift drawn - p02 (x + fly's right, y + ventral); boundary distance = from each drawn outline voxel to the nearest p02 outline voxel (median, p95, max).
"""
import argparse
import csv
import gzip
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = {"MED": "#e6194a", "LO": "#3db54a", "LP": "#4d6fe0"}


def read_seg_nrrd(path):
    """Header dict and voxel array (i, j, k). Handles the 3D single-layer, gzip form Slicer wrote here."""
    raw = open(path, "rb").read()
    end = raw.index(b"\n\n")
    head = {}
    for line in raw[:end].decode("latin-1").splitlines():
        if line.startswith("#") or line.startswith("NRRD"):
            continue
        if ":=" in line:
            k, v = line.split(":=", 1)
        else:
            k, v = line.split(": ", 1)
        head[k] = v
    if head["dimension"] != "3" or head["encoding"] != "gzip" or head["type"] != "unsigned char":
        sys.exit(f"unexpected seg.nrrd form: dimension {head['dimension']}, encoding {head['encoding']}, type {head['type']}")
    sizes = [int(x) for x in head["sizes"].split()]
    return head, np.frombuffer(gzip.decompress(raw[end + 2:]), np.uint8).reshape(sizes, order="F")


def outline(m):
    return m & ~ndi.binary_erosion(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    _, absp = config(a.config)
    d = os.path.join(os.path.dirname(absp("synthmorph_outdir")), "meanbrain_lobe_drawing")
    out = os.path.join(d, "trial_check")
    os.makedirs(out, exist_ok=True)
    plan = json.load(open(os.path.join(d, "lobe_planes.json")))
    segs = plan["segments"]
    ld = lambda n: nib.load(os.path.join(d, n))  # noqa: E731
    im, im_planes, im_full = ld("meanbrain_lobes_drawn_labels.nii.gz"), ld("prefill_p02_planes.nii.gz"), ld("prefill_p02_labels.nii.gz")
    drawn, start, full = (np.asarray(x.dataobj).astype(np.int16) for x in (im, im_planes, im_full))
    head, seg = read_seg_nrrd(os.path.join(d, "meanbrain_lobes_drawn.seg.nrrd"))

    # ---- read back
    n_seg = sum(1 for k in head if k.endswith("_Name") and k.startswith("Segment"))
    in_file = [{"index": i, "name": head[f"Segment{i}_Name"], "id": head[f"Segment{i}_ID"], "label_value": int(head[f"Segment{i}_LabelValue"]),
                "layer": int(head[f"Segment{i}_Layer"])} for i in range(n_seg)]
    rb = {"labels_file": {"shape": list(im.shape), "axes": "".join(nib.aff2axcodes(im.affine)), "same_affine_as_prefill": bool(np.allclose(im.affine, im_planes.affine)),
                          "values": np.unique(drawn).tolist()},
          "seg_nrrd": {"sizes": head["sizes"], "space": head["space"], "space_directions": head["space directions"], "space_origin": head["space origin"], "segments": in_file},
          "regions": {}}
    for s in segs:
        v, name = s["value"], s["name"]
        entry = next((e for e in in_file if e["name"] == name), None)
        m = drawn == v
        idx = np.nonzero(m.any((1, 2)))[0]
        rb["regions"][name] = {"in_seg_nrrd": entry is not None, "seg_nrrd_equals_labels_file": bool(entry is not None and np.array_equal(seg == entry["label_value"], m)),
                               "voxels_drawn": int(m.sum()), "voxels_prefill_planes": int((start == v).sum()),
                               "x_um_drawn": [int(idx[0]), int(idx[-1])] if len(idx) else None,
                               "x_um_full_guess": np.nonzero((full == v).any((1, 2)))[0][[0, -1]].tolist()}
    json.dump(rb, open(os.path.join(out, "readback.json"), "w"), indent=1)
    print(json.dumps(rb, indent=1))

    # ---- planes
    names = {s["value"]: s["name"] for s in segs}
    side_vals = {s: [x["value"] for x in segs if x["name"].endswith(s)] for s in "LR"}
    region_start = {v: set(np.nonzero((start == v).any((0, 1)))[0].tolist()) for v in names}
    rows = []
    diff = drawn != start
    print("planes differing from prefill:", np.nonzero(diff.any((0, 1)))[0].tolist())
    for s in "LR":
        vals = side_vals[s]
        lobe_start = sorted(set().union(*[region_start[v] for v in vals]))
        for z in range(drawn.shape[2]):
            a0, b0 = start[:, :, z], drawn[:, :, z]
            sel = np.isin(a0, vals) | np.isin(b0, vals)
            n = int(((a0 != b0) & sel).sum())
            if not n:
                continue
            row = {"lobe": s, "z_um": z, "voxels_changed": n, "start_plane_for_lobe": z in lobe_start}
            for v in vals:
                nm = names[v].split("_")[0]
                row[f"{nm}_added"] = int(((b0 == v) & (a0 != v)).sum())
                row[f"{nm}_removed"] = int(((a0 == v) & (b0 != v)).sum())
                row[f"{nm}_start_plane"] = z in region_start[v]
            rows.append(row)
    with open(os.path.join(out, "planes_changed.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r)

    # ---- drawn voxels on planes that were not start planes (of the region, or of the lobe), and lobe-level plane list
    off = []
    for v in names:
        m = drawn == v
        for z in np.nonzero(m.any((0, 1)))[0].tolist():
            if z not in region_start[v]:
                s = names[v][-1]
                off.append({"region": names[v], "z_um": z, "voxels": int(m[:, :, z].sum()),
                            "start_plane_for_lobe": any(z in region_start[u] for u in side_vals[s])})
    print("drawn on a plane that is not a start plane of that region:", off)
    removed_all = [{"region": names[v], "z_um": z} for v in names for z in sorted(region_start[v]) if not (drawn[:, :, z] == v).any()]
    print("start planes of a region now emptied:", removed_all)

    # ---- per region, per plane
    shift_rows = []
    for v, name in names.items():
        for z in range(drawn.shape[2]):
            ref = start[:, :, z] == v if z in region_start[v] else full[:, :, z] == v
            mine = drawn[:, :, z] == v
            if not (mine != ref).any() or (not mine.any() and z not in region_start[v]):
                continue
            row = {"region": name, "z_um": z, "reference": "start plane" if z in region_start[v] else "full guess", "area_p02_um2": int(ref.sum()), "area_drawn_um2": int(mine.sum()),
                   "voxels_added": int((mine & ~ref).sum()), "voxels_removed": int((ref & ~mine).sum()), "pieces_drawn": int(ndi.label(mine)[1]), "pieces_p02": int(ndi.label(ref)[1])}
            if mine.any() and ref.any():
                c1, c0 = np.array(ndi.center_of_mass(mine)), np.array(ndi.center_of_mass(ref))
                bd = ndi.distance_transform_edt(~outline(ref))[outline(mine)]
                row.update({"centroid_dx_um": round(float(c1[0] - c0[0]), 1), "centroid_dy_um": round(float(c1[1] - c0[1]), 1), "centroid_shift_um": round(float(np.linalg.norm(c1 - c0)), 1),
                            "boundary_median_um": round(float(np.median(bd)), 1), "boundary_p95_um": round(float(np.percentile(bd, 95)), 1), "boundary_max_um": round(float(bd.max()), 1)})
            shift_rows.append(row)
    fields = ["region", "z_um", "reference", "area_p02_um2", "area_drawn_um2", "voxels_added", "voxels_removed", "centroid_dx_um", "centroid_dy_um", "centroid_shift_um",
              "boundary_median_um", "boundary_p95_um", "boundary_max_um", "pieces_drawn", "pieces_p02"]
    with open(os.path.join(out, "region_plane_shifts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(shift_rows)
    for r in shift_rows:
        print(r)

    # ---- figure: shallowest, middle and deepest changed plane of the left lobe (or the only lobe changed); Slicer's orientation
    side = "L" if any(r["lobe"] == "L" for r in rows) else "R"
    zs = sorted(r["z_um"] for r in rows if r["lobe"] == side)
    picks = sorted({zs[0], zs[len(zs) // 2], zs[-1]})
    nat_im = nib.load(plan["native"])
    nat = nat_im.dataobj
    sp = float(nat_im.header.get_zooms()[0])
    box = plan["view_boxes"][side]
    xs, ys = np.arange(drawn.shape[0]), np.arange(drawn.shape[1])
    fig, axes = plt.subplots(1, len(picks), figsize=(5.2 * len(picks), 5.6), facecolor="black", squeeze=False)
    for ax, z in zip(axes[0], picks):
        img = np.asarray(nat[:, :, z]).astype(np.float32)
        i0, i1 = int(box["x"][0] / sp), int(box["x"][1] / sp) + 1
        j0, j1 = int(box["y"][0] / sp), int(box["y"][1] / sp) + 1
        lo, hi = np.percentile(img[i0:i1, j0:j1], (1, 99.8))
        ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", extent=(-sp / 2, sp * (img.shape[0] - 0.5), sp * (img.shape[1] - 0.5), -sp / 2))
        for v in side_vals[side]:
            nm = names[v].split("_")[0]
            ref = start[:, :, z] == v if z in region_start[v] else full[:, :, z] == v
            mine = drawn[:, :, z] == v
            if ref.any():
                ax.contour(xs, ys, ref.astype(float).T, levels=[0.5], colors="white", linewidths=1.0, linestyles="--")
            if mine.any():
                ax.contour(xs, ys, mine.astype(float).T, levels=[0.5], colors=COLOURS[nm], linewidths=1.5)
        ax.set_xlim(box["x"][1], box["x"][0])    # as in Slicer: the fly's left lobe on screen right
        ax.set_ylim(box["y"][1], box["y"][0])
        ax.set_xticks([])
        ax.set_yticks([])
        tag = {zs[0]: "shallowest changed", zs[-1]: "deepest changed"}.get(z, "middle changed")
        ax.set_title(f"z = {z} um ({tag})", color="white", fontsize=12)
        ax.plot([box["x"][1] - 6, box["x"][1] - 56], [box["y"][1] - 6, box["y"][1] - 6], color="white", lw=2.2)
    fig.suptitle(f"{'Left' if side == 'L' else 'Right'} lobe, native meanbrain plane; display scale 1-99.8 percentile per panel; scale bar 50 um", color="white", fontsize=12, y=0.985)
    fig.text(0.5, 0.02, "Solid: your outlines (red MED, green LO, blue LP). White dashed: p02's guess.", color="white", fontsize=11, ha="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.07, wspace=0.03)
    png = os.path.join(out, "trial_outlines_vs_p02.png")
    fig.savefig(png, dpi=170, facecolor="black")
    print("figure planes", picks, png)


if __name__ == "__main__":
    main()
