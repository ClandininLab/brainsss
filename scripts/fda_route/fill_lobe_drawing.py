"""Fill between the hand-drawn lobe planes, on a copy. The drawing files are only read (md5 recorded before and after).

    python fill_lobe_drawing.py --config config_synthmorph.json --version fill_v2 [--figure-only] [--source DIR] [--outdir DIR]

Writes <drawing folder>/<version>/ (or --outdir):
  input_copy/                           copies of meanbrain_lobes_drawn.seg.nrrd and _labels.nii.gz; everything below is built from the copy of the labels file.
  drawn_planes_clean.nii.gz             kept planes only (copies dropped, small stray pieces removed, small holes closed if the version says so).
  meanbrain_lobes_filled_labels.nii.gz  filled regions, same grid and values as the drawing (MED_L 1, LO_L 2, LP_L 3, MED_R 4, LO_R 5, LP_R 6).
  dropped_planes.csv, strays_removed.csv, holes_closed.csv, plane_areas.csv, region_summary.csv, leave_one_out.csv, fill_report.json,
  horizontal_cut_LO.json, qc_filled_outlines.png; pieces_removed.csv (fill_v3 on); with compare_with: compare_<it>_regions.csv,
  compare_<it>_leave_one_out.csv and (fill_v3 on) changed_since_<it>.csv.
--source: folder holding the two drawing files (default: the drawing folder). --outdir: write somewhere else (used to re-run fill_v1 from its input copy).

Kept planes (VERSIONS below): per lobe, the plane positions drawn on; a region on a kept plane is kept unless listed in drop_regions for that plane.
Every other region-on-plane with voxels is a copy made by the old 2-plane brush and is dropped (dropped_planes.csv, one row per region and plane).
Strays: 2D pieces (8-connected) smaller than STRAY_UM2 that are not the largest piece of that region on that kept plane.
Holes (versions with close_holes_max > 0): 4-connected unlabelled holes inside one region on a kept plane, up to close_holes_max voxels, are set to that region.
Gaps enclosed by two or more regions are not holes of any one region and stay as drawn.
Fill: per region, between consecutive kept planes a < z < b: signed distance d = edt(outside) - edt(inside) in the plane (1 um grid, negative inside), linear in z:
d(z) = (1 - t) d_a + t d_b, t = (z - a) / (b - a); inside where d < 0. A voxel inside several regions goes to the one with the smallest d. Voxels of regions kept on that
plane are never overwritten (counted as blocked). No extrapolation: each region stops at its first and last kept plane. Kept planes are copied unchanged.
Small pieces (versions with remove_pieces_max > 0; corner contact does not connect): on kept planes before the fill and on every plane after it, 2D pieces
(4-connected) of a region smaller than remove_pieces_max voxels that are not its largest piece on that plane; then, after the fill, 3D pieces (6-connected) of a
region smaller than remove_pieces_max voxels. All set to background; listed in pieces_removed.csv.
changed_since_<compare_with>.csv: region-on-plane differences between this input copy and the compared version's input copy.
Leave-one-out: for each interior kept plane k of a region, refill k from the region's kept planes before and after it (that region alone) and compare with the drawn plane:
Dice, and outline-to-outline distance in both directions pooled (median, p95, max), in um.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

KEEP_V1 = {"L": [20, 22, 31, 40, 50, 60, 70, 80, 90, 100, 110, 115, 120, 130, 135, 140, 150, 160, 170, 180, 190, 194],
           "R": [20, 22, 31, 40, 50, 60, 70, 80, 90, 100, 110, 113, 120, 130, 132, 140, 150, 160, 170, 179, 195]}
VERSIONS = {
    "fill_v1": {"planes": KEEP_V1, "drop_regions": {}, "close_holes_max": 0},
    # v2: new left planes every 5 um and 145/155; new right planes 25 and 145; right copy planes 39-139 edited by hand are kept, except the regions not edited there.
    "fill_v2": {"planes": {"L": sorted(KEEP_V1["L"] + [25, 45, 55, 65, 75, 85, 95, 105, 145, 155]),
                           "R": sorted(KEEP_V1["R"] + [25, 145, 39, 49, 59, 69, 79, 89, 99, 109, 119, 129, 139])},
                "drop_regions": {"LP_R": [69, 79, 89, 99], "LO_R": [129, 139]}, "close_holes_max": 5, "compare_with": "fill_v1"},
}
# v3: new left planes 27, 29, 35; MED_L redrawn on copy plane 30 (LO_L, LP_L there still copies); MED_R and LO_R redrawn on copy plane 149.
VERSIONS["fill_v3"] = {"planes": {"L": sorted(VERSIONS["fill_v2"]["planes"]["L"] + [27, 29, 30, 35]), "R": sorted(VERSIONS["fill_v2"]["planes"]["R"] + [149])},
                       "drop_regions": dict(VERSIONS["fill_v2"]["drop_regions"], LO_L=[30], LP_L=[30]), "close_holes_max": 5, "remove_pieces_max": 5,
                       "compare_with": "fill_v2"}
FOUR = ndi.generate_binary_structure(2, 1)
SIX = ndi.generate_binary_structure(3, 1)
STRAY_UM2 = 20
MARGIN = 6
EIGHT = np.ones((3, 3), bool)
FIG_PLANES = [25, 40, 110, 160, "last"]
FIG_Z_RANGE = (8, 206)
LO_CUT_Z = (130, 170)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sdf(m):
    return ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)


def outline(m):
    return m & ~ndi.binary_erosion(m)


def outline_dist(a, b):
    oa, ob = outline(a), outline(b)
    d = np.concatenate([ndi.distance_transform_edt(~ob)[oa], ndi.distance_transform_edt(~oa)[ob]])
    return float(np.median(d)), float(np.percentile(d, 95)), float(d.max())


def region_keep(spec, names, side_vals):
    """Kept planes per region value."""
    return {v: [z for z in spec["planes"][names[v][-1]] if z not in spec["drop_regions"].get(names[v], [])] for sd in side_vals for v in side_vals[sd]}


def drop_small_2d(sl, v, max_vox, stage, z, log):
    """Remove 4-connected pieces of v smaller than max_vox that are not the largest piece, in place on the 2D label slice sl."""
    cc, n = ndi.label(sl == v, FOUR)
    if n < 2:
        return
    sizes = np.bincount(cc.ravel())[1:]
    big = int(np.argmax(sizes)) + 1
    for k in range(1, n + 1):
        if k != big and sizes[k - 1] < max_vox:
            ij = np.argwhere(cc == k)
            sl[cc == k] = 0
            log.append({"stage": stage, "region_value": v, "z_um": z, "voxels": int(sizes[k - 1]), "x_um": ij[:, 0].tolist(), "y_um": ij[:, 1].tolist()})


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        if rows:
            keys = fields or list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--version", required=True, choices=sorted(VERSIONS))
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--source")
    ap.add_argument("--outdir")
    a = ap.parse_args()
    _, absp = config(a.config)
    d = os.path.join(os.path.dirname(absp("synthmorph_outdir")), "meanbrain_lobe_drawing")
    out = a.outdir or os.path.join(d, a.version)
    plan = json.load(open(os.path.join(d, "lobe_planes.json")))
    segs = plan["segments"]
    names = {s["value"]: s["name"] for s in segs}
    colours = {s["value"]: s["colour"] for s in segs}
    side_vals = {sd: [s["value"] for s in segs if s["name"].endswith(sd)] for sd in "LR"}
    spec = VERSIONS[a.version]
    if not a.figure_only:
        fill(a.source or d, d, out, a.version, spec, names, side_vals)
    figure(d, out, a.version, spec, plan, names, colours, side_vals)


def fill(src_dir, d, out, version, spec, names, side_vals):
    keep_r = region_keep(spec, names, side_vals)
    kset = {v: set(ks) for v, ks in keep_r.items()}
    os.makedirs(os.path.join(out, "input_copy"), exist_ok=True)
    src = {n: os.path.join(src_dir, n) for n in ("meanbrain_lobes_drawn.seg.nrrd", "meanbrain_lobes_drawn_labels.nii.gz")}
    md5_before = {n: md5(p) for n, p in src.items()}
    for n, p in src.items():
        shutil.copy2(p, os.path.join(out, "input_copy", n))
    md5_copy = {n: md5(os.path.join(out, "input_copy", n)) for n in src}
    im = nib.load(os.path.join(out, "input_copy", "meanbrain_lobes_drawn_labels.nii.gz"))
    drawn = np.asarray(im.dataobj).astype(np.int16)
    nz = drawn.shape[2]

    # ---- keep / drop, per region and plane
    clean = np.zeros_like(drawn)
    dropped = []
    for sd, vals in side_vals.items():
        lobe = np.isin(drawn, vals)
        has = np.nonzero(lobe.any((0, 1)))[0].tolist()
        missing = [z for z in spec["planes"][sd] if z not in has]
        if missing:
            sys.exit(f"kept planes without drawing, lobe {sd}: {missing}")
        for v in vals:
            for z in np.nonzero((drawn == v).any((0, 1)))[0].tolist():
                if z in kset[v]:
                    clean[:, :, z][drawn[:, :, z] == v] = v
                    continue
                m = drawn[:, :, z] == v
                dropped.append({"lobe": sd, "region": names[v], "z_um": z, "voxels": int(m.sum()), "region_kept_on_plane_above": (z + 1) in kset[v],
                                "voxels_not_same_label_on_plane_above": int((m & (drawn[:, :, z + 1] != v)).sum())})
    # ---- strays and small holes on kept planes
    strays, holes, pieces_log = [], [], []
    for v, name in names.items():
        for z in keep_r[v]:
            m = clean[:, :, z] == v
            cc, n = ndi.label(m, EIGHT)
            if n >= 2:
                sizes = np.bincount(cc.ravel())[1:]
                big = int(np.argmax(sizes)) + 1
                for k in range(1, n + 1):
                    if k != big and sizes[k - 1] < STRAY_UM2:
                        ij = np.argwhere(cc == k)
                        clean[:, :, z][cc == k] = 0
                        strays.append({"region": name, "z_um": z, "voxels": int(sizes[k - 1]), "x_um": ij[:, 0].tolist(), "y_um": ij[:, 1].tolist()})
            if spec.get("remove_pieces_max"):
                drop_small_2d(clean[:, :, z], v, spec["remove_pieces_max"], "kept plane, 2D 4-connected, before fill", z, pieces_log)
            if spec["close_holes_max"]:
                m = clean[:, :, z] == v
                hc, hn = ndi.label(ndi.binary_fill_holes(m) & ~m)
                for k in range(1, hn + 1):
                    h = hc == k
                    ij = np.argwhere(h)
                    unlabelled = not clean[:, :, z][h].any()
                    row = {"region": name, "z_um": z, "voxels": len(ij), "x_um": ij[:, 0].tolist(), "y_um": ij[:, 1].tolist(), "unlabelled": unlabelled}
                    row["closed"] = bool(unlabelled and len(ij) <= spec["close_holes_max"])
                    if row["closed"]:
                        clean[:, :, z][h] = v
                    holes.append(row)
    nib.save(nib.Nifti1Image(clean, im.affine, im.header), os.path.join(out, "drawn_planes_clean.nii.gz"))

    # ---- fill
    filled = clean.copy()
    overlap_vox, blocked_vox, region_planes = {}, {}, {}
    for sd, vals in side_vals.items():
        lobe = np.isin(clean, vals)
        ii, jj = np.nonzero(lobe.any(2))
        bx = (max(ii.min() - MARGIN, 0), min(ii.max() + MARGIN + 1, clean.shape[0]))
        by = (max(jj.min() - MARGIN, 0), min(jj.max() + MARGIN + 1, clean.shape[1]))
        crop = clean[bx[0]:bx[1], by[0]:by[1], :]
        sd_planes = {}
        for v in vals:
            ks = [z for z in keep_r[v] if (crop[:, :, z] == v).any()]
            inside = [z for z in keep_r[v] if ks[0] < z < ks[-1] and z not in ks]
            if inside:
                sys.exit(f"{names[v]}: kept planes inside its range without drawing: {inside}")
            region_planes[v] = ks
            sd_planes[v] = {z: sdf(crop[:, :, z] == v) for z in ks}
        n_over = n_block = 0
        for z in range(nz):
            to_fill = [v for v in vals if region_planes[v][0] < z < region_planes[v][-1] and z not in kset[v]]
            if not to_fill:
                continue
            kept_here = np.isin(crop[:, :, z], vals)
            best = np.full(crop.shape[:2], np.inf)
            lab = np.zeros(crop.shape[:2], np.int16)
            for v in to_fill:
                ks = region_planes[v]
                i = int(np.searchsorted(ks, z))
                z0, z1 = ks[i - 1], ks[i]
                t = (z - z0) / float(z1 - z0)
                dz = (1 - t) * sd_planes[v][z0] + t * sd_planes[v][z1]
                ins = dz < 0
                n_over += int((ins & (lab > 0)).sum())
                take = ins & (dz < best)
                lab[take] = v
                best[take] = dz[take]
            n_block += int(((lab > 0) & kept_here).sum())
            put = (lab > 0) & ~kept_here
            filled[bx[0]:bx[1], by[0]:by[1], z][put] = lab[put]
        overlap_vox[sd] = n_over
        blocked_vox[sd] = n_block
    if spec.get("remove_pieces_max"):
        mx = spec["remove_pieces_max"]
        for v in names:
            ks = region_planes[v]
            for z in range(ks[0], ks[-1] + 1):
                drop_small_2d(filled[:, :, z], v, mx, "any plane, 2D 4-connected, after fill", z, pieces_log)
            cc, n = ndi.label(filled == v, SIX)
            sizes = np.bincount(cc.ravel())[1:]
            for k in np.nonzero(sizes < mx)[0] + 1:
                ijk = np.argwhere(cc == k)
                filled[cc == k] = 0
                pieces_log.append({"stage": "3D 6-connected, after fill", "region_value": v, "z_um": ijk[:, 2].tolist(), "voxels": len(ijk),
                                   "x_um": ijk[:, 0].tolist(), "y_um": ijk[:, 1].tolist()})
    for r in pieces_log:
        r["region"] = names[r.pop("region_value")]
        r["on_kept_plane"] = all(z in kset[[v for v in names if names[v] == r["region"]][0]] for z in np.atleast_1d(r["z_um"]))
    nib.save(nib.Nifti1Image(filled, im.affine, im.header), os.path.join(out, "meanbrain_lobes_filled_labels.nii.gz"))

    # ---- checks
    area_rows, summary, loo = [], [], []
    for v, name in names.items():
        ks = region_planes[v]
        m = filled == v
        kept_same = bool(all(np.array_equal(m[:, :, z], clean[:, :, z] == v) for z in keep_r[v]))
        areas = m.sum((0, 1))
        zr = range(ks[0], ks[-1] + 1)
        empty = [z for z in zr if areas[z] == 0]
        outside = int(m.sum() - m[:, :, ks[0]:ks[-1] + 1].sum())
        pieces2d, pieces4 = {}, {}
        for z in zr:
            n = ndi.label(m[:, :, z], EIGHT)[1]
            pieces2d[z] = n
            pieces4[z] = ndi.label(m[:, :, z], FOUR)[1]
            area_rows.append({"region": name, "z_um": z, "kept_plane": z in ks, "area_um2": int(areas[z]), "pieces_2d": n})
        jumps = [(abs(int(areas[z + 1]) - int(areas[z])), z, z + 1) for z in range(ks[0], ks[-1])]
        ratios = [(max(areas[z + 1], areas[z]) / max(min(areas[z + 1], areas[z]), 1), z, z + 1) for z in range(ks[0], ks[-1])]
        j, r = max(jumps), max(ratios)
        cc6, n6 = ndi.label(m)
        cc26, n26 = ndi.label(m, np.ones((3, 3, 3), bool))
        s6 = sorted(np.bincount(cc6.ravel())[1:].tolist(), reverse=True)
        summary.append({"region": name, "first_plane": ks[0], "last_plane": ks[-1], "kept_planes": len(ks), "volume_um3": int(m.sum()),
                        "empty_planes_inside_range": str(empty), "voxels_outside_range": outside, "kept_planes_unchanged": kept_same,
                        "components_6conn": n6, "component_sizes_6conn_top3": str(s6[:3]), "components_26conn": n26,
                        "planes_with_gt1_piece_2d": str([z for z, n in pieces2d.items() if n > 1]),
                        "largest_area_jump_um2": j[0], "largest_jump_planes": f"{j[1]}-{j[2]}", "largest_area_ratio": round(float(r[0]), 2),
                        "largest_ratio_planes": f"{r[1]}-{r[2]}"})
        if spec.get("remove_pieces_max"):
            summary[-1]["planes_with_gt1_piece_2d_4conn"] = str([z for z, n in pieces4.items() if n > 1])
            summary[-1]["components_6conn_lt_remove_max"] = int((np.bincount(cc6.ravel())[1:] < spec["remove_pieces_max"]).sum())
        for i in range(1, len(ks) - 1):
            p, k, n = ks[i - 1], ks[i], ks[i + 1]
            t = (k - p) / float(n - p)
            ref = clean[:, :, k] == v
            dz = (1 - t) * sdf(clean[:, :, p] == v) + t * sdf(clean[:, :, n] == v)
            got = dz < 0
            dice = 2 * (got & ref).sum() / max(got.sum() + ref.sum(), 1)
            row = {"region": name, "z_um": k, "from_planes": f"{p},{n}", "gap_um": n - p, "area_drawn_um2": int(ref.sum()), "area_refilled_um2": int(got.sum()),
                   "dice": round(float(dice), 3)}
            if got.any():
                med, p95, mx = outline_dist(ref, got)
                row.update({"outline_median_um": round(med, 1), "outline_p95_um": round(p95, 1), "outline_max_um": round(mx, 1)})
            loo.append(row)
    md5_after = {n: md5(p) for n, p in src.items()}
    rep = {"version": version, "source": src, "md5_drawing_before": md5_before, "md5_copy": md5_copy, "md5_drawing_after": md5_after,
           "drawing_unchanged": md5_before == md5_after, "copy_equals_drawing": md5_before == md5_copy, "planes": spec["planes"], "drop_regions": spec["drop_regions"],
           "close_holes_max": spec["close_holes_max"], "region_on_plane_dropped": len(dropped),
           "planes_dropped": {sd: sorted({r["z_um"] for r in dropped if r["lobe"] == sd} - set(spec["planes"][sd])) for sd in side_vals},
           "strays_removed": strays, "holes_closed": [h for h in holes if h["closed"]], "holes_left": [h for h in holes if not h["closed"]],
           "region_planes": {names[v]: ks for v, ks in region_planes.items()}, "voxels_inside_more_than_one_region": overlap_vox,
           "filled_voxels_blocked_by_kept_region": blocked_vox, "labels_overlap_check": "single label volume"}
    if spec.get("remove_pieces_max"):
        rep["remove_pieces_max"] = spec["remove_pieces_max"]
        rep["pieces_removed"] = [{k: r[k] for k in ("stage", "region", "z_um", "voxels", "on_kept_plane")} for r in pieces_log]
        write_csv(os.path.join(out, "pieces_removed.csv"), pieces_log)
    json.dump(rep, open(os.path.join(out, "fill_report.json"), "w"), indent=1)
    loo_fields = ["region", "z_um", "from_planes", "gap_um", "area_drawn_um2", "area_refilled_um2", "dice", "outline_median_um", "outline_p95_um", "outline_max_um"]
    write_csv(os.path.join(out, "dropped_planes.csv"), dropped)
    write_csv(os.path.join(out, "strays_removed.csv"), strays)
    write_csv(os.path.join(out, "holes_closed.csv"), holes)
    write_csv(os.path.join(out, "plane_areas.csv"), area_rows)
    write_csv(os.path.join(out, "region_summary.csv"), summary)
    write_csv(os.path.join(out, "leave_one_out.csv"), loo, loo_fields)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("planes", "region_planes", "source")}, indent=1))
    for r in summary:
        print(r)

    # ---- side by side with the compared version
    prev = spec.get("compare_with")
    pdir = os.path.join(d, prev) if prev else None
    if prev and os.path.isdir(pdir):
        tp, tv = prev.replace("fill_", ""), version.replace("fill_", "")
        s1 = {r["region"]: r for r in csv.DictReader(open(os.path.join(pdir, "region_summary.csv")))}
        comp = []
        for r in summary:
            for k in r:
                if k != "region":
                    comp.append({"region": r["region"], "metric": k, prev: s1[r["region"]].get(k, ""), version: r[k]})
        write_csv(os.path.join(out, f"compare_{prev}_regions.csv"), comp)
        l1 = {(r["region"], int(r["z_um"])): r for r in csv.DictReader(open(os.path.join(pdir, "leave_one_out.csv")))}
        l2 = {(r["region"], r["z_um"]): r for r in loo}
        order = [n for n in names.values()]
        rows = []
        for key in sorted(set(l1) | set(l2), key=lambda x: (order.index(x[0]), x[1])):
            row = {"region": key[0], "z_um": key[1]}
            for tag, src_rows in ((tp, l1), (tv, l2)):
                r = src_rows.get(key, {})
                for f in loo_fields[2:]:
                    row[f"{f}_{tag}"] = r.get(f, "")
            rows.append(row)
        write_csv(os.path.join(out, f"compare_{prev}_leave_one_out.csv"), rows)
        if version != "fill_v2":       # fill_v2 predates this table
            old = np.asarray(nib.load(os.path.join(pdir, "input_copy", "meanbrain_lobes_drawn_labels.nii.gz")).dataobj).astype(np.int16)
            pk = region_keep(VERSIONS[prev], names, side_vals)
            ch = []
            for v, name in names.items():
                for z in np.nonzero(((old == v) != (drawn == v)).any((0, 1)))[0].tolist():
                    a, b = old[:, :, z] == v, drawn[:, :, z] == v
                    row = {"lobe": name[-1], "region": name, "z_um": z, f"kept_in_{prev}": z in pk[v], f"kept_in_{version}": z in kset[v],
                           f"area_{prev}_input": int(a.sum()), "area_now": int(b.sum()), "added": int((b & ~a).sum()), "removed": int((a & ~b).sum())}
                    if a.any() and b.any():
                        row["dice"] = round(float(2 * (a & b).sum() / (a.sum() + b.sum())), 3)
                        row["outline_median_um"], _, row["outline_max_um"] = (round(x, 1) for x in outline_dist(a, b))
                    ch.append(row)
            write_csv(os.path.join(out, f"changed_since_{prev}.csv"), ch)


def lo_cut(filled, y, val, zr):
    """z values in zr with no voxel of val in the horizontal cut at y, as runs; and the number of 8-connected pieces of val in the cut within zr."""
    row = filled[:, y, zr[0]:zr[1] + 1] == val
    empty = [zr[0] + i for i in np.nonzero(~row.any(0))[0].tolist()]
    runs = []
    for z in empty:
        if runs and z == runs[-1][1] + 1:
            runs[-1][1] = z
        else:
            runs.append([z, z])
    return {"empty_z_runs": runs, "pieces_in_cut": int(ndi.label(row, EIGHT)[1])}


def figure(d, out, version, spec, plan, names, colours, side_vals):
    filled = np.asarray(nib.load(os.path.join(out, "meanbrain_lobes_filled_labels.nii.gz")).dataobj).astype(np.int16)
    nat_im = nib.load(plan["native"])
    nat = nat_im.dataobj
    sp = float(nat_im.header.get_zooms()[0])
    xs, ys, zs = np.arange(filled.shape[0]), np.arange(filled.shape[1]), np.arange(filled.shape[2])
    planes = spec["planes"]
    last = {sd: planes[sd][-1] for sd in "LR"}
    cols = ["R", "L"]                     # right lobe on screen left, as in Slicer
    boxes = plan["view_boxes"]
    nrow = len(FIG_PLANES) + 1
    pw = 4.6
    ph = [pw * (boxes["L"]["y"][1] - boxes["L"]["y"][0]) / (boxes["L"]["x"][1] - boxes["L"]["x"][0])] * len(FIG_PLANES)
    ph.append(pw * (FIG_Z_RANGE[1] - FIG_Z_RANGE[0]) / (boxes["L"]["x"][1] - boxes["L"]["x"][0]))
    fig_h = sum(ph) + 1.6
    fig = plt.figure(figsize=(2 * pw + 0.9, fig_h), facecolor="black")
    gs = fig.add_gridspec(nrow, 2, height_ratios=ph, left=0.75 / (2 * pw + 0.9), right=0.995, top=1 - 1.05 / fig_h, bottom=0.55 / fig_h, wspace=0.03, hspace=0.06)
    ymid = {}
    for sd in "LR":
        jj = np.nonzero(np.isin(filled, side_vals[sd]))[1]
        ymid[sd] = int(round(float(jj.mean())))
    for r, zp in enumerate(FIG_PLANES):
        for c, sd in enumerate(cols):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            z = last[sd] if zp == "last" else zp
            box = boxes[sd]
            img = np.asarray(nat[:, :, z]).astype(np.float32)
            i0, i1, j0, j1 = int(box["x"][0] / sp), int(box["x"][1] / sp) + 1, int(box["y"][0] / sp), int(box["y"][1] / sp) + 1
            lo, hi = np.percentile(img[i0:i1, j0:j1], (1, 99.8))
            ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", extent=(-sp / 2, sp * (img.shape[0] - 0.5), sp * (img.shape[1] - 0.5), -sp / 2))
            for v in side_vals[sd]:
                m = filled[:, :, z] == v
                if m.any():
                    ax.contour(xs, ys, m.astype(float).T, levels=[0.5], colors=[colours[v]], linewidths=1.5)
            ax.set_xlim(box["x"][1], box["x"][0])
            ax.set_ylim(box["y"][1], box["y"][0])
            ax.set_xticks([])
            ax.set_yticks([])
            drawn_here = "drawn plane" if z in planes[sd] else "filled"
            ax.set_title(f"{'Right' if sd == 'R' else 'Left'} lobe, z = {z} um ({drawn_here})", color="white", fontsize=10.5, pad=3)
            if r == 0:
                ax.plot([box["x"][1] - 6, box["x"][1] - 56], [box["y"][1] - 6, box["y"][1] - 6], color="white", lw=2)
                ax.text(box["x"][1] - 31, box["y"][1] - 10, "50 um", color="white", fontsize=8, ha="center", va="bottom")
    for c, sd in enumerate(cols):
        ax = fig.add_subplot(gs[nrow - 1, c])
        ax.set_facecolor("black")
        box = boxes[sd]
        j = int(round(ymid[sd] / sp))
        img = np.asarray(nat[:, j, :]).astype(np.float32)
        i0, i1 = int(box["x"][0] / sp), int(box["x"][1] / sp) + 1
        lo, hi = np.percentile(img[i0:i1, FIG_Z_RANGE[0]:FIG_Z_RANGE[1] + 1], (1, 99.8))
        ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", aspect="equal", extent=(-sp / 2, sp * (img.shape[0] - 0.5), img.shape[1] - 0.5, -0.5))
        for v in side_vals[sd]:
            m = filled[:, ymid[sd], :] == v
            if m.any():
                ax.contour(xs, zs, m.astype(float).T, levels=[0.5], colors=[colours[v]], linewidths=1.3)
        x_hi, x_lo = box["x"][1], box["x"][0]
        for z in planes[sd]:
            ax.plot([x_hi, x_hi - 5], [z, z], color="white", lw=1.4)
            ax.plot([x_lo, x_lo + 5], [z, z], color="white", lw=1.4)
        ax.set_xlim(x_hi, x_lo)
        ax.set_ylim(FIG_Z_RANGE[1], FIG_Z_RANGE[0])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{'Right' if sd == 'R' else 'Left'} lobe, horizontal cut at y = {ymid[sd]} um", color="white", fontsize=10.5, pad=3)
        if c == 0:
            ax.set_yticks([25, 50, 100, 150, 200])
            ax.tick_params(axis="y", colors="white", labelsize=8, length=3)
            ax.set_ylabel("z (um)", color="white", fontsize=9, labelpad=2)
    fig.suptitle(f"Filled MED, LO, LP ({version}) on the native meanbrain; 1-99.8 percentile per panel.\n"
                 "Rows 1-5: drawing planes; fly's left lobe on screen right, as in Slicer.\n"
                 "Bottom row: horizontal cut across planes, z increasing downward; white ticks = planes you drew on.",
                 color="white", fontsize=10, y=1 - 0.08 / fig_h, va="top")
    handles = [plt.Line2D([], [], color=colours[v], lw=2, label=names[v]) for sd in cols for v in side_vals[sd]]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, labelcolor="white", fontsize=9, bbox_to_anchor=(0.5, 0.0))
    png = os.path.join(out, "qc_filled_outlines.png")
    fig.savefig(png, dpi=150, facecolor="black")
    plt.close(fig)

    # ---- LO in the horizontal cut, z LO_CUT_Z; also the compared version at the same y when it exists
    lo_val = {sd: [v for v in side_vals[sd] if names[v].startswith("LO")][0] for sd in "LR"}
    cut = {"z_range": list(LO_CUT_Z), "y_um": ymid, version: {names[lo_val[sd]]: lo_cut(filled, ymid[sd], lo_val[sd], LO_CUT_Z) for sd in "LR"}}
    prev = spec.get("compare_with")
    v1 = os.path.join(d, prev, "meanbrain_lobes_filled_labels.nii.gz") if prev else ""
    if prev and os.path.exists(v1):
        f1 = np.asarray(nib.load(v1).dataobj).astype(np.int16)
        cut[f"{prev}_same_y"] = {names[lo_val[sd]]: lo_cut(f1, ymid[sd], lo_val[sd], LO_CUT_Z) for sd in "LR"}
    json.dump(cut, open(os.path.join(out, "horizontal_cut_LO.json"), "w"), indent=1)
    print(png, json.dumps(cut))


if __name__ == "__main__":
    main()
