"""One combined label set in meanbrain space: JRC2018F central-brain labels pulled through the inverse of s07, plus the hand-drawn optic lobes (fill_v3).

    python combine_meanbrain_labels.py --config config_synthmorph.json [--replace]

Reads (never writes): meanbrain_lobe_drawing/fill_v3/meanbrain_lobes_filled_labels.nii.gz, bifrost_verify/jrc_labels_in_fda_space_1um_lobemask.nii.gz,
meanbrain_to_FDA_synthmorph/s07/{affine_stage.mat, bifrost/transform.h5}, meanbrain_brainmask_2um_withOL.nii.gz, jrc2018f_neuropil_label_names.csv, the native
meanbrain (lobe_planes.json "native"). Refuses to run if the output folder exists, unless --replace (the current build is moved into superseded_<time>/).
Writes <jrc_bridge_work>/meanbrain_combined_labels/:
  meanbrain_combined_labels.nii.gz          uint16 on the 1 um drawing grid (668 x 313 x 241, fill_v3's header; voxel (i, j, k) = meanbrain point (i, j, k) um).
  meanbrain_combined_labels_native.nii.gz   the same, nearest neighbour on the native meanbrain grid (1024 x 480 x 241, 0.65282 x 0.65282 x 1 um, native header).
  meanbrain_combined_labels_lut.csv         id, name, side, source, volume_um3 (1 um grid), voxels_native, volume_um3_native, certainty (drawn: the
                                            drawn lobes; lower: paired JRC regions flagged in volumes_left_right.csv; standard: the rest).
  meanbrain_combined_labels.ctbl            Slicer colour table (drawn regions in the drawing colours).
  detached_pieces.csv                       central-label pieces of >= MIN_PIECE voxels that are not the label's largest piece (kept, listed).
  wrong_side_pieces_removed.csv             detached pieces of a paired label (_L/_R) whose centre is on the other side of the midline (removed).
  volumes_left_right.csv                    L and R volume per paired region, its L/R ratio, JRC2018F's own L/R ratio (voxels in its 2 um label file), the
                                            difference in %, a flag where it exceeds 10%, and for flagged regions the side that is larger than JRC's ratio
                                            implies, the excess (um3) and where it sits (see below); volumes_left_right_mirror_detail.csv lists all of it.
  combine_report.json                       input md5 (before and after), counts, checks.   qc_combined_labels.png
Central labels: meanbrain voxel m (um) -> s07 affine^-1 -> FDA 2 um voxel -> SynthMorph^-1 (damped Newton, as synthmorph_compose) -> FDA point -> nearest
neighbour in the lobe-masked FDA labels. Only voxels inside the meanbrain brain mask (2 um mask read at the 1 um voxel by linear interpolation, >= 0.5).
Optic-lobe JRC labels (MED, LO, LP both sides, unnamed_2, unnamed_52) are dropped everywhere. The drawn regions are then written over everything, with the
JRC id of the same name (MED_L 71, LO_L 53, LP_L 69, MED_R 25, LO_R 3, LP_R 22). Last, each central label's 6-connected pieces smaller than MIN_PIECE voxels
(other than its largest) are set to 0; then detached pieces of paired labels whose centre lies on the other side of the midline (mean over paired labels
of the midpoint between left and right centroids) are set to 0. Drawn regions are copied unchanged and not clipped to the mask.
Where the extra volume sits (flagged regions): the label map is mirrored about the midline (x -> 2 * midline - x). For region X larger on side S than
JRC2018F's ratio implies: net per region N = (voxels of X_S whose mirror point is N on the other side) - (voxels of X on the other side whose mirror point is N
on side S). excess_um3 = V(X_S) - V(X_other) * J(X_S) / J(X_other).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from bifrost_map import SP as BM_SP, BifrostMap, _Field  # noqa: E402
from prepare_correction_routes import save_label  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FDA_SHAPE = (314, 146, 91)
FDA_GRID_UM = 2.0
CHUNK = 1_000_000
MIN_PIECE = 5
OPTIC_JRC = ["MED_L", "LO_L", "LP_L", "MED_R", "LO_R", "LP_R", "unnamed_2", "unnamed_52"]
UNPAIRED = ["NO", "PB", "SAD", "EB", "FB", "GNG", "PRW"]
FIG_Z = [40, 110, 180]
SIX = ndi.generate_binary_structure(3, 1)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pull_central(vox, root, lab_fda, lab_affine, log):
    """JRC id (lobe-masked FDA labels) at each meanbrain point vox (N,3 um) through the inverse of s07; also the inverse residual (um)."""
    H = C.read_h(os.path.join(root, "s07", "affine_stage.mat"))
    M, t = H[:3, :3], H[:3, 3]
    stored, _ = warp_in_array_axes(os.path.join(root, "s07", "bifrost", "transform.h5"), FDA_SHAPE)
    inv = object.__new__(BifrostMap)
    inv.SM = _Field(stored, 1, 200)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lab_affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    got = np.zeros(len(vox), np.uint16)
    res = np.full(len(vox), np.nan)
    for c0 in range(0, len(vox), CHUNK):
        v = vox[c0:c0 + CHUNK].astype(np.float64)
        xq = (v - t) @ np.linalg.inv(M).T / FDA_GRID_UM
        ok = np.all((xq >= 0) & (xq <= np.array(FDA_SHAPE) - 1), axis=1)
        pv, r = inv._inv_S(xq[ok])
        q = np.rint((pv * FDA_GRID_UM - lo) / G).astype(int)
        inside = np.all((q >= 0) & (q < np.array(lab_fda.shape)), axis=1)
        g = np.zeros(len(q), np.uint16)
        g[inside] = lab_fda[q[inside, 0], q[inside, 1], q[inside, 2]]
        idx = np.arange(c0, c0 + len(v))[ok]
        got[idx] = g
        res[idx] = r / BM_SP * FDA_GRID_UM
        log(f"chunk {c0 // CHUNK + 1}/{(len(vox) + CHUNK - 1) // CHUNK}")
    return got, res


def pieces(comb, k):
    """6-connected pieces of label k inside its bounding box: (slice, piece image, sizes)."""
    sl = ndi.find_objects((comb == k).astype(np.int8))[0]
    cc, _ = ndi.label(comb[sl] == k, SIX)
    return sl, cc, np.bincount(cc.ravel())[1:]


def piece_row(nm, k, ijk, largest):
    return {"label": nm, "id": k, "voxels_um3": len(ijk), "largest_piece_um3": largest, "x_um": f"{ijk[:, 0].min()}-{ijk[:, 0].max()}",
            "y_um": f"{ijk[:, 1].min()}-{ijk[:, 1].max()}", "z_um": f"{ijk[:, 2].min()}-{ijk[:, 2].max()}",
            "centre_um": [round(float(x), 1) for x in ijk.mean(0)]}


def midline(comb, ids):
    """Mean over paired labels of the midpoint between the left and right centroids (x, um)."""
    cx = {}
    for k in set(np.unique(comb).tolist()) - {0}:
        cx[k] = float(np.argwhere(comb == k)[:, 0].mean())
    bases = [n[:-2] for n in ids if n.endswith("_L") and n[:-2] + "_R" in ids]
    return float(np.mean([(cx[ids[b + "_L"]] + cx[ids[b + "_R"]]) / 2 for b in bases if ids[b + "_L"] in cx and ids[b + "_R"] in cx]))


def add_certainty(lut, lr):
    """certainty: 'drawn' for the drawn lobes, 'lower' for paired JRC regions whose L/R ratio differs from JRC2018F's by > 10% (both sides), 'standard' otherwise."""
    flagged = {r["region"] for r in lr if str(r["flag_gt_10pct"]) == "True"}
    for r in lut:
        base = r["name"][:-2] if r["name"][-2:] in ("_L", "_R") else r["name"]
        r["certainty"] = "drawn" if r["source"].startswith("drawn") else ("lower" if base in flagged else "standard")
    return lut


def write_lut(path, lut):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lut[0]))
        w.writeheader()
        w.writerows(lut)


def colour(i):
    """Distinct, deterministic colour for central labels (golden-ratio hue)."""
    import colorsys
    return colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.55, 0.95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--replace", action="store_true", help="move the current build into superseded_<time>/ and rebuild")
    ap.add_argument("--lut-only", action="store_true", help="add/refresh the certainty column of the existing LUT from volumes_left_right.csv; nothing else")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    work = os.path.dirname(root)
    out = os.path.join(work, "meanbrain_combined_labels")
    if a.lut_only:
        lp = os.path.join(out, "meanbrain_combined_labels_lut.csv")
        lut = [{k: v for k, v in r.items() if k != "certainty"} for r in csv.DictReader(open(lp))]
        lr = list(csv.DictReader(open(os.path.join(out, "volumes_left_right.csv"))))
        write_lut(lp, add_certainty(lut, lr))
        print({c: sorted(r["name"] for r in lut if r["certainty"] == c) for c in ("drawn", "lower")})
        return
    if os.path.exists(out):
        if not a.replace:
            sys.exit(f"{out} exists; not overwriting (use --replace to move the current build into superseded_<time>/)")
        keep = os.path.join(out, "superseded_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(keep)
        for n in os.listdir(out):
            if not n.startswith("superseded_") and os.path.join(out, n) != keep:
                os.rename(os.path.join(out, n), os.path.join(keep, n))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    o = lambda n: os.path.join(out, n)  # noqa: E731

    draw_dir = os.path.join(work, "meanbrain_lobe_drawing")
    plan = json.load(open(os.path.join(draw_dir, "lobe_planes.json")))
    inputs = {"fill_v3_labels": os.path.join(draw_dir, "fill_v3", "meanbrain_lobes_filled_labels.nii.gz"),
              "drawing_seg_nrrd": os.path.join(draw_dir, "meanbrain_lobes_drawn.seg.nrrd"),
              "drawing_labels": os.path.join(draw_dir, "meanbrain_lobes_drawn_labels.nii.gz"),
              "fda_labels_lobemask": os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"),
              "s07_affine": os.path.join(root, "s07", "affine_stage.mat"), "s07_transform_h5": os.path.join(root, "s07", "bifrost", "transform.h5"),
              "meanbrain_brainmask_2um": F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz"),
              "jrc_label_names": F.bridge(cfg, "jrc2018f_neuropil_label_names.csv"), "native_meanbrain": plan["native"],
              "jrc2018f_labels_2um": F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")}
    md5_before = {k: md5(p) for k, p in inputs.items()}
    log("input md5 done")

    rows = list(csv.DictReader(open(inputs["jrc_label_names"])))
    name = {int(r["id"]): r["name"] for r in rows}
    ids = {v: k for k, v in name.items()}
    im_d = nib.load(inputs["fill_v3_labels"])
    drawn = np.asarray(im_d.dataobj).astype(np.int32)
    shape = drawn.shape
    seg_name = {s["value"]: s["name"] for s in plan["segments"]}
    seg_col = {s["name"]: s["colour"] for s in plan["segments"]}

    # ---- brain mask on the 1 um grid
    li = (np.asarray(nib.load(inputs["meanbrain_brainmask_2um"]).dataobj) > 0).astype(np.float32)
    mask = np.zeros(shape, bool)
    gi = [np.arange(n) / 2.0 for n in shape]
    for k in range(shape[2]):
        c = np.meshgrid(gi[0], gi[1], indexing="ij")
        mask[:, :, k] = ndi.map_coordinates(li, [c[0], c[1], np.full(c[0].shape, k / 2.0)], order=1, mode="nearest") >= 0.5
    vox = np.argwhere(mask)
    log(f"mask voxels {len(vox)}")

    # ---- central labels
    im_f = nib.load(inputs["fda_labels_lobemask"])
    got, res = pull_central(vox, root, np.asarray(im_f.dataobj).astype(np.uint16), im_f.affine, log)
    J = np.zeros(shape, np.int32)
    J[tuple(vox.T)] = got
    labelled = got > 0
    resid = {"median_um": float(np.nanmedian(res[labelled])), "max_um": float(np.nanmax(res[labelled])), "n_labelled": int(labelled.sum())}
    optic_ids = [ids[n] for n in OPTIC_JRC]
    pulled_counts = {name[k]: int(c) for k, c in zip(*np.unique(J[J > 0], return_counts=True))}
    J[np.isin(J, optic_ids)] = 0

    # ---- drawn regions win
    comb = J.copy()
    overlap = []
    for v, n in seg_name.items():
        m = drawn == v
        for k, c in zip(*np.unique(J[m], return_counts=True)):
            if k:
                overlap.append({"drawn": n, "jrc": name[int(k)], "voxels": int(c)})
        comb[m] = ids[n]
    # ---- small detached central pieces, then pieces on the wrong side of the midline, then list what is left
    drawn_ids = {ids[n] for n in seg_name.values()}
    central_ids = sorted(set(np.unique(comb).tolist()) - {0} - drawn_ids)
    removed = []
    for k in central_ids:
        sl, cc, sizes = pieces(comb, k)
        small = np.nonzero(sizes < MIN_PIECE)[0]
        small = small[small != np.argmax(sizes)]
        if len(small):
            comb[sl][np.isin(cc, small + 1)] = 0
        removed.append({"label": name[k], "pieces_lt_min": int(len(small)), "voxels": int(sizes[small].sum())})
    mid_x = midline(comb, ids)
    wrong_side = []
    for k in central_ids:
        if name[k][-2:] not in ("_L", "_R"):
            continue
        sl, cc, sizes = pieces(comb, k)
        off = np.array([s.start for s in sl])
        for p in range(1, len(sizes) + 1):
            if p == int(np.argmax(sizes)) + 1:
                continue
            ijk = np.argwhere(cc == p) + off
            cx = float(ijk[:, 0].mean())
            if (name[k].endswith("_L") and cx > mid_x) or (name[k].endswith("_R") and cx < mid_x):    # x increases toward the fly's right
                comb[tuple(ijk.T)] = 0
                wrong_side.append(piece_row(name[k], k, ijk, int(sizes.max())))
    detached = []
    for k in central_ids:
        sl, cc, sizes = pieces(comb, k)
        off = np.array([s.start for s in sl])
        for p in range(1, len(sizes) + 1):
            if p != int(np.argmax(sizes)) + 1:
                detached.append(piece_row(name[k], k, np.argwhere(cc == p) + off, int(sizes.max())))
    detached.sort(key=lambda r: -r["voxels_um3"])
    log("combined")

    # ---- checks
    drawn_same = {n: bool(np.array_equal(comb == ids[n], drawn == v)) for v, n in seg_name.items()}
    central = (comb > 0) & ~np.isin(comb, list(drawn_ids))
    checks = {"drawn_regions_identical_to_fill_v3": drawn_same, "central_voxels_outside_mask": int((central & ~mask).sum()),
              "optic_jrc_ids_left_outside_drawn": int((np.isin(comb, optic_ids) & ~(drawn > 0)).sum()),
              "drawn_voxels_outside_mask": {n: int(((drawn == v) & ~mask).sum()) for v, n in seg_name.items()},
              "central_small_pieces_left": 0}
    for k in sorted(set(np.unique(comb[central]).tolist())):
        cc, n = ndi.label(comb == k, SIX)
        if n > 1:
            sizes = np.bincount(cc.ravel())[1:]
            small = sizes < MIN_PIECE
            small[np.argmax(sizes)] = False
            checks["central_small_pieces_left"] += int(small.sum())
    save_label(comb, im_d.affine, o("meanbrain_combined_labels.nii.gz"))

    # ---- native grid copy, nearest neighbour
    im_n = nib.load(inputs["native_meanbrain"])
    T = np.linalg.inv(im_d.affine) @ im_n.affine
    nshape = im_n.shape[:3]
    nat = np.zeros(nshape, np.uint16)
    assert np.allclose(T[:3, :3], np.diag(np.diag(T[:3, :3]))), T     # per-axis scaling: native (a, b, c) -> drawing (ia[a], jb[b], kc[c])
    ia = np.rint(np.arange(nshape[0]) * T[0, 0] + T[0, 3]).astype(int)
    jb = np.rint(np.arange(nshape[1]) * T[1, 1] + T[1, 3]).astype(int)
    kc = np.rint(np.arange(nshape[2]) * T[2, 2] + T[2, 3]).astype(int)
    oka, okb, okc = (ia >= 0) & (ia < shape[0]), (jb >= 0) & (jb < shape[1]), (kc >= 0) & (kc < shape[2])
    nat[np.ix_(oka, okb, okc)] = comb[np.ix_(ia[oka], jb[okb], kc[okc])]
    save_label(nat, im_n.affine, o("meanbrain_combined_labels_native.nii.gz"))
    nsp = [float(x) for x in im_n.header.get_zooms()[:3]]
    log("native copy written")

    # ---- LUT, colour table
    cx = {k: float(np.argwhere(comb == k)[:, 0].mean()) for k in set(np.unique(comb).tolist()) - {0}}
    mid_final = midline(comb, ids)
    vol = dict(zip(*np.unique(comb[comb > 0], return_counts=True)))
    nvol = dict(zip(*np.unique(nat[nat > 0], return_counts=True)))
    lut = []
    for k in sorted(cx):
        n = name[k]
        if n.endswith("_L") or n.endswith("_R"):
            side = n[-1]
        elif n in UNPAIRED:
            side = "midline"
        else:
            side = "L" if cx[k] < mid_final else "R"     # x increases toward the fly's right
        src = "drawn (fill_v3)" if k in drawn_ids else "JRC2018F via s07 inverse (lobe-masked FDA labels)"
        lut.append({"id": k, "name": n, "side": side, "source": src, "volume_um3": int(vol.get(k, 0)), "voxels_native": int(nvol.get(k, 0)),
                    "volume_um3_native": round(float(nvol.get(k, 0)) * nsp[0] * nsp[1] * nsp[2], 1)})
    cols = {}
    with open(o("meanbrain_combined_labels.ctbl"), "w") as f:
        f.write("# Slicer colour table: id name R G B A\n0 background 0 0 0 0\n")
        for i, r in enumerate(lut):
            c = seg_col[r["name"]] if r["id"] in drawn_ids else colour(i)
            cols[r["id"]] = c
            f.write(f"{r['id']} {r['name']} {int(round(c[0] * 255))} {int(round(c[1] * 255))} {int(round(c[2] * 255))} 255\n")
    with open(o("detached_pieces.csv"), "w", newline="") as f:
        if detached:
            w = csv.DictWriter(f, fieldnames=list(detached[0]))
            w.writeheader()
            w.writerows(detached)

    with open(o("wrong_side_pieces_removed.csv"), "w", newline="") as f:
        if wrong_side:
            w = csv.DictWriter(f, fieldnames=list(wrong_side[0]))
            w.writeheader()
            w.writerows(wrong_side)

    # ---- left vs right volumes, next to JRC2018F's own ratio (voxel counts in its 2 um label file)
    jl = np.asarray(nib.load(inputs["jrc2018f_labels_2um"]).dataobj).astype(np.int32)
    jvox = dict(zip(*np.unique(jl[jl > 0], return_counts=True)))
    nxm = shape[0]
    xm = np.rint(2 * mid_final - np.arange(nxm)).astype(int)
    okm = (xm >= 0) & (xm < nxm)
    mirror = np.zeros_like(comb)
    mirror[okm] = comb[xm[okm]]      # label at the mirror point (x -> 2 * midline - x)
    base = lambda n: n[:-2] if n[-2:] in ("_L", "_R") else n  # noqa: E731
    lr, lr_detail = [], []
    for b in sorted({r["name"][:-2] for r in lut if r["side"] in "LR" and r["name"][-2:] in ("_L", "_R")}):
        vl, vr = int(vol.get(ids.get(b + "_L", -1), 0)), int(vol.get(ids.get(b + "_R", -1), 0))
        jlv, jrv = int(jvox.get(ids[b + "_L"], 0)), int(jvox.get(ids[b + "_R"], 0))
        ours, theirs = vl / vr, jlv / jrv
        diff = 100.0 * (ours / theirs - 1.0)
        row = {"region": b, "source": "drawn" if ids.get(b + "_L") in drawn_ids else "JRC", "L_um3": vl, "R_um3": vr, "L_over_R": round(ours, 3),
               "jrc2018f_L_vox2um": jlv, "jrc2018f_R_vox2um": jrv, "jrc2018f_L_over_R": round(theirs, 3), "ratio_diff_pct": round(diff, 1),
               "flag_gt_10pct": abs(diff) > 10.0}
        if abs(diff) > 10.0:
            S, Oth = ("L", "R") if ours > theirs else ("R", "L")
            vS, vO = (vl, vr) if S == "L" else (vr, vl)
            jS, jO = (jlv, jrv) if S == "L" else (jrv, jlv)
            row["side_larger_than_jrc_ratio"] = S
            row["excess_um3"] = int(round(vS - vO * jS / jO))
            # where: voxels of b_S whose mirror point is another region, minus voxels of b_other whose mirror point is that region on side S
            net = {}
            mS, mO = comb == ids[b + "_" + S], comb == ids[b + "_" + Oth]
            def key(k):
                if k == 0:
                    return "unlabelled"
                return f"{b} itself (reaches across the midline)" if base(name[int(k)]) == b else base(name[int(k)])
            for k, c in zip(*np.unique(mirror[mS & (mirror != ids[b + "_" + Oth])], return_counts=True)):
                net[key(k)] = net.get(key(k), 0) + int(c)
            for k, c in zip(*np.unique(mirror[mO & (mirror != ids[b + "_" + S])], return_counts=True)):
                net[key(k)] = net.get(key(k), 0) - int(c)
            top = sorted(net.items(), key=lambda x: -x[1])
            row["mirror_net_top3_um3"] = "; ".join(f"{n} {v}" for n, v in top[:3])
            for n, v in top:
                lr_detail.append({"region": b, "side_larger": S, "mirror_region": n, "net_um3": v})
        lr.append(row)
    keys = list(dict.fromkeys(k for r in lr for k in r))
    with open(o("volumes_left_right.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(lr)
    with open(o("volumes_left_right_mirror_detail.csv"), "w", newline="") as f:
        if lr_detail:
            w = csv.DictWriter(f, fieldnames=list(lr_detail[0]))
            w.writeheader()
            w.writerows(lr_detail)

    write_lut(o("meanbrain_combined_labels_lut.csv"), add_certainty(lut, lr))
    md5_after = {k: md5(p) for k, p in inputs.items()}
    rep = {"inputs": inputs, "md5_before": md5_before, "md5_after": md5_after, "inputs_unchanged": md5_before == md5_after,
           "grid": {"shape": list(shape), "voxel_um": 1.0}, "native_grid": {"shape": list(nshape), "voxel_um": nsp},
           "native_index_map": {"T": T.round(6).tolist(), "native_voxels_outside_1um_grid": {"x": int((~oka).sum()), "y": int((~okb).sum()), "z": int((~okc).sum())}},
           "mask_voxels": int(mask.sum()), "inverse_residual": resid, "jrc_labels_pulled_um3": pulled_counts,
           "dropped_optic_jrc": OPTIC_JRC, "drawn_over_central_voxels": overlap, "min_piece_voxels": MIN_PIECE, "small_pieces_removed": removed,
           "small_pieces_removed_total": {"pieces": sum(r["pieces_lt_min"] for r in removed), "voxels": sum(r["voxels"] for r in removed)},
           "detached_pieces_kept": len(detached), "midline_x_um_for_wrong_side_test": round(mid_x, 2), "midline_x_um": round(mid_final, 2),
           "wrong_side_pieces_removed": wrong_side, "wrong_side_removed_total_um3": sum(r["voxels_um3"] for r in wrong_side), "checks": checks, "n_labels": len(lut),
           "voxels_labelled_1um": int((comb > 0).sum()), "voxels_labelled_native": int((nat > 0).sum())}
    json.dump(rep, open(o("combine_report.json"), "w"), indent=1)
    figure(o, comb, im_n, cols, drawn_ids, name, seg_col)
    log("done")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("inputs", "md5_before", "jrc_labels_pulled_um3", "small_pieces_removed")}, indent=1))
    for r in lr:
        print(r)


def figure(o, comb, im_n, cols, drawn_ids, name, seg_col):
    nat = im_n.dataobj
    sp = float(im_n.header.get_zooms()[0])
    nx, ny = comb.shape[:2]
    any_lab = (comb > 0).any(2)
    xs_, ys_ = np.nonzero(any_lab)
    x0, x1, y0, y1 = max(xs_.min() - 10, 0), min(xs_.max() + 10, nx - 1), max(ys_.min() - 10, 0), min(ys_.max() + 10, ny - 1)
    pw = 13.0
    ph = pw * (y1 - y0) / (x1 - x0)
    fig_h = len(FIG_Z) * (ph + 0.35) + 1.4
    fig = plt.figure(figsize=(pw + 0.4, fig_h), facecolor="black")
    gs = fig.add_gridspec(len(FIG_Z), 1, left=0.015, right=0.985, top=1 - 0.8 / fig_h, bottom=0.55 / fig_h, hspace=0.12)
    xs, ys = np.arange(nx), np.arange(ny)
    for r, z in enumerate(FIG_Z):
        ax = fig.add_subplot(gs[r])
        ax.set_facecolor("black")
        img = np.asarray(nat[:, :, z]).astype(np.float32)
        sel = img[int(x0 / sp):int(x1 / sp), int(y0 / sp):int(y1 / sp)]
        lo, hi = np.percentile(sel, (1, 99.8))
        ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", extent=(-sp / 2, sp * (img.shape[0] - 0.5), sp * (img.shape[1] - 0.5), -sp / 2))
        sl = comb[:, :, z]
        cen = np.where(np.isin(sl, list(drawn_ids)), 0, sl)
        edge = np.zeros(sl.shape, bool)
        for ax_ in (0, 1):
            d = np.diff(cen, axis=ax_) != 0
            if ax_ == 0:
                edge[:-1] |= d
                edge[1:] |= d
            else:
                edge[:, :-1] |= d
                edge[:, 1:] |= d
        edge &= (cen > 0) | ndi.binary_dilation(cen > 0)
        rgba = np.zeros(sl.shape + (4,), np.float32)
        rgba[edge] = (1, 1, 1, 0.75)
        ax.imshow(np.transpose(rgba, (1, 0, 2)), interpolation="nearest", extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
        for k in drawn_ids:
            m = sl == k
            if m.any():
                ax.contour(xs, ys, m.astype(float).T, levels=[0.5], colors=[seg_col[name[k]]], linewidths=1.8)
        ax.set_xlim(x1, x0)     # fly's left (low x) on screen right, as in Slicer
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"z = {z} um", color="white", fontsize=11, pad=3)
        if r == 0:
            ax.plot([x1 - 8, x1 - 108], [y1 - 8, y1 - 8], color="white", lw=2)
            ax.text(x1 - 58, y1 - 12, "100 um", color="white", fontsize=9, ha="center", va="bottom")
    fig.suptitle("Combined labels on the native meanbrain (1-99.8 percentile per plane). Thick colour: your drawn optic lobes (fill_v3).\n"
                 "Thin white: JRC2018F central-brain label borders (via s07 inverse). Fly's left on screen right, as in Slicer.",
                 color="white", fontsize=10.5, y=1 - 0.1 / fig_h, va="top")
    handles = [plt.Line2D([], [], color=seg_col[n], lw=2, label=n) for n in ("MED_R", "LO_R", "LP_R", "MED_L", "LO_L", "LP_L")]
    handles.append(plt.Line2D([], [], color="white", lw=1, label="JRC central borders"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, labelcolor="white", fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(o("qc_combined_labels.png"), dpi=150, facecolor="black")
    plt.close(fig)


if __name__ == "__main__":
    main()
