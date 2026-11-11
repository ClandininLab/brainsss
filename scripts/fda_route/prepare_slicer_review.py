"""Build a self-contained 3D Slicer review package of the meanbrain <-> FDA bridge (s07), for checking plane by plane.

    python prepare_slicer_review.py --config config_synthmorph.json [--grid-um 1] [--overwrite]
    python prepare_slicer_review.py --config config_synthmorph.json --scripts-only     # refresh slicer_review.py and README.md only

Writes <jrc_bridge_work>/slicer_review/ (refuses if it exists; --overwrite removes it first, only when it holds this script's manifest.json):
  fda_space/       FDA_published_thresholded      published thresholded FDA (0.38 um) block-averaged to the grid
                   meanbrain_s07_in_FDA            native meanbrain (block-averaged to the grid) pulled into FDA space by s07 (affine + SynthMorph)
                   JRC_labels_lobemask_FDA_1um     jrc_labels_in_fda_space_1um_lobemask.nii.gz, voxel data identical, display header (below)
                   bridge_optic_lobe_mask_FDA      /synthmorph_mask of the published bridge h5 (FDA space), nearest neighbour as in BifrostMap
  meanbrain_space/ meanbrain                       native meanbrain block-averaged to the grid
                   FDA_in_meanbrain_inverse_s07    the FDA grid image above pulled into meanbrain space by the inverse of s07 (damped Newton, as the labels)
                   meanbrain_combined_labels_1um   byte copy of meanbrain_combined_labels.nii.gz
  combined_labels.ctbl (copy of the combined .ctbl), fda_labels.ctbl (the same colours plus unnamed_2/unnamed_52 from jrc_labels.ctbl),
  region_index.json (jump point, coronal plane and box per region and per space), slicer_review.py, README.md, manifest.json.

Display headers (NIfTI RAS, 1 Slicer mm = 1 um): FDA space LIP (FDA x -> fly's left, y -> ventral, z -> posterior), meanbrain space RIA, so Slicer's
coronal view is the FDA z / meanbrain z plane in both spaces and the fly's left is on screen right. Intensities are stored as uint16 (linear scale,
0 stays 0; scale in manifest.json). Label voxel data and every input file are unchanged (md5 before/after in manifest.json).
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from bifrost_map import SP as FDA_SP, BifrostMap, _Field  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

S07_SHAPE = (314, 146, 91)          # FDA 2 um grid of s07
S07_UM = 2.0
CHUNK = 1_000_000
MB_SP = 0.65282                      # native meanbrain x/y spacing (z 1 um)
UNNAMED = ("unnamed_2", "unnamed_52")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lip(g, lo=(0.0, 0.0, 0.0)):
    """FDA voxel (i,j,k) at FDA um lo + g*(i,j,k) -> RAS (-x, -z, -y)."""
    return np.array([[-g, 0, 0, -lo[0]], [0, 0, -g, -lo[2]], [0, -g, 0, -lo[1]], [0, 0, 0, 1]], float)


def ria(g):
    """Meanbrain voxel (i,j,k) at um g*(i,j,k) (x -> fly's right, y -> ventral, z -> anterior) -> RAS (x, z, -y)."""
    return np.array([[g, 0, 0, 0], [0, 0, g, 0], [0, -g, 0, 0], [0, 0, 0, 1]], float)


def block_average(read_plane, src_shape, src_sp, tgt_shape, tgt_sp):
    """Overlap-weighted average onto a grid centred at tgt_sp*t (fda_common.overlap_matrix per axis); read_plane(k) gives source plane k."""
    Wx, Wy, Wz = (F.overlap_matrix(n, s, m, t) for n, s, m, t in zip(src_shape, src_sp, tgt_shape, tgt_sp))
    xy = np.zeros((tgt_shape[0], tgt_shape[1], src_shape[2]), np.float32)
    for k in range(src_shape[2]):
        xy[:, :, k] = Wx @ read_plane(k) @ Wy.T
    return np.tensordot(xy, Wz, axes=([2], [1])).astype(np.float32)


def to_uint16(a, mask=None):
    """Linear scale so the 99.99th percentile of nonzero voxels is 30000 (0 stays 0); returns (array, scale)."""
    v = a[mask] if mask is not None else a[a > 0]
    top = float(np.percentile(v[v > 0], 99.99))
    s = 30000.0 / top
    return np.clip(np.rint(a * s), 0, 65535).astype(np.uint16), s


def save(arr, aff, path, dtype=None):
    im = nib.Nifti1Image(arr if dtype is None else arr.astype(dtype), aff)
    im.header.set_xyzt_units("mm")
    im.set_qform(aff, 1)
    im.set_sform(aff, 1)
    nib.save(im, path)


def corr(a, b, m):
    return round(float(np.corrcoef(a[m].astype(np.float64), b[m].astype(np.float64))[0, 1]), 4)


def read_ctbl(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        rows.append((int(p[0]), p[1], tuple(int(x) for x in p[2:6])))
    return rows


def write_ctbl(path, rows, title):
    with open(path, "w") as f:
        f.write(f"# {title}\n")
        for i, n, c in sorted(rows):
            f.write(f"{i} {n} {c[0]} {c[1]} {c[2]} {c[3]}\n")


def region_index(lab, aff, names, z_um):
    """Per region (and per paired base name, both sides): jump point (RAS), box (RAS), coronal plane. Coronal = array axis 2.
    Plane: the one with most voxels (both sides: most voxels of the smaller side); point: the in-plane point of the largest 2D piece farthest
    from its border (both sides: midway between the two such points)."""
    nz = lab.shape[2]
    ids = [int(i) for i in np.unique(lab) if i]
    area = np.bincount((lab.astype(np.int64) * nz + np.arange(nz)[None, None, :]).ravel(), minlength=(max(ids) + 1) * nz).reshape(-1, nz)
    objs = ndi.find_objects(lab.astype(np.int32))

    def ras(ijk):
        return [round(float(x), 2) for x in (aff @ np.r_[np.asarray(ijk, float), 1.0])[:3]]

    def interior(k, z):
        sl = objs[k - 1]
        sub = lab[sl[0], sl[1], z] == k
        cc, n = ndi.label(sub)
        big = cc == (int(np.argmax(np.bincount(cc.ravel())[1:])) + 1)
        dt = ndi.distance_transform_edt(np.pad(big, 1))[1:-1, 1:-1]
        i, j = np.unravel_index(int(np.argmax(dt)), sub.shape)
        return np.array([i + sl[0].start, j + sl[1].start, z], float)

    def box(ks):
        c = []
        for k in ks:
            sl = objs[k - 1]
            for corner in np.array(np.meshgrid(*[(s.start - 0.5, s.stop - 0.5) for s in sl], indexing="ij")).reshape(3, -1).T:
                c.append(ras(corner))
        c = np.array(c)
        return [list(map(float, c.min(0))), list(map(float, c.max(0)))]

    out = {}
    by_name = {names[k]: k for k in ids if k in names}
    for nm, k in by_name.items():
        z = int(np.argmax(area[k]))
        out[nm] = {"ids": [k], "point_ras": ras(interior(k, z)), "box_ras": box([k]), "coronal_plane": z_um(z), "voxels": int(area[k].sum())}
    for nm in sorted(by_name):
        if nm.endswith("_L") and nm[:-2] + "_R" in by_name:
            base, kl, kr = nm[:-2], by_name[nm], by_name[nm[:-2] + "_R"]
            both = np.minimum(area[kl], area[kr])
            z = int(np.argmax(both)) if both.max() > 0 else int(np.argmax(area[kl] + area[kr]))
            pts = [interior(k, z) for k in (kl, kr) if area[k, z] > 0]
            out[base + " (both)"] = {"ids": [kl, kr], "point_ras": ras(np.mean(pts, 0)), "box_ras": box([kl, kr]), "coronal_plane": z_um(z),
                                     "voxels": int(area[kl].sum() + area[kr].sum())}
    return out


SESSION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slicer_review_session.py")


def human(n):
    return "%.1f MB" % (n / 1e6)


OTHER = {"combined_labels.ctbl": "copy of meanbrain_combined_labels.ctbl (Slicer colour table)",
         "fda_labels.ctbl": "the same colours plus unnamed_2 / unnamed_52, for the FDA labels",
         "manifest.json": "inputs with md5, checks, uint16 scales", "region_index.json": "jump point, coronal plane and box per region and space",
         "slicer_review.py": "the Slicer session (run with the line above)"}


def write_scripts(out):
    """slicer_review.py (copy of slicer_review_session.py) and README.md (sizes and checks from manifest.json)."""
    shutil.copy2(SESSION, os.path.join(out, "slicer_review.py"))
    man = json.load(open(os.path.join(out, "manifest.json")))
    ck = man["checks"]
    rows, total = [], 0
    for dp, _, fs in os.walk(out):
        for f in sorted(fs):
            if f in (".DS_Store", "README.md"):
                continue
            rel = os.path.relpath(os.path.join(dp, f), out)
            n = os.path.getsize(os.path.join(dp, f))
            total += n
            rows.append(f"| `{rel}` | {human(n)} | {man['files'].get(rel, {}).get('what', OTHER.get(rel, ''))} |")
    rows.sort()
    g = "%g" % man["grid_um"]
    r = ck["inverse_s07_residual_um"]
    lines = [
        "# Bridge review in 3D Slicer (meanbrain <-> published FDA, s07)",
        "",
        "Plane-by-plane check of the s07 bridge between the YS300YS500 meanbrain and the published thresholded FDA, with the label sets on top.",
        "",
        "## Open it",
        "",
        "1. 3D Slicer 5.x (made and tested with 5.12.4). Copy this whole folder anywhere.",
        "2. View > Python Console, paste this one line, with the real path of this folder's `slicer_review.py`:",
        "",
        "```python",
        'p = r"/path/to/slicer_review/slicer_review.py"; exec(open(p).read(), {"__file__": p})',
        "```",
        "",
        "Loading takes a few seconds and about 2 GB of memory. Running the line again replaces the review session in that window.",
        "",
        "## What you see",
        "",
        "Two side-by-side views that always show the same plane (slice, zoom and pan follow each other) and a shared crosshair that follows the mouse.",
        "The `Bridge review` panel on the right switches the space:",
        "",
        "| Space | Left view | Right view | Outlines |",
        "|---|---|---|---|",
        "| FDA | published thresholded FDA | meanbrain pulled into FDA space by s07 (affine + SynthMorph) | JRC2018F labels in FDA space (lobe-masked bridge), "
        "coloured; the bridge's optic-lobe mask, thick white |",
        "| Meanbrain | native meanbrain | FDA pulled into meanbrain space by the inverse of s07 | meanbrain_combined_labels (drawn MED/LO/LP + JRC central "
        "labels via s07), colours from its .ctbl |",
        "",
        "Region names under the mouse: the panel's `Under mouse` line (also the position in that space's own um coordinates, and inside/outside the optic-lobe "
        "mask in FDA space) and Slicer's Data Probe (bottom left). The same region has the same colour in both spaces.",
        "",
        "**Region picker:** type a name (e.g. `IPS`, `MB_PED`, `AL`). Each paired region has `_L`, `_R` and `(both)`. `Jump + highlight` fills it in yellow "
        "and centres both views on its largest coronal section (for `(both)`: the coronal plane where the smaller side is largest). The highlight follows "
        "when you switch space, so the same region can be compared in FDA and meanbrain space. `unnamed_2` / `unnamed_52` exist only in the FDA labels.",
        "",
        "**Orientation:** the fly's left is on screen right in every view. FDA space: x -> fly's left, y -> ventral, z -> posterior. Meanbrain space: x -> fly's "
        "right, y -> ventral, z -> anterior (imaging depth). The `Plane` menu switches both views between coronal (constant z in both spaces), axial and "
        "sagittal. 1 Slicer mm = 1 um.",
        "",
        "## How the volumes were made",
        "",
        f"- Intensity volumes on a {g} um grid, block-averaged (overlap-weighted) from the published FDA (0.38 um) and the native meanbrain "
        "(0.65 x 0.65 x 1 um); stored as uint16 with a linear scale (0 stays 0; scale in manifest.json), so only relative intensities are meaningful.",
        "- meanbrain -> FDA: each FDA grid point through SynthMorph then the s07 affine to a meanbrain point, trilinear sample. The 1 um result block-averaged "
        f"back to 2 um correlates r = {ck.get('meanbrain_s07_in_fda_blockavg_to_2um_vs_s07_meanbrain_raw_in_fda_r_in_FDA', 'n/a')} with s07's own "
        "meanbrain_raw_in_fda.nii.gz (inside the FDA); the FDA grid volume block-averaged to 2 um gives r = "
        f"{ck.get('fda_grid_blockavg_to_2um_vs_fda_2um_blockavg_r', 'n/a')} against the 2 um FDA used for s07.",
        "- FDA -> meanbrain: each meanbrain grid point through the inverse affine and the inverse of SynthMorph (damped Newton, the same inverse that pulled "
        f"the JRC labels into the meanbrain), trilinear sample of the FDA grid volume. Inverse residual median {r['median']:.1e} um, max {r['max']:.1e} um. "
        "Points that fall outside the s07 FDA grid are 0.",
        "- FDA labels: jrc_labels_in_fda_space_1um_lobemask.nii.gz with identical voxel data "
        f"({'checked' if ck.get('fda_labels_voxel_data_identical_to_source') else 'NOT identical'}), only the header reoriented for display. "
        "Meanbrain labels: byte copy of meanbrain_combined_labels.nii.gz.",
        "- Optic-lobe mask: `/synthmorph_mask` of the published bridge file (thresholded_FDA_to_JRC2018_female.h5), the region where the bridge skips its "
        "SynthMorph stage, nearest neighbour onto the grid.",
        "",
        f"## Files ({human(total)} in total)",
        "",
        "| File | Size | Content |",
        "|---|---|---|",
    ] + rows + ["", f"Built {man['built']} by `scripts/fda_route/prepare_slicer_review.py` (brainsss, branch atlas-registration); inputs and md5s in "
                "manifest.json.", ""]
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(lines))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid-um", type=float, default=1.0, help="grid of the intensity volumes (labels stay on their 1 um grids)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--scripts-only", action="store_true", help="refresh slicer_review.py and README.md in an existing package")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    work = os.path.dirname(root)
    out = os.path.join(work, "slicer_review")
    if a.scripts_only:
        print(f"{out}: {human(write_scripts(out))}")
        return
    if os.path.exists(out):
        if not (a.overwrite and os.path.exists(os.path.join(out, "manifest.json"))):
            sys.exit(f"{out} exists; not overwriting (--overwrite replaces a folder this script made)")
        shutil.rmtree(out)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    g = a.grid_um
    gs = ("%g" % g).replace(".", "p") + "um"
    plan = json.load(open(os.path.join(work, "meanbrain_lobe_drawing", "lobe_planes.json")))
    comb_dir = os.path.join(work, "meanbrain_combined_labels")
    inputs = {"fda_thresholded": absp("fda"), "bridge_h5": absp("bifrost_h5"),
              "native_meanbrain": plan["native"],
              "s07_affine": os.path.join(root, "s07", "affine_stage.mat"), "s07_transform_h5": os.path.join(root, "s07", "bifrost", "transform.h5"),
              "fda_labels_lobemask": os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"),
              "combined_labels": os.path.join(comb_dir, "meanbrain_combined_labels.nii.gz"),
              "combined_ctbl": os.path.join(comb_dir, "meanbrain_combined_labels.ctbl"),
              "jrc_ctbl": os.path.join(work, "meanbrain_to_FDA_landmarks", "jrc_labels.ctbl"),
              "s07_meanbrain_raw_in_fda_2um": os.path.join(root, "s07", "meanbrain_raw_in_fda.nii.gz"),
              "fda_2um_blockavg": os.path.join(absp("outdir"), "fda_2um_blockavg.nii.gz")}
    small = [k for k in inputs if k not in ("fda_thresholded", "bridge_h5")]
    md5_before = {k: md5(inputs[k]) for k in small}
    stat_before = {k: (os.path.getsize(inputs[k]), os.path.getmtime(inputs[k])) for k in ("fda_thresholded", "bridge_h5")}
    log("input md5 done")
    os.makedirs(os.path.join(out, "fda_space"))
    os.makedirs(os.path.join(out, "meanbrain_space"))
    o = lambda *p: os.path.join(out, *p)  # noqa: E731
    man = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "command": " ".join([sys.executable] + sys.argv), "grid_um": g, "files": {}, "checks": {}}

    # ---- FDA on the grid
    fobj = nib.load(inputs["fda_thresholded"], mmap=True).dataobj
    fsrc = fobj.shape[:3]
    fshape = tuple(int(round(n * FDA_SP / g)) for n in fsrc)
    fda = block_average(lambda k: np.asarray(fobj[:, :, k], np.float32), fsrc, (FDA_SP,) * 3, fshape, (g,) * 3)
    fda_mask = fda > 0
    log(f"FDA block-averaged to {fshape}")

    # ---- optic-lobe mask of the bridge, nearest neighbour at each grid point (BifrostMap.in_lobe_mask rule: voxel rint(x / 0.38))
    with h5py.File(inputs["bridge_h5"], "r") as f:
        ds = f["synthmorph_mask"]
        full = np.zeros(ds.shape, bool)
        for s in range(0, ds.shape[0], 104):
            full[s:s + 104] = ds[s:s + 104] > 0
    ix = [np.clip(np.rint(np.arange(n) * g / FDA_SP).astype(int), 0, m - 1) for n, m in zip(fshape, full.shape)]
    olm = full[np.ix_(*ix)].astype(np.uint8)
    del full
    log(f"optic-lobe mask: {int(olm.sum())} voxels")

    # ---- meanbrain on the grid
    nat_im = nib.load(inputs["native_meanbrain"])
    nat = np.asarray(nat_im.dataobj, np.float32)
    msp = (MB_SP, MB_SP, 1.0)
    mshape = tuple(int(round(n * s / g)) for n, s in zip(nat.shape, msp))
    mb = block_average(lambda k: nat[:, :, k], nat.shape, msp, mshape, (g,) * 3)
    mb_hi = (np.array(mshape) - 1) * g
    del nat
    log(f"meanbrain block-averaged to {mshape}")

    # ---- s07 pieces
    H = C.read_h(inputs["s07_affine"])
    M, t = H[:3, :3], H[:3, 3]
    stored, _ = warp_in_array_axes(inputs["s07_transform_h5"], S07_SHAPE)
    bm = object.__new__(BifrostMap)
    bm.SM = _Field(stored, 1, 200)

    # ---- meanbrain -> FDA (forward: FDA point -> SynthMorph -> affine -> meanbrain point)
    n_f = int(np.prod(fshape))
    mb_in_fda = np.zeros(n_f, np.float32)
    for c0 in range(0, n_f, CHUNK):
        p = np.stack(np.unravel_index(np.arange(c0, min(c0 + CHUNK, n_f)), fshape), 1).astype(np.float64) * g
        q = bm._S(p / S07_UM)
        m = (q * S07_UM) @ M.T + t
        ok = np.all((m >= 0) & (m <= mb_hi), axis=1)
        mb_in_fda[c0:c0 + CHUNK][ok] = ndi.map_coordinates(mb, (m[ok] / g).T, order=1, mode="nearest", prefilter=False)
    mb_in_fda = mb_in_fda.reshape(fshape)
    log("meanbrain in FDA done")

    # ---- FDA -> meanbrain (inverse: meanbrain point -> affine^-1 -> SynthMorph^-1 -> FDA point), as pull_central in combine_meanbrain_labels
    n_m = int(np.prod(mshape))
    fda_in_mb = np.zeros(n_m, np.float32)
    res = np.full(n_m, np.nan, np.float32)
    Minv = np.linalg.inv(M).T
    nchunk = (n_m + CHUNK - 1) // CHUNK
    for c0 in range(0, n_m, CHUNK):
        v = np.stack(np.unravel_index(np.arange(c0, min(c0 + CHUNK, n_m)), mshape), 1).astype(np.float64) * g
        xq = (v - t) @ Minv / S07_UM
        ok = np.all((xq >= 0) & (xq <= np.array(S07_SHAPE) - 1), axis=1)
        pv, r = bm._inv_S(xq[ok])
        fda_in_mb[c0:c0 + CHUNK][ok] = ndi.map_coordinates(fda, (pv * S07_UM / g).T, order=1, mode="constant", cval=0.0, prefilter=False)
        res[c0:c0 + CHUNK][ok] = r / FDA_SP * S07_UM
        if (c0 // CHUNK) % 10 == 0:
            log(f"FDA in meanbrain chunk {c0 // CHUNK + 1}/{nchunk}")
    fda_in_mb = fda_in_mb.reshape(mshape)
    rr = res[np.isfinite(res)]
    man["checks"]["inverse_s07_residual_um"] = {"median": float(np.median(rr)), "p99": float(np.percentile(rr, 99)), "max": float(rr.max()),
                                                 "points": int(len(rr)), "points_outside_s07_grid": int(np.isnan(res).sum())}
    del res
    log("FDA in meanbrain done")

    # ---- consistency checks against the 2 um files already in use
    if g == 1.0:
        def to2(arr, shape2):
            return block_average(lambda k: arr[:, :, k], arr.shape, (1.0,) * 3, shape2, (2.0,) * 3)
        ref_f = np.asarray(nib.load(inputs["fda_2um_blockavg"]).dataobj, np.float32)
        ref_m = np.asarray(nib.load(inputs["s07_meanbrain_raw_in_fda_2um"]).dataobj, np.float32)
        f2, m2 = to2(fda, ref_f.shape), to2(mb_in_fda, ref_m.shape)
        sel = ref_f > 0
        man["checks"]["fda_grid_blockavg_to_2um_vs_fda_2um_blockavg_r"] = corr(f2, ref_f, sel)
        man["checks"]["meanbrain_s07_in_fda_blockavg_to_2um_vs_s07_meanbrain_raw_in_fda_r_in_FDA"] = corr(m2, ref_m, sel & (ref_m > 0))
        log(f"checks {man['checks']}")

    # ---- write intensity volumes
    for arr, aff, rel, key, desc in (
            (fda, lip(g), ("fda_space", f"FDA_published_thresholded_{gs}.nii.gz"), "fda", "published thresholded FDA, block-averaged from 0.38 um"),
            (mb_in_fda, lip(g), ("fda_space", f"meanbrain_s07_in_FDA_{gs}.nii.gz"), "mb_in_fda", "meanbrain (block-averaged) pulled into FDA by s07"),
            (mb, ria(g), ("meanbrain_space", f"meanbrain_{gs}.nii.gz"), "mb", "native meanbrain block-averaged from 0.65 x 0.65 x 1 um"),
            (fda_in_mb, ria(g), ("meanbrain_space", f"FDA_in_meanbrain_inverse_s07_{gs}.nii.gz"), "fda_in_mb",
             "FDA (grid version above) pulled into meanbrain space by the inverse of s07")):
        u, s = to_uint16(arr)
        save(u, aff, o(*rel))
        man["files"]["/".join(rel)] = {"what": desc, "shape": list(arr.shape), "uint16_scale": s}
    save(olm, lip(g), o("fda_space", f"bridge_optic_lobe_mask_FDA_{gs}.nii.gz"))
    man["files"][f"fda_space/bridge_optic_lobe_mask_FDA_{gs}.nii.gz"] = {"what": "/synthmorph_mask of the published bridge h5, nearest (rint(x/0.38))",
                                                                         "shape": list(olm.shape)}
    log("intensity volumes written")

    # ---- labels
    im_f = nib.load(inputs["fda_labels_lobemask"])
    lab_f = np.asarray(im_f.dataobj)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im_f.affine
    assert np.allclose(to_um[:3, :3], np.eye(3)), to_um
    lo = to_um[:3, 3]
    aff_f = lip(1.0, lo)
    save(lab_f.astype(np.uint16), aff_f, o("fda_space", "JRC_labels_lobemask_FDA_1um.nii.gz"))
    back = np.asarray(nib.load(o("fda_space", "JRC_labels_lobemask_FDA_1um.nii.gz")).dataobj)
    man["checks"]["fda_labels_voxel_data_identical_to_source"] = bool(np.array_equal(back, lab_f))
    man["files"]["fda_space/JRC_labels_lobemask_FDA_1um.nii.gz"] = {"what": "jrc_labels_in_fda_space_1um_lobemask.nii.gz, same voxels, LIP display header",
                                                                    "fda_um_of_voxel_000": list(map(float, lo))}
    shutil.copy2(inputs["combined_labels"], o("meanbrain_space", "meanbrain_combined_labels_1um.nii.gz"))
    man["files"]["meanbrain_space/meanbrain_combined_labels_1um.nii.gz"] = {"what": "byte copy of meanbrain_combined_labels/meanbrain_combined_labels.nii.gz"}
    im_c = nib.load(inputs["combined_labels"])
    lab_c = np.asarray(im_c.dataobj)

    comb_rows = read_ctbl(inputs["combined_ctbl"])
    jrc_rows = {n: (i, n, c) for i, n, c in read_ctbl(inputs["jrc_ctbl"])}
    shutil.copy2(inputs["combined_ctbl"], o("combined_labels.ctbl"))
    fda_rows = comb_rows + [jrc_rows[n] for n in UNNAMED if n in jrc_rows]
    write_ctbl(o("fda_labels.ctbl"), fda_rows, "FDA-space JRC labels: colours of meanbrain_combined_labels.ctbl, plus unnamed_2/unnamed_52 from jrc_labels.ctbl")
    names_f = {i: n for i, n, _ in fda_rows}
    names_c = {i: n for i, n, _ in comb_rows}
    missing = {"fda": sorted(set(map(int, np.unique(lab_f))) - set(names_f) - {0}), "meanbrain": sorted(set(map(int, np.unique(lab_c))) - set(names_c) - {0})}
    man["checks"]["label_ids_without_colour_table_entry"] = missing

    idx = {"fda": region_index(lab_f, aff_f, names_f, lambda z: {"fda_z_um": float(lo[2] + z)}),
           "meanbrain": region_index(lab_c, im_c.affine, names_c, lambda z: {"meanbrain_z_um": float(z)})}
    json.dump(idx, open(o("region_index.json"), "w"), indent=1)
    log(f"region index: {len(idx['fda'])} FDA entries, {len(idx['meanbrain'])} meanbrain entries")

    # ---- inputs unchanged
    man["inputs"] = {k: {"path": p, "md5": md5_before.get(k)} for k, p in inputs.items()}
    man["checks"]["inputs_unchanged"] = all(md5(inputs[k]) == md5_before[k] for k in small) and all(
        (os.path.getsize(inputs[k]), os.path.getmtime(inputs[k])) == stat_before[k] for k in stat_before)
    json.dump(man, open(o("manifest.json"), "w"), indent=1)
    log(f"done: {out}, {human(write_scripts(out))}")


if __name__ == "__main__":
    main()
