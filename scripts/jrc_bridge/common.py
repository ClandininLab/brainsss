"""Shared helpers for the meanbrain -> JRC2018F registration bridge.

Conventions (all steps):
- Every volume used for registration is "header-stripped": the raw nibabel array, with the
  real voxel spacing, origin (0,0,0) and identity direction. Orientation differences live
  entirely in the initial affine. Images written by these scripts should be read back with
  ``ants.image_read`` (or ``load_stripped``), not interpreted through their NIfTI affine.
- Array axes: axis0 = left/right, axis1 = dorsal->ventral (both inputs), axis2 =
  anterior/posterior (meanbrain header: ->A, JRC header: ->P).
"""
import datetime
import json
import os

import ants
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage import exposure, filters, measure  # noqa: E402


# --------------------------------------------------------------------------- config / IO

PATH_KEYS = ("moving", "fixed", "labels_2um", "label_names_csv", "labels_fullres", "labels_076",
             "label_names_pickle", "outdir", "landmarks", "luke", "old_fda_in_jrc")


def load_config(path):
    """JSON config; relative paths are resolved against the config file's directory."""
    with open(path) as f:
        cfg = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k in PATH_KEYS:
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
    return cfg


def load_stripped(path, spacing=None, dtype=np.float32):
    """Raw array -> ANTs image with real spacing, origin 0, identity direction."""
    im = nib.load(path)
    arr = np.asarray(im.dataobj).squeeze().astype(dtype)
    sp = tuple(float(s) for s in (spacing if spacing is not None else im.header.get_zooms()[:3]))
    img = ants.from_numpy(arr, origin=(0.0, 0.0, 0.0), spacing=sp, direction=np.eye(3))
    return img


def header_summary(path):
    im = nib.load(path)
    h = im.header
    return {
        "path": path,
        "shape": [int(s) for s in im.shape],
        "dtype": str(h.get_data_dtype()),
        "zooms": [round(float(z), 6) for z in h.get_zooms()],
        "axcodes": list(nib.aff2axcodes(im.affine)),
        "qform_code": int(h["qform_code"]),
        "sform_code": int(h["sform_code"]),
        "affine": np.round(im.affine, 4).tolist(),
    }


def antialias_resample(img, target_spacing, interp="linear"):
    """Gaussian pre-smoothing (FWHM ~ target voxel) before downsampling, then resample."""
    sp = np.array(img.spacing)
    tgt = np.array(target_spacing, dtype=float)
    sig = np.sqrt(np.clip(tgt ** 2 - sp ** 2, 0, None)) / 2.3548
    if np.any(sig > 0):
        img = ants.smooth_image(img, sigma=list(sig), sigma_in_physical_coordinates=True)
    itype = {"linear": 0, "nearest": 1, "bspline": 4}[interp]
    return ants.resample_image(img, tuple(tgt), use_voxels=False, interp_type=itype)


def clahe(img, kernel_um=10.0, clip=0.02, pct=(0.5, 99.5)):
    """CLAHE with a kernel given in micrometres (Minseung: clip 0.02, 10 um)."""
    arr = img.numpy().astype(np.float32)
    lo, hi = np.percentile(arr, pct)
    arr = np.clip((arr - lo) / (hi - lo + 1e-12), 0, 1)
    ks = [max(3, int(round(kernel_um / s))) for s in img.spacing]
    out = exposure.equalize_adapthist(arr, kernel_size=ks, clip_limit=clip).astype(np.float32)
    return img.new_image_like(out), ks


def depth_normalise(img, axis=2, pct=99.0, smooth_um=2.0, smooth_planes=3.0, floor_frac=0.02):
    """Per-plane intensity normalisation along `axis` (imaging depth).

    Each plane is divided by the `pct` percentile of the (lightly smoothed) plane; the percentile
    profile is Gaussian-smoothed across planes and floored at floor_frac * max so that nearly
    empty end planes are not blown up. Returns (image, raw_profile, used_profile).
    """
    a = np.clip(img.numpy().astype(np.float32), 0, None)
    sm = ndi.gaussian_filter(a, [smooth_um / s for s in img.spacing])
    am = np.moveaxis(sm, axis, 0)
    prof = np.array([np.percentile(p, pct) for p in am])
    used = ndi.gaussian_filter1d(prof, smooth_planes, mode="nearest")
    used = np.maximum(used, floor_frac * used.max())
    shape = [1, 1, 1]
    shape[axis] = -1
    out = a / used.reshape(shape)
    return img.new_image_like(out.astype(np.float32)), prof, used


def brain_mask(img, smooth_um=4.0, method="otsu", close_um=8.0, scale=1.0, min_component_frac=0.05):
    """Smooth -> threshold -> keep components >= min_component_frac of the largest (so detached
    optic lobes survive; 1.0 = largest only) -> close -> fill holes."""
    arr = img.numpy().astype(np.float32)
    sig = [smooth_um / s for s in img.spacing]
    sm = ndi.gaussian_filter(arr, sig)
    vals = sm[sm > np.percentile(sm, 1)]
    thr = {"otsu": filters.threshold_otsu, "li": filters.threshold_li,
           "triangle": filters.threshold_triangle}[method](vals) * scale
    m = sm > thr
    lab = measure.label(m, connectivity=1)
    if lab.max() > 1:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        keep = np.nonzero(counts >= min_component_frac * counts.max())[0]
        m = np.isin(lab, keep)
    r = [max(1, int(round(close_um / s))) for s in img.spacing]
    st = _ellipsoid(r)
    m = ndi.binary_closing(np.pad(m, max(r)), structure=st)[tuple(slice(max(r), -max(r)) for _ in r)]
    m = fill_holes_3d(m)
    return img.new_image_like(m.astype(np.float32)), float(thr)


def fill_holes_3d(m):
    m = ndi.binary_fill_holes(m)
    for ax in range(3):  # also fill per-slice holes open to a neighbouring slice
        m = np.stack([ndi.binary_fill_holes(s) for s in np.moveaxis(m, ax, 0)], axis=0)
        m = np.moveaxis(m, 0, ax)
    return m


def _ellipsoid(r):
    zz = np.ogrid[tuple(slice(-ri, ri + 1) for ri in r)]
    return sum((z / max(ri, 1e-9)) ** 2 for z, ri in zip(zz, r)) <= 1.0


def write(img, path):
    ants.image_write(img, path)
    return path


# --------------------------------------------------------------------------- labels

def mode_downsample_planes(read_plane, src_shape, src_spacing, tgt_shape, tgt_spacing,
                           n_labels, check_integer=True):
    """Majority-vote downsample of an integer label volume, streaming source planes along axis2.

    Target voxel t covers physical [t*ts - ts/2, t*ts + ts/2) (ITK centre convention, origin 0).
    read_plane(k) must return source plane [:, :, k] as a float/int array.
    Returns (labels uint8, n_nonint_voxels).
    """
    ss = np.asarray(src_spacing, float)
    ts = np.asarray(tgt_spacing, float)
    tx = np.clip(np.floor(np.arange(src_shape[0]) * ss[0] / ts[0] + 0.5).astype(int), 0, tgt_shape[0] - 1)
    ty = np.clip(np.floor(np.arange(src_shape[1]) * ss[1] / ts[1] + 0.5).astype(int), 0, tgt_shape[1] - 1)
    tz_of_k = np.floor(np.arange(src_shape[2]) * ss[2] / ts[2] + 0.5).astype(int)
    txy = (tx[:, None] * tgt_shape[1] + ty[None, :]).ravel()  # target in-plane index per src pixel
    nxy = tgt_shape[0] * tgt_shape[1]
    out = np.zeros(tgt_shape, np.uint8)
    nonint = 0
    for tz in range(tgt_shape[2]):
        ks = np.where(tz_of_k == tz)[0]
        if ks.size == 0:
            continue
        counts = np.zeros(nxy * n_labels, np.int64)
        for k in ks:
            p = np.asarray(read_plane(int(k)))
            if check_integer:
                nonint += int(np.count_nonzero(np.abs(p - np.round(p)) > 1e-3))
            lab = np.clip(np.round(p).astype(np.int64), 0, n_labels - 1).ravel()
            counts += np.bincount(txy * n_labels + lab, minlength=nxy * n_labels)
        out[:, :, tz] = counts.reshape(tgt_shape[0], tgt_shape[1], n_labels).argmax(-1)
    return out, nonint


def repair_interpolated_labels(arr, tol=1e-3):
    """Give every non-integer voxel the label of its nearest integer-valued voxel."""
    clean = np.abs(arr - np.round(arr)) <= tol
    _, idx = ndi.distance_transform_edt(~clean, return_indices=True)
    rounded = np.round(arr).astype(np.int16)
    return rounded[tuple(idx)], int((~clean).sum())


# --------------------------------------------------------------------------- QC plotting

def _norm(a, pct=(1, 99.5)):
    a = a.astype(np.float32)
    nz = a[a > 0] if np.any(a > 0) else a
    lo, hi = np.percentile(nz, pct)
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)


def take(arr, view, idx):
    """2-D display slice. 'cor' = plane along axis2 (x horizontal, dorsal up),
    'sag' = plane along axis0 (axis2 horizontal, dorsal up), 'hor' = plane along axis1."""
    if view == "cor":
        return arr[:, :, idx].T
    if view == "sag":
        return arr[idx, :, :]
    if view == "hor":
        return arr[:, idx, :].T
    raise ValueError(view)


def lr_tags(axis0_toward):
    """Text for the left/right edges of 'cor'/'hor' views, given which way axis0 increases."""
    if axis0_toward is None:
        return ("x=0", "x=max")
    other = {"L": "R", "R": "L"}[axis0_toward]
    return (other, axis0_toward)  # left edge = low index


def annotate_lr(ax, tags, note=""):
    kw = dict(transform=ax.transAxes, color="yellow", fontsize=9, fontweight="bold",
              va="top", bbox=dict(facecolor="black", alpha=0.6, pad=1, lw=0))
    ax.text(0.01, 0.99, tags[0], ha="left", **kw)
    ax.text(0.99, 0.99, tags[1], ha="right", **kw)
    if note:
        ax.text(0.5, 0.01, note, ha="center", transform=ax.transAxes, color="white",
                fontsize=7, va="bottom", bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))


def save_fig(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- manifest / README

MANIFEST = "manifest.json"


def load_manifest(outdir):
    p = os.path.join(outdir, MANIFEST)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"title": "", "inputs": {}, "conventions": [], "steps": {}}


def update_manifest(outdir, step, params=None, files=None, notes=None, inputs=None,
                    title=None, conventions=None, status=None):
    import fcntl
    with open(os.path.join(outdir, ".manifest.lock"), "w") as lk:   # parallel runs: serialise read-modify-write
        fcntl.flock(lk, fcntl.LOCK_EX)
        return _update_manifest(outdir, step, params, files, notes, inputs, title, conventions, status)


def _update_manifest(outdir, step, params, files, notes, inputs, title, conventions, status):
    man = load_manifest(outdir)
    if title:
        man["title"] = title
    if inputs:
        man["inputs"].update(inputs)
    if conventions:
        man["conventions"] = conventions
    if status:
        man["status"] = status
    st = man["steps"].setdefault(step, {})
    st["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    if params is not None:
        st["params"] = params
    if files is not None:
        st["files"] = files
    if notes is not None:
        st["notes"] = notes
    with open(os.path.join(outdir, MANIFEST), "w") as f:
        json.dump(man, f, indent=2, default=str)
    render_readme(outdir, man)
    return man


def render_readme(outdir, man):
    L = [f"# {man.get('title') or os.path.basename(outdir.rstrip('/'))}", ""]
    L += ["Generated from `manifest.json` by `scripts/jrc_bridge` (branch `atlas-registration`). "
          "Regenerated after every step; edit the code, not this file.", ""]
    if man.get("status"):
        s = man["status"]
        L += [f"## Status: {s.get('level', '')}", ""] + [f"- {x}" for x in s.get("lines", [])] + [""]
    if man.get("conventions"):
        L += ["## Conventions", ""] + [f"- {c}" for c in man["conventions"]] + [""]
    if man.get("inputs"):
        L += ["## Inputs (read-only)", ""]
        for k, v in man["inputs"].items():
            if isinstance(v, dict):
                L.append(f"- **{k}**: `{v.get('path', '')}`")
                for kk, vv in v.items():
                    if kk != "path":
                        L.append(f"  - {kk}: {vv}")
            else:
                L.append(f"- **{k}**: {v}")
        L.append("")
    for step in sorted(man["steps"]):
        st = man["steps"][step]
        L += [f"## {step}", "", f"_updated {st.get('updated', '')}_", ""]
        if st.get("params"):
            L += ["**Parameters**", "", "```json", json.dumps(st["params"], indent=2, default=str), "```", ""]
        if st.get("files"):
            L += ["**Files**", "", "| file | description |", "|---|---|"]
            L += [f"| `{k}` | {v} |" for k, v in st["files"].items()]
            L.append("")
        if st.get("notes"):
            L += ["**Notes**", ""] + [f"- {n}" for n in st["notes"]] + [""]
    with open(os.path.join(outdir, "README.md"), "w") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------- transforms
# All affines are kept as 4x4 homogeneous matrices H mapping a FIXED physical point to a MOVING
# physical point (ITK/ANTs forward-transform convention), with any ITK centre folded in.

def flip_matrix(img, flips):
    """H mapping flipped-image physical coords to original-image physical coords (origin 0)."""
    H = np.eye(4)
    for ax, f in enumerate(flips):
        if f:
            H[ax, ax] = -1.0
            H[ax, 3] = (img.shape[ax] - 1) * img.spacing[ax]
    return H


def flip_image(img, flips):
    a = img.numpy()
    for ax, f in enumerate(flips):
        if f:
            a = np.flip(a, axis=ax)
    return img.new_image_like(np.ascontiguousarray(a))


def tx_to_h(tx):
    p = np.asarray(tx.parameters, float)
    A, t = p[:9].reshape(3, 3), p[9:12]
    c = np.asarray(tx.fixed_parameters, float)
    H = np.eye(4)
    H[:3, :3] = A
    H[:3, 3] = t + c - A @ c
    return H


def h_to_tx(H):
    return ants.create_ants_transform(transform_type="AffineTransform", precision="double", dimension=3,
                                      matrix=H[:3, :3], translation=H[:3, 3], center=np.zeros(3))


def read_h(path):
    return tx_to_h(ants.read_transform(path))


def write_h(H, path):
    ants.write_transform(h_to_tx(H), path)
    return path


def warp_h(H, moving, fixed, interp="linear"):
    return ants.apply_ants_transform_to_image(h_to_tx(H), moving, fixed, interpolation=interp)


def euler_h(pitch_deg, yaw_deg, roll_deg):
    """Rotation about axis0 (pitch, L-R axis), axis1 (yaw, D-V axis), axis2 (roll, A-P axis)."""
    a, b, c = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mask_centroid_um(img):
    return np.argwhere(img.numpy() > 0).mean(0) * np.asarray(img.spacing)


def parse_run(run):
    """'withOL_fx1' -> ('withOL', 'fx1', 'fx1', ''); 'withOL_fx1_Otsu_s2' -> ('withOL', 'fx1_Otsu_s2', 'fx1',
    '_Otsu_s2'). Returns (mask version, file tag used by steps 3/4, base x tag, variant suffix)."""
    mask_ver, tag = run.split("_", 1)
    fx, _, var = tag.partition("_")
    return mask_ver, tag, fx, f"_{var}" if var else ""


def chosen_run(outdir, default="withOL_fx1"):
    """Run recorded in bridge_CHOSEN.json (finalise_bridge.py), else `default`."""
    p = os.path.join(outdir, "bridge_CHOSEN.json")
    return json.load(open(p))["run"] if os.path.exists(p) else default


QC_GATE = {"regions": ["MED_L", "MED_R", "LP_L", "LP_R"], "min_inside": 0.5,
           "mask": "meanbrain_brainmask_2um_withOL.nii.gz"}


def qc_gate(outdir, run):
    """Optic-lobe QC gate: fraction of each pulled-back MED/LP (per side) inside the Li brain mask (which contains
    the optic lobes) must be >= QC_GATE['min_inside']. Catches runs that converge with the optic lobes off the
    tissue (seen in 2 of 6 seeded runs; Jacobian and peak scores did not flag them reliably).
    Needs jrc_labels_in_meanbrain_<run>.nii.gz. Returns {'pass', 'inside': {region: frac}, 'failed': [...]}."""
    import csv
    o = lambda n: os.path.join(outdir, n)  # noqa: E731
    inv = {r["name"]: int(r["id"]) for r in csv.DictReader(open(o("jrc2018f_neuropil_label_names.csv")))}
    lab = np.rint(ants.image_read(o(f"jrc_labels_in_meanbrain_{run}.nii.gz")).numpy()).astype(np.int32)
    mask = ants.image_read(o(QC_GATE["mask"])).numpy() > 0
    inside = {}
    for nm in QC_GATE["regions"]:
        r = lab == inv[nm]
        inside[nm] = round(float((r & mask).sum() / r.sum()), 3) if r.any() else 0.0
    failed = [nm for nm, v in inside.items() if v < QC_GATE["min_inside"]]
    return {"pass": not failed, "inside": inside, "failed": failed, "threshold": QC_GATE["min_inside"],
            "mask": QC_GATE["mask"]}


def register(fixed, moving, random_seed, **kw):
    """ants.registration with a real random seed.

    ANTsPy 0.6.x has no random_seed parameter: ants.registration(random_seed=...) is swallowed by **kwargs and
    antsRegistration runs unseeded (random metric sampling differs between runs). The seed only reaches
    antsRegistration through ants.config._random_seed, set here for this call.
    """
    old = ants.config._random_seed
    ants.config._random_seed = int(random_seed)
    try:
        return ants.registration(fixed, moving, **kw)
    finally:
        ants.config._random_seed = old


def registration_h(reg, moving, fixed, H_init=None, tol=0.01):
    """4x4 H from an ants.registration result; verifies it reproduces reg['warpedmovout'] and folds in
    H_init if ANTs did not collapse the initial transform into the written affine."""
    H = np.eye(4)
    for t in reg["fwdtransforms"]:  # ants applies the first-listed transform to the fixed point first
        H = read_h(t) @ H
    ref = reg["warpedmovout"].numpy()
    scale = np.abs(ref).max() + 1e-9
    if np.abs(warp_h(H, moving, fixed).numpy() - ref).mean() / scale <= tol:
        return H
    if H_init is not None:
        H2 = H @ H_init
        if np.abs(warp_h(H2, moving, fixed).numpy() - ref).mean() / scale <= tol:
            return H2
    raise RuntimeError("could not reproduce ants.registration output from its transforms")


# --------------------------------------------------------------------------- similarity metrics

def mutual_information(a, b, bins=32, pct=(0.5, 99.5)):
    """MI (nats) and Studholme NMI of two 1-D samples; intensities clipped to percentiles."""
    def q(x):
        lo, hi = np.percentile(x, pct)
        return np.clip(((x - lo) / (hi - lo + 1e-12) * (bins - 1)).astype(int), 0, bins - 1)
    j = np.bincount(q(a) * bins + q(b), minlength=bins * bins).reshape(bins, bins).astype(float)
    p = j / j.sum()
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    hxy = -(p[nz] * np.log(p[nz])).sum()
    hx = -(px[px > 0] * np.log(px[px > 0])).sum()
    hy = -(py[py > 0] * np.log(py[py > 0])).sum()
    return float(hx + hy - hxy), float((hx + hy) / hxy)
