"""Shared helpers for the meanbrain -> published FDA route (phase 1).

Frames (all header-stripped: origin 0, identity direction, real spacing):
- FDA 2 um = published thresholded_FDA (0.38 um, JRC2018F raster, axes: axis0 -> fly's left, axis1 -> ventral,
  axis2 -> posterior) block-averaged onto a 2 um grid (314 x 146 x 91, the JRC2018F 2 um grid); voxel k of the
  2 um grid is centred at 2k um and averages every 0.38 um voxel j (centre 0.38j) by its overlap with
  [2k-1, 2k+1) per axis.
- Meanbrain 2 um = the bridge's meanbrain_2um_stripped (axis0 -> R, axis1 -> V, axis2 -> A, imaging depth
  increases with axis2). Orientation to the FDA: x-flip + z-flip (fx1), folded into every initial affine.
Affines are 4x4 H mapping a FIXED (FDA) point to a MOVING (meanbrain) point, as in scripts/jrc_bridge/common.py.
"""
import json
import os
import sys

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "jrc_bridge"))
import common as C  # noqa: E402

PATH_KEYS = ("fda", "bridge_outdir", "outdir")


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k in PATH_KEYS:
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
    os.makedirs(cfg["outdir"], exist_ok=True)
    return cfg


def overlap_matrix(n_src, sp_src, n_tgt, sp_tgt):
    """W[t, s] = overlap length of source voxel s ([sp_src*s -/+ sp_src/2]) with target voxel t
    ([sp_tgt*t -/+ sp_tgt/2]), rows normalised to 1 (voxels at the border average what data exist)."""
    s0 = np.arange(n_src) * sp_src - sp_src / 2
    s1 = s0 + sp_src
    t0 = np.arange(n_tgt) * sp_tgt - sp_tgt / 2
    t1 = t0 + sp_tgt
    W = np.clip(np.minimum(t1[:, None], s1[None, :]) - np.maximum(t0[:, None], s0[None, :]), 0, None)
    return (W / np.maximum(W.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def fda_2um(cfg, shape=(314, 146, 91), sp_tgt=2.0):
    """Published FDA block-averaged to 2 um (cached in outdir)."""
    p = os.path.join(cfg["outdir"], "fda_2um_blockavg.nii.gz")
    if os.path.exists(p):
        return ants.image_read(p)
    dobj = nib.load(cfg["fda"], mmap=True).dataobj
    src = dobj.shape[:3]
    sp = cfg["fda_spacing_um"]
    Wx, Wy, Wz = (overlap_matrix(n, sp, m, sp_tgt) for n, m in zip(src, shape))
    xy = np.zeros((shape[0], shape[1], src[2]), np.float32)
    for k in range(src[2]):
        pl = np.asarray(dobj[:, :, k], dtype=np.float32)
        xy[:, :, k] = Wx @ pl @ Wy.T
    out = np.tensordot(xy, Wz, axes=([2], [1]))
    img = ants.from_numpy(out.astype(np.float32), origin=(0.0,) * 3, spacing=(sp_tgt,) * 3, direction=np.eye(3))
    C.write(img, p)
    return img


def fda_mask(cfg):
    """FDA support (thresholded FDA > 0 at 2 um), closed 4 um, holes filled (cached)."""
    p = os.path.join(cfg["outdir"], "fda_2um_mask.nii.gz")
    if os.path.exists(p):
        return ants.image_read(p)
    f = fda_2um(cfg)
    m = f.numpy() > 0
    r = 2
    m = ndi.binary_closing(np.pad(m, r), structure=C._ellipsoid((r, r, r)))[r:-r, r:-r, r:-r]
    m = C.fill_holes_3d(m)
    img = f.new_image_like(m.astype(np.float32))
    C.write(img, p)
    return img


def bridge(cfg, name):
    return os.path.join(cfg["bridge_outdir"], name)


def label_ids(cfg):
    import csv
    return {r["name"]: int(r["id"]) for r in csv.DictReader(open(bridge(cfg, "jrc2018f_neuropil_label_names.csv")))}


# --------------------------------------------------------------------------- moving-image preparation
# Every option acts on the meanbrain in its own (native 2 um) frame before the flips, except "crop_syn",
# which is a fixed-space metric mask for the SyN stage only (applied in sweep_runs.py).

OPTIC = ("MED", "LO", "LP")


def plane_reference(img, mask):
    """Per-plane brightness reference along axis2 (imaging depth): smoothed 99th percentile inside the brain mask."""
    a = img.numpy()
    prof = np.array([np.percentile(a[:, :, z][mask[:, :, z]], 99) if mask[:, :, z].sum() > 50 else 0.0
                     for z in range(a.shape[2])])
    prof = ndi.gaussian_filter1d(prof, 3.0, mode="nearest")
    return np.maximum(prof, 0.05 * prof.max())


def prepare_moving(cfg, prep):
    """Returns (prepared meanbrain 2 um image, description list). prep keys:
    mask: 'li' (zero outside the Li brain mask incl. optic lobes) | None
    thr: None | ('step', f) | ('grad', f_shallow, f_deep): zero voxels whose 2 um-smoothed value is below
         f(z) x plane reference (smoothed per-plane p99 in the brain); f linear in axis2 for 'grad'
    dim: None | (n_planes, divisor): Brezovec deep-plane dimming, the deepest n planes (highest axis2) / divisor
    trim_ant / trim_post: planes zeroed at the anterior (high axis2) / posterior (low axis2) end
    no_ol: True -> zero the optic lobes (bridge-pulled-back MED/LO/LP labels, dilated 6 um, minus central labels)
    clahe: True -> CLAHE (10 um kernel, clip 0.02) as the last step
    """
    mb = ants.image_read(bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    li = ants.image_read(bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    a = np.clip(mb.numpy().astype(np.float32), 0, None)
    nz = a.shape[2]
    desc = []
    if prep.get("mask") == "li":
        a = a * li
        desc.append("Li brain mask")
    if prep.get("thr"):
        t = prep["thr"]
        ref = plane_reference(mb, li)
        if t[0] == "step":
            f = np.full(nz, t[1])
        else:
            f = np.linspace(t[1], t[2], nz)
        sm = ndi.gaussian_filter(a, 1.0)
        keep = sm >= (f * ref)[None, None, :]
        a = a * keep
        desc.append(f"threshold {t[0]} {t[1:]} x plane p99 (kept {keep[li].mean():.2f} of Li-mask voxels)")
    if prep.get("dim"):
        n, d = prep["dim"]
        a[:, :, nz - n:] /= d
        desc.append(f"deepest {n} planes / {d}")
    if prep.get("trim_ant"):
        a[:, :, nz - prep["trim_ant"]:] = 0
        desc.append(f"anterior {prep['trim_ant']} planes zeroed")
    if prep.get("trim_post"):
        a[:, :, :prep["trim_post"]] = 0
        desc.append(f"posterior {prep['trim_post']} planes zeroed")
    if prep.get("no_ol"):
        ids = label_ids(cfg)
        lab = np.rint(ants.image_read(bridge(cfg, cfg["bridge_labels_in_meanbrain"])).numpy()).astype(int)
        ol_ids = [ids[f"{b}_{s}"] for b in OPTIC for s in "LR"] + [ids["unnamed_2"], ids["unnamed_52"]]
        ol = np.isin(lab, ol_ids)
        ol = ndi.binary_dilation(ol, C._ellipsoid((3, 3, 3))) & ~((lab > 0) & ~np.isin(lab, ol_ids))
        a = a * ~ol
        desc.append("optic lobes zeroed (bridge labels, dilated 6 um)")
    img = mb.new_image_like(a)
    if prep.get("clahe"):
        img, _ = C.clahe(img, 10.0, 0.02)
        img = img.new_image_like(img.numpy() * (a > 0))
        desc.append("CLAHE 10 um, clip 0.02")
    return img, desc


# --------------------------------------------------------------------------- regions / offsets

REGIONS = {"AL": ["AL"], "MB_ML": ["MB_ML"], "MB_VL": ["MB_VL"], "EB": ["EB"], "FB": ["FB"], "PB": ["PB"],
           "LO": ["LO"], "LP": ["LP"], "MED": ["MED"]}
MIDLINE = {"EB", "FB", "PB"}


def region_patches(cfg, pad=5, R=8):
    """Fixed anatomical patches in FDA 2 um space: bounding box of the JRC2018F label (the FDA raster is
    JRC2018F-shaped) + pad voxels, clipped so a +/-R shift stays inside the grid."""
    ids = label_ids(cfg)
    lab = np.rint(ants.image_read(bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(int)
    out = {}
    for reg, bases in REGIONS.items():
        for side in (("M",) if reg in MIDLINE else ("L", "R")):
            m = np.isin(lab, [ids[b if side == "M" else f"{b}_{side}"] for b in bases])
            idx = np.argwhere(m)
            lo = np.maximum(idx.min(0) - pad, R)
            hi = np.minimum(idx.max(0) + pad + 1, np.array(m.shape) - R)
            out[(reg, side)] = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
    return out, lab, ids


def lnorm(a, sigma):
    a = ndi.gaussian_filter(np.clip(a.astype(np.float32), 0, None), sigma)
    return a / (ndi.gaussian_filter(a, 15.0) + 1e-3 * a.max())       # 15 vox = 30 um local normalisation


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def best_shift(J, T, sel, R, step=1):
    """Coarse (step 2) then fine (+/-1) integer search of the shift of T maximising NCC with J[sel]."""
    ref = J[sel]

    def at(s):
        return ncc(ref, T[tuple(slice(sl.start + o, sl.stop + o) for sl, o in zip(sel, s))])
    import itertools
    best, bs = -2.0, (0, 0, 0)
    for s in itertools.product(*([range(-R, R + 1, 2)] * 3)):
        v = at(s)
        if v > best:
            best, bs = v, s
    c = bs
    for s in itertools.product(*[range(max(-R, x - 1), min(R, x + 1) + 1) for x in c]):
        v = at(s)
        if v > best:
            best, bs = v, s
    return np.array(bs), at((0, 0, 0)), best


def gradmag(a, sigma):
    """Gradient magnitude of the local-normalised image: insensitive to the sign of the contrast (structures that
    are bright in one line and dark in the other still match)."""
    return ndi.gaussian_gradient_magnitude(lnorm(a, sigma), 1.0)


def region_offsets(cfg, ref, img, sig_ref=1.0, sig_img=0.5, R=8, mode="grad"):
    """Per-region shift of img's structure relative to ref's fixed anatomical patches (JRC2018F label bbox + 5 vox),
    integer search +/-R voxels. mode 'grad': NCC on gradient magnitude (contrast-sign insensitive); 'ncc': plain NCC
    on local-normalised intensities."""
    patches, _, _ = region_patches(cfg, pad=5, R=R)
    if mode == "grad":
        J, T = gradmag(ref, sig_ref), gradmag(img, sig_img)
    else:
        J, T = lnorm(ref, sig_ref), lnorm(img, sig_img)
    rows = []
    for (reg, side), sel in patches.items():
        s, n0, nb = best_shift(J, T, sel, R)
        lat, ven, ant = anat(s, side)
        rows.append({"region": reg, "side": side, "lateral_um": lat, "ventral_um": ven, "anterior_um": ant,
                     "dist_um": round(float(np.linalg.norm(s * 2.0)), 1), "ncc_at_0": round(n0, 3),
                     "ncc_best": round(nb, 3), "at_edge": bool(np.abs(s).max() == R), "mode": mode})
    return rows


def anat(s_vox, side, sp=2.0):
    """FDA/JRC axes: axis0 -> fly's left, axis1 -> ventral, axis2 -> posterior. Returns (+lateral, +ventral,
    +anterior) um; midline regions: + lateral = toward the fly's right."""
    d = np.asarray(s_vox, float) * sp
    lateral = d[0] if side == "L" else -d[0]
    return round(float(lateral), 1), round(float(d[1]), 1), round(float(-d[2]), 1)
