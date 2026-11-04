"""Zoom check of small paired structures (positions, not overlay colour): the stalk/ring structures lateral to the EB
(FDA planes 38-46) and the bright dots at the FB level (planes 50-58), both sides.

    python zoom_rings.py --config config_local.json

Contrast can be inverted between the lines (FDA bright dot = meanbrain dark spot), so:
- each feature is located in EACH image separately, per plane: maximum of the scale-normalised |LoG| (sigma 2-4
  voxels = 4-8 um; bright or dark blob/ring centre), within 15 um of the reference centre (a 40 um search is also
  reported), sub-voxel by a weighted centroid; offsets are centre-to-centre in the coronal plane (the structures are
  tubes running antero-posteriorly, so the AP position is not defined by a centre);
- a contrast-insensitive 3-D offset search over +/-15 um: NCC on Gaussian gradient magnitude (and |NCC| on the
  local-normalised intensities), integer search + parabolic sub-voxel refinement.
Spaces / images:
  FDA space:       reference = published FDA; moving = meanbrain warped by the sweep run (cfg fda_route_run).
  JRC2018F space:  reference = JRC2018F; (a) old FDA via the published BIFROST bridge (lobe mask on), (b) meanbrain
                   via the FDA route, (c) meanbrain via the direct bridge (cfg compare_bridge_run). The search starts
                   at the JRC point the BIFROST forward map sends to the FDA centre; (b), (c) are also compared to (a).
Crops: 80 um, each crop with its own contrast; FDA from the native 0.38 um raster (2 um plane average), the rest from
their 2 um grids. Markers: red + = reference centre, cyan x = the image's own detected centre (orange o = (a)'s
centre in JRC space). Needs compose_fda_route.py outputs. Writes <compose_outdir>/zoom_structures/.
"""
import argparse
import csv
import itertools
import json
import os
import sys

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# name, side, guess (view x, view y) on the FDA 2 um grid (view = a[::-1, :, z].T), planes
FEATURES = [("EB_ring", "L", (118, 50), range(38, 47)), ("EB_ring", "R", (202, 50), range(38, 47)),
            ("FB_dot", "L", (112, 50), range(50, 59)), ("FB_dot", "R", (205, 50), range(50, 59))]
NX = 314
HALF_UM, DISP_UM = 40.0, 0.5
SIGMAS = (2.0, 2.5, 3.0, 3.5, 4.0)       # voxels (2 um)
R_NEAR, R_FAR = 7.5, 20.0                # voxels: 15 um, 40 um
PATCH_HALF, R_SHIFT = 10, 7


def to_array(xv, yv):
    return np.array([NX - 1 - xv, yv], float)


def log_response(sl):
    best = np.zeros(sl.shape, np.float32)
    sign = np.zeros(sl.shape, np.float32)
    for s in SIGMAS:
        r = (s * s) * ndi.gaussian_laplace(sl.astype(np.float32), s)
        upd = np.abs(r) > best
        best[upd] = np.abs(r[upd])
        sign[upd] = np.sign(r[upd])
    return best, sign


def detect(img, z, guess, radius):
    """Feature centre (axis0, axis1 voxels) in plane z of img nearest-strongest within radius of guess."""
    a0, a1 = int(round(guess[0])), int(round(guess[1]))
    w = int(radius) + 14
    lo0, lo1 = max(a0 - w, 0), max(a1 - w, 0)
    sl = img[lo0:a0 + w + 1, lo1:a1 + w + 1, z]
    sl = sl / (np.percentile(sl, 99) + 1e-9)
    R, S = log_response(sl)
    ii, jj = np.indices(R.shape)
    d = np.hypot(ii + lo0 - guess[0], jj + lo1 - guess[1])
    Rm = np.where(d <= radius, R, -1)
    i, j = np.unravel_index(np.argmax(Rm), Rm.shape)
    i0, i1, j0, j1 = max(i - 1, 0), min(i + 2, R.shape[0]), max(j - 1, 0), min(j + 2, R.shape[1])
    wgt = R[i0:i1, j0:j1] - R[i0:i1, j0:j1].min() + 1e-9
    ci = (np.indices(wgt.shape)[0] * wgt).sum() / wgt.sum() + i0
    cj = (np.indices(wgt.shape)[1] * wgt).sum() / wgt.sum() + j0
    at_limit = bool(d[i, j] >= radius - 1.0)       # strongest response on the search boundary = nothing found inside
    return np.array([ci + lo0, cj + lo1]), ("bright" if S[i, j] < 0 else "dark"), at_limit


def detect_planes(img, planes, guesses, radius):
    out = [detect(img, z, g, radius) for z, g in zip(planes, guesses)]
    return np.array([o[0] for o in out]), [o[1] for o in out], np.array([o[2] for o in out])


def inplane(d_vox, side):
    """(+lateral, +ventral) um for an axis0/axis1 offset."""
    lat, ven, _ = F.anat(np.array([d_vox[0], d_vox[1], 0.0]), side)
    return lat, ven


def gradmag(a, sigma):
    return ndi.gaussian_gradient_magnitude(F.lnorm(a, sigma), 1.0)


def shift_search(J, T, c_vox, planes, R=R_SHIFT, absolute=False):
    a0, a1 = int(round(c_vox[0])), int(round(c_vox[1]))
    sel = (slice(a0 - PATCH_HALF, a0 + PATCH_HALF + 1), slice(a1 - PATCH_HALF, a1 + PATCH_HALF + 1),
           slice(planes[0], planes[-1] + 1))
    ref = J[sel]
    vals = {}
    for s in itertools.product(*([range(-R, R + 1)] * 3)):
        v = F.ncc(ref, T[tuple(slice(sl.start + o, sl.stop + o) for sl, o in zip(sel, s))])
        vals[s] = abs(v) if absolute else v
    bs = max(vals, key=vals.get)
    sub = np.array(bs, float)
    for k in range(3):
        if abs(bs[k]) < R:
            e = np.zeros(3, int)
            e[k] = 1
            ym, y0, yp = vals[tuple(np.array(bs) - e)], vals[bs], vals[tuple(np.array(bs) + e)]
            den = ym - 2 * y0 + yp
            if den < 0:
                sub[k] += 0.5 * (ym - yp) / den
    return sub, vals[(0, 0, 0)], vals[bs], bool(np.abs(bs).max() == R)


def crop2d(arr, sp, c_um, z_um):
    u = np.arange(-HALF_UM, HALF_UM + 1e-6, DISP_UM)
    V, U = np.meshgrid(u, u, indexing="ij")
    return ndi.map_coordinates(arr, [(c_um[0] - U) / sp, (c_um[1] + V) / sp, np.full(U.shape, z_um / sp)],
                               order=1, mode="constant", cval=0.0)


def norm(a):
    v = a[a > 0] if (a > 0).sum() > 50 else a.ravel()
    lo, hi = np.percentile(v, (1, 99.5))
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def to_pix(c_vox, c0_um):
    """array voxel (axis0, axis1) at 2 um -> crop pixel (col, row)."""
    col = (-(c_vox[0] * 2.0 - c0_um[0]) + HALF_UM) / DISP_UM
    row = (c_vox[1] * 2.0 - c0_um[1] + HALF_UM) / DISP_UM
    return col, row


def panel(rows, planes, c0_um, title, png):
    """rows: list of (label, crops, own_centres (n,2) vox, marks [(centres, style)])"""
    n = len(planes)
    fig, axs = plt.subplots(len(rows), n, figsize=(2.0 * n, 2.05 * len(rows) + 0.9), facecolor="black")
    for r, (lab, crops, own, marks) in enumerate(rows):
        for c, z in enumerate(planes):
            ax = axs[r, c]
            ax.imshow(crops[c], cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            for cen, sty in marks:
                x, y = to_pix(cen[c], c0_um)
                ax.plot([x], [y], sty["m"], color=sty["c"], ms=sty.get("ms", 7), mew=1.0, mfc="none")
            if own is not None:
                x, y = to_pix(own[0][c], c0_um)
                lim = own[1][c]
                ax.plot([x], [y], "x", color="dimgray" if lim else "cyan", ms=7, mew=1.2)
            ax.set_xlim(-0.5, crops[c].shape[1] - 0.5)
            ax.set_ylim(crops[c].shape[0] - 0.5, -0.5)
            if r == 0:
                ax.set_title(f"plane {z}", color="white", fontsize=8)
            if c == 0:
                ax.text(-0.06, 0.5, lab, transform=ax.transAxes, color="white", fontsize=7.5, rotation=90,
                        ha="right", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
    axs[0, 0].text(0.02, 0.98, "fly L", transform=axs[0, 0].transAxes, color="yellow", va="top", fontsize=7)
    axs[0, -1].text(0.98, 0.98, "fly R", transform=axs[0, -1].transAxes, color="yellow", va="top", ha="right",
                    fontsize=7)
    fig.suptitle(title, color="white", fontsize=9)
    fig.tight_layout(rect=(0.02, 0, 1, 0.93))
    fig.savefig(png, dpi=110, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mb-fda", default=None, help="meanbrain (depth-normalised) in FDA space; default: sweep run")
    ap.add_argument("--mb-jrc", default=None, help="meanbrain (depth-normalised) in JRC space for row (b)")
    ap.add_argument("--label", default=None, help="name of the route shown in the panels")
    ap.add_argument("--outsub", default="zoom_structures", help="output subfolder of compose_outdir")
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    absp = lambda k: os.path.normpath(os.path.join(base, cfg[k]))  # noqa: E731
    brun = cfg["compare_bridge_run"]
    run = a.label or cfg["fda_route_run"]
    cdir = absp("compose_outdir")
    out = os.path.join(cdir, a.outsub)
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731

    fda2 = F.fda_2um(cfg).numpy()
    fda_nat = np.asarray(nib.load(cfg["fda"]).dataobj, np.float32)
    sp_n = cfg["fda_spacing_um"]
    mb_fda = ants.image_read(a.mb_fda or os.path.join(cfg["outdir"], cfg["fda_route_run"],
                                                      "meanbrain_depthnorm_in_fda.nii.gz")).numpy()
    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz")).numpy()
    va = np.asarray(nib.load(absp("old_fda_in_jrc")).dataobj, np.float32)
    vb = ants.image_read(a.mb_jrc or os.path.join(
        cdir, f"meanbrain_depthnorm_in_jrc_via_fda_{cfg['fda_route_run']}.nii.gz")).numpy()
    vc = ants.image_read(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz")).numpy()
    bv = absp("bifrost_fwd_check")
    x_full = np.asarray(nib.load(os.path.join(bv, "fwd_map_jrc2um_to_fda_um.nii.gz")).dataobj, np.float32)
    x_nosm = np.load(os.path.join(bv, "fwd_map_nosm_jrc2um_to_fda_um.npy"))
    lm = np.asarray(nib.load(os.path.join(bv, "lobe_mask_in_jrc_2um.nii.gz")).dataobj) > 0
    xmap = np.where(lm[..., None], x_nosm, x_full)
    del x_full, x_nosm
    sig = {"FDA": 1.0, "mb": 0.5, "JRC2018F": 1.0, "a": 1.0, "b": 0.5, "c": 0.5}
    G = {"FDA": gradmag(fda2, 1.0), "mb": gradmag(mb_fda, 0.5), "JRC2018F": gradmag(jrc, 1.0), "a": gradmag(va, 1.0),
         "b": gradmag(vb, 0.5), "c": gradmag(vc, 0.5)}
    L = {"FDA": F.lnorm(fda2, 1.0), "mb": F.lnorm(mb_fda, 0.5), "JRC2018F": F.lnorm(jrc, 1.0), "a": F.lnorm(va, 1.0),
         "b": F.lnorm(vb, 0.5), "c": F.lnorm(vc, 0.5)}

    def fda_plane(c_um, z_um):
        return np.mean([crop2d(fda_nat, sp_n, c_um, z_um + dz) for dz in np.arange(-2, 3) * sp_n], 0)

    rows_out = []

    def record(space, feat, side, ref_name, mov_name, ref_c, mov_c, pol, planes, Jn, Tn, c_mean, lim):
        d = mov_c - ref_c                                   # per plane, voxels
        lat_ven = np.array([inplane(x, side) for x in d])
        ok = ~lim
        med = np.median(lat_ven[ok], 0) if ok.any() else np.array([np.nan, np.nan])
        pol = [p for p, k in zip(pol, ok) if k] or ["none"]
        s_g, g0, gb, ge = shift_search(G[Jn], G[Tn], c_mean, list(planes))
        s_i, i0, ib, ie = shift_search(L[Jn], L[Tn], c_mean, list(planes), absolute=True)
        lg, vg, ag = F.anat(s_g, side)
        li_, vi, ai = F.anat(s_i, side)
        rows_out.append({"space": space, "feature": feat, "side": side, "reference": ref_name, "moving": mov_name,
                         "planes": f"{planes[0]}-{planes[-1]}", "moving_polarity": max(set(pol), key=pol.count),
                         "centre_lateral_um": round(float(med[0]), 1), "centre_ventral_um": round(float(med[1]), 1),
                         "centre_dist_um": round(float(np.hypot(*med)), 1), "planes_found": f"{ok.sum()}/{len(ok)}",
                         "centre_dist_per_plane_um": " ".join(f"{np.hypot(*x):.0f}" if k else "-"
                                                              for x, k in zip(lat_ven, ok)),
                         "gradNCC_lateral_um": lg, "gradNCC_ventral_um": vg, "gradNCC_anterior_um": ag,
                         "gradNCC_dist_um": round(float(np.linalg.norm(s_g) * 2), 1), "gradNCC_at0": round(g0, 3),
                         "gradNCC_best": round(gb, 3), "gradNCC_at_edge": ge,
                         "absNCC_dist_um": round(float(np.linalg.norm(s_i) * 2), 1), "absNCC_lat_ven_ant_um":
                         f"{li_} {vi} {ai}", "absNCC_best": round(ib, 3), "absNCC_at_edge": ie})

    for feat, side, guess, planes in FEATURES:
        planes = list(planes)
        g0 = to_array(*guess)
        # ---------------- FDA space
        c_fda, pol_f, lim_f = detect_planes(fda2, planes, [g0] * len(planes), 6)
        c_mb, pol_m, lim_m = detect_planes(mb_fda, planes, list(c_fda), R_NEAR)
        c_mb_far, pol_mf, lim_mf = detect_planes(mb_fda, planes, list(c_fda), R_FAR)
        c_mean = np.r_[c_fda.mean(0), np.mean(planes)]
        c0_um = c_fda.mean(0) * 2.0
        record("FDA", feat, side, "FDA", f"meanbrain {run}", c_fda, c_mb, pol_m, planes, "FDA", "mb", c_mean, lim_m)
        record("FDA", feat, side, "FDA", f"meanbrain {run} (40 um search)", c_fda, c_mb_far, pol_mf, planes, "FDA",
               "mb", c_mean, lim_mf)
        r0, r1 = rows_out[-2], rows_out[-1]
        crops_f = [norm(fda_plane(c0_um, 2.0 * z)) for z in planes]
        crops_m = [norm(crop2d(mb_fda, 2.0, c0_um, 2.0 * z)) for z in planes]
        red = {"m": "+", "c": "red", "ms": 9}
        mag = {"m": "D", "c": "magenta", "ms": 7}
        panel([("FDA (native 0.38 um)", crops_f, (c_fda, lim_f), []),
               (f"meanbrain {run}", crops_m, (c_mb, lim_m), [(c_fda, red)]),
               (f"meanbrain, 40 um search", crops_m, None, [(c_fda, red), (c_mb_far, mag)])],
              planes, c0_um,
              f"FDA space, {feat} fly's {side}, view centre ({NX - 1 - c_fda.mean(0)[0]:.0f}, {c_fda.mean(0)[1]:.0f}). "
              f"Meanbrain feature within 15 um: {r0['planes_found']} planes, {r0['centre_dist_um']} um (lat "
              f"{r0['centre_lateral_um']}, ven {r0['centre_ventral_um']}, {r0['moving_polarity']}); within 40 um: "
              f"{r1['planes_found']} planes, {r1['centre_dist_um']} um (lat {r1['centre_lateral_um']}, ven "
              f"{r1['centre_ventral_um']}, {r1['moving_polarity']}).\nGradient-NCC shift (+/-15 um): "
              f"{r0['gradNCC_dist_um']} um{' (at search edge)' if r0['gradNCC_at_edge'] else ''}. red + FDA centre, "
              f"cyan x own centre (grey x = nothing found inside 15 um), magenta diamond = strongest feature within 40 um",
              o(f"zoom_FDAspace_{feat}_{side}.png"))
        # ---------------- JRC space
        cz_um = np.r_[c0_um, 2.0 * np.mean(planes)]
        dist = np.linalg.norm(xmap - cz_um, axis=-1)
        cj = np.array(np.unravel_index(np.argmin(dist), dist.shape), float)
        zc = int(cj[2])
        jpl = list(range(zc - 4, zc + 5))
        imgs = {"JRC2018F": jrc, "a": va, "b": vb, "c": vc}
        cen = {"JRC2018F": detect_planes(jrc, jpl, [cj[:2]] * len(jpl), R_NEAR)}
        for k in ("a", "b", "c"):
            cen[k] = detect_planes(imgs[k], jpl, list(cen["JRC2018F"][0]), R_NEAR)
        cjm = np.r_[cen["JRC2018F"][0].mean(0), zc]
        far = {}
        for ref, mov in (("JRC2018F", "a"), ("JRC2018F", "b"), ("JRC2018F", "c"), ("a", "b"), ("a", "c")):
            if ref == "a":
                cm = detect_planes(imgs[mov], jpl, list(cen["a"][0]), R_NEAR)
            else:
                cm = cen[mov]
            record("JRC2018F", feat, side, ref, mov, cen[ref][0], cm[0], cm[1], jpl, ref, mov,
                   np.r_[cen[ref][0].mean(0), zc], cm[2])
            if ref == "JRC2018F" and mov in ("b", "c"):
                far[mov] = detect_planes(imgs[mov], jpl, list(cen["JRC2018F"][0]), R_FAR)
                record("JRC2018F", feat, side, ref, f"{mov} (40 um search)", cen[ref][0], far[mov][0], far[mov][1],
                       jpl, ref, mov, np.r_[cen[ref][0].mean(0), zc], far[mov][2])
        cj0 = cen["JRC2018F"][0].mean(0) * 2.0
        lab = {"JRC2018F": "JRC2018F", "a": "(a) old FDA, BIFROST", "b": f"(b) mb via {run}",
               "c": "(c) mb direct bridge"}
        orange = {"m": "o", "c": "orange", "ms": 8}
        prow = []
        for k in ("JRC2018F", "a", "b", "c"):
            marks = [] if k == "JRC2018F" else [(cen["JRC2018F"][0], red)]
            if k in ("b", "c"):
                marks.append((cen["a"][0], orange))
                marks.append((far[k][0], mag))
            prow.append((lab[k], [norm(crop2d(imgs[k], 2.0, cj0, 2.0 * z)) for z in jpl], (cen[k][0], cen[k][2]),
                         marks))
        js = [r for r in rows_out if r["space"] == "JRC2018F" and r["feature"] == feat and r["side"] == side
              and r["reference"] == "JRC2018F"]
        panel(prow, jpl, cj0,
              f"JRC2018F space, {feat} fly's {side} (JRC plane {zc}). Feature vs JRC2018F centre [planes found, dist]: "
              + ", ".join(f"{r['moving']} [{r['planes_found']}, {r['centre_dist_um']} um]" for r in js)
              + "\nred + JRC2018F centre, orange o (a) centre, cyan x own centre within 15 um (grey = none found), "
              "magenta diamond = strongest feature within 40 um",
              o(f"zoom_JRCspace_{feat}_{side}.png"))
        print(f"{feat} {side} done", flush=True)
    keys = list(rows_out[0])
    with open(o("structure_offsets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows_out)
    short = ["space", "feature", "side", "reference", "moving", "moving_polarity", "planes_found", "centre_dist_um", "centre_lateral_um",
             "centre_ventral_um", "centre_dist_per_plane_um", "gradNCC_dist_um", "gradNCC_lateral_um",
             "gradNCC_ventral_um", "gradNCC_anterior_um", "gradNCC_at_edge", "absNCC_dist_um"]
    md = ["| " + " | ".join(short) + " |", "|" + "---|" * len(short)]
    md += ["| " + " | ".join(str(r[k]) for k in short) + " |" for r in rows_out]
    open(o("structure_offsets.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
