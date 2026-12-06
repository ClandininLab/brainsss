"""
step3b_asymmetry.py -- STEP 3b (diagnostic): why labels_in_func0 has more left than right voxels.
Uses the step-3 transforms unchanged (step3/fit.json chain lists, link A in step3/linkA_transforms); writes step3b/.

  1. Midlines. Meanbrain: the mirror centre of template_2um (x maximising corr(T, mirrored T)), compared with the label
     build's midline (combine_report.json 'midline_x_um'). anat1: (a) the meanbrain midline pulled back through link A
     (an image of meanbrain x pulled onto the anat1 grid; the midline surface fitted as x = a + b y + c z), and (b) anat1's
     own mirror centre per depth slab and per y band (independent of link A). Link A's affine decomposed (rotation about
     y = yaw, about z = roll, x shift at the brain centre).
     Coverage: every func0 voxel's position relative to the midline, in meanbrain um (meanbrain x pulled onto the func0
     grid through the full step-3 chain) and in anat1 um (func0 -> anat1 by f2a0 + a0a1, minus the fitted midline).
  2. Mirror test in meanbrain space (labels grid, 1 um): func0's footprint F (func0 domain pushed through the chain, NN),
     its mirror F' across the meanbrain midline, and the symmetric part F & F'. Label L/R counts in each.
  3. One figure: a meanbrain frontal plane with F, F' and the midline.

Usage: step3b_asymmetry.py <fly-dir> <master_2P.csv> <labels-dir> [--a0a1 rigid|shear]   (default rigid; must match step 3)
"""
import os
import sys
import json
import csv
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import a0a1_fit as F                                     # noqa: E402
import bruker_meta as BM                                 # noqa: E402
import f2a0_fit as H                                     # noqa: E402
import step2_f2a0 as S2                                  # noqa: E402
import labels_to_fly as LF                               # noqa: E402

PAIRS_FOCUS = ("AVLP", "LO", "SPS", "PVLP", "IVLP", "VES", "IPS", "AMMC", "FLA", "LAL", "PLP", "AL", "GOR", "EPA")


def mirror_centre_1d(vol, sp_x, mask=None, search_vox=40):
    """x (um) of the mirror plane maximising corr(vol, vol mirrored), sub-voxel (linear shift), over the mask."""
    v = vol.astype("float32")
    n = v.shape[0]
    flipped = v[::-1]
    best = None
    for d in np.arange(-search_vox, search_vox + 0.01, 0.25):
        s = ndi.shift(flipped, (d,) + (0,) * (v.ndim - 1), order=1, mode="constant", cval=0.0)
        m = (s > 0) & (v > 0) if mask is None else mask & (s > 0)
        if m.sum() < 1000:
            continue
        r = float(np.corrcoef(v[m], s[m])[0, 1])
        if best is None or r > best[1]:
            best = (d, r)
    d, r = best
    return ((n - 1 + d) / 2.0) * sp_x, r


def main():
    import ants
    fly_dir = Path(sys.argv[1])
    master = Path(sys.argv[2])
    labels_dir = Path(sys.argv[3])
    hop = sys.argv[sys.argv.index("--a0a1") + 1] if "--a0a1" in sys.argv else "rigid"   # step-1 a0a1 hop: rigid | shear
    if hop not in ("rigid", "shear"):
        raise SystemExit("--a0a1 must be rigid or shear, got {!r}".format(hop))
    fly = fly_dir.name
    s3 = fly_dir / "step3"
    out = fly_dir / "step3b"
    out.mkdir(exist_ok=True)
    log = S2.Log(out / "step3b.log")
    fit3 = json.load(open(str(s3 / "fit.json")))
    if not fit3["files"]["a0a1"].endswith("a0a1_{}.mat".format(hop)):     # must match the step-3 chain
        raise SystemExit("--a0a1 {} but step3 used {}".format(hop, fit3["files"]["a0a1"]))
    pull, push = fit3["chain"]["pull_func0_to_meanbrain"], fit3["chain"]["push_meanbrain_to_func0"]
    la = fit3["linkA"]["transforms"]
    Dm = F.direction()
    geo = {s: BM.master_geometry(master, fly, s) for s in BM.SCANS}
    a1, _, _ = BM.load_mean(fly_dir, "anat1", geo["anat1"])
    f1, _, _ = BM.load_mean(fly_dir, "func0", geo["func0"])
    sp1, spf = (np.asarray(geo[s]["spacing"], float) for s in ("anat1", "func0"))
    labels = LF.load(str(labels_dir / LF.LABELS)).astype("int32")
    lut = LF.read_lut(str(labels_dir))
    name = {k: r["name"] for k, r in lut.items()}
    build_mid = json.load(open(str(labels_dir / "combine_report.json"))).get("midline_x_um")

    # ---- 1a. meanbrain midline
    t2 = ants.image_read(str(s3 / "linkA_transforms" / "template_2um.nii"))
    t2n = t2.numpy()
    mb_mask = t2n > np.percentile(t2n, 60)
    xm, r_m = mirror_centre_1d(t2n, 2.0, mb_mask)
    lab_mid = {}
    for k, nm in name.items():                      # L/R centroid pairs
        if nm.endswith("_L") and (nm[:-2] + "_R") in name.values():
            kr = [kk for kk, vv in name.items() if vv == nm[:-2] + "_R"][0]
            cl, cr = [np.argwhere(labels == kk)[:, 0].mean() for kk in (k, kr)]
            lab_mid[nm[:-2]] = float((cl + cr) / 2)
    xm_lab = float(np.median(list(lab_mid.values())))
    log("{}: meanbrain midline: mirror centre of the meanbrain {:.2f} um (corr {:.3f}); label build {}; median of "
        "L/R label-centroid midpoints {:.2f} um (range {:.1f}-{:.1f})".format(
            fly, xm, r_m, build_mid, xm_lab, min(lab_mid.values()), max(lab_mid.values())))
    XM = float(build_mid) if build_mid is not None else xm

    # ---- 1b. meanbrain x pulled back into anat1 (link A) and onto func0 (full chain)
    xs = (np.arange(t2n.shape[0]) * 2.0).astype("float32")
    Ximg = ants.from_numpy(np.ascontiguousarray(np.broadcast_to(xs[:, None, None], t2n.shape).astype("float32") + 1000.0),
                           spacing=(2.0, 2.0, 2.0))       # +1000 so 'outside' (0) is distinguishable
    a1_2 = ants.resample_image(LF.to_ants(a1, sp1), (2.0, 2.0, 2.0), use_voxels=False)
    X_a1 = ants.apply_transforms(fixed=a1_2, moving=Ximg, transformlist=[la["affine"], la["inverse_warp"]],
                                 whichtoinvert=[True, False]).numpy() - 1000.0
    a1m = ndi.zoom(LF.brain_mask(a1.copy()).astype("float32"), np.array(a1_2.shape) / np.array(a1.shape), order=0) > 0.5
    a1m &= X_a1 > -900
    pts = []
    for j in range(X_a1.shape[1]):
        for k in range(X_a1.shape[2]):
            row = X_a1[:, j, k] - XM
            ok = a1m[:, j, k]
            if ok.sum() < 20:
                continue
            idx = np.where(ok[:-1] & ok[1:] & (np.sign(row[:-1]) != np.sign(row[1:])))[0]
            if len(idx) != 1:
                continue
            i = idx[0]
            xi = (i + row[i] / (row[i] - row[i + 1])) * 2.0
            pts.append((xi, j * 2.0, k * 2.0))
    P = np.array(pts)
    A_ = np.c_[np.ones(len(P)), P[:, 1], P[:, 2]]
    coef, *_ = np.linalg.lstsq(A_, P[:, 0], rcond=None)
    res_sd = float(np.std(P[:, 0] - A_ @ coef))
    yaw_pull = float(np.degrees(np.arctan(coef[2])))
    roll_pull = float(np.degrees(np.arctan(coef[1])))
    log("  anat1 midline from link A (meanbrain x = {:.2f} pulled back): x = {:.2f} + {:+.4f} y + {:+.4f} z um (n {}, "
        "resid sd {:.2f} um) -> roll (x vs y) {:+.2f} deg, yaw (x vs z) {:+.2f} deg".format(
            XM, coef[0], coef[1], coef[2], len(P), res_sd, roll_pull, yaw_pull))

    # anat1's own mirror centre per depth slab and per y band (independent of link A)
    a1n = a1_2.numpy()
    a1mask = a1m
    zsl, ysl = [], []
    for k0 in range(0, a1n.shape[2] - 10, 10):
        sub = a1n[:, :, k0:k0 + 10]
        if (a1mask[:, :, k0:k0 + 10]).sum() < 5000:
            continue
        c, r = mirror_centre_1d(sub, 2.0, a1mask[:, :, k0:k0 + 10] & (sub > 0))
        zsl.append(((k0 + 4.5) * 2.0, c, r))
    for j0 in range(0, a1n.shape[1] - 10, 10):
        sub = a1n[:, j0:j0 + 10, :]
        if (a1mask[:, j0:j0 + 10, :]).sum() < 5000:
            continue
        c, r = mirror_centre_1d(sub, 2.0, a1mask[:, j0:j0 + 10, :] & (sub > 0))
        ysl.append(((j0 + 4.5) * 2.0, c, r))
    zsl, ysl = np.array(zsl), np.array(ysl)
    pz = np.polyfit(zsl[:, 0], zsl[:, 1], 1)
    py = np.polyfit(ysl[:, 0], ysl[:, 1], 1)
    log("  anat1 own mirror centre: per 20 um depth slab {} um -> slope {:+.4f} (yaw {:+.2f} deg); per 20 um y band {} um "
        "-> slope {:+.4f} (roll {:+.2f} deg)".format(np.round(zsl[:, 1], 1).tolist(), pz[0], np.degrees(np.arctan(pz[0])),
                                                    np.round(ysl[:, 1], 1).tolist(), py[0],
                                                    np.degrees(np.arctan(py[0]))))

    # link A affine (meanbrain phys -> anat1 phys, identity frames)
    M = F.read_affine(la["affine"])
    U, s, Vt = np.linalg.svd(M[:3, :3])
    from scipy.spatial.transform import Rotation
    eul = Rotation.from_matrix(U @ Vt).as_euler("xyz", degrees=True)
    c_mb = np.array([XM, t2n.shape[1] * 1.0, t2n.shape[2] * 1.0])        # midline point at the meanbrain centre (y, z)
    c_a1 = M[:3, :3] @ c_mb + M[:3, 3]
    log("  link A affine (meanbrain -> anat1): rotation about x {:+.2f}, y (yaw) {:+.2f}, z (roll) {:+.2f} deg; scales {}; "
        "meanbrain midline centre {} -> anat1 {} um (x offset {:+.2f} um)".format(
            eul[0], eul[1], eul[2], np.round(s, 3).tolist(), np.round(c_mb, 1).tolist(), np.round(c_a1, 1).tolist(),
            c_a1[0] - c_mb[0]))

    # coverage: func0 voxels relative to the midline
    func_ref = H.to_ants(f1, spf, normalise=False)
    Xf = ants.apply_transforms(fixed=func_ref, moving=Ximg, transformlist=pull["transformlist"],
                               whichtoinvert=pull["whichtoinvert"]).numpy() - 1000.0
    mask_f = nib.load(str(s3 / "brain_mask_func0.nii.gz")).get_fdata() > 0
    dmb = Xf - XM
    in_mb = Xf > -900
    f2a0 = H.f2a_from_mat(F.read_affine(str(s3 / "transforms" / "f2a0_affine.mat")), Dm)
    A_r = np.asarray(json.load(open(str(fly_dir / "step1" / "fit.json")))["hops"][hop]["A"])
    b_r = np.asarray(json.load(open(str(fly_dir / "step1" / "fit.json")))["hops"][hop]["b_um"])
    q = np.argwhere(np.ones(f1.shape, bool)) * spf
    # step-1 hop (s42_15 Ab_from / Problem.ncc): anat1 index-um u = A q0 + b for anat0 index-um q0 (as func0_check)
    U1 = f2a0(q) @ A_r.T + b_r
    xmid_u = coef[0] + coef[1] * U1[:, 1] + coef[2] * U1[:, 2]
    da1 = (U1[:, 0] - xmid_u).reshape(f1.shape)
    cov = {}
    for nm_, d_, m_ in (("meanbrain_um_all_func0", dmb, in_mb), ("meanbrain_um_brain_mask", dmb, in_mb & mask_f),
                        ("anat1_um_all_func0", da1, np.ones(f1.shape, bool)), ("anat1_um_brain_mask", da1, mask_f)):
        v = d_[m_]
        cov[nm_] = dict(left_reach_um=float(-v.min()), right_reach_um=float(v.max()),
                        centre_offset_um=float((v.min() + v.max()) / 2), frac_voxels_left=float((v < 0).mean()))
        log("  coverage ({}): reaches {:.1f} um to the fly's left, {:.1f} um to the right of the midline (field centre "
            "{:+.1f} um; {:.1%} of voxels on the left)".format(nm_, -v.min(), v.max(), (v.min() + v.max()) / 2,
                                                              (v < 0).mean()))
    # per plane (anat1 um, all func0 voxels)
    per_plane = [dict(plane=int(k), left=float(-da1[:, :, k].min()), right=float(da1[:, :, k].max()))
                 for k in range(f1.shape[2])]

    # ---- 2. mirror test on the labels grid (1 um)
    lab_ref = LF.to_ants(labels.astype("float32"), (1.0, 1.0, 1.0))
    ones = H.to_ants(np.ones(f1.shape, np.float32), spf, normalise=False)
    Fp = ants.apply_transforms(fixed=lab_ref, moving=ones, transformlist=push["transformlist"],
                               whichtoinvert=push["whichtoinvert"], interpolator="nearestNeighbor").numpy() > 0.5
    n = labels.shape[0]
    src = np.rint(2 * XM - np.arange(n)).astype(int)            # mirror index i -> 2 XM - i (1 um grid, origin 0)
    okx = (src >= 0) & (src < n)
    Fm = np.zeros_like(Fp)
    Fm[okx] = Fp[src[okx]]
    Fs = Fp & Fm
    log("  footprint on the 1 um labels grid: F {} um3, mirror F' {} um3, symmetric F & F' {} um3".format(
        int(Fp.sum()), int(Fm.sum()), int(Fs.sum())))
    rows = []
    lf = np.asarray(nib.load(str(s3 / "labels_in_func0.nii.gz")).dataobj)
    bases = sorted({nm[:-2] for nm in name.values() if nm.endswith("_L") and nm[:-2] + "_R" in name.values()})
    inv = {v: k for k, v in name.items()}
    for b in bases:
        kL, kR = inv[b + "_L"], inv[b + "_R"]
        r = dict(region=b)
        for tag, Msk in (("F", Fp), ("Fmirror", Fm), ("Fsym", Fs)):
            sel = labels[Msk]
            r[tag + "_L"], r[tag + "_R"] = int((sel == kL).sum()), int((sel == kR).sum())
        r["whole_L"], r["whole_R"] = int((labels == kL).sum()), int((labels == kR).sum())
        if r["F_L"] + r["F_R"] == 0:
            continue
        r["func0_L"], r["func0_R"] = int((lf == kL).sum()), int((lf == kR).sum())
        rows.append(r)
    with open(str(out / "mirror_test.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in sorted(rows, key=lambda r: -(r["F_L"] + r["F_R"])):
        lr = lambda a_, b_: "{:.2f}".format(a_ / b_) if b_ else "inf"
        log("    {:5s} F L/R {:7d}/{:7d} ({})  F' {:7d}/{:7d} ({})  F&F' {:7d}/{:7d} ({})  whole {}  func0 {}/{}".format(
            r["region"], r["F_L"], r["F_R"], lr(r["F_L"], r["F_R"]), r["Fmirror_L"], r["Fmirror_R"],
            lr(r["Fmirror_L"], r["Fmirror_R"]), r["Fsym_L"], r["Fsym_R"], lr(r["Fsym_L"], r["Fsym_R"]),
            lr(r["whole_L"], r["whole_R"]), r["func0_L"], r["func0_R"]))

    # ---- 3. figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zc = int(np.round(np.argwhere(Fp)[:, 2].mean()))
    tm = LF.load(str(s3 / "linkA_transforms" / "template_2um.nii"))
    tz = LF.normalize(tm[:, :, int(round(zc / 2.0))])
    fig, ax = plt.subplots(1, 1, figsize=(13, 6.6))
    ext = (-1, tm.shape[0] * 2 - 1, tm.shape[1] * 2 - 1, -1)
    ax.imshow(tz.T, cmap="gray", extent=ext, interpolation="nearest")
    yy, xx = np.arange(labels.shape[1]), np.arange(labels.shape[0])
    for Msk, col, lab in ((Fp, "orange", "func0 footprint F"), (Fm, "cyan", "mirrored footprint F'")):
        ax.contour(xx, yy, Msk[:, :, zc].T.astype(float), levels=[0.5], colors=[col], linewidths=2)
        ax.plot([], [], color=col, lw=2, label=lab)
    for b, col in (("AVLP", "magenta"), ("LO", "lime"), ("SPS", "yellow")):
        for sd in ("_L", "_R"):
            m_ = labels[:, :, zc] == inv[b + sd]
            if m_.any():
                ax.contour(xx, yy, m_.T.astype(float), levels=[0.5], colors=[col], linewidths=0.8)
        ax.plot([], [], color=col, lw=0.8, label=b + " (L and R)")
    ax.axvline(XM, color="red", lw=1.5, ls="--", label="midline x = {:.1f} um".format(XM))
    ax.set_xlim(ext[1], ext[0])                       # fly's left on screen right (labels_to_fly convention)
    ax.set_title("{}: meanbrain frontal plane z = {} um; fly's LEFT on screen RIGHT".format(fly, zc), fontsize=11)
    ax.set_xlabel("meanbrain x (um)")
    ax.set_ylabel("meanbrain y (um, inferior down)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.8)
    fig.tight_layout()
    fig.savefig(str(out / "footprint_mirror.png"), dpi=110)
    plt.close(fig)

    BM.dump(dict(fly=fly, midline=dict(meanbrain_mirror_centre_um=xm, meanbrain_mirror_corr=r_m, label_build_um=build_mid,
                                       label_pair_midpoints_um=lab_mid, used_um=XM),
                 anat1_midline_from_linkA=dict(coef_a_b_c=coef.tolist(), n=len(P), resid_sd_um=res_sd,
                                                roll_deg=roll_pull, yaw_deg=yaw_pull),
                 anat1_own_mirror=dict(z_slabs=zsl.tolist(), y_bands=ysl.tolist(), yaw_deg=float(np.degrees(np.arctan(pz[0]))),
                                       roll_deg=float(np.degrees(np.arctan(py[0])))),
                 linkA_affine=dict(euler_xyz_deg=eul.tolist(), scales=s.tolist(), midline_centre_mb=c_mb.tolist(),
                                   midline_centre_a1=c_a1.tolist()),
                 coverage=cov, coverage_per_plane_anat1_um=per_plane, figure_plane_z_um=zc,
                 footprint_um3=dict(F=int(Fp.sum()), Fmirror=int(Fm.sum()), Fsym=int(Fs.sum())), mirror_test=rows),
            out / "fit.json")
    log("  done")


if __name__ == "__main__":
    main()
