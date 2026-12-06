"""
step4_fda.py -- STEP 4 (brainsss route): the subvolume anatomy (anat0) into the FDA template in ONE resampling, reusing
brainsss's own anat_1 -> meanbrain transforms (scripts/align_anat.py, run by preprocess.py anat2atlas) instead of link A.

Frames:
  ours (steps 0-3) .. anat0 / anat1 physical = Dm (q * spacing), Dm = a0a1_fit.direction() ('LSP'), origin 0, spacing from
                      the XML (bruker_meta.geometry). a0a1_rigid.mat maps anat1 phys -> anat0 phys in this frame
                      (a0a1_fit.py:71-77, 215-221; step1_rigid_fit.py docstring).
  brainsss anat_1 ... ants.from_numpy + set_spacing: identity direction, origin 0, spacing --brainsss-anat-spacing
                      (0.653, 0.653, 1: preprocess.py:579; align_anat.py:73-79), then resampled to 2 um (align_anat.py:84-85).
  FDA ............... the template array, identity direction, origin 0, spacing --template-spacing (2, 2, 2)
                      (preprocess.py:580; align_anat.py:61-63, no resampling: iso_2um_fixed False, preprocess.py:616).
  C_b ............... our anat1 phys -> brainsss anat_1 phys for the SAME voxel: diag(brainsss / XML spacing) Dm^T
                      (= step3_meanbrain.py's C = Dm^T, :210-213, plus the 0.653 vs XML spacing ratio). Written as C_b.mat.

Validation gates (nothing about anat0 is computed unless all pass):
  A  brainsss reproduced: clean_anat(our anat_1 ch1 mean) (step3_meanbrain.clean_anat = scripts/clean_anat.py) in the
     brainsss frame, resampled to 2 um with brainsss's own call, pushed with [Warp, Affine] onto the template grid, vs
     brainsss's warped output (warp/anat_1-to-meanbrain.nii): corr >= --gate-corr over voxels where either is > 0.
     Info: the plain (uncleaned) mean through the same route, corr inside brainsss's > 0 voxels.
  B  frame change: the same clean array at full resolution declared in OUR frame (Dm, XML spacing), pushed with
     [Warp, Affine, C_b] (C_b inverted), vs the same array in the brainsss frame pushed with [Warp, Affine] (same
     sample points, so they must agree to interpolation rounding): corr >= GATE_B_CORR and max |diff| / p99 <= GATE_B_REL.
     Control: OUR frame without C_b must fail (corr < CONTROL_MAX_CORR, or < half of the voxels land).
Then:
  anat0 -> FDA ... fixed = template (FDA frame), moving = anat0 ch1 mean (our frame);
                   transformlist [Warp, Affine, C_b, a0a1_rigid], whichtoinvert [F, F, T, F] (ANTs takes an FDA point
                   through the list first-listed first: Warp, Affine -> brainsss anat_1, C_b^-1 -> our anat1, a0a1 ->
                   our anat0; step3_meanbrain.py:217-222). Linear, 0 outside.
  footprint ...... ones(anat0) through the same chain, nearest neighbour.
  consistency .... corr(anat0_in_FDA, brainsss warped anat_1) inside the footprint (Pearson and Spearman: brainsss's
                   image is quantile-transformed, so only the rank correlation is free of that intensity remapping).
Outputs (<out>): C_b.mat, anat0_in_FDA.nii and anat0_footprint_in_FDA.nii (FDA grid, diagonal header with the template
spacing, um), fda_template_2um.nii (the template data with that header, for Fiji), overlay.png, fit.json, step4.log.

Usage (all paths are arguments):
  ~/.venvs/jrc_bridge/bin/python scripts/subvolume/step4_fda.py --fly-dir subvolume_work/fly_009_new \
      --template subvolume_work/fda/20220301_luke_2_jfrc_affine_zflip_2umiso.nii \
      --fwd-dir subvolume_work/fly_009_new/warp/anat_1-to-meanbrain_fwdtransforms_2umiso \
      --brainsss-warped subvolume_work/fly_009_new/warp/anat_1-to-meanbrain.nii
"""
import os

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "8")

import argparse                                          # noqa: E402
import json                                              # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from pathlib import Path                                 # noqa: E402

import numpy as np                                       # noqa: E402
import nibabel as nib                                    # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                     # scripts/ (labels_to_fly, imported by step3_meanbrain)
import a0a1_fit as F                                     # noqa: E402
import bruker_meta as BM                                 # noqa: E402
from step3_meanbrain import clean_anat                   # noqa: E402

GATE_B_CORR, GATE_B_REL = 0.9999, 0.01
CONTROL_MAX_CORR = 0.5
PLANE_FRACTIONS = (0.25, 0.5, 0.75)
CROP_MARGIN_UM = 20.0


class Log:
    def __init__(self, path):
        self.fh = open(str(path), "w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg=""):
        line = "[{} +{:6.0f}s] {}".format(time.strftime("%H:%M:%S"), time.time() - self.t0, msg)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def find_one(folder, pattern, exclude=None):
    hits = [p for p in sorted(Path(folder).glob(pattern)) if not (exclude and exclude in p.name)]
    if len(hits) != 1:
        raise FileNotFoundError("{}: expected one {}, found {}".format(folder, pattern, [p.name for p in hits]))
    return str(hits[0])


def corr_in(a, b, m):
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else float("nan")


def save_um(arr, spacing, path, dtype=np.float32):
    """NIfTI with a diagonal header carrying the real spacing (origin 0, um, qform = sform = 1)."""
    aff = np.diag(list(spacing) + [1.0])
    img = nib.Nifti1Image(np.asarray(arr, dtype), aff)
    img.header.set_xyzt_units(xyz="micron")
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    nib.save(img, str(path))


def _norm(img, lo_pct=0.5, hi_pct=99.5):
    v = img[img > 0]
    if v.size < 10:
        return np.zeros_like(img)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def figure(tmpl, a0f, foot, sp, zs, title, path):
    """Per FDA plane: left = template with the footprint outline (yellow); right = template (magenta) + anat0 (green),
    cropped to the footprint (+ margin). Axes are FDA array axes (index x spacing), shown as stored."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs, ys = np.where(foot.any(axis=(1, 2)))[0], np.where(foot.any(axis=(0, 2)))[0]
    m = [int(round(CROP_MARGIN_UM / s)) for s in sp[:2]]
    cx = slice(max(xs[0] - m[0], 0), min(xs[-1] + 1 + m[0], tmpl.shape[0]))
    cy = slice(max(ys[0] - m[1], 0), min(ys[-1] + 1 + m[1], tmpl.shape[1]))
    fig, axs = plt.subplots(len(zs), 2, figsize=(16, 4.2 * len(zs)),
                            gridspec_kw=dict(width_ratios=[tmpl.shape[0], cx.stop - cx.start]))
    full = (0, tmpl.shape[0] * sp[0], tmpl.shape[1] * sp[1], 0)
    crop = (cx.start * sp[0], cx.stop * sp[0], cy.stop * sp[1], cy.start * sp[1])
    for r, z in enumerate(zs):
        ax = axs[r, 0]
        ax.imshow(_norm(tmpl[:, :, z]).T, cmap="gray", origin="upper", extent=full)
        X, Y = np.meshgrid((np.arange(tmpl.shape[0]) + 0.5) * sp[0], (np.arange(tmpl.shape[1]) + 0.5) * sp[1])
        if foot[:, :, z].any():
            ax.contour(X, Y, foot[:, :, z].T.astype(float), levels=[0.5], colors="yellow", linewidths=1.0)
        ax.set_title("FDA plane {} (z {:.0f} um): template + anat0 footprint (yellow)".format(z, z * sp[2]), fontsize=9)
        ax.set_xlabel("FDA axis 0 (um)", fontsize=8)
        ax.set_ylabel("FDA axis 1 (um)", fontsize=8)
        ax.tick_params(labelsize=7)
        B = _norm(tmpl[cx, cy, z])
        F_ = foot[cx, cy, z]
        P = np.where(F_, _norm(np.where(F_, a0f[cx, cy, z], 0)), 0)
        ax = axs[r, 1]
        ax.imshow(np.transpose(np.stack([B, P, B], -1), (1, 0, 2)), origin="upper", extent=crop)
        ax.set_title("template (magenta) + anat0 in FDA (green), crop", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)


def main():
    import ants
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly-dir", required=True, type=Path)
    ap.add_argument("--template", required=True, type=Path, help="FDA template (brainsss 'meanbrain') NIfTI")
    ap.add_argument("--fwd-dir", required=True, type=Path,
                    help="brainsss anat_1-to-meanbrain_fwdtransforms_2umiso (one *GenericAffine.mat, one *Warp.nii.gz)")
    ap.add_argument("--brainsss-warped", required=True, type=Path, help="brainsss warp/anat_1-to-meanbrain.nii")
    ap.add_argument("--a0a1-mat", default=None, type=Path, help="default: <fly-dir>/step1/a0a1_rigid.mat")
    ap.add_argument("--out", default=None, type=Path, help="default: <fly-dir>/step4_fda")
    ap.add_argument("--layout", choices=sorted(BM.LAYOUTS), default="brainsss")
    ap.add_argument("--master-csv", default=None, type=Path, help="only for --layout david")
    ap.add_argument("--fly", default=None)
    ap.add_argument("--template-spacing", nargs=3, type=float, default=(2.0, 2.0, 2.0))
    ap.add_argument("--brainsss-anat-spacing", nargs=3, type=float, default=(0.653, 0.653, 1.0),
                    help="spacing brainsss gave anat_1 (preprocess.py:579)")
    ap.add_argument("--gate-corr", type=float, default=0.99, help="validation A threshold")
    a = ap.parse_args()
    if a.layout == "david" and a.master_csv is None:
        ap.error("--master-csv is required for --layout david")
    BM.set_layout(a.layout)
    fly = a.fly or a.fly_dir.name
    out = a.out or (a.fly_dir / "step4_fda")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "step4.log")
    Dm = F.direction()
    sp_t = np.asarray(a.template_spacing, float)
    sp_b = np.asarray(a.brainsss_anat_spacing, float)
    warp = find_one(a.fwd_dir, "*Warp.nii.gz", exclude="Inverse")
    aff = find_one(a.fwd_dir, "*GenericAffine.mat")
    a0a1 = str(a.a0a1_mat or (a.fly_dir / "step1" / "a0a1_rigid.mat"))
    res = dict(fly=fly, layout=a.layout, inputs=dict(template=str(a.template), warp=warp, affine=aff,
                                                     brainsss_warped=str(a.brainsss_warped), a0a1=a0a1),
               gates=dict(A_corr=a.gate_corr, B_corr=GATE_B_CORR, B_max_rel=GATE_B_REL, control_max_corr=CONTROL_MAX_CORR))

    # ---- inputs, frames
    tmpl = np.asarray(nib.load(str(a.template)).dataobj, dtype=np.float32).squeeze()       # align_anat.py:61
    tmpl_img = ants.from_numpy(tmpl, spacing=tuple(sp_t))                                   # origin 0, identity
    bw = np.asarray(nib.load(str(a.brainsss_warped)).dataobj, dtype=np.float32).squeeze()
    if bw.shape != tmpl.shape:
        raise ValueError("brainsss warped {} != template {}".format(bw.shape, tmpl.shape))
    geo = {s: BM.geometry(a.fly_dir, fly, s, a.master_csv) for s in ("anat0", "anat1")}
    a0, p0, _ = BM.load_mean(a.fly_dir, "anat0", geo["anat0"])
    a1, p1, _ = BM.load_mean(a.fly_dir, "anat1", geo["anat1"])
    sp0, sp1 = (np.asarray(geo[s]["spacing"], float) for s in ("anat0", "anat1"))
    C = np.eye(4)
    C[:3, :3] = np.diag(sp_b / sp1) @ Dm.T
    c_path = out / "C_b.mat"
    F.write_affine(C, c_path)
    c_rt = float(np.abs(F.read_affine(c_path) - C).max())
    log("{}: template {} at {} um; anat1 {} (XML spacing {}); anat0 {} (XML spacing {}); brainsss anat_1 spacing {}".format(
        fly, tmpl.shape, sp_t.tolist(), a1.shape, np.round(sp1, 6).tolist(), a0.shape, np.round(sp0, 6).tolist(),
        sp_b.tolist()))
    log("  transforms: {} + {}; a0a1 {}".format(Path(warp).name, Path(aff).name, a0a1))
    log("  C_b = diag(brainsss / XML spacing) Dm^T:\n{}\n  (written {}, read-back max |diff| {:.1e})".format(
        np.round(C[:3, :3], 6), c_path.name, c_rt))
    res["frames"] = dict(Dm_LSP=Dm.tolist(), C_b=C.tolist(), C_b_readback_max_abs=c_rt, xml_spacing_anat1=sp1.tolist(),
                         xml_spacing_anat0=sp0.tolist(), brainsss_spacing_anat1=sp_b.tolist(), template_spacing=sp_t.tolist())

    # ---- A: reproduce brainsss's warped output
    clean = clean_anat(a1)
    mv = ants.from_numpy(np.ascontiguousarray(clean))
    mv.set_spacing(tuple(sp_b))                                                           # align_anat.py:78-79
    mv2 = ants.resample_image(mv, (2, 2, 2), use_voxels=False)                            # align_anat.py:85, same call
    A_img = ants.apply_transforms(tmpl_img, mv2, [warp, aff], interpolator="linear").numpy()
    mA = (A_img > 0) | (bw > 0)
    rA = corr_in(A_img, bw, mA)
    raw = ants.from_numpy(np.ascontiguousarray(a1))
    raw.set_spacing(tuple(sp_b))
    raw_t = ants.apply_transforms(tmpl_img, ants.resample_image(raw, (2, 2, 2), use_voxels=False), [warp, aff],
                                  interpolator="linear").numpy()
    r_raw = corr_in(raw_t, bw, bw > 0)
    passA = bool(rA >= a.gate_corr)
    res["A"] = dict(corr_clean_vs_brainsss=rA, n_voxels=int(mA.sum()), passed=passA,
                    info_corr_plain_mean_vs_brainsss_in_brainsss_gt0=r_raw,
                    max_abs_rel_p99=float(np.abs(A_img - bw)[mA].max() / np.percentile(bw[bw > 0], 99)))
    log("  A (brainsss reproduced): clean anat_1 -> [Warp, Affine] vs brainsss's anat_1-to-meanbrain: corr {:.5f} over {} "
        "voxels (gate {}) -> {}; info: plain (uncleaned) mean, corr {:.4f}".format(
            rA, int(mA.sum()), a.gate_corr, "PASS" if passA else "FAIL", r_raw))
    del mv, mv2, raw, raw_t

    # ---- B: frame change
    full_b = ants.from_numpy(np.ascontiguousarray(clean), spacing=tuple(sp_b))                 # brainsss frame
    full_d = ants.from_numpy(np.ascontiguousarray(clean), spacing=tuple(sp1), origin=(0.0, 0.0, 0.0), direction=Dm)
    ref = ants.apply_transforms(tmpl_img, full_b, [warp, aff], interpolator="linear").numpy()
    vB = ants.apply_transforms(tmpl_img, full_d, [warp, aff, str(c_path)], whichtoinvert=[False, False, True],
                               interpolator="linear").numpy()
    vC = ants.apply_transforms(tmpl_img, full_d, [warp, aff], interpolator="linear").numpy()
    p99 = float(np.percentile(ref[ref > 0], 99))
    mB = (ref > 0) | (vB > 0)
    mC = (ref > 0) | (vC > 0)
    B = dict(corr=corr_in(vB, ref, mB), max_abs_rel_p99=float(np.abs(vB - ref)[mB].max() / p99),
             frac_landed=float((vB > 0).sum() / max((ref > 0).sum(), 1)))
    Cc = dict(corr=corr_in(vC, ref, mC) if (vC > 0).any() else float("nan"),
              frac_landed=float((vC > 0).sum() / max((ref > 0).sum(), 1)))
    B["passed"] = bool(B["corr"] >= GATE_B_CORR and B["max_abs_rel_p99"] <= GATE_B_REL)
    Cc["fails_as_it_should"] = bool(not (Cc["corr"] >= CONTROL_MAX_CORR) or Cc["frac_landed"] < 0.5)
    res["A"]["info_corr_full_res_vs_brainsss"] = corr_in(ref, bw, (ref > 0) | (bw > 0))
    res["B"], res["B_control_without_C_b"] = B, Cc
    log("  B (frame change): our frame + C_b vs brainsss frame, same array: corr {:.6f}, max |diff| / p99 {:.2e}, landed "
        "{:.3f} -> {}".format(B["corr"], B["max_abs_rel_p99"], B["frac_landed"], "PASS" if B["passed"] else "FAIL"))
    log("  B control (our frame, no C_b): corr {:.4f}, landed {:.3f} -> {}".format(
        Cc["corr"], Cc["frac_landed"], "fails, as it should" if Cc["fails_as_it_should"] else "DOES NOT FAIL"))
    log("  info: full-resolution brainsss-frame push vs brainsss's output: corr {:.5f}".format(
        res["A"]["info_corr_full_res_vs_brainsss"]))
    del full_b, full_d, ref, vB, vC, clean
    if not (passA and B["passed"] and Cc["fails_as_it_should"]):
        res["status"] = "STOPPED: validation gate failed; anat0 not processed"
        BM.dump(res, out / "fit.json")
        log("  " + res["status"])
        sys.exit(2)

    # ---- anat0 -> FDA, one resampling
    tl, inv = [warp, aff, str(c_path), a0a1], [False, False, True, False]
    a0_img = ants.from_numpy(np.ascontiguousarray(a0), spacing=tuple(sp0), origin=(0.0, 0.0, 0.0), direction=Dm)
    a0f = ants.apply_transforms(tmpl_img, a0_img, tl, whichtoinvert=inv, interpolator="linear").numpy().astype(np.float32)
    ones = ants.from_numpy(np.ones(a0.shape, np.float32), spacing=tuple(sp0), origin=(0.0, 0.0, 0.0), direction=Dm)
    foot = ants.apply_transforms(tmpl_img, ones, tl, whichtoinvert=inv, interpolator="nearestNeighbor").numpy() > 0.5
    save_um(a0f, sp_t, out / "anat0_in_FDA.nii")
    save_um(foot.astype(np.uint8), sp_t, out / "anat0_footprint_in_FDA.nii", dtype=np.uint8)
    save_um(tmpl, sp_t, out / "fda_template_2um.nii")
    log("  anat0 -> FDA: transformlist {} whichtoinvert {}; wrote anat0_in_FDA.nii, anat0_footprint_in_FDA.nii, "
        "fda_template_2um.nii ({} um header)".format([Path(t).name for t in tl], inv, sp_t.tolist()))

    # ---- footprint, consistency
    idx = np.argwhere(foot)
    lo, hi = idx.min(0), idx.max(0)
    n = int(foot.sum())
    vol_fda = n * float(np.prod(sp_t))
    vol_native = float(np.prod(np.asarray(a0.shape) * sp0))
    fp = dict(n_voxels=n, volume_um3=vol_fda, native_anat0_volume_um3=vol_native, volume_ratio_fda_over_native=vol_fda / vol_native,
              bbox_index_lo=lo.tolist(), bbox_index_hi=hi.tolist(),
              bbox_extent_um=((hi - lo + 1) * sp_t).tolist(), z_planes=[int(lo[2]), int(hi[2])],
              z_um=[float(lo[2] * sp_t[2]), float(hi[2] * sp_t[2])],
              frac_in_template_brain=float((tmpl[foot] > 0).mean()))
    from scipy.ndimage import binary_erosion
    from scipy.stats import spearmanr
    core = binary_erosion(foot, iterations=1)
    cons = {}
    for nm, m in (("footprint", foot), ("footprint_eroded_1vox", core)):
        mm = m & (bw > 0)
        cons[nm] = dict(n=int(mm.sum()), pearson=corr_in(a0f, bw, mm),
                        spearman=float(spearmanr(a0f[mm], bw[mm]).correlation))
    res.update(footprint=fp, consistency_vs_brainsss_anat1=cons, transformlist=[Path(t).name for t in tl],
               whichtoinvert=inv, status="ok")
    log("  footprint: {} voxels = {:.3g} um3 ({:.3f} x anat0's native {:.3g} um3); bbox {} um; FDA planes {}-{} "
        "(z {:.0f}-{:.0f} um); {:.3f} of it inside the template (> 0)".format(
            n, vol_fda, fp["volume_ratio_fda_over_native"], vol_native, np.round(fp["bbox_extent_um"], 1).tolist(),
            lo[2], hi[2], fp["z_um"][0], fp["z_um"][1], fp["frac_in_template_brain"]))
    for nm, c in cons.items():
        log("  consistency in {} (both > 0, {} voxels): anat0_in_FDA vs brainsss anat_1-to-meanbrain: Pearson {:.4f}, "
            "Spearman {:.4f}".format(nm, c["n"], c["pearson"], c["spearman"]))

    zs = [int(round(lo[2] + f * (hi[2] - lo[2]))) for f in PLANE_FRACTIONS]
    figure(tmpl, a0f, foot, sp_t, zs, "{} step 4: anat0 in the FDA template (brainsss anat_1 -> FDA + step 1 rigid; one "
           "resampling); planes {}".format(fly, zs), out / "overlay.png")
    res["overlay_planes"] = zs
    BM.dump(res, out / "fit.json")
    log("  wrote overlay.png (FDA planes {}), fit.json; done".format(zs))


if __name__ == "__main__":
    main()
