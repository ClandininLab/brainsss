"""
step3_meanbrain.py -- STEP 3: last hop (link A, anat1 -> meanbrain) and the full chain func0 -> meanbrain for one fly.

  1. Inputs: David's YS300YS500_subvolume41 meanbrain (template_syn2_channel_1_centred.nii, the centred syn2 build of
     subvolume_4.1, s41_01_centre_template.py) and the combined labels v1 (meanbrain_combined_labels.nii.gz + LUT/ctbl),
     the same files labels_to_fly.py / labels_to_fly.sbatch use (local copies under jrc_bridge_work/).
  2. Orientation check before registering: the meanbrain header's axis codes vs David's LSP array convention, and a data
     test (quick seeded ANTs Affine at 4 um of anat1 as-is / z-flipped / x-flipped onto the meanbrain). One figure.
  3. Link A exactly as labels_to_fly.py (its own functions are called: run_linka = check_david_a2a.py's Affine then SyN at
     2 um iso, header-stripped frames, fixed = meanbrain, moving = clean anat via clean_anat.py's rule). anat1 spacing
     from master_2P.csv, origin 0, no flip (if the orientation check agrees).
  4. Chain in one resampling: func0 -(f2a0_affine.mat, step 2)-> anat0 -(a0a1_rigid.mat, step 1; a0a1_shear.mat with
     --a0a1 shear)-> anat1 (David frame:
     LSP direction, origin 0) -(C: frame change to link A's identity-direction frame)-> anat1 -(link A)-> meanbrain.
     Labels pulled into the func0 grid (nearest neighbour; times the anat1 brain mask, labels_to_fly's rule); func0 mean
     pushed into the meanbrain grid (linear).
  5. QC: link A overlay (labels_to_fly / check_david_a2a style), labels on the func0 mean, label table, chain tests.

Usage: ~/.venvs/jrc_bridge/bin/python scripts/subvolume/step3_meanbrain.py --fly-dir subvolume_work/fly_047 \
           --master-csv subvolume_work/master_2P.csv --template jrc_bridge_work/inputs/template_syn2_channel_1_centred.nii \
           --labels-dir jrc_bridge_work/meanbrain_combined_labels
"""
import os

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "8")     # labels_to_fly.sbatch: cpus-per-task 8

import argparse                                          # noqa: E402
import csv                                               # noqa: E402
import json                                              # noqa: E402
import shutil                                            # noqa: E402
import sys                                               # noqa: E402
from pathlib import Path                                 # noqa: E402

import numpy as np                                       # noqa: E402
import nibabel as nib                                    # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                     # scripts/ (labels_to_fly.py)
import a0a1_fit as F                                     # noqa: E402
import bruker_meta as BM                                 # noqa: E402
import f2a0_fit as H                                     # noqa: E402
import step2_f2a0 as S2                                  # noqa: E402
import labels_to_fly as LF                               # noqa: E402

ORIENT_ISO = (4.0, 4.0, 4.0)
ORIENT_MARGIN = 0.05            # as-is must beat the z flip by this much in correlation


def clean_anat(brain):
    """scripts/clean_anat.py (the link A moving image, anatomy_channel_1_moc_mean_clean.nii): Gaussian sigma 10,
    triangle / 2, largest connected piece, the rest NaN, quantile transform (500 quantiles, random_state 0), NaN -> 0."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_triangle
    from sklearn.preprocessing import quantile_transform
    b = ndi.gaussian_filter(brain.astype("float32"), sigma=10)
    b[b < threshold_triangle(b) / 2] = 0
    lab, _ = ndi.label(b)
    keep = np.bincount(lab.ravel())[1:].argmax() + 1
    c = brain.astype("float32").copy()
    c[lab != keep] = np.nan
    out = quantile_transform(c.reshape(-1, 1), n_quantiles=500, random_state=0, copy=True).reshape(brain.shape)
    return np.nan_to_num(out).astype("float32")


def axcodes_toward(Dm_lps):
    """axis codes ('toward' naming, as nibabel) of an LPS direction matrix."""
    M = np.eye(4)
    M[:3, :3] = np.diag([-1.0, -1.0, 1.0]) @ Dm_lps              # LPS -> RAS
    return tuple(nib.aff2axcodes(M))


def orientation_check(tmpl, sp_t, anat_clean, sp1, out_png, log):
    """Quick seeded Affine at 4 um iso (labels_to_fly frames: identity direction, origin 0) for anat1 as-is, z-flipped,
    x-flipped; correlation with the meanbrain where both are > 0."""
    import ants
    fixed = ants.resample_image(LF.to_ants(tmpl, sp_t), ORIENT_ISO, use_voxels=False)
    fx = fixed.numpy()
    res = {}
    views = {}
    for name, arr in (("as_is", anat_clean), ("flip_z", anat_clean[:, :, ::-1]), ("flip_x", anat_clean[::-1])):
        mv = ants.resample_image(LF.to_ants(np.ascontiguousarray(arr), sp1), ORIENT_ISO, use_voxels=False)
        old = ants.config._random_seed
        ants.config._random_seed = 1
        try:
            r = ants.registration(fixed, mv, type_of_transform="Affine")
        finally:
            ants.config._random_seed = old
        w = r["warpedmovout"].numpy()
        m = (fx > 0) & (w > 0)
        res[name] = dict(corr=float(np.corrcoef(fx[m], w[m])[0, 1]), n=int(m.sum()))
        views[name] = w
        for p in set(r["fwdtransforms"] + r["invtransforms"]):
            try:
                os.remove(p)
            except OSError:
                pass
        log("  orientation test {}: corr with meanbrain after a 4 um Affine {:.4f}".format(name, res[name]["corr"]))
    _orientation_figure(fx, views, res, out_png)
    return res


def _orientation_figure(fx, views, res, path):
    import matplotlib.pyplot as plt
    rows = [("meanbrain", fx)] + [("anat1 {} (corr {:.3f})".format(k.replace("_", " "), res[k]["corr"]), v)
                                  for k, v in views.items()]
    c = [s // 2 for s in fx.shape]
    fig, axs = plt.subplots(len(rows), 3, figsize=(15, 3.2 * len(rows)),
                            gridspec_kw=dict(width_ratios=[fx.shape[0], fx.shape[0], fx.shape[1]]))
    for r, (lab, v) in enumerate(rows):
        n = LF.normalize(v)
        panels = [(n[:, :, c[2]].T, "frontal plane z = {} um (x right, y down = inferior)".format(c[2] * 4)),
                  (n[:, c[1], :].T, "horizontal plane y = {} um (x right, z down = anterior)".format(c[1] * 4)),
                  (n[c[0], :, :].T, "sagittal plane x = {} um (y right = inferior, z down = anterior)".format(c[0] * 4))]
        for ax, (img, ttl) in zip(axs[r], panels):
            ax.imshow(img, cmap="gray", interpolation="nearest")
            ax.set_title("{}: {}".format(lab, ttl), fontsize=8)
            ax.axis("off")
    fig.suptitle("Orientation check (4 um, after a quick Affine onto the meanbrain; array axes as stored, both "
                 "declared LSP = axis 0 L->R, 1 S->I, 2 P->A)", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(path), dpi=90)
    plt.close(fig)


def main():
    import ants
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly-dir", required=True, type=Path)
    ap.add_argument("--master-csv", required=True, type=Path)
    ap.add_argument("--template", required=True, type=Path)
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--fly", default=None)
    ap.add_argument("--out", default=None, type=Path, help="default: <fly-dir>/step3")
    ap.add_argument("--reuse-linka", action="store_true", help="use the link A transforms already in <out>/linkA_transforms")
    ap.add_argument("--a0a1", choices=("rigid", "shear"), default="rigid",
                    help="step-1 a0a1 hop in the chain: step1/a0a1_<rigid|shear>.mat; default rigid")
    a = ap.parse_args()
    fly = a.fly or a.fly_dir.name
    out = a.out or (a.fly_dir / "step3")
    out.mkdir(parents=True, exist_ok=True)
    tdir = out / "transforms"
    tdir.mkdir(exist_ok=True)
    log = S2.Log(out / "step3.log")
    Dm = F.direction()
    geo = {s: BM.master_geometry(a.master_csv, fly, s) for s in BM.SCANS}
    a1, a1_path, _ = BM.load_mean(a.fly_dir, "anat1", geo["anat1"])
    f1, f1_path, f1_img = BM.load_mean(a.fly_dir, "func0", geo["func0"])
    sp1, spf = (np.asarray(geo[s]["spacing"], float) for s in ("anat1", "func0"))
    tn = nib.load(str(a.template))
    tmpl = LF.load(str(a.template))
    sp_t = tuple(float(z) for z in tn.header.get_zooms()[:3])
    lab_path = a.labels_dir / LF.LABELS
    labels = LF.load(str(lab_path))
    files = dict(template=str(a.template), labels=str(lab_path), lut=str(a.labels_dir / LF.LUT),
                 ctbl=str(a.labels_dir / LF.CTBL), anat1_mean=str(a1_path), func0_mean=str(f1_path),
                 f2a0=str(a.fly_dir / "step2" / "f2a0_affine.mat"),
                 a0a1=str(a.fly_dir / "step1" / "a0a1_{}.mat".format(a.a0a1)))
    md5s = {k: LF.md5(v) for k, v in files.items()}
    log("{}: meanbrain {} {} um; labels {} at 1 um; anat1 {} at {} um (master_2P); func0 {} at {} um".format(
        fly, tmpl.shape, np.round(sp_t, 5).tolist(), labels.shape, a1.shape, np.round(sp1, 5).tolist(), f1.shape,
        np.round(spf, 4).tolist()))

    # ---- 2. orientation
    codes_t = tuple(nib.aff2axcodes(tn.affine))
    codes_l = tuple(nib.aff2axcodes(nib.load(str(lab_path)).affine))
    codes_d = axcodes_toward(Dm)
    log("  axis codes ('toward' naming): meanbrain header {}, labels header {}, David's LSP {} -> {}".format(
        codes_t, codes_l, codes_d, "same" if codes_t == codes_l == codes_d else "DIFFERENT"))
    anat_clean = clean_anat(a1)
    nib.Nifti1Image(anat_clean, np.eye(4)).to_filename(str(out / "anat1_clean.nii.gz"))
    orient = orientation_check(tmpl, sp_t, anat_clean, sp1, out / "qc_orientation.png", log)
    ok_z = orient["as_is"]["corr"] - orient["flip_z"]["corr"] >= ORIENT_MARGIN
    x_better = orient["flip_x"]["corr"] > orient["as_is"]["corr"] + 0.02
    orientation = dict(axcodes_meanbrain=codes_t, axcodes_labels=codes_l, axcodes_david_lsp=codes_d, tests=orient,
                       z_ok=bool(ok_z), x_flip_clearly_better=bool(x_better), flip_z=False)
    if codes_t != codes_d or not ok_z or x_better:
        BM.dump(dict(fly=fly, orientation=orientation, files=files), out / "fit.json")
        log("  orientation NOT confirmed; stopping before link A")
        sys.exit(1)
    log("  orientation confirmed: no flip (z: as-is beats z-flip by {:.3f}; x flip {:+.3f} vs as-is)".format(
        orient["as_is"]["corr"] - orient["flip_z"]["corr"], orient["flip_x"]["corr"] - orient["as_is"]["corr"]))

    # ---- 3. link A, exactly as labels_to_fly.run_linka (check_david_a2a.py)
    la_dir = out / "linkA_transforms"
    found = {k: la_dir / ("linkA_" + n) for k, n in (("affine", "0GenericAffine.mat"), ("warp", "1Warp.nii.gz"),
                                                      ("inverse_warp", "1InverseWarp.nii.gz"))}
    if a.reuse_linka and all(p.exists() for p in found.values()):
        la = {k: str(v) for k, v in found.items()}
        log("  link A reused from {} (not re-run; SyN is not bit-reproducible)".format(la_dir))
    else:
        log("  link A (labels_to_fly.run_linka: 2 um iso, Affine then SyN), ITK threads {}".format(
            os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"]))
        la = LF.run_linka(str(a.template), anat_clean, tuple(sp1), False, str(la_dir))
        log("  link A done: {}".format({k: Path(v).name for k, v in la.items()}))
    mask_a = LF.brain_mask(a1.copy())
    anat_ref = LF.to_ants(anat_clean, sp1)
    tmpl_img = LF.to_ants(tmpl, sp_t)
    tmpl_on_anat = ants.apply_transforms(fixed=anat_ref, moving=tmpl_img, transformlist=[la["affine"], la["inverse_warp"]],
                                         whichtoinvert=[True, False]).numpy()
    sanity_linka = LF.corr_in(tmpl_on_anat, anat_clean, mask_a)
    t2 = LF.load(str(la_dir / "template_2um.nii"))
    w2 = LF.load(str(la_dir / "fly_to_template_syn.nii"))
    m2 = (t2 > 0) & (w2 > 0)
    corr_syn_2um = LF.corr_in(t2, w2, m2)
    log("  link A sanity (labels_to_fly): meanbrain on the anat1 grid vs clean anat1, in the brain mask: corr {:.4f}; "
        "anat1 on the meanbrain (2 um) vs meanbrain: corr {:.4f}".format(sanity_linka, corr_syn_2um))

    # ---- 4. chain
    C = np.eye(4)
    C[:3, :3] = Dm.T                                             # anat1 David phys (Dm q) -> link A frame (q)
    c_path = tdir / "anat1_lsp_to_linkA_frame.mat"
    F.write_affine(C, c_path)
    for k in ("f2a0", "a0a1"):
        shutil.copyfile(files[k], str(tdir / Path(files[k]).name))
    f2a0, a0a1 = str(tdir / "f2a0_affine.mat"), str(tdir / "a0a1_{}.mat".format(a.a0a1))
    # ANTs maps a fixed-space point through the list FIRST-listed first (tested on a synthetic scale + shift; matches
    # labels_to_fly's link A lists and the step-2 chain [a0a1_rigid.mat, f2a0_affine.mat] for anat1 -> func0)
    pull = dict(transformlist=[f2a0, a0a1, str(c_path), la["affine"], la["inverse_warp"]],
                whichtoinvert=[True, True, False, True, False])       # func0 point -> meanbrain point
    push = dict(transformlist=[la["warp"], la["affine"], str(c_path), a0a1, f2a0],
                whichtoinvert=[False, False, True, False, False])     # meanbrain point -> func0 point
    func_ref = H.to_ants(f1, spf, normalise=False)                  # David frame: LSP direction, origin 0
    lab_img = LF.to_ants(labels, (1.0, 1.0, 1.0))
    lab_f = np.rint(ants.apply_transforms(fixed=func_ref, moving=lab_img, interpolator="nearestNeighbor",
                                          **pull).numpy()).astype("int32")
    mask_img = H.to_ants(mask_a.astype("float32"), sp1, normalise=False)
    mask_f = ants.apply_transforms(fixed=func_ref, moving=mask_img, transformlist=[f2a0, a0a1], whichtoinvert=[True, True],
                                   interpolator="nearestNeighbor").numpy() > 0.5
    before = lab_f.copy()
    lab_f[~mask_f] = 0
    LF.save_label(lab_f, str(out / "labels_in_func0.nii.gz"))
    LF.save_label(mask_f, str(out / "brain_mask_func0.nii.gz"))
    f_in_t = ants.apply_transforms(fixed=tmpl_img, moving=func_ref, interpolator="linear", **push).numpy()
    nib.Nifti1Image(f_in_t.astype("float32"), tn.affine, tn.header).to_filename(str(out / "func0_in_meanbrain.nii.gz"))
    log("  chain applied: labels -> func0 grid {} (NN; {} voxels labelled, {} before the brain mask); func0 mean -> "
        "meanbrain grid {} (linear)".format(lab_f.shape, int((lab_f > 0).sum()), int((before > 0).sum()), f_in_t.shape))

    # chain tests
    # frame test: link A's own moving image (clean anat1 resampled to 2 um in the link A frame) re-declared in the David
    # frame (same array, direction Dm, origin 0), pushed through [link A, C^-1], vs link A's own warped output; control:
    # the same without C (a frame error) must fail
    t2img = ants.image_read(str(la_dir / "template_2um.nii"))
    mv2 = ants.resample_image(LF.to_ants(anat_clean, sp1), LF.ISO, use_voxels=False)
    mv2_d = ants.from_numpy(mv2.numpy(), spacing=tuple(mv2.spacing), origin=(0.0, 0.0, 0.0), direction=Dm)
    test_frame = {}
    for nm, tl, inv in (("with_C", [la["warp"], la["affine"], str(c_path)], [False, False, True]),
                        ("control_without_C", [la["warp"], la["affine"]], [False, False])):
        v = ants.apply_transforms(fixed=t2img, moving=mv2_d, transformlist=tl, whichtoinvert=inv).numpy()
        m = (w2 > 0) | (v > 0)
        test_frame[nm] = dict(corr=LF.corr_in(v, w2, m) if (v > 0).any() else None,
                              frac_landed_inside=float((v > 0).sum() / max((w2 > 0).sum(), 1)),
                              max_abs=float(np.abs(v - w2)[m].max()),
                              max_abs_rel_p99=float(np.abs(v - w2)[m].max() / np.percentile(w2[w2 > 0], 99)))
    tmpl_on_f = ants.apply_transforms(fixed=func_ref, moving=tmpl_img, **pull).numpy()
    a1_on_f = ants.apply_transforms(fixed=func_ref, moving=H.to_ants(a1, sp1, normalise=False), transformlist=[f2a0, a0a1],
                                    whichtoinvert=[True, True]).numpy()
    tests = dict(frame_change=test_frame,
                 meanbrain_on_func0_vs_func0_mean=LF.corr_in(tmpl_on_f, f1, mask_f),
                 anat1_on_func0_vs_func0_mean=LF.corr_in(a1_on_f, f1, mask_f),
                 meanbrain_on_func0_vs_anat1_on_func0=LF.corr_in(tmpl_on_f, a1_on_f, mask_f))
    for nm, t_ in test_frame.items():
        log("  frame test {}: anat1 (2 um, David frame) through link A vs link A's own warped output: corr {}, "
            "landed {:.3f} of link A's footprint, max |diff| / p99 {:.2e}".format(
                nm, "none (nothing landed)" if t_["corr"] is None else "{:.6f}".format(t_["corr"]),
                t_["frac_landed_inside"], t_["max_abs_rel_p99"]))
    ctrl = test_frame["control_without_C"]["corr"]
    if not (test_frame["with_C"]["corr"] > 0.9999 and (ctrl is None or not ctrl > 0.9)):
        raise AssertionError("frame test failed: {}".format(test_frame))
    log("  on the func0 grid (brain mask): meanbrain vs func0 mean {:.3f}; anat1 vs func0 mean {:.3f}; meanbrain vs "
        "anat1 {:.3f}".format(tests["meanbrain_on_func0_vs_func0_mean"], tests["anat1_on_func0_vs_func0_mean"],
                              tests["meanbrain_on_func0_vs_anat1_on_func0"]))

    # ---- 5. QC
    lut = LF.read_lut(str(a.labels_dir))
    LF.qc_figure(f1, lab_f, tuple(spf), lut, LF.read_ctbl(str(a.labels_dir)), fly, str(out / "qc_labels_on_func0_mean.png"))
    shutil.copyfile(str(la_dir / "overlay_syn.png"), str(out / "qc_linkA_overlay.png"))
    n_all, n_mask = int(f1.size), int(mask_f.sum())
    vf = float(np.prod(spf))
    ids, cnt = np.unique(lab_f[lab_f > 0], return_counts=True)
    cb = dict(zip(*np.unique(before[before > 0], return_counts=True)))
    rows = []
    for k, n in sorted(zip(ids.tolist(), cnt.tolist()), key=lambda t: -t[1]):
        r = lut.get(k, {})
        rows.append(dict(id=k, name=r.get("name", "?"), side=r.get("side", ""), certainty=r.get("certainty", ""),
                         func0_voxels=n, um3=round(n * vf, 1), pct_of_func0=round(100 * n / n_all, 2),
                         pct_of_func0_brain=round(100 * n / n_mask, 2), voxels_before_mask=int(cb.get(k, 0))))
    with open(str(out / "labels_in_func0_counts.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cover = dict(func0_voxels=n_all, brain_mask_voxels=n_mask, labelled=int((lab_f > 0).sum()),
                 pct_labelled_of_func0=round(100 * (lab_f > 0).mean(), 2),
                 pct_labelled_of_brain=round(100 * (lab_f > 0).sum() / max(n_mask, 1), 2),
                 n_labels_present=len(rows), n_labels_lut=len(lut),
                 labelled_outside_mask_removed=int((before > 0).sum() - (lab_f > 0).sum()))
    log("  {} labels present; labelled {} % of func0, {} % of the func0 brain mask".format(
        cover["n_labels_present"], cover["pct_labelled_of_func0"], cover["pct_labelled_of_brain"]))
    for r in rows:
        log("    {:>3} {:12s} {:8s} {:6d} vox  {:6.2f} % of func0".format(r["id"], r["name"], r["side"], r["func0_voxels"],
                                                                      r["pct_of_func0"]))
    BM.dump(dict(fly=fly, files=files, md5=md5s, orientation=orientation,
                 linkA=dict(transforms={k: str(v) for k, v in la.items()}, reused_from_earlier_run=bool(a.reuse_linka),
                            settings="labels_to_fly.run_linka "
                            "(check_david_a2a.py): template header spacing, anat1 spacing from master_2P.csv, 2 um iso, "
                            "ANTs Affine then SyN (initial = the Affine), identity direction, origin 0, no flip; unseeded, "
                            "ITK threads {}".format(os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"]),
                            sanity_meanbrain_on_anat1_vs_clean_anat1_in_mask=sanity_linka,
                            anat1_on_meanbrain_2um_vs_meanbrain=corr_syn_2um),
                 chain=dict(frames="func0, anat0, anat1: David frame (LSP direction, origin 0, um); link A and labels: "
                                   "identity direction, origin 0 (labels_to_fly); C = anat1 David -> link A frame (Dm^T)",
                            pull_func0_to_meanbrain=pull, push_meanbrain_to_func0=push),
                 tests=tests, coverage=cover, labels_in_func0=rows),
            out / "fit.json")
    log("  done")


if __name__ == "__main__":
    main()
