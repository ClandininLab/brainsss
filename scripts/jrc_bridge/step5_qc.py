"""Step 5: QC for step-4 runs: per-stage overlays, JRC labels pulled back onto the meanbrain, label
outlines on meanbrain anatomy, Jacobian / stretch summary, optional landmark error.

    python step5_qc.py --config config_local.json --run withOL_fx1 [--run noOL_fx1 ...]

Labels are pulled back with InverseComposite_<run>.h5 (genericLabel). Jacobian: the SyN displacement
field is extracted from Composite_<run>.h5 with SimpleITK; its determinant det(I + grad u) is reported
within the step-3 metric mask and within the whole crop, together with the stretch along each JRC axis
(1 + du_i/dx_i) and the affine part's per-axis scale. Landmarks: if cfg landmarks (or outdir/landmarks.csv)
exists with columns tmpl_x,tmpl_y,tmpl_z,jrc_x,jrc_y,jrc_z (stripped physical um), errors are reported
for init / affine / SyN.
"""
import argparse
import csv
import json
import os
import sys

import ants
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from skimage import segmentation  # noqa: E402

GROUPS = {   # name -> ids (JRC label names); colours fixed per group
    "AL": ([24, 70], "#ff7f0e"), "MB lobes": ([17, 18, 19, 64, 65, 66], "#e377c2"), "EB": ([23], "#ffff33"),
    "FB": ([26], "#17becf"), "MED": ([25, 71], "#2ca02c"), "LO": ([3, 53], "#d62728"), "LP": ([22, 69], "#9467bd"),
}
SIDE_TAGS = {"AL_R": 24, "AL_L": 70, "MED_R": 25, "MED_L": 71, "LO_R": 3, "LO_L": 53, "LP_R": 22, "LP_L": 69}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", action="append", required=True, help="e.g. withOL_fx1 (repeatable)")
    return ap.parse_args()


# --------------------------------------------------------------------------- jacobian

def split_composite(path):
    tx = sitk.ReadTransform(path)
    comp = sitk.CompositeTransform(tx) if tx.GetName() == "CompositeTransform" else None
    parts = [comp.GetNthTransform(i) for i in range(comp.GetNumberOfTransforms())] if comp else [tx]
    field, linear = None, []
    for p in parts:
        nm = p.GetName()
        if "DisplacementField" in nm:
            field = sitk.DisplacementFieldTransform(p).GetDisplacementField()
        else:
            linear.append(p)
    return field, linear, [p.GetName() for p in parts]


def jacobian_stats(field, mask_img):
    """field: sitk vector image on the fixed crop grid. mask_img: ants mask on the same grid."""
    det = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field)).transpose(2, 1, 0)
    u = sitk.GetArrayFromImage(field).transpose(2, 1, 0, 3)          # x,y,z,component
    sp = field.GetSpacing()
    stretch = [1.0 + np.gradient(u[..., i], sp[i], axis=i) for i in range(3)]
    m = mask_img.numpy() > 0
    if m.shape != det.shape:
        raise RuntimeError(f"field grid {det.shape} != mask grid {m.shape}")

    def summ(a, sel):
        v = a[sel]
        return {"min": round(float(v.min()), 4), "p1": round(float(np.percentile(v, 1)), 4),
                "median": round(float(np.median(v)), 4), "p99": round(float(np.percentile(v, 99)), 4),
                "max": round(float(v.max()), 4), "pct_le0": round(100 * float((v <= 0).mean()), 4),
                "pct_gt2": round(100 * float((v > 2).mean()), 3), "pct_lt0.5": round(100 * float((v < 0.5).mean()), 3)}
    res = {"det_in_mask": summ(det, m), "det_whole_crop": summ(det, np.ones_like(m, bool))}
    for i, s in enumerate(stretch):
        res[f"stretch_axis{i}_in_mask"] = summ(s, m)
    return res, det


def linear_scale(H):
    """Per-JRC-axis length scale of the linear part (|column|) and singular values; H: JRC->meanbrain."""
    A = H[:3, :3]
    return {"col_norms_jrc_axes": [round(float(x), 4) for x in np.linalg.norm(A, axis=0)],
            "singular_values": [round(float(x), 4) for x in np.linalg.svd(A, compute_uv=False)],
            "det": round(float(np.linalg.det(A)), 4)}


# --------------------------------------------------------------------------- QC figures

def stage_figs(out, run, fix, stages, lab, tags, expected):
    fa = C._norm(fix.numpy())
    cen = {k: np.argwhere(lab == v).mean(0) for k, v in SIDE_TAGS.items() if np.any(lab == v)}
    z_al = int(round((cen["AL_L"][2] + cen["AL_R"][2]) / 2))
    zs = sorted(set([z_al, z_al + 8] + [int(round(f * (fix.shape[2] - 1))) for f in (0.38, 0.5, 0.62, 0.76)]))
    fig, axs = plt.subplots(len(stages) + 1, len(zs), figsize=(3.1 * len(zs), 2.0 * (len(stages) + 1) + 0.6))
    for c, z in enumerate(zs):
        for r, (nm, w) in enumerate(stages):
            ax = axs[r, c]
            ax.imshow(np.stack([C.take(C._norm(w), "cor", z), C.take(fa, "cor", z), C.take(C._norm(w), "cor", z)], -1))
            C.annotate_lr(ax, tags, f"{nm} axis2={z}")
            ax.axis("off")
        ax = axs[-1, c]
        sl = C.take(lab, "cor", z)
        ax.imshow(C.take(fa, "cor", z), cmap="gray", vmin=0, vmax=1)
        draw_outlines(ax, sl)
        C.annotate_lr(ax, tags, f"JRC + labels axis2={z}" + (" (AL)" if z == z_al else ""))
        ax.axis("off")
    fig.suptitle(f"{run}{expected}: JRC green, meanbrain magenta, per stage (init / affine / SyN). L/R from JRC label names.",
                 color="white")
    p1 = C.save_fig(fig, os.path.join(out, f"qc_{run}_stages_cor.png"))
    # horizontal + sagittal per stage
    y_al = int(round((cen["AL_L"][1] + cen["AL_R"][1]) / 2))
    views = [("hor", y_al, "horizontal (AL level), A at top"), ("hor", fix.shape[1] // 2 - 15, "horizontal (dorsal), A at top"),
             ("sag", int(round(cen["AL_R"][0])), "sagittal through AL_R, dorsal up, A left"),
             ("sag", fix.shape[0] // 2, "sagittal midline, dorsal up, A left")]
    fig, axs = plt.subplots(len(stages), len(views), figsize=(4.6 * len(views), 2.5 * len(stages) + 0.6))
    for c, (v, i, t) in enumerate(views):
        for r, (nm, w) in enumerate(stages):
            ax = axs[r, c]
            ax.imshow(np.stack([C.take(C._norm(w), v, i), C.take(fa, v, i), C.take(C._norm(w), v, i)], -1))
            C.annotate_lr(ax, tags if v == "hor" else ("A", "P"), f"{nm}: {t}")
            ax.axis("off")
    fig.suptitle(f"{run}{expected}: horizontal / sagittal per stage (JRC green, meanbrain magenta)", color="white")
    p2 = C.save_fig(fig, os.path.join(out, f"qc_{run}_stages_hor_sag.png"))
    return {os.path.basename(p1): f"Run {run}: init / affine / SyN overlays on JRC at axis2 planes {zs} (AL plane {z_al}); "
                                  "bottom row JRC with the QC label outlines.",
            os.path.basename(p2): f"Run {run}: horizontal (AL level, dorsal) and sagittal (AL_R, midline) per stage."}


def draw_outlines(ax, sl, names=True):
    for g, (ids, col) in GROUPS.items():
        m = np.isin(sl, ids)
        if m.any():
            b = segmentation.find_boundaries(m, mode="inner")
            ax.imshow(np.ma.masked_where(~b, np.ones_like(sl, float)),
                      cmap=plt.matplotlib.colors.ListedColormap([col]), vmin=0, vmax=1, interpolation="nearest")
    if names:
        for nm, v in SIDE_TAGS.items():
            yy, xx = np.nonzero(sl == v)
            if xx.size > 15:
                ax.text(xx.mean(), yy.mean(), nm, color="white", fontsize=6, ha="center",
                        bbox=dict(facecolor="black", alpha=0.45, pad=0.4, lw=0))
        for g in ("EB", "FB"):
            yy, xx = np.nonzero(np.isin(sl, GROUPS[g][0]))
            if xx.size > 8:
                ax.text(xx.mean(), yy.mean(), g, color="white", fontsize=6, ha="center",
                        bbox=dict(facecolor="black", alpha=0.45, pad=0.4, lw=0))


def outline_figs(out, run, mb_disp, lab_mb, mov_tags, expected):
    """Pulled-back label outlines on the meanbrain at the planes where each structure group is centred."""
    planes = []
    for g, (ids, _) in GROUPS.items():
        m = np.isin(lab_mb, ids)
        if m.any():
            planes.append((g, int(round(np.argwhere(m)[:, 2].mean()))))
    planes = sorted(planes, key=lambda t: t[1])
    da = C._norm(mb_disp, (1, 99.7))
    fig, axs = plt.subplots(2, len(planes), figsize=(3.6 * len(planes), 4.8))
    for c, (g, z) in enumerate(planes):
        sl = C.take(lab_mb, "cor", z)
        for r in range(2):
            ax = axs[r, c]
            ax.imshow(C.take(da, "cor", z), cmap="gray", vmin=0, vmax=1)
            if r == 1:
                draw_outlines(ax, sl)
            C.annotate_lr(ax, mov_tags, f"meanbrain axis2={z} ({g} centre)" + (" + outlines" if r else ""))
            ax.axis("off")
    handles = [plt.matplotlib.patches.Patch(color=col, label=g) for g, (_, col) in GROUPS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(GROUPS), facecolor="black", labelcolor="white", fontsize=8)
    fig.suptitle(f"{run}{expected}: JRC labels pulled back onto the depth-normalised meanbrain (top: bare, bottom: outlines). "
                 "L/R tags: meanbrain header (confirmed by the template author: axis0 -> fly right).", color="white")
    p = C.save_fig(fig, os.path.join(out, f"qc_{run}_labels_on_meanbrain_cor.png"))
    # horizontal views at 3 depths of axis1
    ys = [int(round(f * (lab_mb.shape[1] - 1))) for f in (0.3, 0.45, 0.6)]
    fig, axs = plt.subplots(2, len(ys), figsize=(6.2 * len(ys), 4.6))
    for c, y in enumerate(ys):
        sl = C.take(lab_mb, "hor", y)
        for r in range(2):
            ax = axs[r, c]
            ax.imshow(C.take(da, "hor", y), cmap="gray", vmin=0, vmax=1)
            if r:
                draw_outlines(ax, sl)
            C.annotate_lr(ax, mov_tags, f"meanbrain horizontal axis1={y}; axis2 (depth, P->A) down")
            ax.axis("off")
    fig.legend(handles=handles, loc="lower center", ncol=len(GROUPS), facecolor="black", labelcolor="white", fontsize=8)
    fig.suptitle(f"{run}{expected}: pulled-back outlines, horizontal planes", color="white")
    p2 = C.save_fig(fig, os.path.join(out, f"qc_{run}_labels_on_meanbrain_hor.png"))
    return {os.path.basename(p): f"Run {run}: pulled-back LP/LO/MED/EB/FB/MB-lobe/AL outlines on the meanbrain at each "
                                 "group's centre plane (top bare, bottom outlined).",
            os.path.basename(p2): f"Run {run}: same outlines on 3 horizontal planes."}


def jac_fig(out, run, det, mask, expected):
    m = mask.numpy() > 0
    zs = [int(round(f * (det.shape[2] - 1))) for f in (0.25, 0.45, 0.65, 0.85)]
    fig, axs = plt.subplots(1, len(zs) + 1, figsize=(3.4 * (len(zs) + 1), 2.8))
    for ax, z in zip(axs, zs):
        im = ax.imshow(C.take(det, "cor", z), cmap="RdBu_r", vmin=0, vmax=2)
        ax.contour(C.take(m.astype(float), "cor", z), [0.5], colors="k", linewidths=0.6)
        ax.set_title(f"det(I+grad u) axis2={z}", color="white", fontsize=8)
        ax.axis("off")
    axs[-1].hist(det[m].ravel(), bins=120, range=(-0.5, 3), color="#7fb3ff")
    axs[-1].axvline(0, color="red")
    axs[-1].set_facecolor("black")
    axs[-1].tick_params(colors="white")
    axs[-1].set_title("det in metric mask", color="white", fontsize=8)
    fig.colorbar(im, ax=axs[:-1].tolist(), fraction=0.02)
    fig.suptitle(f"{run}{expected}: Jacobian determinant of the SyN field (crop grid; black = metric mask)", color="white")
    p = C.save_fig(fig, os.path.join(out, f"qc_{run}_jacobian.png"))
    return {os.path.basename(p): f"Run {run}: SyN Jacobian determinant maps (0..2) and histogram within the metric mask."}


def edge_alignment(mb, lab_mb, brain):
    """Mean gradient magnitude of the meanbrain on each group's pulled-back boundary, relative to the brain mean
    (>1 = outline sits on intensity edges)."""
    g = ndi.gaussian_gradient_magnitude(mb.astype(np.float32), 1.0)
    base = g[brain].mean()
    res = {}
    for nm, (ids, _) in GROUPS.items():
        m = np.isin(lab_mb, ids)
        if m.sum() < 50:
            res[nm] = None
            continue
        b = m & ~ndi.binary_erosion(m)
        res[nm] = round(float(g[b].mean() / base), 3)
    return res


def landmarks(cfg, out, Hs, comp_inv):
    p = cfg.get("landmarks") or os.path.join(out, "landmarks.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    t = np.array([[float(r[k]) for k in ("tmpl_x", "tmpl_y", "tmpl_z")] for r in rows])
    j = np.array([[float(r[k]) for k in ("jrc_x", "jrc_y", "jrc_z")] for r in rows])
    res = {}
    for nm, H in Hs.items():   # H: JRC -> meanbrain; map JRC landmarks into meanbrain and compare
        pred = (H[:3, :3] @ j.T).T + H[:3, 3]
        e = np.linalg.norm(pred - t, axis=1)
        res[nm] = {"mean_um": round(float(e.mean()), 2), "max_um": round(float(e.max()), 2)}
    import pandas as pd
    pts = ants.apply_transforms_to_points(3, pd.DataFrame(t, columns=["x", "y", "z"]), [comp_inv])
    e = np.linalg.norm(pts[["x", "y", "z"]].values - j, axis=1)
    res["syn"] = {"mean_um": round(float(e.mean()), 2), "max_um": round(float(e.max()), 2), "n": len(rows)}
    return res


# --------------------------------------------------------------------------- main

def main():
    a = parse()
    cfg = C.load_config(a.config)
    P = cfg.get("step5", {})
    expected_fx = P.get("expected_fx")
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    lab_img = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz"))
    lab = lab_img.numpy().astype(np.uint8)
    movc = ants.image_read(o("meanbrain_2um_clahe.nii.gz"))
    movd = ants.image_read(o("meanbrain_2um_depthnorm.nii.gz"))
    s1 = json.load(open(o("params_step1.json")))
    jrc_tags = C.lr_tags(s1["labels"]["jrc_axis0_toward_by_labels"])
    mov_tags = C.lr_tags(P.get("moving_axis0_toward", "R"))  # template author: axis0 -> fly right
    man = C.load_manifest(out)["steps"].get("step5_qc", {})
    files, summary = dict(man.get("files", {})), dict(man.get("params", {}).get("runs", {}))

    for run in a.run:
        mask_ver, tag, fx, var = C.parse_run(run)        # tag = fx (+ _variant): suffix of steps 2-4 files
        mt = ants.image_read(o(f"meanbrain_brainmask_trimmed_2um{var}.nii.gz")).numpy() > 0
        expected = "  [EXPECTED x: x-flip]" if fx == expected_fx else ("  [x NOT expected]" if expected_fx else "")
        H0 = C.read_h(o(f"init_affine_B_via_luke_{tag}.txt"))
        Ha = C.read_h(o(f"affine_stage_{run}.txt"))
        comp, icomp = o(f"Composite_{run}.h5"), o(f"InverseComposite_{run}.h5")
        stages = [("init", ants.image_read(o(f"meanbrain_in_jrc_init_{tag}.nii.gz")).numpy()),
                  ("affine", ants.image_read(o(f"meanbrain_in_jrc_affine_{run}.nii.gz")).numpy()),
                  ("SyN", ants.image_read(o(f"meanbrain_in_jrc_syn_{run}.nii.gz")).numpy())]
        files.update(stage_figs(out, run, fix, stages, lab, jrc_tags, expected))
        # labels pulled back
        lab_mb_img = ants.apply_transforms(movc, lab_img, [icomp], interpolator="genericLabel")
        C.write(lab_mb_img, o(f"jrc_labels_in_meanbrain_{run}.nii.gz"))
        lab_mb = np.rint(lab_mb_img.numpy()).astype(np.uint8)
        files[f"jrc_labels_in_meanbrain_{run}.nii.gz"] = (f"Run {run}: JRC2018F neuropil labels pulled back onto the 2 um "
                                                          "meanbrain via InverseComposite (genericLabel).")
        files.update(outline_figs(out, run, movd.numpy(), lab_mb, mov_tags, expected))
        # jacobian
        field, linear, parts = split_composite(comp)
        crop_mask = ants.image_read(o(f"jrc_mask_crop_{mask_ver}_{tag}.nii.gz"))
        jac, det = jacobian_stats(field, crop_mask)
        files.update(jac_fig(out, run, det, crop_mask, expected))
        # edge alignment of pulled-back outlines (affine-only labels for comparison)
        # inverse of the JRC->meanbrain affine maps meanbrain points to JRC: pulls JRC labels onto the meanbrain grid
        lab_mb_aff = np.rint(C.warp_h(np.linalg.inv(Ha), lab_img, movc, "nearestneighbor").numpy()).astype(np.uint8)
        edges = {"syn": edge_alignment(movd.numpy(), lab_mb, mt), "affine": edge_alignment(movd.numpy(), lab_mb_aff, mt)}
        cover = {g: round(float(np.isin(lab_mb, ids)[mt].sum() / max(np.isin(lab_mb, ids).sum(), 1)), 3)
                 for g, (ids, _) in GROUPS.items()}
        lm = landmarks(cfg, out, {"init": H0, "affine": Ha}, icomp)
        summary[run] = {"expected_x": fx == expected_fx, "composite_parts": parts,
                        "linear_init": linear_scale(H0), "linear_affine_stage": linear_scale(Ha),
                        "jacobian": jac, "edge_alignment_ratio": edges,
                        "pulled_back_inside_meanbrain_mask": cover, "landmarks": lm}
        print(f"\n=== {run}{expected}")
        print(" composite parts:", parts)
        print(" affine stage scale per JRC axis:", summary[run]["linear_affine_stage"])
        print(" SyN det in mask:", jac["det_in_mask"])
        print(" SyN det whole crop:", jac["det_whole_crop"])
        for i in range(3):
            print(f" stretch axis{i} in mask:", jac[f"stretch_axis{i}_in_mask"])
        print(" edge alignment (syn / affine):", edges)
        print(" fraction of pulled-back group inside meanbrain mask:", cover)
        print(" landmarks:", lm)

    with open(o("qc_step5_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    files["qc_step5_summary.json"] = ("Per run: affine per-axis scale, SyN Jacobian determinant and per-axis stretch "
                                      "(min/p1/median/p99/max, % <= 0, % > 2, % < 0.5), outline edge-alignment ratios, landmarks.")
    notes = [
        "Handedness (template author, 2026-11-02): meanbrain axis0 increases toward the fly's RIGHT (header R is correct); "
        "JRC2018F axis0 increases toward L, so the bridge needs an x-flip: **fx1 runs are the expected answer**. "
        "fx0 runs are kept for comparison. Not finalised (--choose) pending review.",
        "**Open question:** this conflicts with the Brezovec luke->JRC chain (20230117_warp_all_raw_data_to_FDA.py: "
        "z-flip only, no x-flip). Either luke.nii and the meanbrain differ in x convention, or the Brezovec chain is "
        "mirrored. (B1 r for fx0 vs fx1 is not evidence either way: it varies 0.27-0.37 between seeds.)",
        "Edge-alignment ratio = mean meanbrain gradient magnitude on a group's pulled-back boundary / mean in the brain; "
        ">1 means the outline sits on intensity edges. Auxiliary only; judge by the outline images.",
    ]
    C.update_manifest(out, "step5_qc", params={"runs": summary, "expected_fx": expected_fx}, files=files, notes=notes)


if __name__ == "__main__":
    main()
