"""Step 1: header-stripped registration inputs, CLAHE, brain masks, JRC2018F labels at 2 um.

    python step1_prepare_inputs.py --config config_oak_smb.json

Writes into cfg["outdir"] (created if missing). Reads inputs only.
"""
import argparse
import csv
import json
import os
import pickle
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from skimage import segmentation  # noqa: E402

DEFAULTS = {
    "target_spacing_um": 2.0,
    "clahe_kernel_um": 10.0,
    "clahe_clip": 0.02,
    "mask_smooth_um": 4.0,
    "mask_close_um": 8.0,
    "mask_min_component_frac": 0.05,
    "moving_mask_method": "otsu",
    "fixed_mask_method": "otsu",
    "labels_fullres_spacing_um": 0.38,
    "labels_076_spacing_um": 0.76,
    "n_qc_planes": 6,
}
OL_IDS_FOR_TAGS = {"LO_L": 53, "LO_R": 3, "LP_L": 69, "LP_R": 22, "MED_L": 71, "MED_R": 25}


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="JSON with input paths, outdir and optional parameter overrides")
    ap.add_argument("--skip-labels", action="store_true", help="reuse existing label outputs")
    return ap.parse_args()


def main():
    a = parse()
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("step1", {}))
    out = cfg["outdir"]
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    files, notes = {}, []

    # ---------------------------------------------------------------- headers
    hdr = {k: C.header_summary(cfg[k]) for k in ("moving", "fixed")}
    for k, h in hdr.items():
        print(f"== {k}: {h['path']}\n   shape {h['shape']} dtype {h['dtype']} zooms {h['zooms']} "
              f"axcodes {h['axcodes']} qform/sform {h['qform_code']}/{h['sform_code']}")
    mov_toward = hdr["moving"]["axcodes"][0]   # direction axis0 increases, per header
    ts = (P["target_spacing_um"],) * 3

    # ---------------------------------------------------------------- moving
    mov = C.load_stripped(cfg["moving"])
    print("moving stripped:", mov.shape, mov.spacing, mov.origin)
    mov2 = C.antialias_resample(mov, ts)
    mov2 = mov2.new_image_like(np.clip(mov2.numpy(), 0, None))
    files["meanbrain_2um_stripped.nii.gz"] = C.write(mov2, o("meanbrain_2um_stripped.nii.gz")) and \
        "Meanbrain, Gaussian anti-aliased and resampled to 2 um iso, header stripped (origin 0, identity direction)."
    movc, ks = C.clahe(mov2, P["clahe_kernel_um"], P["clahe_clip"])
    files["meanbrain_2um_clahe.nii.gz"] = C.write(movc, o("meanbrain_2um_clahe.nii.gz")) and \
        f"CLAHE of meanbrain_2um_stripped (clip {P['clahe_clip']}, kernel {ks} vox = {P['clahe_kernel_um']} um). **Moving image for registration.**"
    mmask, mthr = C.brain_mask(mov2, P["mask_smooth_um"], P["moving_mask_method"], P["mask_close_um"], min_component_frac=P["mask_min_component_frac"])
    files["meanbrain_brainmask_2um.nii.gz"] = C.write(mmask, o("meanbrain_brainmask_2um.nii.gz")) and \
        f"Meanbrain brain mask: {P['mask_smooth_um']} um Gaussian, {P['moving_mask_method']} threshold, largest component, {P['mask_close_um']} um closing, holes filled."
    print("moving 2um:", mov2.shape, "mask vox", int(mmask.numpy().sum()), "thr", mthr)

    # ---------------------------------------------------------------- fixed
    fix = C.load_stripped(cfg["fixed"])
    fix = fix.new_image_like(np.clip(fix.numpy(), 0, None))
    files["jrc2018f_2um_stripped.nii.gz"] = C.write(fix, o("jrc2018f_2um_stripped.nii.gz")) and \
        "JRC2018F 2 um iso, header stripped. **Fixed image for registration.**"
    fmask, fthr = C.brain_mask(fix, P["mask_smooth_um"], P["fixed_mask_method"], P["mask_close_um"], min_component_frac=P["mask_min_component_frac"])
    files["jrc2018f_brainmask_2um.nii.gz"] = C.write(fmask, o("jrc2018f_brainmask_2um.nii.gz")) and \
        "JRC2018F brain mask (same recipe as the meanbrain mask)."
    print("fixed:", fix.shape, fix.spacing, "mask vox", int(fmask.numpy().sum()), "thr", fthr)

    # ---------------------------------------------------------------- labels
    lab_path = o("jrc2018f_neuropil_labels_2um.nii.gz")
    names = load_names(cfg.get("label_names_pickle"))
    if a.skip_labels and os.path.exists(lab_path):
        lab = C.load_stripped(lab_path).numpy().astype(np.uint8)
        lab_info = C.load_manifest(out)["steps"]["step1_prepare_inputs"]["params"]["labels"]
    else:
        lab, lab_info = build_labels(cfg, P, fix, notes)
        C.write(fix.new_image_like(lab.astype(np.float32)), lab_path)
    files["jrc2018f_neuropil_labels_2um.nii.gz"] = (
        f"JRC2018F neuropil labels on the 2 um JRC grid (ids 0-{int(lab.max())}), source: {lab_info['source']}. "
        "Read with ants; nearest-neighbour only.")

    # alignment check: JRC intensity inside vs outside labels, at integer voxel shifts
    fa = fix.numpy()
    fg = lab > 0
    shift_tab = {}
    for d in [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
        s = np.roll(fg, d, axis=(0, 1, 2))
        shift_tab[str(d)] = round(float(fa[s].mean() / (fa[~s & (fa > 0)].mean() + 1e-9)), 3)
    lab_info["jrc_in_over_out_by_shift"] = shift_tab
    print("label alignment (JRC mean in labels / outside, by voxel shift):", shift_tab)

    # side check from the label names vs the JRC header
    cents = {k: float(np.argwhere(lab == v)[:, 0].mean()) for k, v in OL_IDS_FOR_TAGS.items() if np.any(lab == v)}
    jrc_left_high = cents["LO_L"] > cents["LO_R"]
    jrc_toward = "L" if jrc_left_high else "R"   # by the labels' naming
    lab_info["label_side_x_centroids_vox"] = {k: round(v, 1) for k, v in cents.items()}
    lab_info["jrc_axis0_toward_by_labels"] = jrc_toward
    lab_info["jrc_axis0_toward_by_header"] = hdr["fixed"]["axcodes"][0]
    print("JRC axis0 increases toward", jrc_toward, "(labels) /", hdr["fixed"]["axcodes"][0], "(header)")

    # label names table
    present, counts = np.unique(lab, return_counts=True)
    with open(o("jrc2018f_neuropil_label_names.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "named", "n_vox_2um", "centroid_x_vox", "centroid_y_vox", "centroid_z_vox"])
        for i, c in zip(present, counts):
            if i == 0:
                continue
            cen = np.argwhere(lab == i).mean(0)
            w.writerow([int(i), names.get(int(i), f"unnamed_{int(i)}"), int(i) in names, int(c)] +
                       [round(float(x), 1) for x in cen])
    unnamed = [int(i) for i in present if i and int(i) not in names]
    missing = sorted(set(names) - set(int(i) for i in present))
    files["jrc2018f_neuropil_label_names.csv"] = (
        "id -> name from WBI_shared/anat_templates/20220425_explosion_plot_rois.pickle (Brezovec); "
        f"unnamed ids kept in the volume: {unnamed}; voxel counts and centroids on the 2 um grid.")
    notes.append(f"Unnamed label ids (kept, listed as unnamed_<id>): {unnamed}.")
    if missing:
        notes.append(f"Named ids absent after downsampling: {missing}.")

    # ---------------------------------------------------------------- QC
    jrc_tags = C.lr_tags(jrc_toward)
    mov_tags = C.lr_tags(mov_toward)
    files.update(qc_inputs(out, mov2, movc, mmask, fix, fmask, lab, names, P["n_qc_planes"], mov_tags, jrc_tags, cents))

    params = dict(P)
    params["clahe_kernel_vox"] = ks
    params["moving_mask_threshold"] = mthr
    params["fixed_mask_threshold"] = fthr
    params["labels"] = lab_info
    params["moving_2um_shape"] = list(mov2.shape)
    params["fixed_shape"] = list(fix.shape)
    params["mask_volumes_um3"] = {"meanbrain": float(mmask.numpy().sum() * 8), "jrc": float(fmask.numpy().sum() * 8)}
    with open(o("params_step1.json"), "w") as f:
        json.dump(params, f, indent=2, default=str)
    files["params_step1.json"] = "All step-1 parameters and derived values."
    notes += [
        f"Moving header axcodes {hdr['moving']['axcodes']}, fixed header axcodes {hdr['fixed']['axcodes']}; "
        "both ignored for registration (stripped).",
        f"JRC axis0 increases toward {jrc_toward} according to the label names (LO_L x-centroid "
        f"{cents['LO_L']:.0f} vs LO_R {cents['LO_R']:.0f}); JRC header says {hdr['fixed']['axcodes'][0]}.",
        f"Meanbrain L/R tags on QC images are from its NIfTI header only (axis0 -> {mov_toward}); "
        "not independently verified.",
    ]
    C.update_manifest(
        out, "step1_prepare_inputs", params=params, files=files, notes=notes,
        title="YS300YS500 meanbrain -> JRC2018F registration bridge",
        inputs={"moving": hdr["moving"], "fixed": hdr["fixed"],
                "labels_used": lab_info["source_path"],
                "label_names": cfg.get("label_names_pickle", ""),
                "oak_mount": "/Volumes/trc on this Mac = /oak/stanford/groups/trc (smb)"},
        conventions=[
            "All registration images are header-stripped: raw array, real spacing, origin (0,0,0), identity "
            "direction. Read outputs with `ants.image_read`; their NIfTI affines are ANTs' LPS->RAS "
            "rendering of an identity direction, not anatomy.",
            "To apply the transforms to another image in meanbrain space (e.g. full-res template), load its "
            "raw array the same way (`common.load_stripped`) with its real spacing.",
            "Array axes: axis0 = left/right, axis1 = dorsal->ventral, axis2 = anterior/posterior.",
            "QC 'cor' panels show planes along axis2 (x horizontal, dorsal up); yellow corner tags give L/R.",
        ])
    print("done; outputs in", out)


def load_names(p):
    if not p or not os.path.exists(p):
        return {}
    with open(p, "rb") as f:
        d = pickle.load(f)
    names = {}
    for grp in d.values():
        for k, v in grp["rois"].items():
            names[int(k)] = str(v)
    return names


def build_labels(cfg, P, fix, notes):
    tgt_shape = fix.shape
    info = {}
    full = cfg.get("labels_fullres")
    if full and os.path.exists(full):
        im = nib.load(full)
        shp = im.shape[:3]
        print("labels: streaming full-res", full, shp)
        sp = (P["labels_fullres_spacing_um"],) * 3
        lab, nonint = C.mode_downsample_planes(lambda k: im.dataobj[:, :, k], shp, sp, tgt_shape, fix.spacing, 128)
        info.update(fullres_nonint_voxels=nonint, fullres_shape=list(shp), fullres_spacing_assumed=sp)
        print("labels: full-res non-integer voxels:", nonint)
        if nonint == 0:
            info.update(source="mode (majority) downsample of full-res 0.38 um integer atlas", source_path=full)
            notes.append(f"Labels: `{full}` is all-integer (header spacing 1.0 is wrong; 0.38 um used, "
                         "same grid as JRC2018_FEMALE_38um). Majority-vote downsampled to the 2 um JRC grid.")
            info["crosscheck_vs_076"] = crosscheck_076(cfg, P, tgt_shape, fix.spacing, lab)
            return lab, info
        notes.append(f"Labels: full-res file has {nonint} non-integer voxels; fell back to the 0.76 um file.")
    p = cfg["labels_076"]
    arr = np.asarray(nib.load(p).dataobj).astype(np.float32)
    fixed_arr, n = C.repair_interpolated_labels(arr)
    sp = (P["labels_076_spacing_um"],) * 3
    lab, _ = C.mode_downsample_planes(lambda k: fixed_arr[:, :, k], arr.shape, sp, tgt_shape, fix.spacing, 128,
                                      check_integer=False)
    info.update(source="0.76 um file, non-integer voxels reassigned to nearest integer voxel, then mode downsample",
                source_path=p, repaired_voxels=n)
    notes.append(f"Labels: `{p}` (header 1.0 um is wrong; 0.76 um used); {n} interpolated voxels "
                 "reassigned to the nearest integer-valued voxel, then majority-vote downsampled to 2 um.")
    return lab, info


def crosscheck_076(cfg, P, tgt_shape, tgt_sp, lab):
    p = cfg.get("labels_076")
    if not p or not os.path.exists(p):
        return None
    arr = np.asarray(nib.load(p).dataobj).astype(np.float32)
    arr[np.abs(arr - np.round(arr)) > 1e-3] = 0
    sp = (P["labels_076_spacing_um"],) * 3
    l2, _ = C.mode_downsample_planes(lambda k: arr[:, :, k], arr.shape, sp, tgt_shape, tgt_sp, 128, check_integer=False)
    fg = (lab > 0) & (l2 > 0)
    res = {"voxels_labelled_in_both": int(fg.sum()),
           "same_id_fraction": round(float((lab[fg] == l2[fg]).mean()), 4),
           "dice_foreground": round(float(2 * fg.sum() / ((lab > 0).sum() + (l2 > 0).sum())), 4)}
    print("labels cross-check vs 0.76 um file:", res)
    return res


def qc_inputs(out, mov2, movc, mmask, fix, fmask, lab, names, n, mov_tags, jrc_tags, cents):
    files = {}
    rows = [("meanbrain 2um", mov2.numpy(), mmask.numpy(), mov_tags, "L/R from meanbrain header"),
            ("meanbrain 2um CLAHE", movc.numpy(), mmask.numpy(), mov_tags, "L/R from meanbrain header"),
            ("JRC2018F 2um", fix.numpy(), fmask.numpy(), jrc_tags, "L/R from JRC label names")]
    # coronal (axis2) planes
    fig, axs = plt.subplots(len(rows), n, figsize=(3.2 * n, 2.0 * len(rows) + 0.5))
    for r, (title, a, m, tags, src) in enumerate(rows):
        zs = np.linspace(0.15, 0.85, n) * (a.shape[2] - 1)
        for c, z in enumerate(zs.astype(int)):
            ax = axs[r, c]
            ax.imshow(C.take(C._norm(a), "cor", z), cmap="gray", vmin=0, vmax=1)
            ax.contour(C.take(m, "cor", z), [0.5], colors="cyan", linewidths=0.6)
            C.annotate_lr(ax, tags, f"{title}  axis2={z}  ({src})")
            ax.axis("off")
    files["qc_step1_inputs_cor.png"] = C.save_fig(fig, os.path.join(out, "qc_step1_inputs_cor.png")) and \
        "6 planes along axis2 for meanbrain (raw, CLAHE) and JRC, brain-mask outline in cyan, L/R tags."
    # sagittal + horizontal mid views
    fig, axs = plt.subplots(len(rows), 2, figsize=(10, 2.3 * len(rows)))
    for r, (title, a, m, tags, src) in enumerate(rows):
        for c, v in enumerate(("sag", "hor")):
            ax = axs[r, c]
            i = a.shape[0] // 2 if v == "sag" else a.shape[1] // 2
            ax.imshow(C.take(C._norm(a), v, i), cmap="gray", vmin=0, vmax=1, aspect="equal")
            ax.contour(C.take(m, v, i), [0.5], colors="cyan", linewidths=0.6)
            if v == "hor":
                C.annotate_lr(ax, tags, f"{title} horizontal axis1={i} ({src})")
            else:
                C.annotate_lr(ax, ("axis2=0", "axis2=max"), f"{title} sagittal axis0={i}; dorsal up")
            ax.axis("off")
    files["qc_step1_inputs_sag_hor.png"] = C.save_fig(fig, os.path.join(out, "qc_step1_inputs_sag_hor.png")) and \
        "Mid sagittal and mid horizontal views of the same three images."
    # labels on JRC
    fa = C._norm(fix.numpy())
    fig, axs = plt.subplots(2, n // 2, figsize=(3.6 * (n // 2), 4.6))
    zs = np.linspace(0.15, 0.85, n) * (fix.shape[2] - 1)
    rng = np.random.default_rng(0)
    cmap = plt.matplotlib.colors.ListedColormap(rng.uniform(0.2, 1, (256, 3)))
    for ax, z in zip(axs.ravel(), zs.astype(int)):
        sl = C.take(lab, "cor", z)
        ax.imshow(C.take(fa, "cor", z), cmap="gray", vmin=0, vmax=1)
        b = segmentation.find_boundaries(sl, mode="inner")
        ax.imshow(np.ma.masked_where(~b, sl), cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        for nm, v in OL_IDS_FOR_TAGS.items():
            yy, xx = np.nonzero(sl == v)
            if xx.size > 20:
                ax.text(xx.mean(), yy.mean(), nm, color="white", fontsize=7, ha="center",
                        bbox=dict(facecolor="black", alpha=0.5, pad=0.5, lw=0))
        C.annotate_lr(ax, jrc_tags, f"JRC labels axis2={z}")
        ax.axis("off")
    files["qc_step1_labels_on_jrc_cor.png"] = C.save_fig(fig, os.path.join(out, "qc_step1_labels_on_jrc_cor.png")) and \
        "Label boundaries on JRC2018F at 6 planes, with LO/LP/MED _L/_R names at their centroids (JRC naming)."
    return files


if __name__ == "__main__":
    main()
