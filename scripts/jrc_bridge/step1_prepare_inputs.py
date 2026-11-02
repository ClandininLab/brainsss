"""Step 1: header-stripped registration inputs, CLAHE, depth-compensated meanbrain + brain masks,
JRC2018F neuropil labels on the 2 um JRC grid.

    python step1_prepare_inputs.py --config config_local.json

Labels: if cfg["labels_2um"] is given, that prebuilt volume (+ cfg["label_names_csv"]) is used and
checked against the fixed grid. Otherwise they are built from cfg["labels_fullres"] (majority-vote
downsample of an all-integer 0.38 um atlas) or, failing that, cfg["labels_076"] (repaired).
Writes only into cfg["outdir"].
"""
import argparse
import csv
import json
import os
import pickle
import shutil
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
    # depth compensation of the meanbrain (axis2 = imaging depth)
    "depth_axis": 2,
    "depth_pct": 99.0,
    "depth_smooth_planes": 3.0,
    "depth_floor_frac": 0.02,
    # brain masks
    "mask_smooth_um": 4.0,
    "mask_close_um": 8.0,
    "moving_mask_source": "depthnorm",      # depthnorm | clahe | raw
    "moving_mask_method": "otsu",
    "moving_mask_threshold_scale": 1.0,
    "moving_mask_min_component_frac": 1.0,  # 1.0 = largest 3-D component only
    "fixed_mask_method": "otsu",
    "fixed_mask_min_component_frac": 0.05,  # keep detached optic lobes in the JRC mask
    "labels_fullres_spacing_um": 0.38,
    "labels_076_spacing_um": 0.76,
    "qc_planes_frac": [0.15, 0.29, 0.43, 0.57, 0.71, 0.85],
}
OL_IDS_FOR_TAGS = {"LO_L": 53, "LO_R": 3, "LP_L": 69, "LP_R": 22, "MED_L": 71, "MED_R": 25}


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="JSON with input paths, outdir and optional 'step1' overrides")
    return ap.parse_args()


def main():
    a = parse()
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("step1", {}))
    out = cfg["outdir"]
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    files, notes = {}, []

    def save(img, name, desc):
        C.write(img, o(name))
        files[name] = desc

    # ---------------------------------------------------------------- headers
    hdr = {k: C.header_summary(cfg[k]) for k in ("moving", "fixed")}
    for k, h in hdr.items():
        print(f"== {k}: {h['path']}\n   shape {h['shape']} dtype {h['dtype']} zooms {h['zooms']} "
              f"axcodes {h['axcodes']} qform/sform {h['qform_code']}/{h['sform_code']}")
    mov_toward = hdr["moving"]["axcodes"][0]
    ts = (P["target_spacing_um"],) * 3

    # ---------------------------------------------------------------- moving
    mov = C.load_stripped(cfg["moving"])
    print("moving stripped:", mov.shape, mov.spacing, mov.origin)
    mov2 = C.antialias_resample(mov, ts)
    mov2 = mov2.new_image_like(np.clip(mov2.numpy(), 0, None))
    save(mov2, "meanbrain_2um_stripped.nii.gz",
         "Meanbrain, Gaussian anti-aliased and resampled to 2 um iso, header stripped (origin 0, identity direction).")
    movc, ks = C.clahe(mov2, P["clahe_kernel_um"], P["clahe_clip"])
    save(movc, "meanbrain_2um_clahe.nii.gz",
         f"CLAHE of meanbrain_2um_stripped (clip {P['clahe_clip']}, kernel {ks} vox = {P['clahe_kernel_um']} um). "
         "**Moving image for registration.**")
    movd, prof, prof_used = C.depth_normalise(mov2, P["depth_axis"], P["depth_pct"], 2.0,
                                              P["depth_smooth_planes"], P["depth_floor_frac"])
    save(movd, "meanbrain_2um_depthnorm.nii.gz",
         f"Depth-compensated meanbrain: each axis{P['depth_axis']} plane divided by its p{P['depth_pct']:g} "
         f"(profile smoothed over {P['depth_smooth_planes']:g} planes, floored at {P['depth_floor_frac']:g} x max). "
         "Alternative moving image; not used yet.")
    src = {"depthnorm": movd, "clahe": movc, "raw": mov2}[P["moving_mask_source"]]
    mmask, mthr = C.brain_mask(src, P["mask_smooth_um"], P["moving_mask_method"], P["mask_close_um"],
                               scale=P["moving_mask_threshold_scale"],
                               min_component_frac=P["moving_mask_min_component_frac"])
    save(mmask, "meanbrain_brainmask_2um.nii.gz",
         f"Meanbrain brain mask from the {P['moving_mask_source']} image: {P['mask_smooth_um']} um Gaussian, "
         f"{P['moving_mask_method']} threshold x{P['moving_mask_threshold_scale']}, largest 3-D component, "
         f"{P['mask_close_um']} um closing, 3-D + per-slice hole filling.")
    mm = mmask.numpy() > 0
    plane_area = mm.sum(axis=(0, 1))
    print("moving 2um:", mov2.shape, "mask vox", int(mm.sum()), "thr", round(mthr, 4),
          "mask planes axis2", int(np.nonzero(plane_area)[0].min()), "-", int(np.nonzero(plane_area)[0].max()))

    # ---------------------------------------------------------------- fixed
    fix = C.load_stripped(cfg["fixed"])
    fix = fix.new_image_like(np.clip(fix.numpy(), 0, None))
    save(fix, "jrc2018f_2um_stripped.nii.gz", "JRC2018F 2 um iso, header stripped. **Fixed image for registration.**")
    fmask, fthr = C.brain_mask(fix, P["mask_smooth_um"], P["fixed_mask_method"], P["mask_close_um"],
                               min_component_frac=P["fixed_mask_min_component_frac"])
    save(fmask, "jrc2018f_brainmask_2um.nii.gz",
         f"JRC2018F brain mask: {P['fixed_mask_method']} threshold, components >= "
         f"{P['fixed_mask_min_component_frac']} x largest (keeps detached optic lobes), closed, filled.")
    print("fixed:", fix.shape, fix.spacing, "mask vox", int(fmask.numpy().sum()), "thr", round(fthr, 1))

    # ---------------------------------------------------------------- labels
    lab, names, lab_info = get_labels(cfg, P, fix, notes)
    C.write(fix.new_image_like(lab.astype(np.float32)), o("jrc2018f_neuropil_labels_2um.nii.gz"))
    files["jrc2018f_neuropil_labels_2um.nii.gz"] = (
        f"JRC2018F neuropil labels on the 2 um JRC grid (ids 0-{int(lab.max())}). Source: {lab_info['source']}. "
        "Nearest-neighbour only.")
    fa = fix.numpy()
    fg = lab > 0
    shift_tab = {}
    for d in [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
        s = np.roll(fg, d, axis=(0, 1, 2))
        shift_tab[str(d)] = round(float(fa[s].mean() / (fa[~s & (fa > 0)].mean() + 1e-9)), 3)
    lab_info["jrc_in_over_out_by_shift"] = shift_tab
    print("label alignment (JRC mean in labels / outside, by voxel shift):", shift_tab)
    cents = {k: float(np.argwhere(lab == v)[:, 0].mean()) for k, v in OL_IDS_FOR_TAGS.items() if np.any(lab == v)}
    jrc_toward = "L" if cents["LO_L"] > cents["LO_R"] else "R"
    lab_info.update(label_side_x_centroids_vox={k: round(v, 1) for k, v in cents.items()},
                    jrc_axis0_toward_by_labels=jrc_toward,
                    jrc_axis0_toward_by_header=hdr["fixed"]["axcodes"][0])
    print("JRC axis0 increases toward", jrc_toward, "(label names) /", hdr["fixed"]["axcodes"][0], "(header)")
    write_names_csv(o("jrc2018f_neuropil_label_names.csv"), lab, names)
    present = [int(i) for i in np.unique(lab) if i]
    unnamed = [i for i in present if i not in names]
    files["jrc2018f_neuropil_label_names.csv"] = (
        f"id -> name (Brezovec explosion-plot ROI names); unnamed ids kept in the volume: {unnamed}; "
        "voxel counts and centroids on the 2 um grid.")
    notes.append(f"Unnamed label ids (kept, listed as unnamed_<id>): {unnamed}.")

    # ---------------------------------------------------------------- QC
    jrc_tags, mov_tags = C.lr_tags(jrc_toward), C.lr_tags(mov_toward)
    files.update(qc_meanbrain(out, mov2, movc, movd, mmask, P, mov_tags))
    files.update(qc_depth_profile(out, prof, prof_used, plane_area, P))
    files.update(qc_jrc(out, fix, fmask, lab, P, jrc_tags))

    params = dict(P)
    params.update(clahe_kernel_vox=ks, moving_mask_threshold=mthr, fixed_mask_threshold=fthr, labels=lab_info,
                  moving_2um_shape=list(mov2.shape), fixed_shape=list(fix.shape),
                  depth_profile_p99=[round(float(x), 5) for x in prof],
                  depth_profile_used=[round(float(x), 5) for x in prof_used],
                  moving_mask_area_per_plane=[int(x) for x in plane_area],
                  mask_volumes_um3={"meanbrain": float(mm.sum() * 8), "jrc": float(fmask.numpy().sum() * 8)})
    with open(o("params_step1.json"), "w") as f:
        json.dump(params, f, indent=2, default=str)
    files["params_step1.json"] = "All step-1 parameters and derived values (incl. depth profile, mask area per plane)."
    notes += [
        f"Moving header axcodes {hdr['moving']['axcodes']}, fixed header axcodes {hdr['fixed']['axcodes']}; "
        "both ignored for registration (stripped).",
        f"JRC axis0 increases toward {jrc_toward} by the label names (LO_L x-centroid {cents['LO_L']:.0f} vs "
        f"LO_R {cents['LO_R']:.0f}); JRC header agrees ({hdr['fixed']['axcodes'][0]}).",
        f"Meanbrain L/R tags on QC images come from its NIfTI header only (axis0 -> {mov_toward}); this is "
        "NOT verified and conflicts with the Brezovec luke->JRC chain (z-flip only). Resolved in step 2.",
    ]
    C.update_manifest(
        out, "step1_prepare_inputs", params=params, files=files, notes=notes,
        title="YS300YS500 meanbrain -> JRC2018F registration bridge",
        inputs={"moving": hdr["moving"], "fixed": hdr["fixed"],
                "labels": {"path": lab_info["source_path"], "provenance": lab_info["source"]},
                "label_names": lab_info.get("names_path", "")},
        conventions=[
            "All registration images are header-stripped: raw array, real spacing, origin (0,0,0), identity "
            "direction. Read outputs with `ants.image_read`; their NIfTI affines are ANTs' LPS->RAS rendering "
            "of an identity direction, not anatomy.",
            "To apply the transforms to another image in meanbrain space (e.g. the full-res template), load "
            "its raw array the same way (`common.load_stripped`) with its real spacing.",
            "Array axes: axis0 = left/right, axis1 = dorsal->ventral, axis2 = anterior/posterior "
            "(= imaging depth for the meanbrain).",
            "QC 'cor' panels are planes along axis2 (axis0 horizontal, axis1 down). Yellow corner tags give "
            "L/R and say where they come from.",
        ])
    print("done; outputs in", out)


# --------------------------------------------------------------------------- labels

def get_labels(cfg, P, fix, notes):
    if cfg.get("labels_2um"):
        p = cfg["labels_2um"]
        im = nib.load(p)
        lab = np.rint(np.asarray(im.dataobj)).astype(np.uint8)
        if tuple(lab.shape) != tuple(fix.shape):
            raise ValueError(f"labels {lab.shape} do not match fixed grid {fix.shape}")
        names = read_names_csv(cfg.get("label_names_csv"))
        prov = cfg.get("labels_source_note", "prebuilt 2 um label volume")
        notes.append(f"Labels: prebuilt `{p}` used as-is ({prov}).")
        return lab, names, {"source": prov, "source_path": p, "names_path": cfg.get("label_names_csv", "")}
    names = load_names_pickle(cfg.get("label_names_pickle"))
    lab, info = build_labels(cfg, P, fix, notes)
    info["names_path"] = cfg.get("label_names_pickle", "")
    return lab, names, info


def read_names_csv(p):
    names = {}
    if p and os.path.exists(p):
        with open(p) as f:
            for r in csv.DictReader(f):
                if str(r.get("named", "True")) == "True":
                    names[int(r["id"])] = r["name"]
    return names


def load_names_pickle(p):
    if not p or not os.path.exists(p):
        return {}
    with open(p, "rb") as f:
        d = pickle.load(f)
    return {int(k): str(v) for grp in d.values() for k, v in grp["rois"].items()}


def write_names_csv(path, lab, names):
    present, counts = np.unique(lab, return_counts=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "named", "n_vox_2um", "centroid_x_vox", "centroid_y_vox", "centroid_z_vox"])
        for i, c in zip(present, counts):
            if i == 0:
                continue
            cen = np.argwhere(lab == i).mean(0)
            w.writerow([int(i), names.get(int(i), f"unnamed_{int(i)}"), int(i) in names, int(c)] +
                       [round(float(x), 1) for x in cen])


def build_labels(cfg, P, fix, notes):
    tgt_shape = fix.shape
    info = {}
    full = cfg.get("labels_fullres")
    if full and os.path.exists(full):
        im = nib.load(full)
        shp = im.shape[:3]
        sp = (P["labels_fullres_spacing_um"],) * 3
        lab, nonint = C.mode_downsample_planes(lambda k: im.dataobj[:, :, k], shp, sp, tgt_shape, fix.spacing, 128)
        info.update(fullres_nonint_voxels=nonint, fullres_shape=list(shp), fullres_spacing_assumed=sp)
        if nonint == 0:
            info.update(source="majority-vote downsample of full-res 0.38 um integer atlas", source_path=full)
            notes.append(f"Labels: `{full}` is all-integer; majority-vote downsampled to the 2 um JRC grid.")
            return lab, info
        notes.append(f"Labels: full-res file has {nonint} non-integer voxels; fell back to the 0.76 um file.")
    p = cfg["labels_076"]
    arr = np.asarray(nib.load(p).dataobj).astype(np.float32)
    fixed_arr, n = C.repair_interpolated_labels(arr)
    sp = (P["labels_076_spacing_um"],) * 3
    lab, _ = C.mode_downsample_planes(lambda k: fixed_arr[:, :, k], arr.shape, sp, tgt_shape, fix.spacing, 128,
                                      check_integer=False)
    info.update(source="0.76 um file, interpolated voxels reassigned to nearest integer voxel, majority-vote "
                       "downsample", source_path=p, repaired_voxels=n)
    notes.append(f"Labels: `{p}`; {n} interpolated voxels repaired, then majority-vote downsampled to 2 um.")
    return lab, info


# --------------------------------------------------------------------------- QC

def _planes(n, frac):
    return [int(round(f * (n - 1))) for f in frac]


def qc_meanbrain(out, mov2, movc, movd, mmask, P, tags):
    files = {}
    m = mmask.numpy()
    rows = [("raw 2um", mov2.numpy(), (1, 99.5)),
            ("CLAHE", movc.numpy(), (1, 99.5)),
            ("depth-normalised", movd.numpy(), (1, 99.5))]
    zs = _planes(mov2.shape[2], P["qc_planes_frac"])
    fig, axs = plt.subplots(len(rows), len(zs), figsize=(3.3 * len(zs), 1.9 * len(rows) + 0.4))
    for r, (title, a, pct) in enumerate(rows):
        an = C._norm(a, pct)
        for c, z in enumerate(zs):
            ax = axs[r, c]
            ax.imshow(C.take(an, "cor", z), cmap="gray", vmin=0, vmax=1)
            sl = C.take(m, "cor", z)
            if sl.any():
                ax.contour(sl, [0.5], colors="cyan", linewidths=0.7)
            C.annotate_lr(ax, tags, f"{title}  axis2={z}")
            ax.axis("off")
    fig.suptitle("Meanbrain planes along axis2 (imaging depth); cyan = brain mask; L/R tags from the meanbrain NIfTI header (unverified)", color="white")
    files["qc_step1_meanbrain_cor.png"] = C.save_fig(fig, os.path.join(out, "qc_step1_meanbrain_cor.png")) and \
        "Meanbrain raw / CLAHE / depth-normalised at 6 axis2 planes with the depth-compensated brain mask (cyan)."
    fig, axs = plt.subplots(len(rows), 2, figsize=(10, 2.4 * len(rows)))
    for r, (title, a, pct) in enumerate(rows):
        an = C._norm(a, pct)
        for c, v in enumerate(("sag", "hor")):
            ax = axs[r, c]
            i = int(np.argmax(m.sum(axis=(1, 2)))) if v == "sag" else a.shape[1] // 2
            ax.imshow(C.take(an, v, i), cmap="gray", vmin=0, vmax=1)
            sl = C.take(m, v, i)
            if sl.any():
                ax.contour(sl, [0.5], colors="cyan", linewidths=0.7)
            if v == "hor":
                C.annotate_lr(ax, tags, f"{title} horizontal axis1={i}; axis2 down (L/R: header)")
            else:
                C.annotate_lr(ax, ("axis2 ->", ""), f"{title} sagittal axis0={i}; axis1 down")
            ax.axis("off")
    files["qc_step1_meanbrain_sag_hor.png"] = C.save_fig(fig, os.path.join(out, "qc_step1_meanbrain_sag_hor.png")) and \
        "Meanbrain sagittal + horizontal views (raw / CLAHE / depth-normalised) with the brain mask."
    return files


def qc_depth_profile(out, prof, used, area, P):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.plot(prof, color="#7fb3ff", label=f"plane p{P['depth_pct']:g} (raw)")
    ax.plot(used, color="#ffb347", ls="--", label="profile used for normalisation")
    ax.set_xlabel("axis2 plane", color="white")
    ax.set_ylabel("intensity", color="white")
    ax2 = ax.twinx()
    ax2.plot(area * 4e-3, color="#9be89b", label="mask area (10^3 um^2)")
    ax2.set_ylabel("mask area per plane (10^3 um^2)", color="white")
    for a in (ax, ax2):
        a.tick_params(colors="white")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    return {"qc_step1_meanbrain_depth_profile.png":
            C.save_fig(fig, os.path.join(out, "qc_step1_meanbrain_depth_profile.png")) and
            "Per-plane p99 intensity of the meanbrain along axis2, the normalisation profile, and brain-mask area per plane."}


def qc_jrc(out, fix, fmask, lab, P, tags):
    files = {}
    fa = C._norm(fix.numpy())
    m = fmask.numpy()
    zs = _planes(fix.shape[2], P["qc_planes_frac"])
    rng = np.random.default_rng(0)
    cmap = plt.matplotlib.colors.ListedColormap(rng.uniform(0.2, 1, (256, 3)))
    fig, axs = plt.subplots(2, len(zs), figsize=(3.4 * len(zs), 4.4))
    for c, z in enumerate(zs):
        ax = axs[0, c]
        ax.imshow(C.take(fa, "cor", z), cmap="gray", vmin=0, vmax=1)
        ax.contour(C.take(m, "cor", z), [0.5], colors="cyan", linewidths=0.7)
        C.annotate_lr(ax, tags, f"JRC2018F axis2={z}, brain mask (L/R: label names)")
        ax.axis("off")
        ax = axs[1, c]
        sl = C.take(lab, "cor", z)
        ax.imshow(C.take(fa, "cor", z), cmap="gray", vmin=0, vmax=1)
        b = segmentation.find_boundaries(sl, mode="inner")
        ax.imshow(np.ma.masked_where(~b, sl), cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        for nm, v in OL_IDS_FOR_TAGS.items():
            yy, xx = np.nonzero(sl == v)
            if xx.size > 20:
                ax.text(xx.mean(), yy.mean(), nm, color="white", fontsize=7, ha="center",
                        bbox=dict(facecolor="black", alpha=0.5, pad=0.5, lw=0))
        C.annotate_lr(ax, tags, f"JRC labels axis2={z}")
        ax.axis("off")
    files["qc_step1_jrc_cor.png"] = C.save_fig(fig, os.path.join(out, "qc_step1_jrc_cor.png")) and \
        "JRC2018F at 6 axis2 planes: brain mask (top) and neuropil label boundaries with LO/LP/MED _L/_R names (bottom)."
    return files


if __name__ == "__main__":
    main()
