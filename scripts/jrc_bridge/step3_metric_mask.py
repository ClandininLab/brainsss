"""Step 3: JRC-space metric masks (withOL / noOL) from neuropils visible in the in-vivo field of view,
plus the cropped JRC, for one initial transform.

    python step3_metric_mask.py --config config_local.json --init B_fx0 [--init B_fx1 ...]

Visibility: the trimmed meanbrain brain mask is warped into JRC with the initial transform (nearest
neighbour); a neuropil is kept if >= cfg step3.min_inside_frac of its voxels fall inside. The union of
kept neuropils is closed, dilated and hole-filled; noOL additionally removes optic-lobe ids. The JRC
is cropped to the mask bounding box +/- crop_pad_vox (origin shifted so physical coords are kept).
Outputs are suffixed _<fx tag> (e.g. _fx0).
"""
import argparse
import csv
import json
import os
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DEFAULTS = {
    "min_inside_frac": 0.5,
    "close_um": 15.0,          # Minseung: close r=40 vox at 0.38 um
    "dilate_um": 10.0,
    "crop_pad_vox": 50,
    # optic lobe ids for the noOL mask: MED, LO, LP (both sides) + unnamed 2/52 (OL-adjacent mirror pair,
    # probably accessory medulla)
    "ol_ids": [25, 71, 3, 53, 22, 69, 2, 52],
    # always included in the withOL mask regardless of the visibility rule (LP, MED: key for OMR)
    "force_include_withOL": [22, 69, 25, 71],
    "init_files": {"A_fx0": "init_affine_A_similarity_mi_fx0.txt", "A_fx1": "init_affine_A_similarity_mi_fx1.txt",
                   "B_fx0": "init_affine_B_via_luke_fx0.txt", "B_fx1": "init_affine_B_via_luke_fx1.txt"},
}


def ball(r):
    k = int(np.ceil(r))
    zz = np.ogrid[(slice(-k, k + 1),) * 3]
    return sum(z ** 2 for z in zz) <= r ** 2


def build_mask(lab, keep_ids, sp, P):
    m = np.isin(lab, keep_ids)
    pad = int(np.ceil((P["close_um"] + P["dilate_um"]) / sp)) + 2
    m = np.pad(m, pad)
    m = ndi.binary_closing(m, ball(P["close_um"] / sp))
    m = ndi.binary_dilation(m, ball(P["dilate_um"] / sp))
    m = C.fill_holes_3d(m)
    return m[pad:-pad, pad:-pad, pad:-pad]


def crop(img, mask, pad):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, np.array(mask.shape))
    return ants.crop_indices(img, lo.tolist(), hi.tolist()), lo.tolist(), hi.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", action="append", required=True, help="initial transform id, e.g. B_fx0 (repeatable)")
    ap.add_argument("--variant", default="", help="use the step-2 variant files (trimmed mask, init) suffixed "
                                                  "_<variant>; outputs are suffixed _<fx>_<variant>")
    a = ap.parse_args()
    v = f"_{a.variant}" if a.variant else ""
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("step3", {}))
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731

    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    lab = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz")).numpy().astype(np.uint8)
    mt = ants.image_read(o(f"meanbrain_brainmask_trimmed_2um{v}.nii.gz"))
    names = {}
    with open(o("jrc2018f_neuropil_label_names.csv")) as f:
        for r in csv.DictReader(f):
            names[int(r["id"])] = r["name"]
    s1 = json.load(open(o("params_step1.json")))
    tags = C.lr_tags(s1["labels"]["jrc_axis0_toward_by_labels"])
    sp = fix.spacing[0]
    man = C.load_manifest(out)["steps"].get("step3_metric_mask", {})
    files, notes = dict(man.get("files", {})), [n for n in man.get("notes", [])]
    params = dict(man.get("params", {}), **{k: v for k, v in P.items() if k != "init_files"})

    for init in a.init:
        tag = init.split("_", 1)[1] + v                  # fx0 / fx1 (+ _variant)
        H = C.read_h(o(P["init_files"][init].replace(".txt", f"{v}.txt")))
        init = init + v
        fov = C.warp_h(H, mt, fix, "nearestNeighbor").numpy() > 0.5
        C.write(fix.new_image_like(fov.astype(np.float32)), o(f"invivo_fov_in_jrc_{tag}.nii.gz"))
        rows, keep, dropped = [], [], []
        for i in sorted(names):
            n = int((lab == i).sum())
            if n == 0:
                continue
            frac = float((fov & (lab == i)).sum() / n)
            ok = frac >= P["min_inside_frac"]
            rows.append([i, names[i], n, round(frac, 3), ok, i in P["ol_ids"], i in P["force_include_withOL"]])
            (keep if ok else dropped).append(i)
        with open(o(f"jrc_mask_neuropil_inclusion_{tag}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "name", "n_vox_2um", "frac_inside_invivo_fov", "kept_by_rule", "optic_lobe",
                        "forced_into_withOL"])
            w.writerows(rows)
        res = {}
        forced = [i for i in P["force_include_withOL"] if i not in keep and np.any(lab == i)]
        with_ids = sorted(set(keep) | set(P["force_include_withOL"]) & set(int(i) for i in np.unique(lab) if i))
        for ver, ids in (("withOL", with_ids), ("noOL", [i for i in keep if i not in P["ol_ids"]])):
            m = build_mask(lab, ids, sp, P)
            mimg = fix.new_image_like(m.astype(np.float32))
            C.write(mimg, o(f"jrc_mask_{ver}_{tag}.nii.gz"))
            jc, lo, hi = crop(fix, m, P["crop_pad_vox"])
            mc = ants.crop_indices(mimg, lo, hi)
            C.write(jc, o(f"jrc_crop_{ver}_{tag}.nii.gz"))
            C.write(mc, o(f"jrc_mask_crop_{ver}_{tag}.nii.gz"))
            res[ver] = dict(n_ids=len(ids), n_vox=int(m.sum()), crop_lo=lo, crop_hi=hi, crop_shape=list(jc.shape),
                            crop_origin=[round(x, 3) for x in jc.origin])
            files[f"jrc_mask_{ver}_{tag}.nii.gz"] = (
                f"Metric mask ({ver}, init {init}): {len(ids)} neuropils, closed {P['close_um']} um, dilated "
                f"{P['dilate_um']} um, filled; full JRC grid.")
            files[f"jrc_crop_{ver}_{tag}.nii.gz"] = (
                f"JRC cropped to the {ver} mask bbox +/- {P['crop_pad_vox']} vox ({list(jc.shape)}, origin shifted to keep "
                "physical coordinates) — fixed image for step 4.")
            files[f"jrc_mask_crop_{ver}_{tag}.nii.gz"] = f"The {ver} mask on the cropped grid."
            print(f"{init} {ver}: {len(ids)} neuropils, {int(m.sum())} vox, crop {lo}-{hi} -> {list(jc.shape)}")
        dropped_names = [f"{names[i]} ({r[3]:.2f})" for i in dropped for r in rows if r[0] == i]
        print(f"{init}: dropped (<{P['min_inside_frac']} inside):", ", ".join(dropped_names))
        files[f"invivo_fov_in_jrc_{tag}.nii.gz"] = f"Trimmed meanbrain brain mask warped into JRC with init {init} (NN)."
        files[f"jrc_mask_neuropil_inclusion_{tag}.csv"] = f"Per-neuropil fraction inside the in-vivo FOV (init {init}), kept flag, OL flag."
        files[f"qc_step3_masks_{tag}_cor.png"] = (f"Init {init}: JRC with in-vivo FOV (yellow), withOL mask (cyan) and "
                                                 "noOL mask (magenta) at 6 planes; L/R from JRC label names.")
        qc(fix, fov, o(f"jrc_mask_withOL_{tag}.nii.gz"), o(f"jrc_mask_noOL_{tag}.nii.gz"),
           o(f"qc_step3_masks_{tag}_cor.png"), tags, init)
        notes = [n for n in notes if not n.startswith(f"{init}:")]
        notes.append(f"{init}: dropped by the {P['min_inside_frac']} rule (fraction inside in-vivo FOV): "
                     f"{', '.join(dropped_names) or 'none'}; force-included into withOL anyway: "
                     f"{', '.join(names[i] for i in forced) or 'none'}.")
        print(f"{init}: force-included into withOL:", ", ".join(names[i] for i in forced))
        params[f"result_{tag}"] = dict(init=init, dropped=[names[i] for i in dropped],
                                       forced_into_withOL=[names[i] for i in forced], **res)
    notes = [n for n in notes if not n.startswith("noOL removes")] + [
        "noOL removes MED, LO, LP (both sides) and unnamed ids 2/52 (an OL-adjacent mirror pair, probably the "
        "accessory medulla). Crop padding 50 vox at 2 um is ~100 um, so the crop is close to the full JRC."]
    C.update_manifest(out, "step3_metric_mask", params=params, files=files, notes=notes)


def qc(fix, fov, p_with, p_no, path, tags, init):
    fa = C._norm(fix.numpy())
    mw = ants.image_read(p_with).numpy()
    mn = ants.image_read(p_no).numpy()
    zs = [int(round(f * (fix.shape[2] - 1))) for f in (0.15, 0.29, 0.43, 0.57, 0.71, 0.85)]
    fig, axs = plt.subplots(1, len(zs), figsize=(3.3 * len(zs), 2.6))
    for ax, z in zip(axs, zs):
        ax.imshow(C.take(fa, "cor", z), cmap="gray", vmin=0, vmax=1)
        for m, col in ((fov, "yellow"), (mw, "cyan"), (mn, "magenta")):
            sl = C.take(m.astype(float), "cor", z)
            if sl.any():
                ax.contour(sl, [0.5], colors=col, linewidths=0.8)
        C.annotate_lr(ax, tags, f"{init} axis2={z}")
        ax.axis("off")
    fig.suptitle(f"Step 3 masks ({init}): yellow = in-vivo FOV, cyan = withOL, magenta = noOL", color="white")
    C.save_fig(fig, path)


if __name__ == "__main__":
    main()
