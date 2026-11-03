"""Compare the lab's old FDA-in-JRC (luke after Brezovec's z-flip + affine) with our pipeline.

    python old_fda_compare.py --config config_local.json --part repro

repro: is the old FDA-in-JRC (cfg old_fda_in_jrc) reproduced by our route-B step B2 (luke -> JRC affine,
       recomputed from Brezovec's recipe in step 2)? Ours = the B2 moving image (z-flipped luke, NN-resampled to
       256x128x49 voxels, exactly as in her script) warped onto the JRC 2 um grid with the B2 affine (linear, like
       ants' warpedmovout). Reports Pearson r inside the JRC brain mask (old vs ours, and each vs JRC), and the
       residual misalignment: an affine registration of ours onto old, summarised as the displacement it applies
       to JRC brain-mask voxels (um). Writes an overlay figure.
"""
import argparse
import json
import os
import sys

import ants
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from slide_figure import bbox2, level_planes, panel, tags  # noqa: E402

DEFAULTS = {"luke_spacing": [0.65, 0.65, 1.0], "B2_lowres_voxels": [256, 128, 49], "random_seed": 1}


def load_old(cfg, fix, axis2_flipped):
    """Old FDA-in-JRC on the JRC 2 um grid (its header, identity / 1 um, is ignored). The file is stored with axis2
    reversed relative to the JRC array (detected in repro); axis2_flipped=True flips it back into JRC order."""
    arr = np.asarray(nib.load(cfg["old_fda_in_jrc"]).dataobj).squeeze().astype(np.float32)
    if arr.shape != tuple(fix.shape):
        raise SystemExit(f"old FDA shape {arr.shape} != JRC 2 um grid {fix.shape}")
    if axis2_flipped:
        arr = np.ascontiguousarray(arr[:, :, ::-1])
    return fix.new_image_like(arr)


def ours_b2(cfg, fix, P, o):
    larr = np.asarray(nib.load(cfg["luke"]).dataobj).squeeze().astype(np.float32)
    lflip = ants.from_numpy(np.ascontiguousarray(larr[:, :, ::-1]))
    lflip.set_spacing(tuple(P["luke_spacing"]))
    l_low = ants.resample_image(lflip, tuple(P["B2_lowres_voxels"]), use_voxels=True)   # as in her script (NN)
    return C.warp_h(C.read_h(o("B2_luke_zflip_to_jrc_affine_brezovec.txt")), l_low, fix)


def pearson(a, b, m):
    return round(float(np.corrcoef(a[m], b[m])[0, 1]), 4)


def displacement_um(H, mask_img):
    idx = np.argwhere(mask_img.numpy() > 0).astype(float) * np.asarray(mask_img.spacing)
    d = idx @ H[:3, :3].T + H[:3, 3] - idx
    n = np.linalg.norm(d, axis=1)
    return {"mean": round(float(n.mean()), 2), "p95": round(float(np.percentile(n, 95)), 2),
            "max": round(float(n.max()), 2), "mean_vector_um": [round(float(x), 2) for x in d.mean(0)],
            "per_axis_scale": [round(float(x), 4) for x in np.linalg.norm(H[:3, :3], axis=0)]}


def repro(cfg, P, out, o):
    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    jmask = ants.image_read(o("jrc2018f_brainmask_2um.nii.gz"))
    m = jmask.numpy() > 0
    ours = ours_b2(cfg, fix, P, o)
    ua, fa = ours.numpy(), fix.numpy()
    # storage orientation of the old file: test every axis flip against ours
    raw = load_old(cfg, fix, False).numpy()
    flips = {}
    for f in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 0), (1, 1, 1)]:
        a = raw
        for ax, fl in enumerate(f):
            a = np.flip(a, ax) if fl else a
        flips["".join(map(str, f))] = {"vs_ours": pearson(a, ua, m), "vs_jrc": pearson(a, fa, m)}
    best = max(flips, key=lambda k: flips[k]["vs_ours"])
    if best not in ("001", "101"):
        raise SystemExit(f"unexpected storage orientation of the old FDA: {flips}")
    old = load_old(cfg, fix, True)
    C.write(old, o("old_fda_in_jrc_2um_stripped.nii.gz"))
    C.write(ours, o("luke_in_jrc_B2_ours.nii.gz"))
    oa = old.numpy()
    res = {"old_file_storage_flip_test_(axes012)": flips,
           "old_file_axis2_reversed": True,
           "pearson_in_jrc_brainmask": {"old_vs_ours": pearson(oa, ua, m), "old_vs_jrc": pearson(oa, fa, m),
                                        "ours_vs_jrc": pearson(ua, fa, m)},
           "support_dice_(>0)": round(float(2 * ((oa > 0) & (ua > 0)).sum() / ((oa > 0).sum() + (ua > 0).sum())), 4)}
    # residual: affine of ours onto old (fixed = old). H maps old-grid points to ours-grid points.
    tmp = o("_tmp_repro_")
    reg = ants.registration(old, ours, type_of_transform="Affine", random_seed=P["random_seed"], outprefix=tmp)
    H = C.registration_h(reg, ours, old)
    for f in os.listdir(out):
        if f.startswith("_tmp_repro_"):
            os.remove(o(f))
    res["residual_affine_ours_onto_old"] = displacement_um(H, jmask)
    res["pearson_in_jrc_brainmask"]["old_vs_ours_after_residual"] = pearson(oa, reg["warpedmovout"].numpy(), m)
    print(json.dumps(res, indent=2))
    with open(o("old_fda_repro.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig_path = repro_fig(fix, old, ours, o, cfg, res)
    C.update_manifest(out, "step9_old_fda_repro", params=res, files={
        "old_fda_in_jrc_2um_stripped.nii.gz": "Lab's old FDA-in-JRC (input), header-stripped onto the JRC 2 um grid.",
        "luke_in_jrc_B2_ours.nii.gz": "Our B2 (Brezovec recipe, recomputed in step 2) applied to luke.nii: z-flipped, "
                                      "NN-resampled to 256x128x49, affine to JRC 2 um (linear).",
        "old_fda_repro.json": "Pearson r in the JRC brain mask (old vs ours, each vs JRC), >0-support Dice, and the "
                              "residual affine (ours onto old) as voxel displacement in um.",
        os.path.basename(fig_path): "Old FDA-in-JRC (green) vs our B2 luke-in-JRC (magenta) at the AL / MB lobes / "
                                    "EB / LP levels, plus horizontal and sagittal views."},
        notes=["The old file is stored with axis2 reversed relative to the JRC2018F 2 um array (its header is "
               "identity, so nothing says so): as stored it correlates r~0.03 with JRC; flipped along axis2 it "
               "matches ours and JRC. old_fda_in_jrc_2um_stripped.nii.gz is the flipped (JRC-ordered) copy. "
               "x cannot be decided this way (luke is near-symmetric: x-flipped scores are within 0.001).",
               "Our luke input is luke.nii; her script used 20210310_luke_exp_thresh.nii (thresholded version), so "
               "intensities differ even with identical geometry. The residual affine measures geometry only.",
               "Her fixed image was JRC2018_FEMALE_38um_iso_16bit resampled to 2 um; ours is "
               "JRC2018_FEMALE_2um_iso.nii.gz (same grid shape)."])


def repro_fig(fix, old, ours, o, cfg, res):
    lab_j = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz")).numpy().astype(np.uint8)
    jm = ants.image_read(o("jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    mirror = json.load(open(o("params_step1.json")))["labels"]["jrc_axis0_toward_by_labels"] == "L"
    zs = level_planes(lab_j, ascending_is_anterior=True)
    bb = bbox2(jm)
    oa, ua = old.numpy(), ours.numpy()
    fig = plt.figure(figsize=(26, 9.6), facecolor="black")
    gs = fig.add_gridspec(2, 4, hspace=0.12, wspace=0.03, left=0.01, right=0.99, top=0.88, bottom=0.04)
    for c, (name, z) in enumerate(zs):
        ax = fig.add_subplot(gs[0, c])
        g, mg = panel(oa, z, bb, mirror, norm=True), panel(ua, z, bb, mirror, norm=True)
        ax.imshow(np.stack([mg, g, mg], -1), interpolation="bilinear")
        tags(ax, "L", "R")
        ax.set_title(f"{name} level (JRC axis2={z})", color="white", fontsize=18)
        ax.axis("off")
    # horizontal (through AL level dorsoventral middle) and sagittal (midline and through the right MED)
    yi = int(np.argwhere(jm)[:, 1].mean())
    xm = int(np.argwhere(jm)[:, 0].mean())
    views = [("horizontal (axis1=%d), anterior up" % yi, lambda a: a[bb[0], yi, :].T),
             ("sagittal midline (axis0=%d), anterior left" % xm, lambda a: a[xm, bb[1], :]),
             ("sagittal through optic lobe (axis0=%d)" % (bb[0].start + 30), lambda a: a[bb[0].start + 30, bb[1], :])]
    for c, (title, f) in enumerate(views):
        ax = fig.add_subplot(gs[1, c])
        g, mg = C._norm(f(oa), (1, 99.7)), C._norm(f(ua), (1, 99.7))
        if c == 0 and mirror:
            g, mg = g[:, ::-1], mg[:, ::-1]
        ax.imshow(np.stack([mg, g, mg], -1), interpolation="bilinear", aspect="equal")
        if c == 0:
            tags(ax, "L", "R")
        ax.set_title(title, color="white", fontsize=16)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, 3])
    ax.axis("off")
    r, d = res["pearson_in_jrc_brainmask"], res["residual_affine_ours_onto_old"]
    txt = (f"Pearson r in JRC brain mask\n  old vs ours: {r['old_vs_ours']}\n  after residual affine: "
           f"{r['old_vs_ours_after_residual']}\n  old vs JRC: {r['old_vs_jrc']}\n  ours vs JRC: {r['ours_vs_jrc']}\n\n"
           f"Residual misalignment (ours->old)\n  mean {d['mean']} um, p95 {d['p95']} um\n"
           f"  scale {d['per_axis_scale']}")
    ax.text(0.02, 0.95, txt, color="white", fontsize=16, va="top", family="monospace", transform=ax.transAxes)
    fig.suptitle("Reproduction check: old FDA in JRC (green) vs our B2 luke in JRC (magenta); white = overlap",
                 color="white", fontsize=22, y=0.98)
    p = o("qc_old_fda_repro.png")
    fig.savefig(p, dpi=110, facecolor="black")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--part", required=True, choices=["repro"])
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("old_fda", {}))
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    {"repro": repro}[a.part](cfg, P, out, o)


if __name__ == "__main__":
    main()
