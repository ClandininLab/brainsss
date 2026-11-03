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
    reg = C.register(old, ours, type_of_transform="Affine", random_seed=P["random_seed"], outprefix=tmp)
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
    C.update_manifest(out, "step9_old_fda_repro", params=res, inputs={"old_fda_in_jrc": {
        "path": cfg["old_fda_in_jrc"],
        "WARNING": "stored A-P REVERSED relative to the raw JRC2018F array (axis2 flipped; header is identity / 1 um "
                   "and says nothing). The lab code flips it on load; do NOT compare it raw. Use "
                   "old_fda_in_jrc_2um_stripped.nii.gz (flipped back into JRC order).",
        "note": cfg.get("old_fda_note", "")}}, files={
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
    zs = level_planes(lab_j, low_index_is_anterior=True)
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


# --------------------------------------------------------------------------- part score
REGIONS = {"AL": [24, 70], "MB lobes": [17, 18, 19, 64, 65, 66], "EB": [23], "FB": [26], "PB": [6],
           "MED": [25, 71], "LO": [3, 53], "LP": [22, 69]}
CENTRAL, OPTIC = ["AL", "MB lobes", "EB", "FB", "PB"], ["MED", "LO", "LP"]


def edge_scores(arr, support, lab, brain, sigma=1.0, erode_vox=3):
    """Outline edge score (as step5_qc.edge_alignment, in JRC space): mean gradient magnitude of the image on each
    region's JRC-label boundary / mean over the brain. Only voxels >= erode_vox inside the image's valid support
    count (so the FOV border is not scored as an edge); 'cover' = fraction of the boundary that is scored.
    Central / optic = pooled boundary voxels of their regions."""
    from scipy import ndimage as ndi
    g = ndi.gaussian_gradient_magnitude(arr.astype(np.float32), sigma)
    sup = ndi.binary_erosion(support, iterations=erode_vox)
    base = g[brain & sup].mean()
    res, pooled = {}, {"central": [], "optic": []}
    for nm, ids in REGIONS.items():
        m = np.isin(lab, ids)
        b = m & ~ndi.binary_erosion(m)
        bv = b & sup
        cover = float(bv.sum() / b.sum())
        res[nm] = {"score": round(float(g[bv].mean() / base), 3) if bv.sum() >= 30 else None, "cover": round(cover, 3)}
        pooled["central" if nm in CENTRAL else "optic"].append(g[bv])
    for k, v in pooled.items():
        v = np.concatenate(v)
        res[k] = {"score": round(float(v.mean() / base), 3) if v.size >= 30 else None, "cover": None}
    return res


def edge_peak(arr, support, lab, brain, shift_vox=3, sigma=1.0, erode_vox=3):
    """Alignment-specific control: score with the labels in place / mean score with the labels shifted by +-shift_vox
    along each axis (6 shifts). Cancels the image's overall edge content; > 1 means the outlines sit on edges better
    where they are than nearby, i.e. the alignment is at an edge optimum."""
    base = edge_scores(arr, support, lab, brain, sigma, erode_vox)
    shifted = []
    for ax in range(3):
        for s in (-shift_vox, shift_vox):
            shifted.append(edge_scores(arr, support, np.roll(lab, s, axis=ax), brain, sigma, erode_vox))
    out = {}
    for k, v in base.items():
        vals = [d[k]["score"] for d in shifted if d[k]["score"] is not None]
        out[k] = round(v["score"] / np.mean(vals), 3) if v["score"] is not None and vals else None
    return out


def new_in_jrc(cfg, fix, o, run):
    """Our meanbrain (stripped, no CLAHE) and its valid-FOV mask warped into JRC with Composite_<run>.h5."""
    mb = ants.image_read(o("meanbrain_2um_stripped.nii.gz"))
    valid = mb.new_image_like((mb.numpy() > 0).astype(np.float32))
    comp = o(f"Composite_{run}.h5")
    w = ants.apply_transforms(fix, mb, [comp])
    v = ants.apply_transforms(fix, valid, [comp], interpolator="nearestNeighbor").numpy() > 0.5
    return w, v


def score(cfg, P, out, o):
    import csv
    run = P.get("run") or C.chosen_run(out)
    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    lab = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz")).numpy().astype(np.uint8)
    brain = ants.image_read(o("jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    old = ants.image_read(o("old_fda_in_jrc_2um_stripped.nii.gz"))       # flipped-back copy (repro)
    new, new_sup = new_in_jrc(cfg, fix, o, run)
    C.write(new, o(f"meanbrain_raw_in_jrc_syn_{run}.nii.gz"))
    old_sup = old.numpy() > 0
    imgs = {"old": (old, old_sup), "new": (new, new_sup), "jrc_ref": (fix, np.ones_like(brain))}
    res = {}
    for nm, (img, sup) in imgs.items():
        res[f"{nm}_raw"] = edge_scores(img.numpy(), sup, lab, brain)
        res[f"{nm}_peak"] = edge_peak(img.numpy(), sup, lab, brain)
        if nm != "jrc_ref":
            res[f"{nm}_clahe"] = edge_scores(C.clahe(img, 10.0, 0.02)[0].numpy(), sup, lab, brain)
    rows = []
    for r in list(REGIONS) + ["central", "optic"]:
        rows.append({"region": r, "old_affine": res["old_raw"][r]["score"], "new_affine_syn": res["new_raw"][r]["score"],
                     "old_clahe": res["old_clahe"][r]["score"], "new_clahe": res["new_clahe"][r]["score"],
                     "jrc_self": res["jrc_ref_raw"][r]["score"],
                     "old_peak": res["old_peak"][r], "new_peak": res["new_peak"][r], "jrc_self_peak": res["jrc_ref_peak"][r],
                     "cover_old": res["old_raw"][r]["cover"], "cover_new": res["new_raw"][r]["cover"]})
    with open(o("old_vs_new_edge_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(o("old_vs_new_edge_scores.json"), "w") as f:
        json.dump(res, f, indent=2)
    for r in rows:
        print(r)
    C.update_manifest(out, "step10_old_vs_new_score", params={"run": run, "regions": REGIONS, "sigma_vox": 1.0,
                                                              "support_erode_vox": 3, "table": rows},
                      files={"old_vs_new_edge_scores.csv": "Per region and pooled central/optic: outline edge score of the "
                                                           "JRC labels on old FDA-in-JRC vs new meanbrain-in-JRC (raw and "
                                                           "CLAHE-both), JRC self-score as ceiling, boundary coverage.",
                             "old_vs_new_edge_scores.json": "Same, full detail.",
                             f"meanbrain_raw_in_jrc_syn_{run}.nii.gz": f"Stripped meanbrain (no CLAHE) warped into JRC "
                                                                        f"with Composite_{run}.h5 (scored image)."},
                      notes=["Old = lab FDA (luke) in JRC, affine only (Brezovec). New = YS300YS500 meanbrain via the "
                             f"{run} bridge, affine + SyN; SyN can bend the image onto the label edges, so the comparison "
                             "favours the new bridge by construction.",
                             "Edge score = mean gradient magnitude (sigma 1 voxel) on a region's JRC-label boundary / mean "
                             "in the JRC brain mask, both restricted to voxels >= 3 voxels inside the image's valid FOV. "
                             ">1 = outlines sit on edges. Raw images scored as is; CLAHE variant applies the same CLAHE "
                             "(10 um, clip 0.02) to both. jrc_self = JRC2018F scored against its own labels (ceiling).",
                             "The raw edge score also measures how sharp each image is (luke vs the nSyb meanbrain), not "
                             "only alignment. *_peak = score with the labels in place / mean score with the labels "
                             "shifted +-3 voxels (6 um) along each axis: cancels the image's edge content; >1 = the "
                             "outlines sit at a local edge optimum. Use the peak columns to compare alignment.",
                             "Different images (luke vs nSyb-tdTomato meanbrain, different contrast/depth fall-off) limit "
                             "the comparison; use it as a relative indication, not a validation."])


# --------------------------------------------------------------------------- part slide
def slide(cfg, P, out, o):
    from matplotlib import patheffects as pe  # noqa: F401
    from slide_figure import GROUPS as G, SHOW, outlines
    run = P.get("run") or C.chosen_run(out)
    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    lab = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz")).numpy().astype(np.uint8)
    jm = ants.image_read(o("jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    old = ants.image_read(o("old_fda_in_jrc_2um_stripped.nii.gz"))
    new = ants.image_read(o(f"meanbrain_raw_in_jrc_syn_{run}.nii.gz"))
    # same display processing for both: CLAHE (10 um, clip 0.02) in JRC space, then per-panel contrast
    oa, na = C.clahe(old, 10.0, 0.02)[0].numpy(), C.clahe(new, 10.0, 0.02)[0].numpy()
    mirror = json.load(open(o("params_step1.json")))["labels"]["jrc_axis0_toward_by_labels"] == "L"
    zs = level_planes(lab, low_index_is_anterior=True)
    bb = bbox2(jm)
    w, h = bb[0].stop - bb[0].start, bb[1].stop - bb[1].start
    fig = plt.figure(figsize=(26, 26 / 4 * 2 * h / w + 2.6), facecolor="black")
    gs = fig.add_gridspec(2, 4, hspace=0.10, wspace=0.03, left=0.045, right=0.995, top=0.88, bottom=0.10)
    rows = [("Old FDA\n(affine)", oa), ("New template\n(affine+SyN)", na)]
    for r, (rname, arr) in enumerate(rows):
        for c, (name, z) in enumerate(zs):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(panel(arr, z, bb, mirror, norm=True), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            outlines(ax, panel(lab, z, bb, mirror))
            tags(ax, "L", "R")
            if r == 0:
                ax.set_title(f"{name} level", color="white", fontsize=20, pad=6)
            if c == 0:
                ax.text(-0.03, 0.5, rname, transform=ax.transAxes, rotation=90, color="white", fontsize=17,
                        ha="right", va="center")
            ax.axis("off")
    fig.suptitle("Old FDA (affine) vs new-line template (affine+SyN) in JRC2018F", color="white", fontsize=28, y=0.985)
    handles = [plt.matplotlib.lines.Line2D([], [], color=G[g][1], lw=4, label=g) for g in SHOW]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor="white", fontsize=16,
               handlelength=1.6, columnspacing=1.4)
    fig.text(0.995, 0.01, "JRC2018F label outlines; both images CLAHE-processed identically in JRC space",
             color="#aaaaaa", fontsize=12, ha="right", va="bottom")
    png, pdf = o("slide_old_vs_new_FDA.png"), o("slide_old_vs_new_FDA.pdf")
    fig.savefig(png, dpi=200, facecolor="black")
    fig.savefig(pdf, facecolor="black")
    plt.close(fig)
    C.update_manifest(out, "step11_slide_old_vs_new", params={"run": run, "planes_jrc_axis2": zs},
                      files={"slide_old_vs_new_FDA.png": "Slide: old FDA-in-JRC (top, affine) vs new meanbrain-in-JRC "
                                                         f"({run}, affine+SyN, bottom) with the same JRC outlines at the "
                                                         "AL / MB lobes / EB-FB / LO-LP levels; fly's left on the left.",
                             "slide_old_vs_new_FDA.pdf": "Same as PDF."},
                      notes=["Both rows: CLAHE (10 um, clip 0.02) applied in JRC space, per-panel contrast; JRC "
                             "row mirrored for display (fly's left on the left)."])
    print(png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--part", required=True, choices=["repro", "score", "slide"])
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("old_fda", {}))
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    {"repro": repro, "score": score, "slide": slide}[a.part](cfg, P, out, o)


if __name__ == "__main__":
    main()
