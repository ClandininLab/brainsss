"""Phase 1b: compose meanbrain -> FDA (sweep run, default r18_flow5) -> JRC2018F (published BIFROST bridge, lobe mask
on) and compare with the old FDA (published bridge) and with the direct bridge (cfg compare_bridge_run).

    python compose_fda_route.py --config config_local.json [--run r18_flow5]

Chain (point maps; every image is resampled once from its own native grid):
  JRC point p --BIFROST forward (bifrost_map.py)--> FDA point x --sweep run [Warp, affine]--> meanbrain point m
  meanbrain point m --sweep run [affine^-1, InverseWarp]--> FDA point x --BIFROST inverse--> JRC point p
The sweep-run maps are evaluated as coordinate images (meanbrain / FDA physical coordinates warped by ANTs onto the
other grid, linear interpolation = exact for a linear coordinate function, validity from a warped ones image).
Outputs in <compose_outdir>/:
  meanbrain_{raw,depthnorm}_in_jrc_via_fda_<run>.nii.gz       (JRC2018F 2 um, header-stripped)
  meanbrain_depthnorm_in_jrc_bridge_<bridge>.nii.gz            (direct bridge, same display input)
  jrc_labels_in_meanbrain_via_fda_<run>.nii.gz                (meanbrain 2 um frame, nearest)
  labels_dice_fda_route_vs_bridge.csv                          (per label, both label maps on the meanbrain)
  offsets_three_rows.csv / offsets_three_rows.md              (per-region NCC offsets vs JRC2018F, JRC space)
  compare_<level>.png                                          (rows: JRC2018F, a old FDA, b FDA route, c bridge)
  compose_summary.json                                         (checks: map accuracy, inverse consistency, r)
"""
import argparse
import csv
import json
import os
import sys
import time

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage import feature

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import sweep_runs as SR  # noqa: E402
from bifrost_map import BifrostMap  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROWS = ("a", "b", "c")
ROW_TITLE = {"ref": "JRC2018F (reference)", "a": "(a) old FDA via published BIFROST bridge",
             "b": "(b) meanbrain via FDA route ({run} + BIFROST)", "c": "(c) meanbrain via direct bridge ({bridge})"}
# level name, plane from the centroid of these labels (mean z), zoom box from the bbox of these labels in the plane
LEVELS = [("MB lobes", ["MB_ML_L", "MB_ML_R"], ["MB_ML_L", "MB_ML_R", "MB_VL_L", "MB_VL_R"], 10),
          ("EB-FB", ["EB", "FB"], ["EB", "FB"], 22),
          ("AL", ["AL_L", "AL_R"], ["AL_L", "AL_R"], 8),
          ("PB", ["PB"], ["PB"], 22),
          ("LO-LP", ["LP_L"], ["LO_L", "LP_L", "MED_L"], 6)]


def coord_image(img):
    """Three images holding the physical x/y/z coordinate (um) of every voxel of img (header-stripped)."""
    idx = np.indices(img.shape).astype(np.float32) * np.float32(img.spacing[0])
    return [img.new_image_like(idx[k]) for k in range(3)]


def warp_coords(fixed, moving, tl, inv=None):
    """Physical point on `moving` for every voxel of `fixed` under transform list tl (ANTs pull-back), + validity."""
    kw = {} if inv is None else {"whichtoinvert": inv}
    xs = [ants.apply_transforms(fixed, c, transformlist=tl, interpolator="linear", **kw).numpy()
          for c in coord_image(moving)]
    ones = moving.new_image_like(np.ones(moving.shape, np.float32))
    valid = ants.apply_transforms(fixed, ones, transformlist=tl, interpolator="linear", **kw).numpy() > 0.999
    return np.stack(xs, -1), valid


def sample(arr, pts_um, sp, order=1):
    return ndi.map_coordinates(arr, (pts_um / sp).T, order=order, mode="constant", cval=0.0, prefilter=False)


def disp_norm(a, mask, sigma_vox=10.0):
    """Per-image display normalisation: divide by the local (masked) mean, then percentiles within the mask.
    Evens out depth/optic-lobe dimming so every row is judged at its own best contrast."""
    m = mask.astype(np.float32)
    loc = ndi.gaussian_filter(a * m, sigma_vox) / np.maximum(ndi.gaussian_filter(m, sigma_vox), 1e-3)
    r = a / np.maximum(loc, np.percentile(a[mask], 5) + 1e-6)
    lo, hi = np.percentile(r[mask], (1, 99.5))
    return np.clip((r - lo) / (hi - lo + 1e-9), 0, 1)


def stretch(a2, box):
    y0, y1, x0, x1 = box
    v = a2[y0:y1, x0:x1]
    lo, hi = np.percentile(v[v > 0] if (v > 0).any() else v, (1, 99.5))
    return np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)


def figure_level(name, z, box, imgs, lab2d, edges, out_png, titles, ids_in_plane):
    kinds = ["ref"] + list(ROWS)
    y0, y1, x0, x1 = box
    asp = (y1 - y0) / (x1 - x0)
    H, W = lab2d.shape
    fig = plt.figure(figsize=(4 * 5.2, len(kinds) * max(3.4, 5.2 * asp) + 1.0), facecolor="black")
    gs = fig.add_gridspec(len(kinds), 4, width_ratios=[1.0, 1.0, 1.0, 1.0])
    ref_zoom = stretch(imgs["ref"], box)
    ext = (-0.5, x1 - x0 - 0.5, y1 - y0 - 0.5, -0.5)
    for r, k in enumerate(kinds):
        a2 = imgs[k]
        # col 0: full section with JRC label outlines and the zoom box
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(a2, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        for i in ids_in_plane:
            ax.contour(lab2d == i, levels=[0.5], colors="yellow", linewidths=0.5)
        ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1.0))
        ax.set_title(titles[k], color="white", fontsize=10, loc="left")
        ax.text(0.01, 0.97, "L", transform=ax.transAxes, color="yellow", va="top", fontweight="bold")
        ax.text(0.99, 0.97, "R", transform=ax.transAxes, color="yellow", va="top", ha="right", fontweight="bold")
        ax.axis("off")
        z2 = stretch(a2, box)
        # col 1: zoom, JRC label outlines
        ax = fig.add_subplot(gs[r, 1])
        ax.imshow(z2, cmap="gray", vmin=0, vmax=1, interpolation="bilinear", extent=ext)
        lz = lab2d[y0:y1, x0:x1]
        for i in ids_in_plane:
            if (lz == i).any():
                ax.contour(lz == i, levels=[0.5], colors="yellow", linewidths=0.9)
        ax.set_title("zoom: JRC neuropil outlines", color="white", fontsize=9)
        ax.axis("off")
        # col 2: zoom, JRC2018F template edges on the image
        ax = fig.add_subplot(gs[r, 2])
        ax.imshow(z2, cmap="gray", vmin=0, vmax=1, interpolation="bilinear", extent=ext)
        e = edges[y0:y1, x0:x1]
        rgba = np.zeros(e.shape + (4,), np.float32)
        rgba[e] = (0.0, 1.0, 1.0, 0.85)
        ax.imshow(rgba, interpolation="nearest", extent=ext)
        ax.set_title("zoom: JRC2018F edges (cyan)", color="white", fontsize=9)
        ax.axis("off")
        # col 3: zoom checkerboard vs JRC2018F (16 um tiles)
        ax = fig.add_subplot(gs[r, 3])
        t = 8
        yy, xx = np.indices(z2.shape)
        chk = ((yy // t + xx // t) % 2).astype(bool)
        cb = np.where(chk, ref_zoom, z2)
        ax.imshow(cb, cmap="gray", vmin=0, vmax=1, interpolation="nearest", extent=ext)
        ax.set_title("zoom: checkerboard with JRC2018F (16 um)", color="white", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}: coronal JRC2018F plane {z} ({2 * z} um). Each image normalised separately "
                 f"(local-mean division + percentiles; zooms re-stretched). L/R = fly's left/right; cyan box = zoom",
                 color="white", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=90, facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    run = a.run or cfg["fda_route_run"]
    brun = cfg["compare_bridge_run"]
    base = os.path.dirname(os.path.abspath(a.config))
    absp = lambda k: os.path.normpath(os.path.join(base, cfg[k]))  # noqa: E731
    out = absp("compose_outdir")
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    rd = os.path.join(cfg["outdir"], run)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
    summ = {"run": run, "bridge_run": brun, "bifrost_h5": os.path.basename(cfg["bifrost_h5"]), "lobe_mask": True,
            "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default")}

    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    lab = np.rint(ants.image_read(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(np.int32)
    jmask = ants.image_read(F.bridge(cfg, "jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}
    fda = F.fda_2um(cfg)
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))

    # ---- sweep-run point maps (coordinate images)
    warp, aff = os.path.join(rd, "syn_1Warp.nii.gz"), os.path.join(rd, "affine_stage.mat")
    iwarp = os.path.join(rd, "syn_1InverseWarp.nii.gz")
    f2m, f2m_ok = warp_coords(fda, raw, [warp, aff])                       # FDA voxel -> meanbrain point
    m2f, m2f_ok = warp_coords(raw, fda, [aff, iwarp], inv=[True, False])   # meanbrain voxel -> FDA point
    log("sweep-run coordinate maps done")
    # inverse consistency of the sweep run's maps on the meanbrain brain (Li mask with optic lobes)
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    sel = li & m2f_ok
    xf = m2f[sel]
    back = np.stack([sample(f2m[..., k], xf, 2.0) for k in range(3)], 1)
    mpts = np.argwhere(sel) * 2.0
    rt = np.linalg.norm(back - mpts, axis=1)
    summ["sweep_run_roundtrip_um_on_meanbrain_brain"] = {"median": float(np.median(rt)), "p95": float(np.percentile(rt, 95)),
                                                         "p99": float(np.percentile(rt, 99)), "max": float(rt.max())}
    log(f"sweep run round trip on meanbrain brain: {summ['sweep_run_roundtrip_um_on_meanbrain_brain']}")

    BM = BifrostMap(absp("bifrost_h5"))
    log("BIFROST fields in memory")

    # ---- (b) forward: JRC 2 um voxel -> FDA -> meanbrain
    p = np.indices(jrc.shape).reshape(3, -1).T.astype(np.float64) * 2.0
    x = BM.forward(p, lobe_mask=True)
    ref_map = cfg.get("bifrost_fwd_check")
    if ref_map:
        bv = absp("bifrost_fwd_check")
        x_full = np.asarray(nib.load(os.path.join(bv, "fwd_map_jrc2um_to_fda_um.nii.gz")).dataobj, np.float64).reshape(-1, 3)
        x_nosm = np.load(os.path.join(bv, "fwd_map_nosm_jrc2um_to_fda_um.npy")).astype(np.float64).reshape(-1, 3)
        lm = np.asarray(nib.load(os.path.join(bv, "lobe_mask_in_jrc_2um.nii.gz")).dataobj).reshape(-1) > 0
        x_ref = np.where(lm[:, None], x_nosm, x_full)
        d = np.linalg.norm(x - x_ref, axis=1)[jmask.reshape(-1)]
        summ["bifrost_forward_vs_fullres_um_in_jrc_mask"] = {"median": float(np.median(d)), "p99": float(np.percentile(d, 99)),
                                                             "max": float(d.max())}
        log(f"BIFROST forward (in-memory, lobe mask) vs full-res streaming map: {summ['bifrost_forward_vs_fullres_um_in_jrc_mask']}")
    m = np.stack([sample(f2m[..., k], x, 2.0) for k in range(3)], 1)
    ok = sample(f2m_ok.astype(np.float32), x, 2.0, order=0) > 0.5
    vb = {}
    for nm, img in (("raw", raw), ("depthnorm", dn)):
        v = np.where(ok, sample(img.numpy(), m, 2.0), 0.0).reshape(jrc.shape).astype(np.float32)
        vb[nm] = v
        C.write(jrc.new_image_like(v), o(f"meanbrain_{nm}_in_jrc_via_fda_{run}.nii.gz"))
    summ["fda_route_jrc_mask_covered"] = float(ok.reshape(jrc.shape)[jmask].mean())
    log("(b) meanbrain in JRC via FDA route written")

    # ---- (c) direct bridge, same display input
    comp = F.bridge(cfg, f"Composite_{brun}.h5")
    vc = ants.apply_transforms(jrc, dn, transformlist=[comp]).numpy()
    C.write(jrc.new_image_like(vc), o(f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz"))
    raw_c = ants.apply_transforms(jrc, raw, transformlist=[comp]).numpy()
    ref_c = ants.image_read(F.bridge(cfg, f"meanbrain_raw_in_jrc_syn_{brun}.nii.gz")).numpy()
    summ["bridge_reproduces_stored_raw_r"] = float(np.corrcoef(raw_c[jmask], ref_c[jmask])[0, 1])
    # ---- (a) old FDA via published bridge (full-precision evaluation, lobe mask on)
    va = np.asarray(nib.load(absp("old_fda_in_jrc")).dataobj, np.float32)

    # ---- labels onto the meanbrain: meanbrain voxel -> FDA -> JRC (nearest)
    sel = m2f_ok & (ndi.binary_dilation(li, iterations=6))
    xm = m2f[sel]
    pj, resid = BM.inverse(xm, lobe_mask=True)
    L = np.zeros(raw.shape, np.int32)
    L[sel] = sample(lab.astype(np.float32), pj, 2.0, order=0).astype(np.int32)
    C.write(raw.new_image_like(L.astype(np.float32)), o(f"jrc_labels_in_meanbrain_via_fda_{run}.nii.gz"))
    summ["bifrost_inverse_residual_um"] = {"p99": float(np.percentile(resid, 99)), "max": float(resid.max())}
    # chain round trip on the meanbrain brain: m -> FDA -> JRC -> FDA -> m
    sb = li[sel]
    xb = BM.forward(pj[sb], lobe_mask=True)
    mb = np.stack([sample(f2m[..., k], xb, 2.0) for k in range(3)], 1)
    rt2 = np.linalg.norm(mb - np.argwhere(sel)[sb] * 2.0, axis=1)
    summ["chain_roundtrip_um_on_meanbrain_brain"] = {"median": float(np.median(rt2)), "p95": float(np.percentile(rt2, 95)),
                                                     "p99": float(np.percentile(rt2, 99)), "max": float(rt2.max())}
    log(f"labels pulled onto meanbrain; chain round trip {summ['chain_roundtrip_um_on_meanbrain_brain']}")
    Lb = np.rint(ants.image_read(F.bridge(cfg, cfg["bridge_labels_in_meanbrain"])).numpy()).astype(np.int32)
    with open(o("labels_dice_fda_route_vs_bridge.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "dice", "vox_fda_route", "vox_bridge", "centroid_dist_um"])
        dl = []
        for i in sorted(set(np.unique(L)) | set(np.unique(Lb))):
            if i == 0:
                continue
            A, B = L == i, Lb == i
            dsc = 2 * (A & B).sum() / max(A.sum() + B.sum(), 1)
            cd = (float(np.linalg.norm((np.argwhere(A).mean(0) - np.argwhere(B).mean(0)) * 2.0))
                  if A.any() and B.any() else float("nan"))
            dl.append(dsc)
            w.writerow([i, names.get(i, ""), round(dsc, 4), int(A.sum()), int(B.sum()), round(cd, 1)])
    summ["labels_dice_vs_bridge_mean"] = float(np.mean(dl))

    # ---- offsets and r vs JRC2018F, three rows
    jr = jrc.numpy()
    imgs3 = {"a": va, "b": vb["depthnorm"], "c": vc}
    allrows = []
    for k in ROWS:
        offs = SR.offsets(cfg, jr, imgs3[k])
        rr = float(np.corrcoef(jr[jmask], imgs3[k][jmask])[0, 1])
        summ[f"r_vs_jrc_{k}"] = rr
        for d in offs:
            allrows.append({"row": k, **d})
    with open(o("offsets_three_rows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    regs = [(d["region"], d["side"]) for d in allrows if d["row"] == "a"]
    hdr = ["row", "r vs JRC"] + [f"{g}_{s}" for g, s in regs] + ["median"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for k in ROWS:
        ds = [d for d in allrows if d["row"] == k]
        cells = [f"{d['dist_um']:.0f}{'*' if d['at_edge'] else ''}" for d in ds]
        md.append("| " + " | ".join([ROW_TITLE[k].format(run=run, bridge=brun), f"{summ[f'r_vs_jrc_{k}']:.3f}"] + cells
                                    + [f"{np.median([d['dist_um'] for d in ds]):.1f}"]) + " |")
    open(o("offsets_three_rows.md"), "w").write(
        "NCC offset distance (um) of each row's structure from the JRC2018F patch, in JRC2018F space "
        "(local-normalised images, +/-16 um search, * = at the search edge). Signed components in offsets_three_rows.csv "
        "(+lateral / +ventral / +anterior).\n\n" + "\n".join(md) + "\n")
    log("offsets done")

    # ---- figures
    edges_vol = None
    disp = {"ref": disp_norm(jr, jmask), "a": disp_norm(va, jmask), "b": disp_norm(vb["depthnorm"], jmask),
            "c": disp_norm(vc, jmask)}
    titles = {k: ROW_TITLE[k].format(run=run, bridge=brun) + (f"  r={summ[f'r_vs_jrc_{k}']:.3f}" if k in ROWS else "")
              for k in ROW_TITLE}
    for name, plane_labels, box_labels, pad in LEVELS:
        z = int(round(np.mean([np.argwhere(lab == ids[n])[:, 2].mean() for n in plane_labels])))
        lab2d = SR.view(lab, "coronal", z)
        boxm = np.isin(lab2d, [ids[n] for n in box_labels])
        yy, xx = np.nonzero(boxm)
        H, W = lab2d.shape
        box = (max(yy.min() - pad, 0), min(yy.max() + pad + 1, H), max(xx.min() - pad, 0), min(xx.max() + pad + 1, W))
        jr2 = SR.view(disp["ref"], "coronal", z)
        edges = feature.canny(ndi.zoom(jr2, 1), sigma=1.2, low_threshold=0.08, high_threshold=0.18)
        imgs = {k: SR.view(disp[k], "coronal", z) for k in disp}
        in_plane = [i for i in np.unique(lab2d) if i > 0]
        figure_level(name, z, box, imgs, lab2d, edges, o(f"compare_{name.replace(' ', '_')}.png"), titles, in_plane)
    log("figures done")
    with open(o("compose_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(open(o("offsets_three_rows.md")).read())
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
