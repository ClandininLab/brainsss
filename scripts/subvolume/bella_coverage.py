"""
bella_coverage.py -- which of Bella's superclusters fall inside a fly's subvolume footprint in the FDA (step4_fda output).

Frames:
  Bella's id map ..... ids 1..2*OFF on the published-FDA 2 um grid (314 x 146 x 91; z as the published FDA, which fits
                       her labels: Dice with FDA tissue 0.72 as-is vs 0.48 z-flipped on fly_009_new's check). Twins k and
                       k + OFF are exact mirror images across x (the map is symmetric), split at x = 157 ([157:] += OFF).
  our footprint ...... brainsss's template frame (20220301_luke_2_jfrc_affine_zflip_2umiso = the published FDA with z
                       reversed: corr 0.94 vs 0.17 as-is). --flip-z (default on) applies that z reversal to the id map.
  left / right ....... cannot be read from the data: the FDA template is L/R-symmetric by construction
                       (docs/refs/brezovec_fda_recipe.md:22) and so is Bella's map. Columns follow Bella's convention
                       (ids <= OFF = left, x <= 156). --flip-x mirrors the map instead (then her "left" ids land on the high
                       x side). The JRC side check (--jrc-labels) records which JRC2018F side (_L / _R) each half falls in,
                       in the published-FDA frame; fda_common.py:4 gives published FDA axis 0 -> fly's left.

Orientation tests (recorded in coverage.json): label mask vs template tissue (Otsu) Dice for all 8 axis flips; twin
mirror symmetry; with --fda-ref, template vs published FDA correlation for the 8 flips and Bella vs FDA tissue Dice.

Coverage, per supercluster (background ids excluded): voxels; on template tissue (> 0); inside the footprint; inside
footprint and tissue; inside the footprint eroded by --erode-vox voxels (edge sensitivity). Pairs (k, k + OFF) side by
side, sorted by the pair's mean % inside the footprint, then by voxels inside. Region per supercluster (with --jrc-labels
and --jrc-names): the JRC2018F neuropil labels in published-FDA space (1 um) sampled by nearest neighbour on Bella's grid
through the two headers (--fda-ref gives the 2 um grid's header); top 3 labels with % of the supercluster.

Outputs (<out>): coverage.csv, coverage.json, pmc_overlay.png, bella_coverage.log.

Usage (all paths are arguments):
  ~/.venvs/jrc_bridge/bin/python scripts/subvolume/bella_coverage.py --ids subvolume_work/bella/bella_SC_ids_FDA.npy \
      --footprint subvolume_work/fly_009_new/step4_fda/anat0_footprint_in_FDA.nii \
      --template subvolume_work/fda/20220301_luke_2_jfrc_affine_zflip_2umiso.nii --out subvolume_work/fly_009_new/step5_bella \
      --fda-ref jrc_bridge_work/meanbrain_to_FDA_sweep/fda_2um_blockavg.nii.gz \
      --jrc-labels jrc_bridge_work/bifrost_verify/jrc_labels_in_fda_space_1um_lobemask.nii.gz \
      --jrc-names jrc_bridge_work/inputs/jrc2018f_neuropil_label_names.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_erosion
from skimage.filters import threshold_otsu

PAIR_COLOURS = ([0.95, 0.15, 0.15], [1.0, 0.6, 0.0], [0.85, 0.2, 0.95])
FLIPS = [(fx, fy, fz) for fx in (0, 1) for fy in (0, 1) for fz in (0, 1)]


class Log:
    def __init__(self, path):
        self.fh = open(str(path), "w", encoding="utf-8")

    def __call__(self, msg=""):
        line = "[{}] {}".format(time.strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def flip(a, fx, fy, fz):
    return a[::(-1 if fx else 1), ::(-1 if fy else 1), ::(-1 if fz else 1)]


def dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def dump(obj, path):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        return o
    with open(str(path), "w", encoding="utf-8") as fh:
        json.dump(conv(obj), fh, indent=1)


def jrc_on_grid(labels_path, ref_path, shape):
    """JRC labels (any grid, header in world mm/um) sampled by nearest neighbour at the voxel centres of the ref grid."""
    li, ri = nib.load(str(labels_path)), nib.load(str(ref_path))
    if tuple(ri.shape[:3]) != tuple(shape):
        raise ValueError("--fda-ref shape {} != id map {}".format(ri.shape[:3], shape))
    L = np.asarray(li.dataobj).astype(np.int32)
    M = np.linalg.inv(li.affine) @ ri.affine
    I = np.indices(shape).reshape(3, -1)
    q = np.rint(M[:3, :3] @ I + M[:3, 3:]).astype(int)
    ok = np.all((q >= 0) & (q < np.array(L.shape)[:, None]), 0)
    J = np.zeros(I.shape[1], np.int32)
    J[ok] = L[q[0, ok], q[1, ok], q[2, ok]]
    return J.reshape(shape), M


def figure(t, foot, I, pairs, names, planes, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    def norm(a):
        v = a[a > 0]
        lo, hi = np.percentile(v, [0.5, 99.5]) if v.size > 10 else (0, 1)
        return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)

    xs, ys = np.where(foot.any(axis=(1, 2)))[0], np.where(foot.any(axis=(0, 2)))[0]
    cx = slice(max(xs[0] - 10, 0), min(xs[-1] + 11, t.shape[0]))
    cy = slice(max(ys[0] - 10, 0), min(ys[-1] + 11, t.shape[1]))
    fig, axs = plt.subplots(len(planes), 2, figsize=(17, 4.4 * len(planes)),
                            gridspec_kw=dict(width_ratios=[t.shape[0], cx.stop - cx.start]))
    for r, (z, why) in enumerate(planes):
        A = norm(t[:, :, z])
        rgb = np.stack([A, A, A], -1)
        for (a, b), col in zip(pairs, PAIR_COLOURS):
            for k in (a, b):
                m = I[:, :, z] == k
                rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(col)
        for c, (sx, sy) in enumerate(((slice(None), slice(None)), (cx, cy))):
            ax = axs[r, c]
            sub = rgb[sx, sy]
            x0, y0 = (sx.start or 0), (sy.start or 0)
            ext = (x0 * 2, (x0 + sub.shape[0]) * 2, (y0 + sub.shape[1]) * 2, y0 * 2)
            ax.imshow(np.transpose(sub, (1, 0, 2)), origin="upper", extent=ext, interpolation="nearest")
            F = foot[sx, sy, z]
            if F.any():
                X, Y = np.meshgrid((np.arange(F.shape[0]) + x0 + 0.5) * 2, (np.arange(F.shape[1]) + y0 + 0.5) * 2)
                ax.contour(X, Y, F.T.astype(float), levels=[0.5], colors="yellow", linewidths=1.0)
            ax.axvline(157 * 2, color="w", lw=0.6, ls=":")
            ax.set_title("FDA plane {} (z {} um){}: footprint (yellow), PMC pieces; dotted = x 157".format(
                z, 2 * z, " - " + why if c == 0 else " (crop)"), fontsize=9)
            ax.tick_params(labelsize=7)
            if c == 0:
                ax.set_xlabel("FDA axis 0 (um); ids <= 250 left of the dotted line (Bella: left)", fontsize=8)
    handles = [Patch(color=col, label="{} / {}  {}".format(a, b, names.get((a, b), ""))) for (a, b), col in zip(pairs, PAIR_COLOURS)]
    fig.legend(handles=handles, loc="upper right", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.9, 0.97))
    fig.savefig(str(path), dpi=95)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", required=True, type=Path, help="Bella's supercluster id map (.npy, published-FDA grid)")
    ap.add_argument("--footprint", required=True, type=Path, help="step4_fda anat0_footprint_in_FDA.nii")
    ap.add_argument("--template", required=True, type=Path, help="the template step 4 used (brainsss meanbrain)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--flip-z", dest="flip_z", action="store_true", default=True, help="(default) reverse z of the id map")
    ap.add_argument("--no-flip-z", dest="flip_z", action="store_false")
    ap.add_argument("--flip-x", action="store_true", help="also mirror the id map in x (default off: Bella's L/R)")
    ap.add_argument("--offset", type=int, default=250, help="twin offset (k, k + offset)")
    ap.add_argument("--background", type=int, nargs="+", default=[140, 390])
    ap.add_argument("--pmc", default="77,185,227", help="PMC ids on the <= offset side (twins = + offset)")
    ap.add_argument("--erode-vox", type=int, default=2)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--fda-ref", type=Path, default=None, help="published FDA on the id map's 2 um grid (header + image)")
    ap.add_argument("--jrc-labels", type=Path, default=None, help="JRC2018F labels in published-FDA space")
    ap.add_argument("--jrc-names", type=Path, default=None, help="CSV with id,name")
    ap.add_argument("--fly", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = Log(a.out / "bella_coverage.log")
    off = a.offset
    res = dict(inputs={k: (str(v) if v is not None else None) for k, v in vars(a).items()})

    ids0 = np.load(str(a.ids), allow_pickle=False)
    t = np.asarray(nib.load(str(a.template)).dataobj, np.float32).squeeze()
    foot = np.asarray(nib.load(str(a.footprint)).dataobj).squeeze() > 0
    if not (ids0.shape == t.shape == foot.shape):
        raise ValueError("shapes differ: ids {}, template {}, footprint {}".format(ids0.shape, t.shape, foot.shape))
    bg = set(a.background)
    lab0 = ~np.isin(ids0, list(bg))
    all_ids = [int(k) for k in np.unique(ids0) if int(k) not in bg]
    log("ids {} {} ({} superclusters, background {}); template / footprint {}; flip z {}, flip x {}".format(
        ids0.shape, ids0.dtype, len(all_ids), sorted(bg), t.shape, a.flip_z, a.flip_x))

    # ---- orientation tests
    tm = t > threshold_otsu(t[t > 0])
    o = dict(dice_labels_vs_template_tissue={"x{}y{}z{}".format(*f): dice(flip(lab0, *f), tm) for f in FLIPS})
    chosen = (int(a.flip_x), 0, int(a.flip_z))
    I = flip(ids0, *chosen)
    lab = ~np.isin(I, list(bg))
    o["chosen"] = "x{}y{}z{}".format(*chosen)
    o["chosen_labels_on_template_gt0"] = float((t[lab] > 0).mean())
    o["chosen_template_tissue_labelled"] = float(lab[tm].mean())
    xlo = np.argwhere(lab0 & (ids0 <= off))[:, 0]
    xhi = np.argwhere(lab0 & (ids0 > off))[:, 0]
    o["bella_frame_x_range_ids_le_offset"] = [int(xlo.min()), int(xlo.max())]
    o["bella_frame_x_range_ids_gt_offset"] = [int(xhi.min()), int(xhi.max())]
    mir = ids0[::-1]
    tw = [dice(ids0 == k, mir == k + off) for k in all_ids if k <= off and (k + off) in all_ids]
    o["twin_mirror_dice"] = dict(median=float(np.median(tw)), min=float(np.min(tw)), n=len(tw))
    log("orientation: Dice label mask vs template tissue: {}; chosen {}: {:.3f} of labels on tissue, {:.3f} of tissue "
        "labelled; twins mirror Dice median {:.3f} min {:.3f}".format(
            {k: round(v, 3) for k, v in o["dice_labels_vs_template_tissue"].items()}, o["chosen"],
            o["chosen_labels_on_template_gt0"], o["chosen_template_tissue_labelled"], o["twin_mirror_dice"]["median"],
            o["twin_mirror_dice"]["min"]))
    if a.fda_ref is not None:
        f2 = np.asarray(nib.load(str(a.fda_ref)).dataobj, np.float32).squeeze()
        cc = {}
        for f in FLIPS:
            g = flip(f2, *f)
            m = (t > 0) | (g > 0)
            cc["x{}y{}z{}".format(*f)] = float(np.corrcoef(t[m], g[m])[0, 1])
        fm = f2 > threshold_otsu(f2[f2 > 0])
        o["template_vs_published_fda_corr"] = cc
        o["bella_vs_published_fda_tissue_dice"] = dict(as_is=dice(lab0, fm), z_flipped=dice(lab0[:, :, ::-1], fm))
        log("template vs published FDA corr: {}; Bella labels vs FDA tissue Dice as-is {:.3f}, z-flipped {:.3f}".format(
            {k: round(v, 3) for k, v in cc.items()}, o["bella_vs_published_fda_tissue_dice"]["as_is"],
            o["bella_vs_published_fda_tissue_dice"]["z_flipped"]))

    # ---- JRC regions (in Bella's own, published-FDA frame)
    region = {}
    names = {}
    if a.jrc_labels is not None and a.fda_ref is not None and a.jrc_names is not None:
        nm = {int(r["id"]): r["name"] for r in csv.DictReader(open(str(a.jrc_names)))}
        J, M = jrc_on_grid(a.jrc_labels, a.fda_ref, ids0.shape)
        side = {}
        for s, sel in (("ids_le_offset", lab0 & (ids0 <= off)), ("ids_gt_offset", lab0 & (ids0 > off))):
            v = J[sel]
            v = v[v > 0]
            side[s] = dict(jrc_R=int(sum(nm.get(int(x), "").endswith("_R") for x in v)),
                           jrc_L=int(sum(nm.get(int(x), "").endswith("_L") for x in v)))
        o["jrc_side_check"] = side
        o["jrc_grid_map_ref_voxel_to_label_voxel"] = M.tolist()
        log("JRC side check (published-FDA frame): ids <= {}: {}; ids > {}: {}".format(off, side["ids_le_offset"], off,
                                                                                    side["ids_gt_offset"]))
        flat_ids, flat_j = ids0[lab0], J[lab0]
        order = np.argsort(flat_ids, kind="stable")
        fi, fj = flat_ids[order], flat_j[order]
        bounds = np.searchsorted(fi, all_ids + [10 ** 9])
        for n_, k in enumerate(all_ids):
            v = fj[bounds[n_]:bounds[n_ + 1]]
            u, c = np.unique(v, return_counts=True)
            top = np.argsort(-c)[:3]
            region[k] = [(nm.get(int(u[i]), "none" if u[i] == 0 else "id{}".format(int(u[i]))),
                          round(100.0 * c[i] / v.size, 1)) for i in top]
    res["orientation"] = o

    # ---- coverage (our frame)
    core = binary_erosion(foot, iterations=a.erode_vox)
    tis = t > 0
    cov = {}
    flat = I.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_ids = flat[order]
    bounds = np.searchsorted(sorted_ids, all_ids + [10 ** 9])
    fF, tF, cF = foot.ravel()[order], tis.ravel()[order], core.ravel()[order]
    zF = np.indices(I.shape)[2].ravel()[order]
    for n_, k in enumerate(all_ids):
        s = slice(bounds[n_], bounds[n_ + 1])
        n = s.stop - s.start
        nf, nt, nft, nc = int(fF[s].sum()), int(tF[s].sum()), int((fF[s] & tF[s]).sum()), int(cF[s].sum())
        z = zF[s]
        cov[k] = dict(n=n, n_tissue=nt, n_fp=nf, n_fp_tissue=nft, n_fp_core=nc, pct_fp=100.0 * nf / n,
                      pct_fp_tissue=100.0 * nft / n, pct_fp_core=100.0 * nc / n, z_range=[int(z.min()), int(z.max())],
                      region=region.get(k))
    rows = []
    for k in all_ids:
        if k > off or (k + off) not in cov:
            continue
        L_, R_ = cov[k], cov[k + off]
        rows.append(dict(id_left_bella=k, id_right_bella=k + off,
                         mean_pct_fp=(L_["pct_fp"] + R_["pct_fp"]) / 2, n_fp_pair=L_["n_fp"] + R_["n_fp"],
                         L=L_, R=R_))
    rows.sort(key=lambda r: (-r["mean_pct_fp"], -r["n_fp_pair"]))
    pmc = [int(v) for v in a.pmc.split(",")]
    reg = lambda c: "; ".join("{} {}%".format(n, p) for n, p in (c["region"] or []))
    with open(str(a.out / "coverage.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "pmc", "id_left_bella", "id_right_bella", "mean_pct_in_footprint",
                    "left_n", "left_pct_in_footprint", "left_pct_in_footprint_and_tissue", "left_pct_in_eroded_footprint",
                    "left_pct_on_tissue", "left_jrc_regions",
                    "right_n", "right_pct_in_footprint", "right_pct_in_footprint_and_tissue", "right_pct_in_eroded_footprint",
                    "right_pct_on_tissue", "right_jrc_regions"])
        for i, r in enumerate(rows, 1):
            L_, R_ = r["L"], r["R"]
            w.writerow([i, int(r["id_left_bella"] in pmc), r["id_left_bella"], r["id_right_bella"], round(r["mean_pct_fp"], 2)] +
                       [L_["n"], round(L_["pct_fp"], 2), round(L_["pct_fp_tissue"], 2), round(L_["pct_fp_core"], 2),
                        round(100.0 * L_["n_tissue"] / L_["n"], 2), reg(L_)] +
                       [R_["n"], round(R_["pct_fp"], 2), round(R_["pct_fp_tissue"], 2), round(R_["pct_fp_core"], 2),
                        round(100.0 * R_["n_tissue"] / R_["n"], 2), reg(R_)])

    pf = np.array([cov[k]["pct_fp"] for k in all_ids])
    pairs_min = np.array([min(r["L"]["pct_fp"], r["R"]["pct_fp"]) for r in rows])
    summ = dict(n_superclusters=len(all_ids), ge90=int((pf >= 90).sum()), ge50=int((pf >= 50).sum()), gt0=int((pf > 0).sum()),
                n_pairs=len(rows), pairs_both_ge90=int((pairs_min >= 90).sum()), pairs_both_ge50=int((pairs_min >= 50).sum()),
                pairs_both_gt0=int((pairs_min > 0).sum()))
    log("summary: of {} superclusters, >= 90 % inside: {}, >= 50 %: {}, > 0 %: {}; pairs with both members >= 90 %: {}, "
        ">= 50 %: {}, > 0 %: {} (of {})".format(summ["n_superclusters"], summ["ge90"], summ["ge50"], summ["gt0"],
                                                summ["pairs_both_ge90"], summ["pairs_both_ge50"], summ["pairs_both_gt0"],
                                                summ["n_pairs"]))
    pmc_tab = []
    for k in pmc:
        for kk, s in ((k, "left (Bella)"), (k + off, "right (Bella)")):
            c = cov[kk]
            pmc_tab.append(dict(id=kk, side=s, **{x: c[x] for x in ("n", "pct_fp", "pct_fp_tissue", "pct_fp_core",
                                                                     "z_range", "region")}))
            log("PMC {} ({}): {} vox, inside footprint {:.1f} %, footprint & tissue {:.1f} %, eroded footprint {:.1f} %; "
                "planes {}; JRC {}".format(kk, s, c["n"], c["pct_fp"], c["pct_fp_tissue"], c["pct_fp_core"], c["z_range"],
                                           reg(c) or "n/a"))
    top = [dict(rank=i + 1, ids=[r["id_left_bella"], r["id_right_bella"]], mean_pct_fp=r["mean_pct_fp"],
                pct_fp=[r["L"]["pct_fp"], r["R"]["pct_fp"]], pct_fp_core=[r["L"]["pct_fp_core"], r["R"]["pct_fp_core"]],
                n=[r["L"]["n"], r["R"]["n"]], region=[r["L"]["region"], r["R"]["region"]]) for i, r in enumerate(rows[:a.top])]
    res.update(summary=summ, pmc=pmc_tab, top_pairs=top,
               notes=dict(ranking="pairs by mean % inside the footprint, then by voxels inside",
                          left_right="Bella's convention (ids <= {} = left); see orientation.jrc_side_check".format(off)))

    # ---- figure: per PMC pair, the plane where the pair is largest
    pairs = [(k, k + off) for k in pmc]
    planes = []
    for (p, q) in pairs:
        area = ((I == p) | (I == q)).sum(axis=(0, 1))
        planes.append((int(np.argmax(area)), "largest plane of {} / {}".format(p, q)))
    pn = {}
    for (p, q) in pairs:
        rg = cov[p]["region"]
        pn[(p, q)] = "({})".format(rg[0][0].rsplit("_", 1)[0]) if rg else ""
    figure(t, foot, I, pairs, pn, planes, "{}Bella's PMC superclusters in the {} footprint (FDA, template frame; id map "
           "{})".format("" if a.fly is None else a.fly + ": ", "subvolume", o["chosen"]), a.out / "pmc_overlay.png")
    res["figure_planes"] = planes
    dump(res, a.out / "coverage.json")
    log("wrote coverage.csv ({} pairs), coverage.json, pmc_overlay.png (planes {})".format(len(rows), [p for p, _ in planes]))


if __name__ == "__main__":
    main()
