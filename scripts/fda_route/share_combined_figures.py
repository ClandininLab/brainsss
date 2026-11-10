"""Two comparison figures for sharing, no checkerboards. Reads labels and images, writes only <meanbrain_combined_labels>/share/.

    python share_combined_figures.py --config config_synthmorph.json

Figure 1, FDA space (FDA 2 um grid images; outlines in FDA um):
  left  = published FDA (fda_2um_blockavg), right = meanbrain (depth-normalised) warped into FDA with s07 (s07/meanbrain_depthnorm_in_fda).
  Both: thin white = borders of bifrost_verify/jrc_labels_in_fda_space_1um_lobemask; dashed cyan = the bridge's optic-lobe mask (/synthmorph_mask of the BIFROST h5).
  Rows: three coronal FDA planes chosen from the labels: most of min(MB_PED area, FB area); most of min(CX area (EB+FB+PB+NO), AL area); most of the optic
  lobes (MED+LO+LP). Shown shallow to deep = posterior to anterior (FDA z increases toward posterior).
Figure 2, meanbrain space (1 um grid, voxel = meanbrain um):
  left  = native meanbrain, right = FDA (fda_2um_blockavg) pulled onto the meanbrain plane through the inverse of s07 (affine^-1, SynthMorph^-1 by damped
  Newton as in synthmorph_compose; linear sampling). Both: meanbrain_combined_labels (central thin white, drawn optic lobes in their colours). Rows z = 40, 110, 180.
Both: fly's left on screen right; names of MB_PED, FB, EB, AL, PB where present on the plane; 1-99.8 percentile stretch per panel inside the brain.
Table under each figure: feature-position distances measured earlier in FDA space (central_check_s07/offsets_central_regions.csv, +/-16 um search, and
central_check_s07_followup/offsets_flagged_30um.csv, +/-30 um, for regions at the 16 um limit). Not recomputed.
"""
import argparse
import csv
import json
import os
import sys

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fda_common import C  # noqa: E402
from bifrost_map import SP as BM_SP, BifrostMap, _Field  # noqa: E402
from qc_combined_labels_named import OUTLINE, centres, edges  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FDA_SHAPE = (314, 146, 91)
G2 = 2.0
KEY = ["MB_PED_L", "MB_PED_R", "FB", "EB", "AL_L", "AL_R", "PB"]
SHORT = {"MB_PED_L": "MB_PED", "MB_PED_R": "MB_PED", "AL_L": "AL", "AL_R": "AL"}
MEAN_Z = [40, 110, 180]
MIN_NAME_UM2 = 40
PAD_UM = 12


def stretch(img, sel):
    lo, hi = np.percentile(img[sel], (1, 99.8))
    return lo, hi


def edge_rgba(sl):
    rgba = np.zeros(sl.shape + (4,), np.float32)
    rgba[edges(sl)] = (1, 1, 1, 0.85)
    return np.transpose(rgba, (1, 0, 2))


def names_on(ax, sl, ids, off=(0.0, 0.0)):
    cen = centres(np.where(np.isin(sl, [ids[n] for n in KEY]), sl, 0))
    for n in KEY:
        k = ids[n]
        if k in cen and (sl == k).sum() >= MIN_NAME_UM2:
            x, y = cen[k]
            ax.text(x + off[0], y + off[1], SHORT.get(n, n), color="yellow", fontsize=10, fontweight="bold", ha="center", va="center", path_effects=OUTLINE)


def offsets_table(root):
    t16 = {r["region"]: r for r in csv.DictReader(open(os.path.join(root, "central_check_s07", "offsets_central_regions.csv")))}
    t30 = {r["region"]: r for r in csv.DictReader(open(os.path.join(root, "central_check_s07_followup", "offsets_flagged_30um.csv")))}
    rows = []
    for n in KEY:
        a, b = t16[n], t30.get(n)
        src = b if b else a
        rows.append([n, a["offset_um"], "yes" if a["at_search_limit"] == "True" else "no", b["offset_30um"] if b else "-",
                     " / ".join(f"{float(src[k]) + 0.0:+.0f}" for k in ("lateral_um", "ventral_um", "anterior_um"))])
    return rows


def add_table(fig, rows, top, height):
    ax = fig.add_axes([0.08, top - height, 0.84, height])
    ax.axis("off")
    cols = ["Region", "Offset, +/-16 um search (um)", "At 16 um limit", "Offset, +/-30 um search (um)", "Lateral / ventral / anterior (um)"]
    tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9.5)
    tb.scale(1, 1.25)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#888888")
        cell.set_facecolor("#1a1a1a" if r else "#333333")
        cell.get_text().set_color("white")
    ax.text(0.5, -0.02, "Feature-position distance of s07 vs the FDA, measured earlier in FDA space (central_check_s07: integer shift on the 2 um grid that "
            "maximises gradient NCC; components of the reported offset; +/-30 um follow-up only for regions at the 16 um limit). Not re-measured here.",
            color="white", fontsize=8.5, ha="center", va="top", transform=ax.transAxes, wrap=True)


def figure_fda(cfg, absp, root, ids, out, rows):
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    lo = (np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine)[:3, 3]          # label voxel (i, j, k) -> FDA point lo + (i, j, k) um
    fda = np.asarray(nib.load(os.path.join(cfg["outdir"], "fda_2um_blockavg.nii.gz")).dataobj).astype(np.float32)
    mb = np.asarray(nib.load(os.path.join(root, "s07", "meanbrain_depthnorm_in_fda.nii.gz")).dataobj).astype(np.float32)
    area = lambda names: np.isin(L, [ids[n] for n in names]).sum((0, 1))  # noqa: E731
    ped, fb, cx = area(["MB_PED_L", "MB_PED_R"]), area(["FB"]), area(["EB", "FB", "PB", "NO"])
    al, ol = area(["AL_L", "AL_R"]), area(["MED_L", "MED_R", "LO_L", "LO_R", "LP_L", "LP_R"])
    even = lambda k: int(k + lo[2]) - int(k + lo[2]) % 2  # noqa: E731   FDA um, even, so the 2 um slice is exact
    picks = {"MB peduncle + FB": even(int(np.argmax(np.minimum(ped, fb)))), "CX + AL": even(int(np.argmax(np.minimum(cx, al)))),
             "optic lobes": even(int(np.argmax(ol)))}
    order = sorted(picks.items(), key=lambda x: -x[1])                   # posterior (high z) = shallow first
    lab_any = (L > 0).any(2)
    ii, jj = np.nonzero(lab_any)
    x0, x1 = max(lo[0] + ii.min() - PAD_UM, 0.0), min(lo[0] + ii.max() + PAD_UM, G2 * (FDA_SHAPE[0] - 1))
    y0, y1 = max(lo[1] + jj.min() - PAD_UM, 0.0), min(lo[1] + jj.max() + PAD_UM, G2 * (FDA_SHAPE[1] - 1))
    pw = 7.0
    ph = pw * (y1 - y0) / (x1 - x0)
    tab_h = 2.3
    fig_h = 3 * (ph + 0.4) + 1.0 + tab_h
    fig = plt.figure(figsize=(2 * pw + 0.6, fig_h), facecolor="black")
    gs = fig.add_gridspec(3, 2, left=0.015, right=0.985, top=1 - 0.75 / fig_h, bottom=(tab_h + 0.1) / fig_h, wspace=0.03, hspace=0.12)
    with h5py.File(absp("bifrost_h5"), "r") as f:
        ds = f["synthmorph_mask"]
        for r, (what, z) in enumerate(order):
            k = int(round(z - lo[2]))
            sl = L[:, :, k]
            kz = int(round(z / BM_SP))
            msk = ds[:, :, kz] > 0
            for c, (img, title) in enumerate(((fda, "Published FDA"), (mb, "Meanbrain warped to FDA (s07)"))):
                ax = fig.add_subplot(gs[r, c])
                ax.set_facecolor("black")
                pl = img[:, :, int(z / G2)]
                xs = slice(int(x0 / G2), int(x1 / G2) + 1)
                ys = slice(int(y0 / G2), int(y1 / G2) + 1)
                sel = np.zeros(pl.shape, bool)
                sel[xs, ys] = True
                sel &= pl > 0
                vmin, vmax = stretch(pl, sel)
                ax.imshow(pl.T, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear",
                          extent=(-G2 / 2, G2 * (pl.shape[0] - 0.5), G2 * (pl.shape[1] - 0.5), -G2 / 2))
                ax.imshow(edge_rgba(sl), interpolation="nearest", extent=(lo[0] - 0.5, lo[0] + sl.shape[0] - 0.5, lo[1] + sl.shape[1] - 0.5, lo[1] - 0.5))
                ax.contour(np.arange(msk.shape[0]) * BM_SP, np.arange(msk.shape[1]) * BM_SP, msk.T.astype(float), levels=[0.5], colors=["cyan"],
                           linewidths=1.3, linestyles="dashed")
                names_on(ax, sl, ids, off=(lo[0], lo[1]))
                ax.set_xlim(x0, x1)       # FDA x increases toward the fly's left: fly's left on screen right
                ax.set_ylim(y1, y0)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{title}; FDA z = {z} um ({what})", color="white", fontsize=10.5, pad=3)
                if r == 0 and c == 0:
                    ax.plot([x0 + 8, x0 + 108], [y0 + 8, y0 + 8], color="white", lw=2)
                    ax.text(x0 + 58, y0 + 12, "100 um", color="white", fontsize=9, ha="center", va="top")
    fig.suptitle("Figure 1. FDA space. Thin white: JRC2018F labels in FDA space (lobe-masked bridge); dashed cyan: the bridge's optic-lobe mask.\n"
                 "Same outlines on both columns. Rows shallow to deep (posterior to anterior). Fly's left on screen right.",
                 color="white", fontsize=11, y=1 - 0.1 / fig_h, va="top")
    add_table(fig, rows, (tab_h - 0.05) / fig_h, (tab_h - 0.5) / fig_h)
    p = os.path.join(out, "figure1_FDA_space.png")
    fig.savefig(p, dpi=150, facecolor="black")
    plt.close(fig)
    return p, dict(order)


def fda_on_meanbrain_plane(cfg, root, z, shape):
    """FDA (2 um block average) at every 1 um meanbrain voxel of plane z, through the inverse of s07; also the inverse residual (um)."""
    H = C.read_h(os.path.join(root, "s07", "affine_stage.mat"))
    M, t = H[:3, :3], H[:3, 3]
    stored, _ = warp_in_array_axes(os.path.join(root, "s07", "bifrost", "transform.h5"), FDA_SHAPE)
    inv = object.__new__(BifrostMap)
    inv.SM = _Field(stored, 1, 200)
    fda = np.asarray(nib.load(os.path.join(cfg["outdir"], "fda_2um_blockavg.nii.gz")).dataobj).astype(np.float32)
    ij = np.indices(shape[:2]).reshape(2, -1).T
    v = np.column_stack([ij, np.full(len(ij), z)]).astype(np.float64)
    xq = (v - t) @ np.linalg.inv(M).T / G2
    ok = np.all((xq >= 0) & (xq <= np.array(FDA_SHAPE) - 1), axis=1)
    pv, r = inv._inv_S(xq[ok])
    val = np.zeros(len(v), np.float32)
    val[ok] = ndi.map_coordinates(fda, pv.T, order=1, mode="constant", cval=0.0)
    res = np.full(len(v), np.nan)
    res[ok] = r / BM_SP * G2
    return val.reshape(shape[:2]), res.reshape(shape[:2])


def figure_meanbrain(cfg, root, d, plan, ids, out, rows):
    comb = np.asarray(nib.load(os.path.join(d, "meanbrain_combined_labels.nii.gz")).dataobj).astype(np.int32)
    nat_im = nib.load(plan["native"])
    nat, sp = nat_im.dataobj, float(nat_im.header.get_zooms()[0])
    seg_col = {s["name"]: s["colour"] for s in plan["segments"]}
    drawn = {ids[n]: c for n, c in seg_col.items()}
    nx, ny = comb.shape[:2]
    xs_, ys_ = np.nonzero((comb > 0).any(2))
    x0, x1, y0, y1 = max(xs_.min() - PAD_UM, 0), min(xs_.max() + PAD_UM, nx - 1), max(ys_.min() - PAD_UM, 0), min(ys_.max() + PAD_UM, ny - 1)
    pw = 7.0
    ph = pw * (y1 - y0) / (x1 - x0)
    tab_h = 2.3
    fig_h = 3 * (ph + 0.4) + 1.0 + tab_h
    fig = plt.figure(figsize=(2 * pw + 0.6, fig_h), facecolor="black")
    gs = fig.add_gridspec(3, 2, left=0.015, right=0.985, top=1 - 0.75 / fig_h, bottom=(tab_h + 0.1) / fig_h, wspace=0.03, hspace=0.12)
    resid = {}
    for r, z in enumerate(MEAN_Z):
        sl = comb[:, :, z]
        cen_sl = np.where(np.isin(sl, list(drawn)), 0, sl)
        brain = np.zeros((nx, ny), bool)
        brain[x0:x1 + 1, y0:y1 + 1] = True
        fz, rz = fda_on_meanbrain_plane(cfg, root, z, comb.shape)
        resid[z] = {"max_um": float(np.nanmax(rz)), "n_gt_0.5um": int((rz > 0.5).sum())}
        nimg = np.asarray(nat[:, :, z]).astype(np.float32)
        nsel = np.zeros(nimg.shape, bool)
        nsel[int(x0 / sp):int(x1 / sp) + 1, int(y0 / sp):int(y1 / sp) + 1] = True
        for c in range(2):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            if c == 0:
                vmin, vmax = stretch(nimg, nsel)
                ax.imshow(nimg.T, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear",
                          extent=(-sp / 2, sp * (nimg.shape[0] - 0.5), sp * (nimg.shape[1] - 0.5), -sp / 2))
                title = "Native meanbrain"
            else:
                vmin, vmax = stretch(fz, brain & (fz > 0))
                ax.imshow(fz.T, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear", extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
                title = "FDA warped to meanbrain (inverse s07)"
            ax.imshow(edge_rgba(cen_sl), interpolation="nearest", extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
            for k, col in drawn.items():
                m = sl == k
                if m.any():
                    ax.contour(np.arange(nx), np.arange(ny), m.astype(float).T, levels=[0.5], colors=[col], linewidths=1.6)
            names_on(ax, sl, ids)
            ax.set_xlim(x1, x0)          # meanbrain x increases toward the fly's right: fly's left on screen right
            ax.set_ylim(y1, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{title}; z = {z} um", color="white", fontsize=10.5, pad=3)
            if r == 0 and c == 0:
                ax.plot([x1 - 8, x1 - 108], [y1 - 8, y1 - 8], color="white", lw=2)
                ax.text(x1 - 58, y1 - 12, "100 um", color="white", fontsize=9, ha="center", va="bottom")
    fig.suptitle("Figure 2. Meanbrain space. Thin white: JRC2018F central labels via s07 inverse; coloured: hand-drawn optic lobes (MED, LO, LP).\n"
                 "Same outlines on both columns. Rows z = 40, 110, 180 um (imaging depth). Fly's left on screen right.",
                 color="white", fontsize=11, y=1 - 0.1 / fig_h, va="top")
    add_table(fig, rows, (tab_h - 0.05) / fig_h, (tab_h - 0.5) / fig_h)
    p = os.path.join(out, "figure2_meanbrain_space.png")
    fig.savefig(p, dpi=150, facecolor="black")
    plt.close(fig)
    return p, resid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    work = os.path.dirname(root)
    d = os.path.join(work, "meanbrain_combined_labels")
    out = os.path.join(d, "share")
    os.makedirs(out, exist_ok=True)
    plan = json.load(open(os.path.join(work, "meanbrain_lobe_drawing", "lobe_planes.json")))
    ids = {r["name"]: int(r["id"]) for r in csv.DictReader(open(os.path.join(d, "meanbrain_combined_labels_lut.csv")))}
    for n in ("NO", "MED_L", "MED_R", "LO_L", "LO_R", "LP_L", "LP_R"):
        assert n in ids
    rows = offsets_table(root)
    p1, planes = figure_fda(cfg, absp, root, ids, out, rows)
    p2, resid = figure_meanbrain(cfg, root, d, plan, ids, out, rows)
    info = {"figure1": p1, "figure1_fda_planes_um": planes, "figure2": p2, "figure2_inverse_residual": resid, "table": rows}
    json.dump(info, open(os.path.join(out, "share_figures.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
