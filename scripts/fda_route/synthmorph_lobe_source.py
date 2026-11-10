"""Ventral lobe plane through each p02 step, and where the MED tissue comes from in the meanbrain.

    python synthmorph_lobe_source.py --config config_synthmorph.json

Figure: y = 223 um (image plane as in synthmorph_lobe_figure.py), both lobes, same crops. Rows: FDA; p02 lobe affine only; p02 SyN result (both not blended);
p02 blended, with the blend weight edges (w > 0 and w = 1) dashed; s07. All meanbrain rows: depth-normalised meanbrain, one 1-99.5 percentile scale per column
pooled over those rows; FDA own scale. Yellow: LO, LP, MED from jrc_labels_in_fda_space_1um_lobemask.
Table: voxels of MED_L / MED_R of the masked labels on each plane (1 um spacing) mapped by each route to meanbrain points; y (+ ventral) and z (+ anterior, imaging
depth increases with z) in meanbrain um. Writes <synthmorph_outdir>/figures/lobes_ventral_p02_source.png and p02/med_source_depth.csv.
"""
import argparse
import csv
import os
import sys

import ants
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_piecewise_blend import apply_h  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
BOXES = {"L": (425.0, 614.0, 36.0, 180.0), "R": (13.0, 214.0, 36.0, 180.0)}   # crops of the lobe figure
PLANE, PLANES = 223.0, (175.0, 223.0)
NAMES = ("LO", "LP", "MED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    p02 = os.path.join(root, "p02")
    ids = F.label_ids(cfg)
    fda = F.fda_2um(cfg)
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    us, vs = lo[0] + np.arange(L.shape[0]) * G, lo[2] + np.arange(L.shape[2]) * G
    ky = lambda y: int(round((y - lo[1]) / G))  # noqa: E731
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    W = ants.image_read(os.path.join(p02, "blend_weight.nii.gz")).numpy()

    # ---- images per side
    aff_img, syn_img = {}, {}
    for s in "LR":
        d = os.path.join(p02, f"lobe_{s}")
        H = C.read_h(os.path.join(d, "affine_stage.mat"))
        aff_img[s] = C.warp_h(H, dn, fda).numpy()
        fc = ants.image_read(os.path.join(d, "fixed_crop.nii.gz"))
        warped = ants.apply_transforms(fc, dn, transformlist=[os.path.join(d, "syn_1Warp.nii.gz"), os.path.join(d, "affine_stage.mat")]).numpy()
        arr = np.zeros(fda.shape, np.float32)
        o = np.rint(np.array(fc.origin) / GRID_UM).astype(int)
        arr[o[0]:o[0] + warped.shape[0], o[1]:o[1] + warped.shape[1], o[2]:o[2] + warped.shape[2]] = warped
        syn_img[s] = arr
    rd = lambda p: ants.image_read(p).numpy()  # noqa: E731
    blended = rd(os.path.join(p02, "meanbrain_depthnorm_in_fda.nii.gz"))
    s07 = rd(os.path.join(root, "s07", "meanbrain_depthnorm_in_fda.nii.gz"))
    fa = fda.numpy()

    # ---- figure
    widths = [BOXES[s][1] - BOXES[s][0] for s in "LR"]
    height = max(b[3] - b[2] for b in BOXES.values())
    sc = 2.35 / height
    labels = ["FDA (reference)", "p02 lobe affine only\n(before SyN, not blended)", "p02 SyN result\n(not blended)", "p02 blended", "s07"]
    fig_w, fig_h = sum(widths) * sc + 2.5, (height * sc + 0.08) * 5 + 1.35
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="black")
    gs = fig.add_gridspec(5, 2, width_ratios=widths, left=2.1 / fig_w, right=0.985, top=1 - 0.95 / fig_h, bottom=0.42 / fig_h, wspace=0.03, hspace=0.03)
    iy = int(round(PLANE / GRID_UM))
    sl = L[:, ky(PLANE), :]
    for c, s in enumerate("LR"):
        x0, x1, z0, z1 = BOXES[s]
        i0, i1, j0, j1 = int(x0 / GRID_UM), int(x1 / GRID_UM) + 1, int(z0 / GRID_UM), int(z1 / GRID_UM) + 1
        imgs = [fa, aff_img[s], syn_img[s], blended, s07]
        pool = np.concatenate([x[i0:i1, iy, j0:j1].ravel() for x in imgs[1:]])
        mb = np.percentile(pool[pool > 0], (1, 99.5))
        cf = fa[i0:i1, iy, j0:j1]
        fl = np.percentile(cf[cf > 0], (1, 99.5))
        gx, gz = np.arange(fa.shape[0]) * GRID_UM, np.arange(fa.shape[2]) * GRID_UM
        for r, x in enumerate(imgs):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("black")
            lim = fl if r == 0 else mb
            ax.imshow(x[:, iy, :].T, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="bilinear",
                      extent=(-1, GRID_UM * fa.shape[0] - 1, GRID_UM * fa.shape[2] - 1, -1))
            for n in NAMES:
                m = sl == ids[f"{n}_{s}"]
                if m.any():
                    ax.contour(us, vs, m.astype(float).T, levels=[0.5], colors="yellow", linewidths=0.6)
            if r == 3:
                w2 = W[:, iy, :]
                ax.contour(gx, gz, (w2 > 0).astype(float).T, levels=[0.5], colors="cyan", linewidths=1.0, linestyles="--")
                ax.contour(gx, gz, (w2 >= 1).astype(float).T, levels=[0.5], colors="magenta", linewidths=1.0, linestyles="--")
            ax.set_xlim(x1, x0)
            ax.set_ylim(z1, z0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"{'Left' if s == 'L' else 'Right'} lobe, y = {PLANE:.0f} um", color="white", fontsize=11.5, pad=5)
            if c == 0:
                ax.text(-0.03, 0.5, labels[r], color="white", fontsize=11, transform=ax.transAxes, ha="right", va="center")
    fig.suptitle("Ventral optic-lobe plane through the p02 steps; anterior up, fly's left on the left", color="white", fontsize=12.5, y=1 - 0.24 / fig_h)
    fig.text(0.5, 0.2 / fig_h, "Yellow: LO, LP, MED (masked labels). p02 blended row: cyan dashed = w = 0 edge, magenta dashed = w = 1 edge.", color="white", fontsize=9.5, ha="center")
    fig.text(0.5, 0.05 / fig_h, "Meanbrain rows share one display scale per column; FDA has its own.", color="white", fontsize=9.5, ha="center")
    png = os.path.join(root, "figures", "lobes_ventral_p02_source.png")
    fig.savefig(png, dpi=170, facecolor="black")
    print(png)

    # ---- table: where MED comes from
    idx = np.moveaxis(np.indices(fda.shape).astype(np.float32), 0, -1)
    HB = C.read_h(os.path.join(root, "s07", "affine_stage.mat"))
    _, u07 = warp_in_array_axes(os.path.join(root, "s07", "bifrost", "transform.h5"), fda.shape)
    fields = {"s07": apply_h(HB, idx + u07), "p02": np.load(os.path.join(p02, "fda_to_meanbrain_um.npy"))}
    rows = []
    for yp in PLANES:
        for s in "LR":
            sl2 = L[:, ky(yp), :] == ids[f"MED_{s}"]
            i, j = np.nonzero(sl2)
            pts = np.stack([us[i], np.full(len(i), yp), vs[j]], 1)
            w_here = CF.sample(W, pts, GRID_UM)
            for route, phi in fields.items():
                m = np.stack([CF.sample(phi[..., k], pts, GRID_UM) for k in range(3)], 1)
                dnv = CF.sample(dn.numpy(), m, GRID_UM)
                rwv = CF.sample(raw.numpy(), m, GRID_UM)
                row = {"fda_y_um": yp, "lobe": s, "route": route, "n_points": len(pts)}
                for ax_i, ax_n in ((1, "mb_y"), (2, "mb_z")):
                    v = m[:, ax_i]
                    row.update({f"{ax_n}_median": round(float(np.median(v)), 1), f"{ax_n}_min": round(float(v.min()), 1), f"{ax_n}_max": round(float(v.max()), 1),
                                f"{ax_n}_p5": round(float(np.percentile(v, 5)), 1), f"{ax_n}_p95": round(float(np.percentile(v, 95)), 1)})
                row.update({"depthnorm_mean": round(float(dnv.mean()), 4), "raw_mean": round(float(rwv.mean()), 4),
                            "pct_points_w_gt_0": round(float((w_here > 0).mean() * 100), 1), "pct_points_w_eq_1": round(float((w_here >= 1).mean() * 100), 1)})
                rows.append(row)
    with open(os.path.join(p02, "med_source_depth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    # depth normalisation per meanbrain plane, for reference
    d, rr = dn.numpy(), raw.numpy()
    li = rd(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")) > 0
    print("meanbrain z_um, depthnorm/raw factor (median in Li mask), raw p99 in Li mask:")
    for k in range(0, d.shape[2], 10):
        m = li[:, :, k] & (rr[:, :, k] > 0)
        if m.sum() > 50:
            print(k * 2, round(float(np.median(d[:, :, k][m] / rr[:, :, k][m])), 3), round(float(np.percentile(rr[:, :, k][m], 99)), 3))


if __name__ == "__main__":
    main()
