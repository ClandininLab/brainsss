"""SynthMorph route, part 3: plain meanbrain through each run's transforms; Jacobian, labels, compare figures.

    python synthmorph_compose.py --config config_synthmorph.json --runs s01,s02,s03,s04,s05 [--work DIR]

Every image shown is the plain meanbrain (raw / depth-normalised, the images of the existing rows), resampled once from
its own grid. bifrost's registered.nii is only used to check that the point map here reproduces bifrost's warp.
Chain:  FDA voxel p -> q = p + s(p) (SynthMorph, /synthmorph) -> H(q) = meanbrain point (ANTs affine)
        JRC point -> FDA point (BifrostMap.forward, lobe mask on, as the r18 row) -> meanbrain point
Outputs in <work>/<run>/ and <work>/figures/:
  meanbrain_{raw,depthnorm}_in_{fda,jrc}.nii.gz, jacobian_synthmorph_fda_2um.nii.gz, jrc_labels_in_meanbrain.nii.gz
  jacobian_stats.csv, dice_vs_r18_per_label.csv, offsets_vs_jrc.csv, results_table.{csv,md}
  figures/compare_synthmorph_<level>.png, figures/jacobian_coronal.png
Jacobian = det(I + grad s) of the stored SynthMorph warp on the FDA 2 um grid (affine not included). Region masks come
from jrc_labels_in_fda_space_1um.nii.gz, which was made without the lobe mask, so optic-lobe mask edges can differ from
the lobe-mask-on map used for the JRC images (SynthMorph moves optic-lobe points by a median of 15 um).
"""
import argparse
import csv
import json
import os
import sys
import time

import ants
import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage import feature

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import sweep_runs as SR  # noqa: E402
from bifrost_map import SP as BM_SP, BifrostMap, _Field  # noqa: E402
from synthmorph_prepare import RUNS, config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_UM = 2.0
OL_SETS = {"optic_lobe_L": ["MED_L", "LO_L", "LP_L", "unnamed_52"], "optic_lobe_R": ["MED_R", "LO_R", "LP_R", "unnamed_2"]}
RUN_TITLE = {"s01": "s01 SynthMorph, no CLAHE",
             "s02": "s02 SynthMorph, CLAHE 21x21x32 moving",
             "s03": "s03 SynthMorph, CLAHE 21x21x32 both",
             "s04": "s04 SynthMorph, CLAHE 32 both",
             "s05": "s05 SynthMorph, no CLAHE, mirror",
             "s06": "s06 s01 affine, CLAHE 21x21x32 both",
             "s07": "s07 s03 affine, no CLAHE",
             "p01": "p01 s07 central + per-lobe affine and SynthMorph",
             "d01": "d01 direct to JRC2018F: CLAHE affine, SynthMorph no CLAHE"}


def warp_in_array_axes(h5path, shape):
    """/synthmorph is stored on the transposed grid (register.py:308,449): returns (stored field, s in array axes)."""
    with h5py.File(h5path, "r") as f:
        s = f["synthmorph"][:].astype(np.float32)
    assert s.shape[:3] == tuple(np.array(shape)[np.argsort(shape)]), s.shape
    return s, np.transpose(s, (2, 1, 0, 3))[..., ::-1]


def jac_det(u):
    g = [[np.gradient(u[..., c], axis=a) for a in range(3)] for c in range(3)]
    a, b, c_ = g[0][0] + 1, g[0][1], g[0][2]
    d, e, f = g[1][0], g[1][1] + 1, g[1][2]
    k, h, i = g[2][0], g[2][1], g[2][2] + 1
    return (a * (e * i - f * h) - b * (d * i - f * k) + c_ * (d * h - e * k)).astype(np.float32)


def region_masks(path, ids, shape):
    """Label image of jrc_labels_in_fda_space_1um on the FDA 2 um grid (nearest), and region name -> bool mask."""
    im = nib.load(path)
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine      # voxel -> ITK physical (= FDA um), prepare_correction_fda
    sp, lo = np.diag(to_um[:3, :3]), to_um[:3, 3]
    idx = np.rint((np.indices(shape).reshape(3, -1).T * GRID_UM - lo) / sp).astype(int)
    inside = np.all((idx >= 0) & (idx < np.array(L.shape)), axis=1)
    out = np.zeros(idx.shape[0], np.int32)
    out[inside] = L[tuple(idx[inside].T)]
    out = out.reshape(shape)
    masks = {k: np.isin(out, [ids[n] for n in v]) for k, v in OL_SETS.items()}
    masks["central_brain"] = (out > 0) & ~masks["optic_lobe_L"] & ~masks["optic_lobe_R"]
    return masks


def jac_stats(J, masks, run):
    rows = []
    for reg, m in masks.items():
        v = J[m]
        rows.append({"run": run, "region": reg, "n_vox": int(v.size), "J_min": round(float(v.min()), 3),
                     "J_max": round(float(v.max()), 3), "J_median": round(float(np.median(v)), 3),
                     "pct_J_lt_0": round(float((v < 0).mean() * 100), 4),
                     "pct_J_lt_0.5_or_gt_2": round(float(((v < 0.5) | (v > 2)).mean() * 100), 3)})
    return rows


def dice_table(L, Lr, names):
    rows = []
    for i in sorted((set(np.unique(L)) | set(np.unique(Lr))) - {0}):
        A, B = L == i, Lr == i
        rows.append({"id": int(i), "name": names.get(int(i), ""), "dice": round(2 * (A & B).sum() / max(A.sum() + B.sum(), 1), 4),
                     "vox_run": int(A.sum()), "vox_r18": int(B.sum())})
    return rows


def dice_summary(rows):
    ol = {n for v in OL_SETS.values() for n in v}
    pick = lambda f: round(float(np.mean([r["dice"] for r in rows if f(r["name"])])), 3)  # noqa: E731
    return {"mean_all": pick(lambda n: True), "mean_central": pick(lambda n: n not in ol), "mean_optic": pick(lambda n: n in ol)}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--work", default=None, help="folder with <run>/bifrost/transform.h5 and for outputs "
                                                 "(default synthmorph_outdir)")
    ap.add_argument("--levels", default=None, help="comma list of compare figures to write (level names as in "
                                                   "compose_fda_route.LEVELS); default all")
    ap.add_argument("--skip-jacobian-figure", action="store_true")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    runs = a.runs.split(",")
    prep_root = absp("synthmorph_outdir")
    work = os.path.abspath(a.work) if a.work else prep_root
    figs = os.path.join(work, "figures")
    os.makedirs(figs, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731

    fda = F.fda_2um(cfg)
    shape = fda.shape
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    jr = jrc.numpy()
    lab = np.rint(ants.image_read(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(np.int32)
    jmask = ants.image_read(F.bridge(cfg, "jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}
    masks = region_masks(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um.nii.gz"), ids, shape)
    fmask = F.fda_mask(cfg).numpy() > 0
    BM = BifrostMap(absp("bifrost_h5"))
    pj = np.indices(jrc.shape).reshape(3, -1).T.astype(np.float64) * 2.0
    x_jrc = BM.forward(pj, lobe_mask=True)
    log("BIFROST forward map done")
    idx = np.indices(shape).astype(np.float32)
    mb_hi = (np.array(raw.shape) - 1) * GRID_UM
    sel_mb = ndi.binary_dilation(li, iterations=6)
    m_vox = np.argwhere(sel_mb)

    # ---- r18 reference: labels pulled onto the meanbrain and Jacobian of its SyN warp
    rd = os.path.join(cfg["outdir"], cfg["fda_route_run"])
    warp18, aff18 = os.path.join(rd, "syn_1Warp.nii.gz"), os.path.join(rd, "affine_stage.mat")
    m2f, m2f_ok = CF.warp_coords(raw, fda, [aff18, os.path.join(rd, "syn_1InverseWarp.nii.gz")], inv=[True, False])
    sel = m2f_ok & sel_mb
    L18 = np.zeros(raw.shape, np.int32)
    L18[sel] = CF.sample(lab.astype(np.float32), BM.inverse(m2f[sel], lobe_mask=True)[0], 2.0, order=0).astype(np.int32)
    C.write(raw.new_image_like(L18.astype(np.float32)), os.path.join(work, "jrc_labels_in_meanbrain_r18_flow5.nii.gz"))
    jac_rows = jac_stats(ants.create_jacobian_determinant_image(fda, warp18).numpy(), masks, "r18_flow5 (SyN warp)")
    log("r18 labels and Jacobian done")

    table, images = [], {}
    J_jrc = {}
    off_rows = []
    for run in runs:
        d = os.path.join(work, run)
        os.makedirs(d, exist_ok=True)
        o = lambda n: os.path.join(d, n)  # noqa: E731, B023
        pd = os.path.join(prep_root, run)
        H = C.read_h(os.path.join(pd, "affine_stage.mat"))
        M, t = H[:3, :3], H[:3, 3]
        stored, u = warp_in_array_axes(os.path.join(d, "bifrost", "transform.h5"), shape)
        q = np.moveaxis(idx, 0, -1) + u
        # point-map check against bifrost's own warped image (same input, rescaled as register.py does)
        ma = ants.image_read(os.path.join(pd, "moving_affine_in_fda.nii.gz")).numpy()
        ma = (ma - ma.min()) / (ma.max() - ma.min())
        mine = ndi.map_coordinates(ma, np.moveaxis(q, -1, 0), order=1, mode="nearest").astype(np.float32)
        reg = ants.image_read(os.path.join(d, "bifrost", "registered.nii")).numpy()
        diff = np.abs(mine - reg)[fmask]
        check = {"median_abs": round(float(np.median(diff)), 6), "p99_abs": round(float(np.percentile(diff, 99)), 6),
                 "r": round(float(np.corrcoef(mine[fmask], reg[fmask])[0, 1]), 6)}
        del mine, reg, ma
        f2m = (q.astype(np.float64) * GRID_UM) @ M.T + t
        f2m_ok = np.all((f2m >= 0) & (f2m <= mb_hi), axis=-1)
        # ---- plain meanbrain in FDA and JRC
        f2m_flat, ok_flat = f2m.reshape(-1, 3), f2m_ok.reshape(-1)
        m_j = np.stack([CF.sample(f2m[..., k], x_jrc, 2.0) for k in range(3)], 1)
        ok_j = CF.sample(f2m_ok.astype(np.float32), x_jrc, 2.0, order=0) > 0.5
        for nm, img in (("raw", raw), ("depthnorm", dn)):
            vf = np.where(ok_flat, CF.sample(img.numpy(), f2m_flat, 2.0), 0.0).reshape(shape).astype(np.float32)
            C.write(fda.new_image_like(vf), o(f"meanbrain_{nm}_in_fda.nii.gz"))
            vj = np.where(ok_j, CF.sample(img.numpy(), m_j, 2.0), 0.0).reshape(jrc.shape).astype(np.float32)
            C.write(jrc.new_image_like(vj), o(f"meanbrain_{nm}_in_jrc.nii.gz"))
            if nm == "depthnorm":
                images[run] = vj
        log(f"{run}: meanbrain in FDA and JRC written; point-map check {check}")
        # ---- Jacobian of the SynthMorph warp
        J = jac_det(u)
        C.write(fda.new_image_like(J), o("jacobian_synthmorph_fda_2um.nii.gz"))
        rows = jac_stats(J, masks, run)
        jac_rows += rows
        J_jrc[run] = CF.sample(J, x_jrc, 2.0).reshape(jrc.shape).astype(np.float32)
        # ---- labels on the meanbrain: meanbrain voxel -> affine^-1 -> S^-1 -> BIFROST inverse -> JRC labels
        xq = (m_vox * GRID_UM - t) @ np.linalg.inv(M).T / GRID_UM
        valid = np.all((xq >= 0) & (xq <= np.array(shape) - 1), axis=1)
        inv = object.__new__(BifrostMap)
        inv.SM = _Field(stored, 1, 200)
        pv, r = inv._inv_S(xq[valid])
        res_um = r / BM_SP * GRID_UM                     # _inv_S reports voxels x 0.38; this field's voxels are 2 um
        L = np.zeros(raw.shape, np.int32)
        L[tuple(m_vox[valid].T)] = CF.sample(lab.astype(np.float32), BM.inverse(pv * GRID_UM, lobe_mask=True)[0], 2.0,
                                             order=0).astype(np.int32)
        C.write(raw.new_image_like(L.astype(np.float32)), o("jrc_labels_in_meanbrain.nii.gz"))
        dr = dice_table(L, L18, names)
        write_csv(o("dice_vs_r18_per_label.csv"), dr)
        ds = dice_summary(dr)
        # ---- offsets vs JRC2018F, as the existing rows
        for row in F.region_offsets(cfg, jr, images[run], 1.0, 0.5, mode="grad"):
            off_rows.append({"run": run, **row})
        by = {x["region"]: x for x in rows}
        table.append({"run": run, "r_vs_jrc": round(float(np.corrcoef(jr[jmask], images[run][jmask])[0, 1]), 3),
                      "folding_pct_central": by["central_brain"]["pct_J_lt_0"],
                      "folding_pct_OL_L": by["optic_lobe_L"]["pct_J_lt_0"], "folding_pct_OL_R": by["optic_lobe_R"]["pct_J_lt_0"],
                      "extreme_pct_OL_L": by["optic_lobe_L"]["pct_J_lt_0.5_or_gt_2"],
                      "extreme_pct_OL_R": by["optic_lobe_R"]["pct_J_lt_0.5_or_gt_2"],
                      "extreme_pct_central": by["central_brain"]["pct_J_lt_0.5_or_gt_2"],
                      "dice_vs_r18_all": ds["mean_all"], "dice_vs_r18_central": ds["mean_central"],
                      "dice_vs_r18_optic": ds["mean_optic"],
                      "offset_median_um_grad": float(np.median([x["dist_um"] for x in off_rows if x["run"] == run]))})
        with open(os.path.join(pd, "run_info.json")) as f:
            info = json.load(f)
        info.update({"point_map_check_vs_registered": check, "inverse_residual_um": {
            "median": round(float(np.median(res_um)), 5), "p99": round(float(np.percentile(res_um, 99)), 4),
            "max": round(float(res_um.max()), 3)}, "dice_vs_r18": ds, "meanbrain_mask_frac_mapped": round(float(valid.mean()), 4)})
        with open(o("run_summary.json"), "w") as f:
            json.dump(info, f, indent=2)
        log(f"{run}: Jacobian, labels and offsets done; Dice {ds}, inverse residual {info['inverse_residual_um']}")

    write_csv(os.path.join(work, "jacobian_stats.csv"), jac_rows)
    write_csv(os.path.join(work, "offsets_vs_jrc.csv"), off_rows)
    write_csv(os.path.join(work, "results_table.csv"), table)
    keys = list(table[0])
    open(os.path.join(work, "results_table.md"), "w").write(
        "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
                  + ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in table]) + "\n")

    # ---- compare figures: existing rows + the new runs, same planes and style
    cdir = absp("compose_outdir")
    brun = cfg["compare_bridge_run"]
    route = cfg["fda_route_run"]
    va = np.asarray(nib.load(absp("old_fda_in_jrc")).dataobj, np.float32)
    vb = ants.image_read(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_via_fda_{route}.nii.gz")).numpy()
    vc = ants.image_read(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz")).numpy()
    imgs3 = {"a": va, "b": vb, "c": vc, **images}
    CF.ROWS = ("a", "b", "c", *runs)
    titles = {"ref": CF.ROW_TITLE["ref"]}
    for k in ("a", "b", "c"):
        titles[k] = CF.ROW_TITLE[k].format(route=f"FDA route, {route}", bridge=brun)
    titles.update({r: RUN_TITLE[r] for r in runs})
    for k in imgs3:
        titles[k] += f"  r={np.corrcoef(jr[jmask], imgs3[k][jmask])[0, 1]:.3f}"
    disp = {"ref": CF.disp_norm(jr, jmask), **{k: CF.disp_norm(v, jmask) for k, v in imgs3.items()}}
    planes = []
    for name, plane_labels, box_labels, pad in CF.LEVELS:
        z = int(round(np.mean([np.argwhere(lab == ids[n])[:, 2].mean() for n in plane_labels])))
        planes.append((name, z))
        if a.levels and name not in a.levels.split(","):
            continue
        lab2d = SR.view(lab, "coronal", z)
        yy, xx = np.nonzero(np.isin(lab2d, [ids[n] for n in box_labels]))
        H_, W_ = lab2d.shape
        box = (max(yy.min() - pad, 0), min(yy.max() + pad + 1, H_), max(xx.min() - pad, 0), min(xx.max() + pad + 1, W_))
        edges = feature.canny(SR.view(disp["ref"], "coronal", z), sigma=1.2, low_threshold=0.08, high_threshold=0.18)
        CF.figure_level(name, z, box, {k: SR.view(disp[k], "coronal", z) for k in disp}, lab2d, edges,
                        os.path.join(figs, f"compare_synthmorph_{name.replace(' ', '_')}.png"), titles,
                        [i for i in np.unique(lab2d) if i > 0])
    log("compare figures done")
    if a.skip_jacobian_figure:
        print(open(os.path.join(work, "results_table.md")).read())
        return

    # ---- Jacobian map, same coronal planes (JRC space, through the same BIFROST map)
    fig, axs = plt.subplots(len(runs), len(planes), figsize=(3.6 * len(planes), 2.1 * len(runs) + 0.9),
                            facecolor="black", squeeze=False)
    for r, run in enumerate(runs):
        for c, (name, z) in enumerate(planes):
            ax = axs[r, c]
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.log2(np.where(J_jrc[run] > 0, J_jrc[run], 2.0 ** -3))
            v2 = np.where(SR.view(jmask, "coronal", z), SR.view(v, "coronal", z), np.nan)
            im = ax.imshow(v2, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            lab2d = SR.view(lab, "coronal", z)
            for i in [i for i in np.unique(lab2d) if i > 0]:
                ax.contour(lab2d == i, levels=[0.5], colors="black", linewidths=0.25)
            ax.axis("off")
            if r == 0:
                ax.set_title(f"{name} (plane {z})", color="white", fontsize=9)
            if c == 0:
                ax.text(-0.02, 0.5, run, transform=ax.transAxes, color="white", ha="right", va="center", fontsize=10)
    fig.subplots_adjust(left=0.03, right=0.92, top=0.9, bottom=0.02, wspace=0.02, hspace=0.02)
    cax = fig.add_axes([0.935, 0.2, 0.012, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["J = 0.5", "J = 1", "J = 2"], color="white")
    fig.suptitle("Jacobian determinant of the SynthMorph warp, shown on JRC2018F coronal planes (outlines: JRC labels); "
                 "brain mask only", color="white", fontsize=11)
    fig.savefig(os.path.join(figs, "jacobian_coronal.png"), dpi=100, facecolor="black")
    plt.close(fig)
    log("Jacobian figure done")
    print(open(os.path.join(work, "results_table.md")).read())


if __name__ == "__main__":
    main()
