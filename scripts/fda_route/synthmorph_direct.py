"""Direct route d01: SynthMorph meanbrain -> JRC2018F, no FDA. Recipe of s07, with JRC2018F (2 um) as the fixed image.

    python synthmorph_direct.py --config config_synthmorph.json --stage prepare
    python synthmorph_run.py    --config config_synthmorph.json --runs d01
    python synthmorph_direct.py --config config_synthmorph.json --stage compose

prepare: scores the two starting affines (direct bridge affine stage, init_luke used as a JRC raster -> meanbrain affine) on
the CLAHE images inside the JRC2018F brain mask (mutual information of common.mutual_information, 32 bins), takes the higher;
Affine (settings of synthmorph_prepare.AFF, seed 1, one ITK thread) on CLAHE 21x21x32 clip 0.03 images (moving = s03's);
moving for SynthMorph = s01's moving_prepared (no CLAHE) resampled with that affine, fixed = JRC2018F, min-max only.
(bifrost's fixed file names are kept: moving_affine_in_fda.nii.gz holds the image on the JRC2018F grid.)
compose: JRC voxel p -> H(p + s(p)) = meanbrain point; plain meanbrain in JRC2018F; Jacobian of the SynthMorph warp (no affine)
with masks from the JRC2018F labels on the same grid; JRC labels on the meanbrain (numerical inverse, nearest); Dice vs r18;
region offsets vs JRC2018F; traced MB_PED centres vs the tube axis. Outputs in <synthmorph_outdir>/d01/.
"""
import argparse
import csv
import json
import os
import shutil
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from synthmorph_affine_report import decompose  # noqa: E402
from synthmorph_compose import OL_SETS, dice_summary, dice_table, jac_det, jac_stats, warp_in_array_axes, write_csv  # noqa: E402
from synthmorph_ped_sagittal import SEED_L_UM, SEED_R_UM, dark_ratio, track_tube  # noqa: E402
from synthmorph_piecewise_blend import invert  # noqa: E402
from synthmorph_prepare import AFF, CLIP, PHYS, config, prep  # noqa: E402

GRID_UM = 2.0


def prepare(cfg, absp, out):
    root = absp("synthmorph_outdir")
    o = lambda n: os.path.join(out, n)  # noqa: E731
    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    jm = ants.image_read(F.bridge(cfg, "jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    fix_c = prep(jrc, PHYS)
    mov_c = ants.image_read(os.path.join(root, "s03", "moving_prepared.nii.gz"))
    C.write(fix_c, o("fixed_clahe.nii.gz"))
    cands = {"direct bridge affine": F.bridge(cfg, f"affine_stage_{cfg['compare_bridge_run']}.txt"),
             "init_luke": os.path.join(cfg["outdir"], "init_luke.txt")}
    scores = {}
    for nm, p in cands.items():
        H = C.read_h(p)
        w = C.warp_h(H, mov_c, fix_c).numpy()
        mi = C.mutual_information(fix_c.numpy()[jm], w[jm])
        scores[nm] = {"file": os.path.basename(p), "mi": round(float(mi[0]), 5), "nmi": round(float(mi[1]), 5),
                      "det": round(float(np.linalg.det(H[:3, :3])), 4),
                      "singular_values": np.round(np.linalg.svd(H[:3, :3], compute_uv=False), 3).tolist(),
                      "r_clahe_in_jrc_mask": round(float(np.corrcoef(fix_c.numpy()[jm], w[jm])[0, 1]), 4)}
    best = max(scores, key=lambda k: scores[k]["mi"])
    H0 = C.read_h(cands[best])
    # check of the direct bridge's direction against its own affine-stage image
    br = C.read_h(cands["direct bridge affine"])
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    ref = ants.image_read(F.bridge(cfg, f"meanbrain_in_jrc_affine_{cfg['compare_bridge_run']}.nii.gz")).numpy()
    scores["direct bridge affine"]["r_vs_its_saved_affine_image"] = round(
        float(np.corrcoef(C.warp_h(br, raw, jrc).numpy().ravel(), ref.ravel())[0, 1]), 4) if ref.shape == jrc.shape else "shape differs"
    C.write_h(H0, o("init.mat"))
    reg = C.register(fix_c, mov_c, random_seed=1, type_of_transform="Affine", initial_transform=[o("init.mat")],
                     outprefix=o("_tmp_aff_"), **AFF)
    H = C.registration_h(reg, mov_c, fix_c, H0)
    C.write_h(H, o("affine_stage.mat"))
    for f in os.listdir(out):
        if f.startswith("_tmp_"):
            os.remove(o(f))
    mov = ants.image_read(os.path.join(root, "s01", "moving_prepared.nii.gz"))
    fix = prep(jrc, None)
    C.write(fix, o("fixed_prepared.nii.gz"))
    C.write(C.warp_h(H, mov, fix), o("moving_affine_in_fda.nii.gz"))
    dec = decompose(H)
    info = {"run": "d01", "fixed": "JRC2018F 2 um (jrc2018f_2um_stripped)", "start_candidates": scores, "start_chosen": best,
            "clip_limit": CLIP, "clahe_kernel_vox": list(PHYS),
            "affine": {"seed": 1, "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default"),
                       **{k: list(v) if isinstance(v, tuple) else v for k, v in AFF.items()}},
            "affine_det": round(dec["det"], 4), "scale_xyz": np.round(dec["scale"], 3).tolist(),
            "rotation_deg_xyz": np.round(dec["rotation_deg_xyz"], 2).tolist(),
            "shear_xy_xz_yz": np.round(dec["shear_xy_xz_yz"], 3).tolist(),
            "singular_values": np.round(dec["singular_values"], 3).tolist(),
            "command_prepare": " ".join([sys.executable] + sys.argv)}
    with open(o("run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=1))


def compose(cfg, absp, out):
    root = absp("synthmorph_outdir")
    o = lambda n: os.path.join(out, n)  # noqa: E731
    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    shape = jrc.shape
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    lab = np.rint(ants.image_read(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(np.int32)
    jmask = ants.image_read(F.bridge(cfg, "jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}
    H = C.read_h(o("affine_stage.mat"))
    M, t = H[:3, :3], H[:3, 3]
    _, u = warp_in_array_axes(o("bifrost/transform.h5"), shape)
    q = np.moveaxis(np.indices(shape).astype(np.float32), 0, -1) + u
    ma = ants.image_read(o("moving_affine_in_fda.nii.gz")).numpy()
    ma = (ma - ma.min()) / (ma.max() - ma.min())
    mine = ndi.map_coordinates(ma, np.moveaxis(q, -1, 0), order=1, mode="nearest").astype(np.float32)
    reg = ants.image_read(o("bifrost/registered.nii")).numpy()
    check = round(float(np.corrcoef(mine[jmask], reg[jmask])[0, 1]), 6)
    phi = (q.astype(np.float64) * GRID_UM) @ M.T + t
    np.save(o("jrc_to_meanbrain_um.npy"), phi.astype(np.float32))
    hi = (np.array(raw.shape) - 1) * GRID_UM
    ok = np.all((phi >= 0) & (phi <= hi), axis=-1)
    vj = None
    for nm, img in (("raw", raw), ("depthnorm", dn)):
        v = np.where(ok.reshape(-1), CF.sample(img.numpy(), phi.reshape(-1, 3), 2.0), 0.0).reshape(shape).astype(np.float32)
        C.write(jrc.new_image_like(v), o(f"meanbrain_{nm}_in_jrc.nii.gz"))
        if nm == "depthnorm":
            vj = v
    J = jac_det(u)
    C.write(jrc.new_image_like(J), o("jacobian_synthmorph_jrc_2um.nii.gz"))
    ol = {k: np.isin(lab, [ids[n] for n in v]) for k, v in OL_SETS.items()}
    masks = {**ol, "central_brain": (lab > 0) & ~ol["optic_lobe_L"] & ~ol["optic_lobe_R"]}
    jr = jac_stats(J, masks, "d01")
    write_csv(o("jacobian_stats.csv"), jr)
    # labels on the meanbrain, through the numerical inverse of the same map
    sel = ndi.binary_dilation(li, iterations=6)
    tg = np.argwhere(sel).astype(np.float64) * GRID_UM
    p0 = (tg - t) @ np.linalg.inv(M).T / GRID_UM
    pv, rn = invert(phi.astype(np.float32), tg, p0)
    inside = np.all((pv >= 0) & (pv <= np.array(shape) - 1), axis=1)
    L = np.zeros(raw.shape, np.int32)
    idx = np.argwhere(sel)[inside]
    L[tuple(idx.T)] = ndi.map_coordinates(lab.astype(np.float32), pv[inside].T, order=0).astype(np.int32)
    C.write(raw.new_image_like(L.astype(np.float32)), o("jrc_labels_in_meanbrain.nii.gz"))
    L18 = np.rint(ants.image_read(os.path.join(root, "jrc_labels_in_meanbrain_r18_flow5.nii.gz")).numpy()).astype(np.int32)
    dr = dice_table(L, L18, names)
    write_csv(o("dice_vs_r18_per_label.csv"), dr)
    ds = dice_summary(dr)
    offs = [{"run": "d01", **r} for r in F.region_offsets(cfg, jrc.numpy(), vj, 1.0, 0.5, mode="grad")]
    write_csv(o("offsets_vs_jrc.csv"), offs)
    # traced MB_PED centres vs the dark tube axis, as synthmorph_ped_axis.py
    R = dark_ratio(dn.numpy())
    rows = []
    for side, seed in (("L", SEED_L_UM), ("R", SEED_R_UM)):
        p = np.argwhere(lab == ids[f"MB_PED_{side}"]).mean(0) * GRID_UM
        m = np.array([CF.sample(phi[..., k], p[None], GRID_UM)[0] for k in range(3)])
        track, _, first, last = track_tube(R, seed)
        ks = np.arange(first, last + 1)
        ax_all = ndi.gaussian_filter1d(np.array([track[k][0] * GRID_UM for k in ks], float), 2.0, axis=0, mode="nearest")
        ax = np.array([np.interp(m[2], ks * GRID_UM, ax_all[:, i]) for i in range(2)])
        rows.append({"side": side, "mb_x_um": round(m[0], 1), "mb_y_um": round(m[1], 1), "mb_z_um": round(m[2], 1),
                     "axis_x_um": round(ax[0], 1), "axis_y_um": round(ax[1], 1), "dx_um": round(m[0] - ax[0], 1),
                     "dy_um": round(m[1] - ax[1], 1), "dist_axis_um": round(float(np.hypot(*(m[:2] - ax))), 1),
                     "dz_mid_um": round(m[2] - (first + last) // 2 * GRID_UM, 1)})
    write_csv(o("mb_ped_trace.csv"), rows)
    summ = json.load(open(o("run_info.json")))
    summ.update({"point_map_r_vs_registered": check, "r_vs_jrc": round(float(np.corrcoef(jrc.numpy()[jmask], vj[jmask])[0, 1]), 3),
                 "dice_vs_r18": ds, "offset_median_um_grad": float(np.median([r["dist_um"] for r in offs])),
                 "inverse_residual_um": {"median": round(float(np.median(rn[inside])), 4), "max": round(float(rn[inside].max()), 2),
                                         "pct_gt_0p5um": round(float((rn[inside] > 0.5).mean() * 100), 3)},
                 "pct_jrc_mask_mapped_inside_meanbrain_grid": round(float(ok[jmask].mean() * 100), 2)})
    with open(o("run_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps({k: summ[k] for k in ("point_map_r_vs_registered", "r_vs_jrc", "dice_vs_r18", "offset_median_um_grad",
                                           "inverse_residual_um", "pct_jrc_mask_mapped_inside_meanbrain_grid")}, indent=1))
    for r in jr + offs + rows:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=("prepare", "compose"))
    a = ap.parse_args()
    cfg, absp = config(a.config)
    out = os.path.join(absp("synthmorph_outdir"), "d01")
    os.makedirs(out, exist_ok=True)
    if a.stage == "prepare":
        prepare(cfg, absp, out)
    else:
        compose(cfg, absp, out)


if __name__ == "__main__":
    main()
