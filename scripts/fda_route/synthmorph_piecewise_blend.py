"""Piecewise routes p01 / p02, part 2: blend s07 and the two lobe maps; images, Jacobian, checks.

    python synthmorph_piecewise_blend.py --config config_synthmorph.json [--run p01|p02]

Maps (FDA 2 um grid -> meanbrain um): phi_s07 = H_B(p + u_s07(p)), phi_lobe = H_lobe(p + u_lobe(p)) inside the lobe's crop.
Central tissue C: FDA mask minus both lobe masks, opened 6 um, largest component. D = distance from C (um).
Weight, per side (L: x > 313 um) and inside that lobe's crop only: w = (1 - cos(pi * clip(D / ramp, 0, 1))) / 2; w = 0 elsewhere.
phi_p01 = (1 - w) phi_s07 + w phi_lobe. Ramp rule per lobe: starting at 30 um, ramp >= 2 x the 95th percentile of
|phi_lobe - phi_s07| over FDA-mask voxels with 0 < D < ramp; otherwise the ramp is widened to that value and rechecked.
Jacobian: det of d phi / d p of the full map, divided by det(H_B), so that s07's values equal its warp-only Jacobian.
Extreme = J < 0.5 or J > 2 on that normalised J. Li cut: FDA lobe-mask voxels mapped by phi, share landing outside the Li
mask or the meanbrain grid. Inverse: damped Newton on phi over Li-mask voxels; residual in meanbrain um.
Outputs in <synthmorph_outdir>/p01/: meanbrain_{raw,depthnorm}_in_{fda,jrc}.nii.gz, blend_weight.nii.gz, fda_to_meanbrain_um.npy,
jacobian_full_norm.nii.gz, jacobian_stats.csv, offsets_vs_jrc.csv, blend_summary.json.
"""
import argparse
import csv
import json
import os
import sys

import ants
import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from bifrost_map import BifrostMap  # noqa: E402
from synthmorph_compose import jac_det, region_masks, warp_in_array_axes  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

GRID_UM = 2.0
RAMP_START = 30.0
RAMP_MAX = 150.0


def apply_h(H, q_vox):
    return (q_vox.astype(np.float64) * GRID_UM) @ H[:3, :3].T + H[:3, 3]


def jac_full(phi):
    g = [[np.gradient(phi[..., c], GRID_UM, axis=a) for a in range(3)] for c in range(3)]
    return (g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
            + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0])).astype(np.float32)


def stats(J, masks, name):
    rows = []
    for reg, m in masks.items():
        v = J[m]
        if not v.size:
            continue
        rows.append({"route": name, "region": reg, "n_vox": int(v.size), "J_min": round(float(v.min()), 3),
                     "J_max": round(float(v.max()), 3), "J_median": round(float(np.median(v)), 3),
                     "pct_J_lt_0": round(float((v < 0).mean() * 100), 4),
                     "pct_extreme": round(float(((v < 0.5) | (v > 2)).mean() * 100), 3)})
    return rows


def invert(phi, targets, p0, iters=25):
    """Damped Newton for phi(p) = target; p in FDA voxels. Returns p and residual (um)."""
    def ev(p):
        return np.stack([ndi.map_coordinates(phi[..., k], p.T, order=1, mode="nearest") for k in range(3)], 1)

    p = p0.copy()
    res = ev(p) - targets
    rn = np.linalg.norm(res, axis=1)
    act = np.where(rn > 1e-2)[0]
    for _ in range(iters):
        if not len(act):
            break
        J = np.empty((len(act), 3, 3))
        for a in range(3):
            e = np.zeros(3)
            e[a] = 0.5
            J[:, :, a] = ev(p[act] + e) - ev(p[act] - e)
        ok = np.abs(np.linalg.det(J)) > 1e-3
        dp = np.zeros((len(act), 3))
        dp[ok] = np.linalg.solve(J[ok], res[act][ok][..., None])[..., 0]
        t = np.ones(len(act))
        todo = np.arange(len(act))
        for _ in range(6):
            cand = p[act[todo]] - t[todo, None] * dp[todo]
            rc = ev(cand) - targets[act[todo]]
            better = np.linalg.norm(rc, axis=1) < rn[act[todo]]
            g = act[todo[better]]
            p[g], res[g], rn[g] = cand[better], rc[better], np.linalg.norm(rc[better], axis=1)
            todo = todo[~better]
            if not len(todo):
                break
            t[todo] *= 0.5
        act = act[rn[act] > 1e-2]
    return p, rn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default="p01", help="piecewise run folder: p01 (SynthMorph lobes) or p02 (ANTs SyN lobes)")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, a.run)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    fda = F.fda_2um(cfg)
    shape = fda.shape
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    jrc = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    jmask = ants.image_read(F.bridge(cfg, "jrc2018f_brainmask_2um.nii.gz")).numpy() > 0
    ids = F.label_ids(cfg)
    fmask = F.fda_mask(cfg).numpy() > 0
    lobes = {s: ants.image_read(os.path.join(root, "p01", f"lobe_mask_{s}.nii.gz")).numpy() > 0 for s in "LR"}
    HB = C.read_h(os.path.join(root, "s07", "affine_stage.mat"))
    det_b = float(np.linalg.det(HB[:3, :3]))
    idx = np.moveaxis(np.indices(shape).astype(np.float32), 0, -1)
    _, u07 = warp_in_array_axes(os.path.join(root, "s07", "bifrost", "transform.h5"), shape)
    phi07 = apply_h(HB, idx + u07)

    central = fmask & ~(lobes["L"] | lobes["R"])
    central = ndi.binary_opening(central, C._ellipsoid((3, 3, 3)))
    lab, n = ndi.label(central)
    central = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    D = ndi.distance_transform_edt(~central, sampling=GRID_UM)

    phi = phi07.copy()
    W = np.zeros(shape, np.float32)
    Jwarp = np.full(shape, np.nan, np.float32)        # lobe SynthMorph warp only (no affine), inside each crop
    summary = {"det_B": det_b, "central_tissue_voxels": int(central.sum()), "lobes": {}}
    for side in "LR":
        d = os.path.join(out, f"lobe_{side}")
        info = json.load(open(os.path.join(d, "run_info.json")))
        lo, hi = np.array(info["crop_vox_lo"]), np.array(info["crop_vox_hi"])
        sel = tuple(slice(int(x), int(y) + 1) for x, y in zip(lo, hi))
        cs = tuple(s.stop - s.start for s in sel)
        assert tuple(np.argsort(cs)) == (2, 1, 0), cs
        H = C.read_h(os.path.join(d, "affine_stage.mat"))
        syn_warp = os.path.join(d, "syn_1Warp.nii.gz")
        if os.path.exists(syn_warp):                 # lobe map from ANTs SyN (p02), evaluated as coordinate images
            fc = ants.image_read(os.path.join(d, "fixed_crop.nii.gz"))
            phi_l, _ = CF.warp_coords(fc, raw, [syn_warp, os.path.join(d, "affine_stage.mat")])
            mv = ants.image_read(os.path.join(root, "s01", "moving_prepared.nii.gz")).numpy()
            mine = ndi.map_coordinates(mv, np.moveaxis(phi_l / GRID_UM, -1, 0), order=1, mode="constant")
            reg = ants.image_read(os.path.join(d, "syn_warped.nii.gz")).numpy()
            J_lobe = ants.create_jacobian_determinant_image(fc, syn_warp).numpy()
        else:                                        # lobe map from bifrost SynthMorph (p01)
            _, u = warp_in_array_axes(os.path.join(d, "bifrost", "transform.h5"), cs)
            cidx = np.moveaxis(np.indices(cs).astype(np.float32), 0, -1)
            ma = ants.image_read(os.path.join(d, "moving_affine_in_fda.nii.gz")).numpy()
            ma = (ma - ma.min()) / (ma.max() - ma.min())
            mine = ndi.map_coordinates(ma, np.moveaxis(cidx + u, -1, 0), order=1, mode="nearest")
            reg = ants.image_read(os.path.join(d, "bifrost", "registered.nii")).numpy()
            J_lobe = jac_det(u)
            phi_l = apply_h(H, cidx + u + lo.astype(np.float32))
        # point-map check against the registration's own warped crop
        check_r = float(np.corrcoef(mine[fmask[sel]], reg[fmask[sel]])[0, 1])
        Dc, fc = D[sel], fmask[sel]
        side_sel = (np.arange(shape[0])[sel[0]] * GRID_UM > 313.0) == (side == "L")
        side_c = np.broadcast_to(side_sel[:, None, None], cs)
        ramp, log = RAMP_START, []
        delta = np.linalg.norm(phi_l - phi07[sel], axis=-1)
        for _ in range(8):
            zone = fc & side_c & (Dc > 0) & (Dc < ramp)
            p95 = float(np.percentile(delta[zone], 95))
            log.append({"ramp_um": ramp, "p95_um": round(p95, 2), "median_um": round(float(np.median(delta[zone])), 2),
                        "max_um": round(float(delta[zone].max()), 2), "passes_2x": bool(ramp >= 2 * p95)})
            if ramp >= 2 * p95 or ramp >= RAMP_MAX:
                break
            ramp = float(min(RAMP_MAX, np.ceil(p95)*2))
        w = 0.5 * (1 - np.cos(np.pi * np.clip(Dc / ramp, 0, 1))) * side_c
        W[sel] = w.astype(np.float32)
        phi[sel] = (1 - w[..., None]) * phi07[sel] + w[..., None] * phi_l
        Jwarp[sel] = np.where(side_c, J_lobe, np.nan)
        # FDA-mask voxels on a crop face that is not a grid face, with w > 0: w jumps to 0 just outside
        faces = np.zeros(cs, bool)
        for ax in range(3):
            if lo[ax] > 0:
                faces[(slice(None),) * ax + (0,)] = True
            if hi[ax] < shape[ax] - 1:
                faces[(slice(None),) * ax + (-1,)] = True
        summary["lobes"][side] = {"seed": info["seed"], "crop_um_lo": info["crop_um_lo"], "crop_um_hi": info["crop_um_hi"],
                                  "ramp_um_final": ramp, "ramp_log": log, "bifrost_point_map_r": round(check_r, 6),
                                  "fda_mask_voxels_on_inner_crop_faces_with_w_gt_0": int((faces & fc & (w > 0)).sum())}
        print(side, summary["lobes"][side], flush=True)
    np.save(o("fda_to_meanbrain_um.npy"), phi.astype(np.float32))
    C.write(fda.new_image_like(W), o("blend_weight.nii.gz"))

    # ---- identical to s07 outside the ramp
    z0 = W == 0
    summary["s07_check"] = {"w0_voxels": int(z0.sum()), "w0_fda_mask_voxels": int((z0 & fmask).sum()),
                            "map_max_diff_um_at_w0": float(np.abs(phi - phi07)[z0].max()),
                            "map_array_equal_at_w0": bool(np.array_equal(phi[z0], phi07[z0]))}

    # ---- images
    hi_m = (np.array(raw.shape) - 1) * GRID_UM
    ok = np.all((phi >= 0) & (phi <= hi_m), axis=-1)
    BM = BifrostMap(absp("bifrost_h5"))
    pj = np.indices(jrc.shape).reshape(3, -1).T.astype(np.float64) * 2.0
    x = BM.forward(pj, lobe_mask=True)
    m_j = np.stack([CF.sample(phi[..., k], x, 2.0) for k in range(3)], 1)
    ok_j = CF.sample(ok.astype(np.float32), x, 2.0, order=0) > 0.5
    w_j = CF.sample((ndi.binary_dilation(W > 0, iterations=1)).astype(np.float32), x, 2.0, order=0).reshape(jrc.shape) > 0.5
    vj_dn = None
    for nm, img in (("raw", raw), ("depthnorm", dn)):
        vf = np.where(ok.reshape(-1), CF.sample(img.numpy(), phi.reshape(-1, 3), 2.0), 0.0).reshape(shape).astype(np.float32)
        C.write(fda.new_image_like(vf), o(f"meanbrain_{nm}_in_fda.nii.gz"))
        vj = np.where(ok_j, CF.sample(img.numpy(), m_j, 2.0), 0.0).reshape(jrc.shape).astype(np.float32)
        C.write(jrc.new_image_like(vj), o(f"meanbrain_{nm}_in_jrc.nii.gz"))
        if nm == "depthnorm":
            vj_dn, vf_dn = vj, vf
    s07_f = ants.image_read(os.path.join(root, "s07", "meanbrain_depthnorm_in_fda.nii.gz")).numpy()
    s07_j = ants.image_read(os.path.join(root, "s07", "meanbrain_depthnorm_in_jrc.nii.gz")).numpy()
    far = ~ndi.binary_dilation(W > 0, iterations=1)
    summary["s07_check"].update({"fda_image_max_abs_diff_at_w0_fda_mask": float(np.abs(vf_dn - s07_f)[far & fmask].max()),
                                 "jrc_image_max_abs_diff_outside_ramp_in_jrc_mask": float(np.abs(vj_dn - s07_j)[~w_j & jmask].max()),
                                 "jrc_mask_voxels_compared": int((~w_j & jmask).sum()),
                                 "jrc_mask_voxels_total": int(jmask.sum())})

    # ---- Jacobian, full map / det(H_B), per region
    Jp, J7 = jac_full(phi) / det_b, jac_full(phi07) / det_b
    C.write(fda.new_image_like(Jp), o("jacobian_full_norm.nii.gz"))
    side_x = (np.arange(shape[0]) * GRID_UM > 313.0)[:, None, None]
    fm = region_masks(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um.nii.gz"), ids, shape)
    regs = {"ramp_L": (W > 0) & (W < 1) & fmask & side_x, "ramp_R": (W > 0) & (W < 1) & fmask & ~side_x,
            "lobe_core_L": (W == 1) & fmask & side_x, "lobe_core_R": (W == 1) & fmask & ~side_x,
            "w0_fda_mask": z0 & fmask, **fm}
    rows = stats(Jp, regs, a.run) + stats(J7, regs, "s07")
    lobe_regs = {k: regs[k] for k in ("ramp_L", "ramp_R", "lobe_core_L", "lobe_core_R")}
    rows += stats(Jp * det_b, lobe_regs, f"{a.run} full map, not normalised")
    rows += stats(Jwarp, lobe_regs, f"{a.run} lobe warp only")
    summary["ramp_share_of_lobe_mask_pct"] = {s: round(float(((W > 0) & (W < 1))[lobes[s]].mean() * 100), 1) for s in "LR"}
    summary["core_share_of_lobe_mask_pct"] = {s: round(float((W == 1)[lobes[s]].mean() * 100), 1) for s in "LR"}
    # ---- L vs R lobe affine, mirrored: L point -> mirror across FDA x = 313 -> H_R -> mirror across meanbrain x = 334
    HL, HR = (C.read_h(os.path.join(out, f"lobe_{s}", "affine_stage.mat")) for s in "LR")
    pts_um = np.argwhere(lobes["L"])[::4] * GRID_UM
    mir = pts_um * np.array([-1.0, 1.0, 1.0]) + np.array([626.0, 0.0, 0.0])
    m_r = mir @ HR[:3, :3].T + HR[:3, 3]
    m_r = m_r * np.array([-1.0, 1.0, 1.0]) + np.array([668.0, 0.0, 0.0])
    d_lr = np.linalg.norm(pts_um @ HL[:3, :3].T + HL[:3, 3] - m_r, axis=1)
    summary["lobe_affines_mirrored_L_vs_R_um"] = {"median": round(float(np.median(d_lr)), 2), "max": round(float(d_lr.max()), 2)}
    summary["lobe_affine_det"] = {"L": round(float(np.linalg.det(HL[:3, :3])), 4), "R": round(float(np.linalg.det(HR[:3, :3])), 4)}
    with open(o("jacobian_stats.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    summary["central_label_voxels_with_w_gt_0_pct"] = round(float((W[fm["central_brain"]] > 0).mean() * 100), 3)

    # ---- share of each FDA lobe mask mapped outside the Li mask / meanbrain grid
    summary["li_cut"] = {}
    for side in "LR":
        pts = np.argwhere(lobes[side])
        for nm, field in ((a.run, phi), ("s07", phi07)):
            m = field[tuple(pts.T)]
            inside = np.all((m >= 0) & (m <= hi_m), axis=1)
            v = np.zeros(len(pts), bool)
            v[inside] = li[tuple(np.rint(m[inside] / GRID_UM).astype(int).T)]
            summary["li_cut"][f"{side}_{nm}"] = {"pct_outside_li_or_grid": round(float((~v).mean() * 100), 2),
                                                 "pct_outside_grid": round(float((~inside).mean() * 100), 2)}

    # ---- numerical inverse on Li-mask voxels
    tgt = np.argwhere(li).astype(np.float64) * GRID_UM
    hbi = np.linalg.inv(HB[:3, :3])
    p0 = (tgt - HB[:3, 3]) @ hbi.T / GRID_UM
    pv, rn = invert(phi.astype(np.float32), tgt, p0)
    in_grid = np.all((pv >= 0) & (pv <= np.array(shape) - 1), axis=1)
    r = rn[in_grid]
    summary["inverse"] = {"li_voxels": int(len(tgt)), "pct_in_fda_grid": round(float(in_grid.mean() * 100), 2),
                          "residual_um_median": round(float(np.median(r)), 4), "residual_um_p99": round(float(np.percentile(r, 99)), 3),
                          "residual_um_max": round(float(r.max()), 2), "pct_residual_gt_0p5um": round(float((r > 0.5).mean() * 100), 3)}

    # ---- offsets vs JRC2018F
    offs = [{"run": a.run, **row} for row in F.region_offsets(cfg, jrc.numpy(), vj_dn, 1.0, 0.5, mode="grad")]
    with open(o("offsets_vs_jrc.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(offs[0]))
        w_.writeheader()
        w_.writerows(offs)
    summary["offset_median_um_grad"] = float(np.median([r_["dist_um"] for r_ in offs]))
    summary["r_vs_jrc"] = round(float(np.corrcoef(jrc.numpy()[jmask], vj_dn[jmask])[0, 1]), 3)
    with open(o("blend_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float))
    for r_ in rows:
        print(r_)
    for r_ in offs:
        print(r_)


if __name__ == "__main__":
    main()
