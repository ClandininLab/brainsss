"""Landmark route: meanbrain -> published FDA from clicked landmarks, then -> JRC2018F via BIFROST.

    python landmark_route.py --config config_local.json [--syn] [--loo-syn] [--force-affine similarity|affine]
                             [--landmarks path.csv] [--outdir dir] [--no-compose]

Input: <landmarks_outdir>/landmarks_fda.csv (slicer_to_landmarks_fda.py): per landmark FDA point p_i and meanbrain
point m_i (header-stripped um) and a weight. The transform T maps an FDA point to a meanbrain point (the pull-back
used to warp the meanbrain into FDA space; same convention as the sweep and scripts/jrc_bridge):
  stage 1  landmark affine     T1(p) = H p                 weighted least squares; 'similarity' (rotation + uniform
                                                           scale + translation, weighted Umeyama) and 'affine' (12
                                                           parameters) are both fitted, the lower leave-one-out (LOO)
                                                           error wins unless --force-affine
  stage 2  landmark warp       T2(p) = H (p + d(p))        d = smooth cubic BSpline displacement field on the FDA 2 um
                                                           grid (ants.fit_bspline_displacement_field, free boundary) fitted to the
                                                           affine residuals H^-1 m_i - p_i (weighted); the (mesh size,
                                                           fitting levels) setting is chosen by LOO error among a small
                                                           grid; settings that fold (Jacobian <= 0.2 in the FDA mask)
                                                           are rejected; "none" (stage 1 only) is a candidate too
  stage 3  optional SyN        T3(p) = T2(W(p))            --syn: gentle masked SyN (CC r4, flow 5, total 0, 40x20x0,
                                                           grad 0.1, seed 2, FDA mask dilated 6 um) between the FDA and
                                                           the meanbrain pre-warped by T2. Landmark error is in-sample
                                                           unless --loo-syn (one SyN per left-out landmark; slow).
Metric: LOO landmark error (um, in the meanbrain frame): refit without landmark i, map p_i, distance to m_i.
Then every stage is composed with BIFROST (compose_fda_route.compose) and the zoom check (zoom_rings.py) is re-run on
the chosen stage. Seeded; run with ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 for bit-reproducible SyN.
Outputs in <landmarks_outdir>/route/ (or --outdir): transforms (landmark_affine.mat, bspline_disp.nii.gz,
bspline_disp_inverse.nii.gz, syn_1Warp/InverseWarp.nii.gz), loo_affine.csv, loo_bspline_grid.csv,
landmark_errors.csv, meanbrain_depthnorm_in_fda_<stage>.nii.gz, gallery_<stage>.png, offsets_fda_<stage>.csv
(gradient NCC, FDA space), route_summary.json; compose outputs in <compose_outdir>/ with tag lm_<stage>.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import ants
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import sweep_runs as SR  # noqa: E402
import compose_fda_route as CF  # noqa: E402

BSPLINE_GRID = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]     # (mesh_size, number_of_fitting_levels)
SYN = {"cc_radius": 4, "flow_sigma": 5.0, "total_sigma": 0.0, "iterations": (40, 20, 0), "grad_step": 0.1}
MIN_LANDMARKS = 8


# --------------------------------------------------------------------------- affine fits
def fit_affine(P, M, w):
    X = np.c_[P, np.ones(len(P))] * np.sqrt(w)[:, None]
    Y = M * np.sqrt(w)[:, None]
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    H = np.eye(4)
    H[:3, :] = B.T
    return H


def fit_similarity(P, M, w):
    """Weighted Umeyama: M ~ s R P + t, proper rotation (the meanbrain -> FDA orientation change is two flips)."""
    w = w / w.sum()
    mp, mm = w @ P, w @ M
    Pc, Mc = P - mp, M - mm
    S = (Mc * w[:, None]).T @ Pc
    U, D, Vt = np.linalg.svd(S)
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = np.trace(np.diag(D) @ E) / (w @ (Pc ** 2).sum(1))
    H = np.eye(4)
    H[:3, :3] = s * R
    H[:3, 3] = mm - s * R @ mp
    return H


FITS = {"similarity": fit_similarity, "affine": fit_affine}


def apply_h(H, P):
    return P @ H[:3, :3].T + H[:3, 3]


# --------------------------------------------------------------------------- BSpline residual warp
def fit_field(fda, P, D, w, mesh, levels):
    return ants.fit_bspline_displacement_field(
        displacement_origins=P.astype(float), displacements=D.astype(float), displacement_weights=w.astype(float),
        origin=list(fda.origin), spacing=list(fda.spacing), size=list(fda.shape), direction=fda.direction,
        number_of_fitting_levels=levels, mesh_size=mesh, spline_order=3, enforce_stationary_boundary=False)


def field_array(field):
    a = field.numpy()
    return a if a.shape[-1] == 3 else np.moveaxis(a, 0, -1)


def sample_field(arr, P, sp=2.0):
    return np.stack([ndi.map_coordinates(arr[..., k], (P / sp).T, order=1, mode="nearest") for k in range(3)], 1)


def map_points(P, steps, sp=2.0):
    """Apply steps in order to FDA points: ('field', arr) -> p + u(p); ('H', H) -> H p."""
    Q = P.copy()
    for kind, v in steps:
        Q = Q + sample_field(v, Q, sp) if kind == "field" else apply_h(v, Q)
    return Q


def jac_min(arr, mask, sp=2.0):
    g = [np.gradient(arr[..., k], sp) for k in range(3)]
    J = np.empty(arr.shape[:3] + (3, 3), np.float32)
    for i in range(3):
        for j in range(3):
            J[..., i, j] = g[i][j] + (1.0 if i == j else 0.0)
    det = np.linalg.det(J[mask])
    return float(det.min()), float(np.percentile(det, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--landmarks", default=None, help="default <landmarks_outdir>/landmarks_fda.csv")
    ap.add_argument("--outdir", default=None, help="default <landmarks_outdir>/route")
    ap.add_argument("--force-affine", choices=list(FITS), default=None)
    ap.add_argument("--syn", action="store_true", help="also run the optional gentle masked SyN (stage 3)")
    ap.add_argument("--loo-syn", action="store_true", help="LOO error for the SyN stage (one SyN per landmark)")
    ap.add_argument("--no-compose", action="store_true", help="skip the BIFROST composition and the zoom check")
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    absp = lambda k: os.path.normpath(os.path.join(base, cfg[k]))  # noqa: E731
    lmdir = absp("landmarks_outdir")
    out = a.outdir or os.path.join(lmdir, "route")
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731

    rows = list(csv.DictReader(open(a.landmarks or os.path.join(lmdir, "landmarks_fda.csv"))))
    names = [r["name"] for r in rows]
    P = np.array([[float(r[f"fda_{c}"]) for c in "xyz"] for r in rows])
    M = np.array([[float(r[f"mb_{c}"]) for c in "xyz"] for r in rows])
    w = np.array([float(r.get("weight") or 1.0) for r in rows])
    n = len(rows)
    if n < MIN_LANDMARKS:
        sys.exit(f"only {n} landmarks with both points; need >= {MIN_LANDMARKS}")
    log(f"{n} landmarks")
    fda = F.fda_2um(cfg)
    fmask = F.fda_mask(cfg).numpy() > 0
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    summ = {"n_landmarks": n, "landmarks": names, "weights": w.tolist(),
            "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default")}
    err = {"name": names}

    # ---- stage 1: affine, LOO
    loo_aff = {}
    with open(o("loo_affine.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["fit", "name", "loo_err_um", "insample_err_um"])
        for kind, fit in FITS.items():
            Hall = fit(P, M, w)
            ins = np.linalg.norm(apply_h(Hall, P) - M, axis=1)
            loo = np.array([np.linalg.norm(apply_h(fit(np.delete(P, i, 0), np.delete(M, i, 0), np.delete(w, i)),
                                                   P[i:i + 1])[0] - M[i]) for i in range(n)])
            loo_aff[kind] = (Hall, loo, ins)
            for nm, e1, e2 in zip(names, loo, ins):
                wr.writerow([kind, nm, round(e1, 2), round(e2, 2)])
            log(f"affine '{kind}': LOO median {np.median(loo):.1f} mean {loo.mean():.1f} max {loo.max():.1f} um "
                f"({names[int(np.argmax(loo))]}); in-sample mean {ins.mean():.1f}")
    kind = a.force_affine or min(loo_aff, key=lambda k: loo_aff[k][1].mean())
    H, loo1, ins1 = loo_aff[kind]
    C.write_h(H, o("landmark_affine.mat"))
    summ["affine"] = {"chosen": kind, "det": float(np.linalg.det(H[:3, :3])),
                      "singular_values": np.linalg.svd(H[:3, :3], compute_uv=False).round(3).tolist(),
                      **{f"{k}_loo_mean_um": float(v[1].mean()) for k, v in loo_aff.items()},
                      **{f"{k}_loo_median_um": float(np.median(v[1])) for k, v in loo_aff.items()}}
    err["affine_loo"], err["affine_insample"] = loo1, ins1
    fit_one = FITS[kind]

    # ---- stage 2: BSpline residual warp, LOO over the grid
    Hinv = np.linalg.inv(H)

    def resid(Hx, Pm, Mm):
        return apply_h(np.linalg.inv(Hx), Mm) - Pm

    grid_rows = []
    best = ("none", None, loo1)
    for mesh, lev in BSPLINE_GRID:
        loo = np.empty(n)
        for i in range(n):
            keep = np.arange(n) != i
            Hk = fit_one(P[keep], M[keep], w[keep])
            fk = field_array(fit_field(fda, P[keep], resid(Hk, P[keep], M[keep]), w[keep], mesh, lev))
            loo[i] = np.linalg.norm(map_points(P[i:i + 1], [("field", fk), ("H", Hk)])[0] - M[i])
        fall = field_array(fit_field(fda, P, resid(H, P, M), w, mesh, lev))
        jmin, jp1 = jac_min(fall, fmask)
        ins = np.linalg.norm(map_points(P, [("field", fall), ("H", H)]) - M, axis=1)
        ok = jmin > 0.2
        grid_rows.append({"mesh_size": mesh, "levels": lev, "loo_mean_um": round(loo.mean(), 2),
                          "loo_median_um": round(float(np.median(loo)), 2), "loo_max_um": round(loo.max(), 2),
                          "insample_mean_um": round(ins.mean(), 2), "jac_min": round(jmin, 3), "jac_p01": round(jp1, 3),
                          "accepted": ok})
        log(f"bspline mesh {mesh} levels {lev}: LOO mean {loo.mean():.1f} median {np.median(loo):.1f} max "
            f"{loo.max():.1f}; in-sample {ins.mean():.1f}; jac min {jmin:.2f}{'' if ok else ' REJECTED'}")
        if ok and loo.mean() < best[2].mean():
            best = ((mesh, lev), (fall, ins), loo)
    with open(o("loo_bspline_grid.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(grid_rows[0]))
        wr.writeheader()
        wr.writerows(grid_rows)
    stages = {"affine": {"tl": [o("landmark_affine.mat")], "tl_inv": [o("landmark_affine.mat")], "inv": [True],
                         "steps": [("H", H)]}}
    if best[0] == "none":
        log("no BSpline setting beats the affine in LOO error; stage 2 = affine")
        summ["bspline"] = {"chosen": None}
    else:
        (mesh, lev), (fall, ins2), loo2 = best
        fimg = ants.from_numpy(fall.astype(np.float32), origin=fda.origin, spacing=fda.spacing,
                               direction=fda.direction, has_components=True)
        ants.image_write(fimg, o("bspline_disp.nii.gz"))
        finv = ants.invert_displacement_field(fimg, fimg * 0.0, maximum_number_of_iterations=50)
        ants.image_write(finv, o("bspline_disp_inverse.nii.gz"))
        summ["bspline"] = {"chosen": {"mesh_size": mesh, "levels": lev}, "loo_mean_um": float(loo2.mean()),
                           "loo_median_um": float(np.median(loo2))}
        err["bspline_loo"], err["bspline_insample"] = loo2, ins2
        stages["bspline"] = {"tl": [o("bspline_disp.nii.gz"), o("landmark_affine.mat")],
                             "tl_inv": [o("landmark_affine.mat"), o("bspline_disp_inverse.nii.gz")],
                             "inv": [True, False], "steps": [("field", fall), ("H", H)]}
    last = "bspline" if "bspline" in stages else "affine"

    # ---- stage 3: optional gentle masked SyN on top of the landmark map
    if a.syn:
        mov, _ = F.prepare_moving(cfg, {"mask": "li"})
        pre = ants.apply_transforms(fda, mov, transformlist=stages[last]["tl"])
        mk = ndi.binary_dilation(fmask, iterations=3)
        reg = C.register(fda, pre, random_seed=2, type_of_transform="SyNOnly", syn_metric="CC",
                         syn_sampling=SYN["cc_radius"], reg_iterations=SYN["iterations"],
                         flow_sigma=SYN["flow_sigma"], total_sigma=SYN["total_sigma"], grad_step=SYN["grad_step"],
                         mask=fda.new_image_like(mk.astype(np.float32)), outprefix=o("syn_"))
        warp = [t for t in reg["fwdtransforms"] if t.endswith("Warp.nii.gz")][0]
        iwarp = [t for t in reg["invtransforms"] if t.endswith("InverseWarp.nii.gz")][0]
        W = field_array(ants.image_read(warp))
        steps = [("field", W)] + stages[last]["steps"]
        ins3 = np.linalg.norm(map_points(P, steps) - M, axis=1)
        err["syn_insample"] = ins3
        stages["syn"] = {"tl": [warp] + stages[last]["tl"], "tl_inv": stages[last]["tl_inv"] + [iwarp],
                         "inv": stages[last]["inv"] + [False], "steps": steps}
        jj = ants.create_jacobian_determinant_image(fda, warp).numpy()[fmask]
        summ["syn"] = {"params": SYN, "insample_mean_um": float(ins3.mean()),
                       "insample_mean_before_um": float(np.linalg.norm(map_points(P, stages[last]["steps"]) - M,
                                                                       axis=1).mean()),
                       "jac_min": float(jj.min()), "jac_frac_below_0.5": float((jj < 0.5).mean())}
        log(f"SyN: landmark error in-sample {ins3.mean():.1f} um (before {summ['syn']['insample_mean_before_um']:.1f})")
        if a.loo_syn:
            loo3 = np.empty(n)
            for i in range(n):
                keep = np.arange(n) != i
                Hk = fit_one(P[keep], M[keep], w[keep])
                st = [("H", Hk)]
                tlk = [C.write_h(Hk, o(f"_loo_aff.mat"))]
                if last == "bspline":
                    fk = fit_field(fda, P[keep], resid(Hk, P[keep], M[keep]), w[keep], *summ["bspline"]["chosen"].values())
                    ants.image_write(fk, o("_loo_disp.nii.gz"))
                    st = [("field", field_array(fk))] + st
                    tlk = [o("_loo_disp.nii.gz")] + tlk
                prek = ants.apply_transforms(fda, mov, transformlist=tlk)
                rk = C.register(fda, prek, random_seed=2, type_of_transform="SyNOnly", syn_metric="CC",
                                syn_sampling=SYN["cc_radius"], reg_iterations=SYN["iterations"],
                                flow_sigma=SYN["flow_sigma"], total_sigma=SYN["total_sigma"],
                                grad_step=SYN["grad_step"], mask=fda.new_image_like(mk.astype(np.float32)),
                                outprefix=o("_loo_syn_"))
                wk = field_array(ants.image_read([t for t in rk["fwdtransforms"] if t.endswith("Warp.nii.gz")][0]))
                loo3[i] = np.linalg.norm(map_points(P[i:i + 1], [("field", wk)] + st)[0] - M[i])
                log(f"  LOO SyN {i + 1}/{n}: {loo3[i]:.1f} um")
            for fn in os.listdir(out):
                if fn.startswith("_loo_"):
                    os.remove(o(fn))
            err["syn_loo"] = loo3
            summ["syn"]["loo_mean_um"] = float(loo3.mean())
            summ["syn"]["loo_median_um"] = float(np.median(loo3))

    with open(o("landmark_errors.csv"), "w", newline="") as f:
        keys = list(err)
        wr = csv.writer(f)
        wr.writerow(keys)
        for i in range(n):
            wr.writerow([err[k][i] if k == "name" else round(float(err[k][i]), 2) for k in keys])

    # ---- per stage: warped meanbrain in FDA, convention check, FDA-space offsets, gallery, coordinate maps
    sc = SR.display_scales(cfg)
    fa = fda.numpy()
    maps = {}
    for st, S in stages.items():
        dn_w = ants.apply_transforms(fda, dn, transformlist=S["tl"])
        C.write(dn_w, o(f"meanbrain_depthnorm_in_fda_{st}.nii.gz"))
        f2m, f2m_ok = CF.warp_coords(fda, raw, S["tl"])
        m2f, m2f_ok = CF.warp_coords(raw, fda, S["tl_inv"], inv=S["inv"])
        # convention check: the ANTs coordinate map must reproduce the analytic landmark mapping
        pa = map_points(P, S["steps"])
        pm = np.stack([CF.sample(f2m[..., k], P, 2.0) for k in range(3)], 1)
        dconv = np.linalg.norm(pa - pm, axis=1)
        if dconv.max() > 1.0:
            raise RuntimeError(f"{st}: ANTs transform list disagrees with the analytic landmark map "
                               f"(max {dconv.max():.2f} um): transform-order convention broken")
        offs = F.region_offsets(cfg, fa, dn_w.numpy(), 1.0, 0.5, mode="grad")
        with open(o(f"offsets_fda_{st}.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(offs[0]))
            wr.writeheader()
            wr.writerows(offs)
        summ[f"{st}_check"] = {"convention_max_um": float(dconv.max()),
                               "roundtrip": CF.roundtrip_stats(f2m, f2m_ok, m2f, m2f_ok,
                                                               ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0),
                               "fda_offsets_grad_median_um": float(np.median([d["dist_um"] for d in offs]))}
        SR.gallery(cfg, st, fa, dn_w.numpy(), sc, o(f"gallery_{st}.png"),
                   f"landmark route, stage {st} ({n} landmarks)")
        maps[st] = (f2m, f2m_ok, m2f, m2f_ok)
        log(f"stage {st}: convention check max {dconv.max():.3f} um; FDA-space grad-NCC median offset "
            f"{summ[f'{st}_check']['fda_offsets_grad_median_um']} um")
    with open(o("route_summary.json"), "w") as f:
        json.dump(summ, f, indent=2, default=float)

    if a.no_compose:
        return
    for st, (f2m, f2m_ok, m2f, m2f_ok) in maps.items():
        CF.compose(cfg, absp, f2m, f2m_ok, m2f, m2f_ok, absp("compose_outdir"), f"lm_{st}",
                   f"landmark route ({st})", log=log, summ={"stage": st, "n_landmarks": n})
    chosen = "syn" if "syn" in stages else last
    subprocess.run([sys.executable, os.path.join(HERE, "zoom_rings.py"), "--config", a.config,
                    "--mb-fda", o(f"meanbrain_depthnorm_in_fda_{chosen}.nii.gz"),
                    "--mb-jrc", os.path.join(absp("compose_outdir"), f"meanbrain_depthnorm_in_jrc_via_lm_{chosen}.nii.gz"),
                    "--label", f"landmarks {chosen}", "--outsub", f"zoom_structures_lm_{chosen}"], check=True)
    log("done")


if __name__ == "__main__":
    main()
