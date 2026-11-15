"""
step2b_f2a0_models.py -- STEP 2b: choose the func0 -> anat0 model (f2a0) with the independent anat1 check.

DIAGNOSTIC ONLY. The f2a0 model is the Affine (David's s41_02 'default', step2_f2a0.py), for fly_047 and as the default
for later flies (decided 2026-11-14 after this comparison: on fly_047 the anat1 scores of rigid / rigid+shear / Affine
were within the seed spread). The 'decision' this script writes is the rule's output, not the pipeline's choice.

The rule is David Tadres's rule for the a0a1 shear (whole_brain_imaging_2/subvolume_4.2/s42_15_a0a1_metadata_rigid.py,
held-out rule): extra freedom is kept only if the held-out check improves. Here the held-out check is the s42_15 func0
consistency check against anat1 (s42_15:641-681; a0a1_fit.func0_check), which never sees the f2a0 fit.

Models (each fitted to anat0 only, from the step-2 starts -- NCC placement and metadata -- with seeds 1-5):
  rigid        ANTs Rigid (MI, ANTsPy defaults, initial_transform Identity): the s41_02 hop-1 call
               (subvolume_4.1/s41_02_within_fly_affines.py:77-86) with type_of_transform='Rigid'.
  rigid_shear  rigid + a z-from-y shear on the func0 side: q0 = R S_k qf + b, S_k[2,1] = k (dz per dy, index-um).
               ANTs has no such transform type, so k is profiled: for each k a fixed shear (about the func0 centre) is
               the ANTs initial transform and ANTs Rigid fits the rest; k is chosen by David's anat0 score. The shear
               bound is s42_15's (BOUND_S = 15 um per 100 um, a0a1_fit.py:32). Coarse grid 0.03, then +-0.01/0.02
               around the coarse best (0.01 resolution). k = 0 is the rigid model.
  affine       the step-2 ANTs Affine runs (step2/fit.json), not refitted.
Per run: David's anat0 score (corr after a 1 um blur, s41_02:62-66), the anat1 chain score after its best translation
(func0_check 'ncc'), the func0 residual, and the displacement vs the metadata. Kept run per model = best anat0 score over
the NCC-start seeds (as step 2). Decision: the model with the best anat1 score, unless a simpler model is within the
seed-to-seed spread (range over the NCC-start seeds, the larger of the two models') -- then the simplest such model.

Outputs (step2b/): f2a0_rigid.mat, f2a0_rigid_shear.mat, f2a0_affine.mat (anat0 physical -> func0 physical, um, LSP,
origins 0, as step2/f2a0_affine.mat), fit.json, overlay.png (3 func0 planes x 3 models), step2b.log.

Usage: ~/.venvs/jrc_bridge/bin/python scripts/subvolume/step2b_f2a0_models.py --fly-dir subvolume_work/fly_047 \
           --master-csv subvolume_work/master_2P.csv
"""
import os

os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"       # seeded ANTs runs are bit-reproducible only with 1
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"                                       # one thread per worker process

import argparse                                          # noqa: E402
import json                                              # noqa: E402
import sys                                               # noqa: E402
import tempfile                                          # noqa: E402
import time                                              # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402
from pathlib import Path                                 # noqa: E402

import numpy as np                                       # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a0a1_fit as F                                     # noqa: E402
import bruker_meta as BM                                 # noqa: E402
import f2a0_fit as H                                     # noqa: E402
import step2_f2a0 as S2                                  # noqa: E402

SEEDS = S2.SEEDS
STARTS = ("ncc", "meta")
K_BOUND = F.BOUND_S / 100.0
K_COARSE = tuple(float(v) for v in np.round(np.arange(-K_BOUND, K_BOUND + 1e-9, 0.03), 3))
K_FINE = (-0.02, -0.01, 0.01, 0.02)
MODELS = ("rigid", "rigid_shear", "affine")                 # simplest first
N_WORKERS = 5

_W = {}                                                  # per-worker data


def _init_worker(fly_dir, master_csv, fly, step1_fit):
    import ants  # noqa: F401
    geo = {s: BM.master_geometry(Path(master_csv), fly, s) for s in BM.SCANS}
    a0, _, _ = BM.load_mean(Path(fly_dir), "anat0", geo["anat0"])
    a1, _, _ = BM.load_mean(Path(fly_dir), "anat1", geo["anat1"])
    f1, _, _ = BM.load_mean(Path(fly_dir), "func0", geo["func0"])
    sp0, sp1, spf = (np.asarray(geo[s]["spacing"], float) for s in ("anat0", "anat1", "func0"))
    A0 = H.to_ants(a0, sp0)
    s1 = json.load(open(step1_fit))
    _W.update(a0=a0, a1=a1, f1=f1, sp0=sp0, sp1=sp1, spf=spf, A0=A0, A0np=A0.numpy(), Dm=F.direction(),
              A_r=np.asarray(s1["hops"]["rigid"]["A"]), b_r=np.asarray(s1["hops"]["rigid"]["b_um"]),
              tmp=tempfile.mkdtemp(prefix="step2b_"))


def shear_init_matrix(k, p0, f_shape, spf, Dm):
    """Initial moving transform (ANTs: x_func = T_init(T_rigid(x_anat0))): func0 physical, func0 at origin Dm p0;
    x -> c + Dm S_k^-1 Dm^T (x - c) about the func0 centre c, so the start position of the centre is unchanged."""
    S = np.eye(3)
    S[2, 1] = k
    L = Dm @ np.linalg.inv(S) @ Dm.T
    c = Dm @ (np.asarray(p0) + (np.asarray(f_shape) - 1) / 2 * np.asarray(spf))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = L, c - L @ c
    return M


def fit_task(start, p0, seed, k):
    import ants
    W = _W
    t0 = time.time()
    Dm, spf = W["Dm"], W["spf"]
    o_f = Dm @ np.asarray(p0)
    F1 = H.to_ants(W["f1"], spf, origin=o_f)
    init = "Identity"
    if k != 0:
        init = [os.path.join(W["tmp"], "shear_{}_{}_{:+.3f}.mat".format(start, seed, k))]
        F.write_affine(shear_init_matrix(k, p0, W["f1"].shape, spf, Dm), init[0])
    M_reg, warped = H.register_affine(W["A0"], F1, seed, type_of_transform="Rigid", initial_transform=init)
    if k != 0:
        os.remove(init[0])
    M = H.translate(-o_f) @ M_reg                                 # func0 at origin 0
    sc = H.score(W["A0np"], warped, W["sp0"])
    # convention test: the written matrix, applied by ANTs to func0 at origin 0, gives the registration's own output
    p = os.path.join(W["tmp"], "conv_{}_{}_{:+.3f}.mat".format(start, seed, k))
    F.write_affine(M, p)
    w = ants.apply_transforms(W["A0"], H.to_ants(W["f1"], spf), [p], interpolator="linear").numpy()
    os.remove(p)
    ins = (w > 0) & (warped > 0)
    conv = dict(apply_vs_registration_corr=float(np.corrcoef(w[ins], warped[ins])[0, 1]),
                apply_vs_registration_max_abs=float(np.abs(w - warped)[ins].max()))
    # does the fitted linear part factor as R S_k (rotation x the imposed shear)?
    A_, b_ = H.index_matrix(M, Dm)
    S = np.eye(3)
    S[2, 1] = k
    R = A_ @ np.linalg.inv(S)
    conv["rs_factor_orthonormality_err"] = float(np.abs(R.T @ R - np.eye(3)).max())
    return dict(start=start, seed=int(seed), k=float(k), M=M.tolist(), corr_smoothed=sc, convention=conv,
                seconds=time.time() - t0)


def check_task(tag, M):
    W = _W
    t0 = time.time()
    f2a = H.f2a_from_mat(np.asarray(M), W["Dm"])
    r = F.func0_check(W["f1"], W["spf"], f2a, W["A_r"], W["b_r"], W["a1"], W["sp1"])
    r["seconds"] = time.time() - t0
    return tag, r


def displacement(f2a, off_meta, shape_f, spf):
    """step 2's displacement vs metadata + the corners of the deepest func0 plane."""
    d = S2.displacement_vs_meta(f2a, off_meta, shape_f, spf)
    sh = np.asarray(shape_f)
    deep = np.array([[i, j, sh[2] - 1] for i in (0, sh[0] - 1) for j in (0, sh[1] - 1)]) * spf
    dd = f2a(deep) - (deep + off_meta)
    d["deep_corners_um"] = dd.tolist()
    d["deep_corners_max_abs_um"] = np.abs(dd).max(0).tolist()
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly-dir", required=True, type=Path)
    ap.add_argument("--master-csv", required=True, type=Path)
    ap.add_argument("--fly", default=None)
    ap.add_argument("--out", default=None, type=Path, help="default: <fly-dir>/step2b")
    ap.add_argument("--workers", default=N_WORKERS, type=int)
    a = ap.parse_args()
    fly = a.fly or a.fly_dir.name
    out = a.out or (a.fly_dir / "step2b")
    out.mkdir(parents=True, exist_ok=True)
    log = S2.Log(out / "step2b.log")
    Dm = F.direction()
    meta = json.load(open(str(a.fly_dir / "step0" / "meta.json")))
    s2 = json.load(open(str(a.fly_dir / "step2" / "fit.json")))
    step1_fit = str(a.fly_dir / "step1" / "fit.json")
    geo = {s: BM.master_geometry(a.master_csv, fly, s) for s in BM.SCANS}
    a0, _, _ = BM.load_mean(a.fly_dir, "anat0", geo["anat0"])
    f1, _, _ = BM.load_mean(a.fly_dir, "func0", geo["func0"])
    sp0, spf = (np.asarray(geo[s]["spacing"], float) for s in ("anat0", "func0"))
    off_meta = np.array([meta["func0_in_anat0"][k] for k in ("x0", "y0", "z0")])
    p0s = dict(ncc=np.asarray(s2["ncc_placement"]["p0_um"]), meta=off_meta)
    log("{}: starts {} (NCC placement from step 2, metadata); seeds {}; shear grid {} then +-{}; {} workers".format(
        fly, {k: v.tolist() for k, v in p0s.items()}, SEEDS, K_COARSE, K_FINE[-2:], a.workers))

    fits = {}
    t_all = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init_worker,
                             initargs=(str(a.fly_dir), str(a.master_csv), fly, step1_fit)) as ex:
        # ---- 1. rigid (k = 0) and coarse shear profile
        def run(tasks, label):
            futs = [ex.submit(fit_task, st, p0s[st].tolist(), sd, k) for st, sd, k in tasks]
            for i, fu in enumerate(as_completed(futs)):
                r = fu.result()
                fits[(r["start"], r["seed"], round(r["k"], 3))] = r
                if (i + 1) % 10 == 0 or i + 1 == len(futs):
                    log("  {}: {}/{} ANTs Rigid runs done ({:.0f} min)".format(label, i + 1, len(futs),
                                                                              (time.time() - t_all) / 60))
        run([(st, sd, k) for st in STARTS for sd in SEEDS for k in K_COARSE], "coarse")
        fine = []
        for st in STARTS:
            for sd in SEEDS:
                kb = max(K_COARSE, key=lambda k: fits[(st, sd, k)]["corr_smoothed"])
                fine += [(st, sd, round(kb + d, 3)) for d in K_FINE if abs(kb + d) <= K_BOUND + 1e-9]
        run(fine, "fine")

        # ---- 2. model runs
        runs = {m: {} for m in MODELS}
        for st in STARTS:
            for sd in SEEDS:
                key = "{}_s{}".format(st, sd)
                prof = sorted([v for (s_, d_, _), v in fits.items() if s_ == st and d_ == sd], key=lambda v: v["k"])
                runs["rigid"][key] = fits[(st, sd, 0.0)]
                best = max(prof, key=lambda v: v["corr_smoothed"])
                runs["rigid_shear"][key] = dict(best, k_profile=[[v["k"], v["corr_smoothed"]] for v in prof],
                                                k_on_bound=bool(abs(best["k"]) >= K_BOUND - 1e-9))
                r2 = s2["runs"][key]
                runs["affine"][key] = dict(start=st, seed=sd, M=r2["M_anat0phys_to_funcphys"],
                                           corr_smoothed=r2["corr_smoothed"], source="step2/fit.json")
        kept = {m: max(["ncc_s{}".format(s) for s in SEEDS], key=lambda k: runs[m][k]["corr_smoothed"])
                for m in MODELS}

        # ---- 3. anat1 checks: every model run, plus the shear profile of the kept rigid_shear run (diagnostic)
        kst, ksd = runs["rigid_shear"][kept["rigid_shear"]]["start"], runs["rigid_shear"][kept["rigid_shear"]]["seed"]
        tasks = [((m, k), runs[m][k]["M"]) for m in MODELS for k in runs[m]]
        tasks += [(("profile", v["k"]), v["M"]) for (s_, d_, _), v in sorted(fits.items())
                  if s_ == kst and d_ == ksd]
        checks = {}
        futs = [ex.submit(check_task, t, M) for t, M in tasks]
        for i, fu in enumerate(as_completed(futs)):
            t, r = fu.result()
            checks[t] = r
            if (i + 1) % 10 == 0 or i + 1 == len(futs):
                log("  anat1 checks: {}/{} done ({:.0f} min)".format(i + 1, len(futs), (time.time() - t_all) / 60))

    # ---- 4. per-run metrics
    for m in MODELS:
        for k, r in runs[m].items():
            M = np.asarray(r["M"])
            f2a = H.f2a_from_mat(M, Dm)
            A_, b_ = H.index_matrix(M, Dm)
            c = checks[(m, k)]
            r.update(A_func_to_anat0_index=A_.tolist(), b_um=b_.tolist(), decomposition=H.decompose_affine(A_),
                     fit_minus_meta=displacement(f2a, off_meta, f1.shape, spf),
                     anat1=dict(ncc=c["ncc"], ncc_at_chain=c["ncc_at_chain"], residual_um=c["residual_um"],
                                on_grid_border=c["on_grid_border"], n_valid_grid=c["n_valid_grid"],
                                n_grid=c["n_grid"]))
            log("  {:11s} {}: k {} anat0 {:.4f} | anat1 {:.4f} (chain {:.4f}) residual {} | centre {} plane-0 {} "
                "deep corners {}".format(m, k, "{:+.3f}".format(r["k"]) if "k" in r else "  -   ",
                                         r["corr_smoothed"], c["ncc"], c["ncc_at_chain"],
                                         np.round(c["residual_um"], 2).tolist(),
                                         np.round(r["fit_minus_meta"]["centre_um"], 2).tolist(),
                                         np.round(r["fit_minus_meta"]["plane0_centre_um"], 2).tolist(),
                                         np.round(r["fit_minus_meta"]["deep_corners_max_abs_um"], 2).tolist()))
    profile = sorted([[t[1], fits[(kst, ksd, round(t[1], 3))]["corr_smoothed"], c["ncc"], c["residual_um"]]
                      for t, c in checks.items() if t[0] == "profile"])
    log("  shear profile of the kept rigid_shear run ({}_s{}): k / anat0 / anat1 / residual".format(kst, ksd))
    for k_, s0_, s1_, r_ in profile:
        log("    {:+.3f}  {:.4f}  {:.4f}  {}".format(k_, s0_, s1_, np.round(r_, 2).tolist()))

    # ---- 5. summary + decision
    summ = {}
    for m in MODELS:
        ncc_keys = ["ncc_s{}".format(s) for s in SEEDS]
        a1n = np.array([runs[m][k]["anat1"]["ncc"] for k in ncc_keys])
        a1all = np.array([r["anat1"]["ncc"] for r in runs[m].values()])
        a0n = np.array([runs[m][k]["corr_smoothed"] for k in ncc_keys])
        K = runs[m][kept[m]]
        summ[m] = dict(kept=kept[m], anat0=K["corr_smoothed"], anat0_ncc_seed_range=[a0n.min(), a0n.max()],
                       anat1=K["anat1"]["ncc"], anat1_ncc_seed_range=[a1n.min(), a1n.max()],
                       anat1_ncc_seed_spread=float(np.ptp(a1n)), anat1_all_runs_range=[a1all.min(), a1all.max()],
                       anat1_ncc_seed_mean=float(a1n.mean()),
                       residual_um=K["anat1"]["residual_um"], anat1_at_chain=K["anat1"]["ncc_at_chain"],
                       centre_um=K["fit_minus_meta"]["centre_um"], plane0_centre_um=K["fit_minus_meta"]["plane0_centre_um"],
                       deep_corners_max_abs_um=K["fit_minus_meta"]["deep_corners_max_abs_um"],
                       rotation_deg=K["decomposition"]["rotation_angle_deg"],
                       euler_xyz_deg=K["decomposition"]["euler_xyz_deg"],
                       stretch_diag_xyz=K["decomposition"]["stretch_diag_xyz"],
                       dz_dy=K["decomposition"]["matrix_offdiag"]["zy"], k=K.get("k"),
                       k_ncc_seeds=[runs[m][k_].get("k") for k_ in ncc_keys])
    best = max(MODELS, key=lambda m: summ[m]["anat1"])
    chosen = best
    for m in MODELS:                                          # simplest first
        if m == best:
            break
        tol = max(summ[best]["anat1_ncc_seed_spread"], summ[m]["anat1_ncc_seed_spread"])
        if summ[best]["anat1"] - summ[m]["anat1"] < tol:
            chosen = m
            break
    decision = dict(best_anat1=best, chosen=chosen,
                    rule="best kept-run anat1 score; a simpler model is chosen if it is within the larger of the two "
                         "models' NCC-start seed ranges of the anat1 score")
    log("  decision: best anat1 = {}, chosen = {}".format(best, chosen))
    for m in MODELS:
        s = summ[m]
        log("    {:11s} kept {}: anat0 {:.4f} [{:.4f}-{:.4f}]  anat1 {:.4f} [{:.4f}-{:.4f}] spread {:.4f}  residual {}".format(
            m, s["kept"], s["anat0"], *s["anat0_ncc_seed_range"], s["anat1"], *s["anat1_ncc_seed_range"],
            s["anat1_ncc_seed_spread"], np.round(s["residual_um"], 2).tolist()))

    # ---- 6. .mat files (kept run per model) + read-back
    mats = {}
    for m in MODELS:
        M = np.asarray(runs[m][kept[m]]["M"])
        p = out / "f2a0_{}.mat".format(m)
        F.write_affine(M, p)
        mats[m] = dict(file=p.name, run=kept[m], readback_max_abs=float(np.abs(F.read_affine(p) - M).max()))
        if mats[m]["readback_max_abs"] > 1e-5:
            raise AssertionError("read-back failed for " + p.name)
    conv_worst = dict(
        apply_corr_min=min(v["convention"]["apply_vs_registration_corr"] for v in fits.values()),
        apply_max_abs_max=max(v["convention"]["apply_vs_registration_max_abs"] for v in fits.values()),
        rs_factor_err_max=max(v["convention"]["rs_factor_orthonormality_err"] for v in fits.values()))
    log("  wrote {}; read-back max {:.1e}; ANTs apply vs registration over all {} rigid runs: corr >= {:.6f}, "
        "max |diff| {:.1e}; R S_k factorisation error <= {:.1e}".format(
            [v["file"] for v in mats.values()], max(v["readback_max_abs"] for v in mats.values()), len(fits),
            conv_worst["apply_corr_min"], conv_worst["apply_max_abs_max"], conv_worst["rs_factor_err_max"]))

    # ---- 7. figure: 3 planes x 3 models
    a0b = F.blur(a0, sp0, s_um=np.sqrt(np.square(F.FUNC_BLUR_UM) + F.BLUR_UM ** 2))
    maps = [H.f2a_from_mat(np.asarray(runs[m][kept[m]]["M"]), Dm) for m in MODELS]
    labs = ["rigid (anat1 {:.3f})".format(summ["rigid"]["anat1"]),
            "rigid + shear k {:+.2f} (anat1 {:.3f})".format(summ["rigid_shear"]["k"], summ["rigid_shear"]["anat1"]),
            "Affine, step 2 (anat1 {:.3f})".format(summ["affine"]["anat1"])]
    ks = S2.figure(fly, f1, spf, a0b, sp0, maps, labs, out / "overlay.png",
                   "{} step 2b: func0 -> anat0 models (kept runs); chosen by the anat1 check: {}".format(fly, chosen))

    BM.dump(dict(fly=fly, starts_um={k: v.tolist() for k, v in p0s.items()}, seeds=list(SEEDS),
                 k_grid=dict(coarse=list(K_COARSE), fine_offsets=list(K_FINE), bound=K_BOUND,
                             definition="q0 = R S_k qf + b, S_k[2,1] = k (dz/dy, func0 side, index-um); shear about "
                                        "the func0 centre at the start"),
                 runs=runs, kept=kept, summary=summ, decision=decision, shear_profile_kept=profile, mats=mats,
                 convention=conv_worst, figure_func0_planes=ks,
                 port_notes=dict(
                     rule="s42_15 keeps extra freedom only if the held-out check improves; here held-out = anat1 "
                          "func0 consistency (s42_15:641-681)",
                     rigid="s41_02 hop-1 ANTs call with type_of_transform='Rigid' (not a David candidate)",
                     rigid_shear="not a David hop model; k profiled with ANTs Rigid inside (fixed initial shear), "
                                 "k chosen by the anat0 score only",
                     affine="step-2 runs reused, not refitted")),
            out / "fit.json")
    log("  done ({:.0f} min)".format((time.time() - t_all) / 60))


if __name__ == "__main__":
    main()
