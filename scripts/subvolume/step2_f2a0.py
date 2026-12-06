"""
step2_f2a0.py -- STEP 2: image-fitted func0 -> anat0 hop (f2a0) for one fly, as David Tadres's subvolume_4.1 hop 1
(whole_brain_imaging_2/subvolume_4.1/s41_02_within_fly_affines.py:69-95, 143-158 with the sv4_03 NCC placement,
subvolume_4/sv4_03_bridge.py:134-161); library f2a0_fit.py. Then the s42_15 func0 consistency check (step 1) with this
f2a0 in place of the metadata substitute.

  1. NCC placement of func0 (ch1 mean, native) in the anat0 2 um block mean, 4 um search (sv4_03 :173-178), compared
     with the metadata func0 -> anat0 translation (step0/meta.json 'func0_in_anat0').
  2. ANTs Affine (MI, ANTsPy defaults, initial_transform Identity) from the NCC placement, anat0 fixed / func0
     moving, both at native resolution and normalised as David's ('default' candidate; his 'refined' needs the sv4_03
     2 um fit, not available). PORT: seeded (5 seeds, 1 ITK thread) to measure run-to-run spread; kept = best of
     those by David's score (corr after 1 um blur, s41_02:62-66). The same fit from the metadata start is run as a
     convergence check (not a kept candidate).
  3. f2a0_affine.mat: anat0 physical (origin 0, LSP) -> func0 physical (origin 0, LSP), the same convention as
     step1/a0a1_rigid.mat. Read-back test and ANTs apply test against the registration's own output.
  4. func0 consistency (s42_15 :641-681): chain func0 -> anat0 (this f2a0) -> anat1 (step1 rigid; shear with
     --a0a1 shear) vs direct
     func0-in-anat1 placement; plus func0 directly in anat0 (should be ~0 now).
  5. One figure: 3 func0 planes, anat0 (magenta, blurred to func0 resolution) + func0 (green), metadata vs fitted.

Usage: ~/.venvs/jrc_bridge/bin/python scripts/subvolume/step2_f2a0.py --fly-dir subvolume_work/fly_047 \
           --master-csv subvolume_work/master_2P.csv
"""
import os

os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"       # seeded ANTs runs are bit-reproducible only with 1
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse                                          # noqa: E402
import json                                              # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from pathlib import Path                                 # noqa: E402

import numpy as np                                       # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a0a1_fit as F                                     # noqa: E402
import bruker_meta as BM                                 # noqa: E402
import f2a0_fit as H                                     # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
FIG_PLANE_FRACTIONS = (0.2, 0.5, 0.8)
SCALE_FLAG, ROT_FLAG_DEG = 0.01, 1.0


class Log:
    def __init__(self, path):
        self.fh = open(str(path), "w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg=""):
        line = "[{} +{:6.0f}s] {}".format(time.strftime("%H:%M:%S"), time.time() - self.t0, msg)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def displacement_vs_meta(f2a, off_meta, shape_f, spf):
    """fitted - metadata position (anat0 index-um) of func0 points: volume centre, plane-0 centre, 8 corners."""
    sh = np.asarray(shape_f)
    qc = (sh - 1) / 2 * spf
    q0c = np.array([qc[0], qc[1], 0.0])
    corners = np.array([[i, j, k] for i in (0, sh[0] - 1) for j in (0, sh[1] - 1) for k in (0, sh[2] - 1)]) * spf
    d = lambda q: (f2a(q) - (np.atleast_2d(q) + off_meta))
    dc = d(corners)
    return dict(centre_um=d(qc)[0].tolist(), plane0_centre_um=d(q0c)[0].tolist(),
                corners_max_abs_um=np.abs(dc).max(0).tolist(), corners_um=dc.tolist())


def anat0_on_func_plane(a0b, sp0, f2a, shape_f, spf, k):
    """anat0 (blurred) sampled at the func0 pixel centres of plane k through f2a (func0 index-um -> anat0 index-um)."""
    from scipy.ndimage import map_coordinates
    gx, gy = np.meshgrid(np.arange(shape_f[0]) * spf[0], np.arange(shape_f[1]) * spf[1], indexing="ij")
    q = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, k * spf[2])], 1)
    q0 = f2a(q)
    return map_coordinates(a0b, (q0 / sp0).T, order=1, mode="constant", cval=0.0).reshape(gx.shape)


def _norm(img, lo_pct=0.5, hi_pct=99.5):
    v = img[img > 0]
    if v.size < 10:
        return np.zeros_like(img)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def figure(fly, f1, spf, a0b, sp0, maps, labels, path, suptitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [int(round(f * (f1.shape[2] - 1))) for f in FIG_PLANE_FRACTIONS]
    fig, axs = plt.subplots(len(ks), len(maps), figsize=(8 * len(maps), 4.4 * len(ks)))
    ext = (-spf[0] / 2, (f1.shape[0] - 0.5) * spf[0], (f1.shape[1] - 0.5) * spf[1], -spf[1] / 2)
    names = ("shallow", "middle", "deep")
    for r, k in enumerate(ks):
        Fn = _norm(f1[:, :, k])
        for c, (lab, f2a) in enumerate(zip(labels, maps)):
            A = _norm(anat0_on_func_plane(a0b, sp0, f2a, f1.shape, spf, k))
            ax = axs[r, c]
            ax.imshow(np.transpose(np.stack([A, Fn, A], -1), (1, 0, 2)), origin="upper", extent=ext,
                      interpolation="nearest")
            ax.set_title("{}: func0 plane {} ({:.0f} um): anat0 magenta + func0 green, {}".format(
                names[r], k, k * spf[2], lab), fontsize=9)
            ax.tick_params(labelsize=7)
            if c == 0:
                ax.set_ylabel("func0 y um (superior at top)", fontsize=8)
            if r == len(ks) - 1:
                ax.set_xlabel("func0 x um (L -> R by the LSP convention)", fontsize=8)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)
    return ks


def main():
    import ants
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly-dir", required=True, type=Path)
    ap.add_argument("--master-csv", required=True, type=Path)
    ap.add_argument("--fly", default=None)
    ap.add_argument("--out", default=None, type=Path, help="default: <fly-dir>/step2")
    ap.add_argument("--a0a1", choices=("rigid", "shear"), default="rigid",
                    help="step-1 a0a1 hop used in the func0 consistency check (step1/fit.json hops[...]); default rigid")
    a = ap.parse_args()
    fly = a.fly or a.fly_dir.name
    out = a.out or (a.fly_dir / "step2")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "step2.log")
    Dm = F.direction()
    meta = json.load(open(str(a.fly_dir / "step0" / "meta.json")))
    step1 = json.load(open(str(a.fly_dir / "step1" / "fit.json")))
    step1_val = json.load(open(str(a.fly_dir / "step1" / "validation.json")))
    geo = {s: BM.master_geometry(a.master_csv, fly, s) for s in BM.SCANS}
    a0, _, _ = BM.load_mean(a.fly_dir, "anat0", geo["anat0"])
    a1, _, _ = BM.load_mean(a.fly_dir, "anat1", geo["anat1"])
    f1, _, _ = BM.load_mean(a.fly_dir, "func0", geo["func0"])
    sp0, sp1, spf = (np.asarray(geo[s]["spacing"], float) for s in ("anat0", "anat1", "func0"))
    off_meta = np.array([meta["func0_in_anat0"][k] for k in ("x0", "y0", "z0")])
    log("{}: anat0 {} at {}, func0 {} at {}; metadata func0 voxel 0 in anat0 {} um".format(
        fly, a0.shape, sp0.tolist(), f1.shape, np.round(spf, 4).tolist(), np.round(off_meta, 3).tolist()))

    # ---- 1. NCC placement (sv4_03 place_fly second step: anat0 2 um block mean, func0 native, 4 um search)
    fb = H.block_for(sp0)
    a0_2 = H.block_mean(a0, fb)
    sp0_2 = sp0 * np.asarray(fb)
    p0_ncc, peak, margin = H.ncc_place(a0_2, sp0_2, f1, spf)
    p0_ncc = np.asarray(p0_ncc)
    log("  NCC placement (anat0 block {} -> {} um, 4 um search): func0 voxel 0 at {} um (peak {:.3f}, margin {:.3f}); "
        "NCC - metadata {} um".format(fb, np.round(sp0_2, 3).tolist(), p0_ncc.tolist(), peak, margin,
                                       np.round(p0_ncc - off_meta, 3).tolist()))

    # ---- 2. Affine fits
    A0 = H.to_ants(a0, sp0)                                       # anat0 native, origin 0
    runs = {}
    warped_keep = {}
    for start_name, p0 in (("ncc", p0_ncc), ("meta", off_meta)):
        o_f = Dm @ p0
        F1 = H.to_ants(f1, spf, origin=o_f)
        for seed in SEEDS:
            t0 = time.time()
            M_reg, warped = H.register_affine(A0, F1, seed)
            M = H.translate(-o_f) @ M_reg                         # func0 at origin 0
            f2a = H.f2a_from_mat(M, Dm)
            sc = H.score(A0.numpy(), warped, sp0)
            A_, b_ = H.index_matrix(M, Dm)
            dm = displacement_vs_meta(f2a, off_meta, f1.shape, spf)
            key = "{}_s{}".format(start_name, seed)
            runs[key] = dict(start=start_name, seed=seed, start_p0_um=p0.tolist(), corr_smoothed=sc,
                             M_anat0phys_to_funcphys=M.tolist(), A_func_to_anat0_index=A_.tolist(), b_um=b_.tolist(),
                             decomposition=H.decompose_affine(A_), fit_minus_meta=dm, seconds=time.time() - t0)
            warped_keep[key] = warped
            log("  {}: corr {:.4f}; fit - meta at func0 centre {} um (plane-0 centre {}); rotation {} deg; "
                "stretch xyz {}; {:.0f} s".format(key, sc, np.round(dm["centre_um"], 2).tolist(),
                                                 np.round(dm["plane0_centre_um"], 2).tolist(),
                                                 np.round(runs[key]["decomposition"]["euler_xyz_deg"], 2).tolist(),
                                                 np.round(runs[key]["decomposition"]["stretch_diag_xyz"], 4).tolist(),
                                                 time.time() - t0))
    ncc_keys = ["ncc_s{}".format(s) for s in SEEDS]
    kept = max(ncc_keys, key=lambda k: runs[k]["corr_smoothed"])
    # spread over seeds / starts, at the func0 centre
    spread = {}
    for nm, keys in (("ncc_seeds", ncc_keys), ("meta_seeds", ["meta_s{}".format(s) for s in SEEDS]),
                     ("all", list(runs))):
        C_ = np.array([runs[k]["fit_minus_meta"]["centre_um"] for k in keys])
        E_ = np.array([runs[k]["decomposition"]["euler_xyz_deg"] for k in keys])
        S_ = np.array([runs[k]["decomposition"]["stretch_diag_xyz"] for k in keys])
        spread[nm] = dict(centre_ptp_um=np.ptp(C_, 0).tolist(), euler_ptp_deg=np.ptp(E_, 0).tolist(),
                          stretch_ptp=np.ptp(S_, 0).tolist(),
                          corr_range=[float(min(runs[k]["corr_smoothed"] for k in keys)),
                                      float(max(runs[k]["corr_smoothed"] for k in keys))])
    log("  kept {} (corr {:.4f}); spread over NCC-start seeds: centre {} um, euler {} deg, stretch {}; all runs incl. "
        "metadata start: centre {} um".format(kept, runs[kept]["corr_smoothed"],
                                              np.round(spread["ncc_seeds"]["centre_ptp_um"], 3).tolist(),
                                              np.round(spread["ncc_seeds"]["euler_ptp_deg"], 3).tolist(),
                                              np.round(spread["ncc_seeds"]["stretch_ptp"], 4).tolist(),
                                              np.round(spread["all"]["centre_ptp_um"], 3).tolist()))
    K = runs[kept]
    M = np.asarray(K["M_anat0phys_to_funcphys"])
    dec = K["decomposition"]
    flags = dict(
        scale_over_1pct=bool(np.any(np.abs(np.asarray(dec["principal_stretches"]) - 1) > SCALE_FLAG)
                             or np.any(np.abs(np.asarray(dec["stretch_diag_xyz"]) - 1) > SCALE_FLAG)),
        shear_over_1pct=bool(max(abs(v) for v in dec["stretch_offdiag"].values()) > SCALE_FLAG),
        rotation_over_1deg=bool(dec["rotation_angle_deg"] > ROT_FLAG_DEG),
    )

    # ---- 3. write + read-back + ANTs apply test
    mat = out / "f2a0_affine.mat"
    F.write_affine(M, mat)
    M_rb = F.read_affine(mat)
    rb = float(np.abs(M_rb - M).max())
    F1_0 = H.to_ants(f1, spf)                                     # func0 normalised, origin 0
    w = ants.apply_transforms(A0, F1_0, [str(mat)], interpolator="linear").numpy()
    wk = warped_keep[kept]
    inside = (wk > 0) & (w > 0)
    apply_corr = float(np.corrcoef(w[inside], wk[inside])[0, 1])
    apply_maxdiff = float(np.abs(w - wk)[inside].max())
    convention = dict(readback_max_abs=rb, apply_vs_registration_corr=apply_corr,
                      apply_vs_registration_max_abs=apply_maxdiff, n_inside=int(inside.sum()),
                      ok=bool(rb < 1e-5 and apply_corr > 0.9999))
    log("  wrote {}: read-back max |diff| {:.2e}; ANTs apply vs registration output corr {:.6f}, max |diff| {:.2e} "
        "-> {}".format(mat.name, rb, apply_corr, apply_maxdiff, "ok" if convention["ok"] else "FAIL"))
    if not convention["ok"]:
        raise AssertionError("f2a0 convention / read-back test failed")

    # ---- 4. func0 consistency (s42_15 5e) with this f2a0
    f2a = H.f2a_from_mat(M, Dm)
    ch = "chain_" + a.a0a1
    A_r, b_r = (np.asarray(step1["hops"][a.a0a1]["A"]), np.asarray(step1["hops"][a.a0a1]["b_um"]))
    func = {ch: F.func0_check(f1, spf, f2a, A_r, b_r, a1, sp1),
            "direct_in_anat0": F.func0_check(f1, spf, f2a, np.eye(3), np.zeros(3), a0, sp0)}
    func[ch]["passed"] = bool(np.all(np.abs(func[ch]["residual_um"]) <= F.TOL_FUNC))
    for k_, f_ in func.items():
        log("  func0 {}: residual {} um (NCC {:.3f} -> {:.3f}){}; valid grid {}/{}".format(
            k_, np.round(f_["residual_um"], 2).tolist(), f_["ncc_at_chain"], f_["ncc"],
            " ON GRID BORDER" if f_["on_grid_border"] else "", f_["n_valid_grid"], f_["n_grid"]))
    prev = step1_val["func0"].get(a.a0a1, {}).get("residual_um")      # step 1 checks only its kept hop
    log("  func0 chain with the metadata f2a0 (step 1) was {} um -> now {} um: {}".format(
        np.round(prev, 2).tolist() if prev is not None else "n/a (step 1 did not check the {} hop)".format(a.a0a1),
        np.round(func[ch]["residual_um"], 2).tolist(),
        "PASS (all |.| <= 3 um)" if func[ch]["passed"] else "FLAG (> 3 um)"))

    # ---- 5. figure (metadata vs fitted)
    a0b = F.blur(a0, sp0, s_um=np.sqrt(np.square(F.FUNC_BLUR_UM) + F.BLUR_UM ** 2))
    meta_map = lambda q: np.atleast_2d(q) + off_meta
    ks = figure(fly, f1, spf, a0b, sp0, [meta_map, f2a], ["metadata", "fitted f2a0 ({})".format(kept)],
                out / "overlay.png",
                "{} step 2: func0 -> anat0, metadata vs fitted Affine (fit - meta at func0 centre {} um; rotation {} deg; "
                "stretch xyz {})".format(fly, np.round(K["fit_minus_meta"]["centre_um"], 2).tolist(),
                                         np.round(dec["euler_xyz_deg"], 2).tolist(),
                                         np.round(dec["stretch_diag_xyz"], 3).tolist()))

    BM.dump(dict(fly=fly, ncc_placement=dict(p0_um=p0_ncc.tolist(), peak=peak, margin=margin, block=fb,
                                             block_spacing=sp0_2.tolist(), ncc_minus_meta_um=(p0_ncc - off_meta).tolist()),
                 metadata_func0_in_anat0_um=off_meta.tolist(), runs=runs, kept=kept, spread=spread,
                 kept_decomposition=dec, kept_fit_minus_meta=K["fit_minus_meta"], flags=flags,
                 convention=convention, func0=func, func0_step1_metadata_f2a0_residual_um=prev, figure_func0_planes=ks,
                 mat=dict(file=mat.name, maps="anat0 physical (origin 0, LSP, um) -> func0 physical (origin 0, LSP, um)",
                          use="ants.apply_transforms(fixed=anat0, moving=func0, [f2a0_affine.mat]); chain: "
                              "apply_transforms(fixed=anat1, moving=func0, [a0a1_{}.mat, f2a0_affine.mat])".format(a.a0a1)),
                 port_notes=dict(
                     candidates="'default' only (s41_02 'refined' needs the sv4_03 2 um fit, not available)",
                     seeds="ANTs seeded via ants.config._random_seed, 1 ITK thread; kept = best corr over NCC-start "
                           "seeds; metadata-start runs are a convergence check only",
                     block_shift="NCC start ignores the 2 um block-centre shift (<= 0.65 um), as David's s41_02")),
            out / "fit.json")
    log("  flags {}; done".format([k for k, v in flags.items() if v] or "none"))


if __name__ == "__main__":
    main()
