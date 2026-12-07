"""
step1_rigid_fit.py -- STEP 1: David Tadres's bounded rigid refinement of the anat0 -> anat1 metadata placement and its
edge-free validation, for one fly. Port of run_fly in whole_brain_imaging_2/subvolume_4.2/s42_15_a0a1_metadata_rigid.py
(:710-939); the library is a0a1_fit.py. Starts from step 0's meta.json (step0_metadata_placement.py).

Kept as David's (same order of operations and of random draws, rng seeded with the fly number, s42_15:757):
  fit images (plane norm, 1 um blur, LCN 8 um), anat0 FIXED in its own grid, anat1 MOVING on a crop around the start,
  mask (anat0 eroded 3 px laterally, minus 4 planes at each end, minus dark gaps), y profile (protocol B: diagnostic),
  translation grid -> bounded Powell multi-start (grid best, z -4/0/+4), rotations +-2 deg, rigid + z-from-y shear,
  checkerboard hold-out (2 folds) and his shear rule, native depth maps (P_lcn, tiles and whole), synthetic
  calibration (k = 0 and +10 %), func0 consistency, fit - metadata with his flags.

PORT changes (no David inputs available locally; all stated in the outputs):
  * The 4.1 products (subvolume_4.1/bridge/<fly>/{placement.json, a0a1_affine.mat, f2a0_affine.mat}) are on David's
    PC only. So: no '4.1 rigid' comparison variant; the .mat files put anat0 at origin 0 (its own native frame,
    direction LSP) instead of the 4.1 placement origin (s42_15:731-732); and the func0 check uses the METADATA
    func0 -> anat0 placement (step 0 'func0_in_anat0', a pure translation) instead of the 4.1 f2a0 affine.
    A diagnostic func0-in-anat0 residual (same func0_check against anat0) separates the two hops.
  * The raw pre-moco mean repeat (5d, s42_15:877-899) is skipped (raw means not copied).
  * planes.csv, a0a1_start.mat and the summary figure are not written; the figure is a step0-style overlay.

Outputs (<out> = <fly-dir>/step1): fit.json, validation.json, a0a1_rigid.mat (+ a0a1_shear.mat and a0a1_affine.mat =
kept, only if the shear is kept), overlay.png, step1.log.
.mat convention (= David's, s42_15:56-59, 417-423): ANTs AffineTransform mapping anat1 physical -> anat0 physical,
both images with spacing in um, direction LSP, origin 0. Use with ants.apply_transforms(fixed=anat1, moving=anat0,
[a0a1_rigid.mat]) to bring anat0 into anat1. Checked against our own resampling on every run (ants_check).

Usage: python scripts/subvolume/step1_rigid_fit.py --fly-dir subvolume_work/fly_047 --master-csv subvolume_work/master_2P.csv
       python scripts/subvolume/step1_rigid_fit.py --layout brainsss --fly-dir subvolume_work/fly_009_new

--layout brainsss: see step0_metadata_placement.py / bruker_meta.LAYOUTS (geometry from the XMLs). Without func0, the
func0 check (5e) is skipped: validation.json func0 = "n/a" and flags.func0 = "n/a" (not counted in n_flags). The rng
seed is the first number in the fly label (David's C.fly_num; fly_009_new -> 9); brainsss runs log it and record it
in validation.json port_notes.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse                                          # noqa: E402
import json                                              # noqa: E402
import re                                                # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from pathlib import Path                                 # noqa: E402

import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a0a1_fit as F                                     # noqa: E402
import bruker_meta as BM                                 # noqa: E402


class Log:
    def __init__(self, path):
        self.fh = open(str(path), "w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg=""):
        line = "[{} +{:6.0f}s] {}".format(time.strftime("%H:%M:%S"), time.time() - self.t0, msg)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def resample_into(sub, sp_sub, ref_shape, sp_ref, A, b, zs):
    """anat0 into chosen anat1 planes through u = A q + b (q = A^-1 (u - b)); 0 outside anat0. For the figure."""
    from scipy.ndimage import map_coordinates
    Ai = np.linalg.inv(A)
    gx, gy = np.meshgrid(np.arange(ref_shape[0]) * sp_ref[0], np.arange(ref_shape[1]) * sp_ref[1], indexing="ij")
    out = {}
    for z in zs:
        U = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z * sp_ref[2])], 1)
        q = (U - b) @ Ai.T
        out[z] = map_coordinates(sub, (q / sp_sub).T, order=1, mode="constant", cval=0.0).reshape(gx.shape)
    return out


def _norm(img, lo_pct=0.5, hi_pct=99.5):
    v = img[img > 0]
    if v.size < 10:
        return np.zeros_like(img)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def figure(fly, a1, a0, sp0, sp1, hops, labels, zs, path, suptitle):
    """Same 3 anat1 planes as step 0 (shallow, middle, deep); per plane: anat1 (magenta) + anat0 (green) placed by
    each hop, cropped to the metadata footprint."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A0, b0 = hops[0]
    corners = np.array([[i, j, k] for i in (0, a0.shape[0] - 1) for j in (0, a0.shape[1] - 1) for k in (0, a0.shape[2] - 1)]) * sp0
    U = corners @ A0.T + b0
    cx = slice(max(int((U[:, 0].min() - 10) / sp1[0]), 0), min(int((U[:, 0].max() + 10) / sp1[0]) + 1, a1.shape[0]))
    cy = slice(max(int((U[:, 1].min() - 10) / sp1[1]), 0), min(int((U[:, 1].max() + 10) / sp1[1]) + 1, a1.shape[1]))
    planes = [resample_into(a0, sp0, a1.shape, sp1, A, b, zs) for A, b in hops]
    names = ("shallow", "middle", "deep")
    fig, axs = plt.subplots(len(zs), len(hops), figsize=(8.5 * len(hops), 4.6 * len(zs)))
    ext = (cx.start * sp1[0], cx.stop * sp1[0], cy.stop * sp1[1], cy.start * sp1[1])
    for r, z in enumerate(zs):
        B = _norm(a1[cx, cy, z])
        for c, (lab, pl) in enumerate(zip(labels, planes)):
            P = pl[z][cx, cy]
            Pn = np.where(P > 0, _norm(P), 0)
            ax = axs[r, c]
            ax.imshow(np.transpose(np.stack([B, Pn, B], -1), (1, 0, 2)), origin="upper", extent=ext)
            ax.set_title("{} (anat1 plane {}): anat1 magenta + anat0 green, {}".format(names[r], z, lab), fontsize=9)
            ax.tick_params(labelsize=7)
            if c == 0:
                ax.set_ylabel("y um (superior at top)", fontsize=8)
            if r == len(zs) - 1:
                ax.set_xlabel("x um (L -> R by the LSP convention)", fontsize=8)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly-dir", required=True, type=Path)
    ap.add_argument("--master-csv", default=None, type=Path, help="required for --layout david; unused for brainsss")
    ap.add_argument("--fly", default=None)
    ap.add_argument("--meta", default=None, type=Path, help="default: <fly-dir>/step0/meta.json")
    ap.add_argument("--out", default=None, type=Path, help="default: <fly-dir>/step1")
    ap.add_argument("--layout", choices=sorted(BM.LAYOUTS), default="david", help="fly directory layout (default david)")
    a = ap.parse_args()
    if a.layout == "david" and a.master_csv is None:
        ap.error("--master-csv is required for --layout david")
    BM.set_layout(a.layout)
    fly = a.fly or a.fly_dir.name
    out = a.out or (a.fly_dir / "step1")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "step1.log")
    t0 = time.time()
    Dm = F.direction()
    o_a0 = np.zeros(3)                                     # PORT: anat0 at origin 0 (no 4.1 placement.json)

    # ---- 1. metadata (step 0)
    meta = json.load(open(str(a.meta or (a.fly_dir / "step0" / "meta.json"))))
    st = np.asarray(meta["start"], float)
    log("{}: protocol {}; metadata start x0 {:.3f} y0 {:.3f} z0 {:.3f} um (from step0/meta.json)".format(
        fly, meta["protocol"], *st))
    # ---- images (s42_15:727-761)
    geo = {s: BM.geometry(a.fly_dir, fly, s, a.master_csv) for s in BM.scans(a.fly_dir)}
    has_f = "func0" in geo
    a0, _, _ = BM.load_mean(a.fly_dir, "anat0", geo["anat0"])
    a1, _, _ = BM.load_mean(a.fly_dir, "anat1", geo["anat1"])
    sp0, sp1 = np.asarray(geo["anat0"]["spacing"], float), np.asarray(geo["anat1"]["spacing"], float)
    assert np.allclose(sp0[:2], sp1[:2]) and np.isclose(sp0[2], sp1[2]), "anat0 / anat1 spacing differ"
    sh0 = np.array(a0.shape)
    c0 = (sh0 - 1) / 2 * sp0
    q_corners = np.array([[i, j, k] for i in (0, sh0[0] - 1) for j in (0, sh0[1] - 1) for k in (0, sh0[2] - 1)]) * sp0
    y_rng = F.Y_SEARCH_A if meta["protocol"] == "A" else F.Y_PROFILE_B
    U = q_corners + st
    lo = np.floor((U.min(0) - F.CROP_MARGIN_UM + np.array([0, min(y_rng[0], 0), 0])) / sp1).astype(int)
    hi = np.ceil((U.max(0) + F.CROP_MARGIN_UM + np.array([0, max(y_rng[1], 0), 0])) / sp1).astype(int) + 1
    lo, hi = np.maximum(lo, 0), np.minimum(hi, a1.shape)
    crop = np.ascontiguousarray(a1[tuple(slice(x, y) for x, y in zip(lo, hi))], np.float32)
    lo_um = lo * sp1
    log("  anat1 crop {} from index {}; anat0 {}".format(crop.shape, lo.tolist(), tuple(sh0)))
    a0n = F.blur(F.plane_norm(a0), sp0)
    Fimg = F.lcn(a0n, np.ones(a0.shape, bool), sp0)
    L1 = F.lcn(F.blur(F.plane_norm(crop), sp1), np.ones(crop.shape, bool), sp1)
    m = np.zeros(a0.shape, bool)
    m[F.ERODE_PX:-F.ERODE_PX, F.ERODE_PX:-F.ERODE_PX, F.EDGE_PLANES:-F.EDGE_PLANES] = True
    m &= a0n > F.DARK
    idx = np.argwhere(m)
    Q = idx * sp0
    Fv = Fimg[m]
    tx_ = np.minimum((idx[:, 0] * F.FIT_TILES[0]) // sh0[0], F.FIT_TILES[0] - 1)
    ty_ = np.minimum((idx[:, 1] * F.FIT_TILES[1]) // sh0[1], F.FIT_TILES[1] - 1)
    parity = (tx_ + ty_) % 2
    seed = int(re.search(r"\d+", fly).group())
    rng = np.random.default_rng(seed)                                    # s42_15:757 (C.fly_num)
    if BM.LAYOUT_NAME != "david":
        log("  layout {}: geometry from the XMLs; rng seed {} (first number in the fly label '{}'); func0 {}".format(
            BM.LAYOUT_NAME, seed, fly, "present" if has_f else "absent (n/a)"))
    pick = lambda pool, n: np.sort(rng.choice(pool, min(n, len(pool)), replace=False))
    allix = np.arange(len(Q))
    P = F.Problem(Fv, Q, L1, lo_um, sp1, c0)
    log("  fit mask {} voxels ({:.2f} of anat0)".format(len(Q), m.mean()))
    # ---- y search (A) / y profile (B) (s42_15:762-771)
    yp = F.y_profile(P, pick(allix, F.N_SEARCH), st, y_rng)
    start = st.copy()
    if meta["protocol"] == "A":
        start[1] = st[1] + yp["peak_y"]
    log("  y profile ({:+.0f}..{:+.0f} um): peak {:+.0f} um r {:.3f}, best outside +-10 um {:.3f} (dominance {:.3f}){}"
        " -> start y0 {:.2f}".format(y_rng[0], y_rng[1], yp["peak_y"], yp["peak_r"], yp["second_r_outside_10um"],
                                     yp["dominance"], " ON BORDER" if yp["on_border"] else "", start[1]))
    A_start, b_start = F.Ab_from(np.zeros(6), start, c0)
    # ---- 3. main fits (s42_15:773-781)
    sel_fit, sel_grid = pick(allix, F.N_FIT), pick(allix, F.N_GRID)
    fits = {}
    fits["rigid"] = P.fit(sel_fit, sel_grid, start)
    fits["shear"] = P.fit(sel_fit, sel_grid, start, shear=True, extra_starts=[fits["rigid"]["p"]])
    for k_, f_ in fits.items():
        log("  {}: t {} um, r {} deg{}; NCC {:.4f} (grid {:.4f} at {}); starts {}; near-best spread {}{}".format(
            k_, np.round(f_["p"][:3], 2).tolist(), np.round(f_["p"][3:6], 2).tolist(),
            ", s %.2f um/100um" % f_["p"][6] if len(f_["p"]) > 6 else "", f_["ncc"], f_["grid_best_ncc"],
            f_["grid_best"], [round(s["ncc"], 4) for s in f_["starts"]], np.round(f_["near_best_spread"], 2).tolist(),
            " BOUND HIT " + str(f_["bound_hit"]) if f_["any_bound_hit"] else ""))
    # ---- 5c. hold-out fits (s42_15:783-803)
    halves = [np.where(parity == h)[0] for h in (0, 1)]
    for h in (0, 1):
        pool = halves[h]
        sf, sg = pick(pool, F.N_FIT), pick(pool, F.N_GRID)
        fits["rigid_h{}".format(h)] = P.fit(sf, sg, start)
        fits["shear_h{}".format(h)] = P.fit(sf, sg, start, shear=True, extra_starts=[fits["rigid_h{}".format(h)]["p"]])
    ho = {}
    for kind in ("rigid", "shear"):
        for h in (0, 1):
            f_ = fits["{}_h{}".format(kind, h)]
            other = pick(halves[1 - h], F.N_FIT)
            f_["ncc_heldout"] = P.ncc(other, *F.Ab_from(f_["p"], start, c0))
        A0_, b0_ = F.Ab_from(fits[kind + "_h0"]["p"], start, c0)
        A1_, b1_ = F.Ab_from(fits[kind + "_h1"]["p"], start, c0)
        dc = (A0_ @ c0 + b0_) - (A1_ @ c0 + b1_)
        dcor = (q_corners @ A0_.T + b0_) - (q_corners @ A1_.T + b1_)
        ho[kind] = dict(centre_diff_um=dc.tolist(), corner_max_abs_diff_um=np.abs(dcor).max(0).tolist(),
                        centre_agree=bool(np.all(np.abs(dc) <= F.TOL_HOLDOUT)))
        log("  hold-out {}: fold displacement difference at the anat0 centre {} um (corners max {}); held-out NCC "
            "{:.4f} / {:.4f}".format(kind, np.round(dc, 2).tolist(), np.round(np.abs(dcor).max(0), 2).tolist(),
                                     fits[kind + "_h0"]["ncc_heldout"], fits[kind + "_h1"]["ncc_heldout"]))
    # ---- transforms, convention check (s42_15:805-813; no rigid41)
    Ab = {k_: F.Ab_from(f_["p"], start, c0) for k_, f_ in fits.items()}
    Ab["start"] = (A_start, b_start)
    conv = {}
    for k_ in ("rigid", "shear"):
        pth = out / "a0a1_{}.mat".format(k_)
        F.write_affine(F.mat_from_Ab(*Ab[k_], o_a0, Dm), pth)
        conv[k_] = F.ants_check(a0, sp0, o_a0, Dm, *Ab[k_], pth, log)
        rt = F.Ab_from_mat(F.read_affine(pth), o_a0, Dm)
        conv[k_]["roundtrip_max_abs"] = float(max(np.abs(rt[0] - Ab[k_][0]).max(), np.abs(rt[1] - Ab[k_][1]).max()))
    # ---- 5b. depth maps (s42_15:815-835)
    A1b = F.blur(crop, sp1, mode="reflect")
    VF = F.ValFrame(a0, sp0, A1b, lo_um, sp1)
    a0b = VF.place_a0(F.blur(a0, sp0))
    rows = []
    a1r_cache = {}
    nan_warn = {}
    for k_ in ("start", "rigid", "shear", "rigid_h0", "rigid_h1", "shear_h0", "shear_h1"):
        a1r = VF.a1_through(*Ab[k_])
        if VF.last_nan:
            nan_warn[k_] = VF.last_nan
            log("  WARNING {}: {} anat1 samples outside the crop (set to 0)".format(k_, VF.last_nan))
        rows += VF.profile(a0b, a1r, k_)
        if k_ in ("rigid", "shear"):
            a1r_cache[k_] = a1r
    tile_par = lambda r: (r["tile_x"] + r["tile_y"]) % 2 if r["tile_x"] >= 0 else -1
    dmap = {}
    for k_ in ("start", "rigid", "shear"):
        rr = [r for r in rows if r["variant"] == k_]
        dmap[k_] = dict(tiles=F.depth_fit(rr, c0), whole=F.depth_fit(rr, c0, "whole"))
    for kind in ("rigid", "shear"):
        for h in (0, 1):
            rr = [r for r in rows if r["variant"] == "{}_h{}".format(kind, h) and tile_par(r) == 1 - h]
            dmap["{}_h{}_on_h{}".format(kind, h, 1 - h)] = dict(tiles=F.depth_fit(rr, c0))
    for k_ in ("start", "rigid", "shear"):
        t_, w_ = dmap[k_]["tiles"], dmap[k_]["whole"]
        log("  depth map {}: tiles a {:+.2f} k {:+.2f} % ty {:+.2f} um/100um; whole a {:+.2f} k {:+.2f} %".format(
            k_, t_.get("a_um", np.nan), t_.get("k_pct", np.nan), t_.get("ty_um_per100", np.nan),
            w_.get("a_um", np.nan), w_.get("k_pct", np.nan)))
    # ---- 4. shear decision (s42_15:837-849)
    fold = []
    for h in (0, 1):
        dr = fits["shear_h{}".format(h)]["ncc_heldout"] - fits["rigid_h{}".format(h)]["ncc_heldout"]
        ty_r = dmap["rigid_h{}_on_h{}".format(h, 1 - h)]["tiles"].get("ty_um_per100", np.nan)
        ty_s = dmap["shear_h{}_on_h{}".format(h, 1 - h)]["tiles"].get("ty_um_per100", np.nan)
        fold.append(dict(d_ncc_heldout=dr, ty_rigid=ty_r, ty_shear=ty_s, s=fits["shear_h{}".format(h)]["p"][6],
                         better=bool(dr > 0 and abs(ty_s) < abs(ty_r))))
    same_sign = bool(np.sign(fold[0]["s"]) == np.sign(fold[1]["s"]))
    keep_shear = bool(fold[0]["better"] and fold[1]["better"] and same_sign)
    kept = "shear" if keep_shear else "rigid"
    log("  shear decision: folds {} (dNCC held-out, ty rigid, ty shear, s) same sign {} -> keep {}".format(
        [(round(f["d_ncc_heldout"], 4), round(f["ty_rigid"], 2), round(f["ty_shear"], 2), round(f["s"], 2)) for f in fold],
        same_sign, kept))
    if kept == "shear":
        F.write_affine(F.mat_from_Ab(*Ab[kept], o_a0, Dm), out / "a0a1_affine.mat")
    else:
        sp_ = out / "a0a1_shear.mat"                                  # only the kept hop (and rigid) are kept on disk
        if sp_.exists():
            sp_.unlink()
    # ---- calibration (s42_15:851-876)
    a1r = a1r_cache[kept]
    inner = VF.inner
    a0raw_ext = VF.place_a0(a0)
    num = np.array([a0raw_ext[:, :, v][inner[:, :, v]].mean() if inner[:, :, v].any() else np.nan for v in range(VF.shape[2])])
    den = np.array([a1r[:, :, v][inner[:, :, v]].mean() if inner[:, :, v].any() else np.nan for v in range(VF.shape[2])])
    g = num / den
    okg = np.isfinite(g)
    g = np.interp(np.arange(len(g)), np.where(okg)[0], pd.Series(g[okg]).rolling(5, center=True, min_periods=1).mean().to_numpy())
    g = (g / np.mean(g[okg])).astype(np.float32)
    N = rng.normal(size=VF.shape).astype(np.float32) * float(np.std(a1r[inner]))
    Nb = F.blur(N, sp0)
    msk = inner
    cen = lambda v: (v[msk] - v[msk].mean()).astype(np.float64)
    solve, r0 = F.calib_sigma(cen(a1r * g), cen(Nb), cen(a1r))
    target = float(np.corrcoef(a0b[msk], a1r[msk])[0, 1])
    sig = solve(target)
    log("  synthetic: corr(anat0, anat1 through hop) blurred {:.3f}; noise sigma {:.3f} x std (no-noise r {:.3f})".format(
        target, sig, r0))
    syn = {}
    for kk, name in ((0.0, "syn0"), (F.K_SYN, "syn10")):
        S = (F.zstretch(a1r, VF.zc, kk) * g[None, None, :] + sig * Nb) * (VF.place_a0(np.ones(a0.shape, np.float32)))
        rr = VF.profile(S, a1r, name, tiles=None)
        rows += rr
        syn[name] = F.depth_fit(rr, c0, "whole")
    calib_ok = bool(abs(syn["syn0"].get("k_pct", np.nan)) <= 0.5 and 9.0 <= syn["syn10"].get("k_pct", np.nan) <= 11.0)
    log("  calibration: k = 0 reads {:+.2f} %, k = +10 % reads {:+.2f} % -> {}".format(
        syn["syn0"].get("k_pct", np.nan), syn["syn10"].get("k_pct", np.nan), "ok" if calib_ok else "FAIL"))
    del a1r_cache
    # ---- 5e. func0 (s42_15:902-905). PORT: f2a0 = metadata (step 0 func0_in_anat0), see the docstring.
    if has_f:
        f1, _, _ = BM.load_mean(a.fly_dir, "func0", geo["func0"])
        spf = np.asarray(geo["func0"]["spacing"], float)
        off_f0 = np.array([meta["func0_in_anat0"][k] for k in ("x0", "y0", "z0")])
        f2a = lambda qf: np.atleast_2d(qf) + off_f0
        func = {}
        for k_ in (kept, "start"):
            func[k_] = F.func0_check(f1, spf, f2a, *Ab[k_], a1, sp1)
        func["direct_in_anat0"] = F.func0_check(f1, spf, f2a, np.eye(3), np.zeros(3), a0, sp0)   # diagnostic: f2a0 alone
        for k_, f_ in func.items():
            log("  func0 {}: residual {} um (NCC {:.3f} -> {:.3f}){}; valid grid {}/{}".format(
                k_, np.round(f_["residual_um"], 2).tolist(), f_["ncc_at_chain"], f_["ncc"],
                " ON GRID BORDER" if f_["on_grid_border"] else "", f_["n_valid_grid"], f_["n_grid"]))
    else:
        func = BM.NA
        log("  func0: n/a (no func0 scan)")
    # ---- 5a. metadata agreement, flags (s42_15:907-928; no rigid41, no raw)
    A_k, b_k = Ab[kept]
    cen_fit = A_k @ c0 + b_k
    cen_meta = c0 + st
    dmeta = cen_fit - cen_meta
    flags = dict(
        meta_x=bool(abs(dmeta[0]) > F.TOL_META[0]),
        meta_y=bool(meta["protocol"] == "B" and abs(dmeta[1]) > F.TOL_META[1]),
        meta_z=bool(abs(dmeta[2]) > F.TOL_META[2]),
        bound_hit=bool(fits[kept]["any_bound_hit"]),
        depth_offset=bool(abs(dmap[kept]["tiles"].get("a_um", np.nan)) > F.TOL_A),
        depth_slope=bool(abs(dmap[kept]["tiles"].get("k_pct", np.nan)) > F.TOL_K),
        holdout=bool(not ho[kept]["centre_agree"]),
        calibration=bool(not calib_ok),
        func0=bool(np.any(np.abs(func[kept]["residual_um"]) > F.TOL_FUNC)) if has_f else BM.NA,
        y_search_not_dominant=bool(meta["protocol"] == "A" and (yp["dominance"] < 0.05 or yp["on_border"])))
    val = dict(fly=fly, protocol=meta["protocol"], kept=kept, shear_folds=fold, shear_same_sign=same_sign,
               centre_fit_um=cen_fit.tolist(), centre_meta_um=cen_meta.tolist(), fit_minus_meta_um=dmeta.tolist(),
               decomposition=F.decompose(A_k), depth_maps=dmap, synthetic=syn, calibration_ok=calib_ok, raw=None,
               holdout=ho, func0=func, flags=flags, n_flags=int(sum(v for v in flags.values() if v is True)),
               seconds=time.time() - t0, y_profile=yp, start_um=start.tolist(), metadata_start_um=st.tolist(),
               port_notes=dict(
                   no_rigid41="4.1 a0a1 / placement not available: no '4.1 rigid' variant, no fit - 4.1 rigid",
                   mat_anat0_origin="anat0 at origin 0 (own native frame, LSP), not the 4.1 placement origin",
                   func0_f2a0="metadata func0 -> anat0 translation {} um (step 0), not the 4.1 f2a0 affine; "
                              "'direct_in_anat0' = residual of that translation alone".format(np.round(off_f0, 3).tolist())
                   if has_f else "n/a: no func0 scan (5e skipped, flags.func0 n/a)",
                   raw_means="5d skipped (raw pre-moco means not copied)",
                   nan_warnings=nan_warn))
    if BM.LAYOUT_NAME != "david":
        val["port_notes"].update(
            layout="{}: shape / spacing from the XMLs, no master_2P.csv".format(BM.LAYOUT_NAME),
            rng_seed="{} (first number in the fly label '{}', David's C.fly_num rule)".format(seed, fly))
    F_ = dict(fits=fits, convention=conv, start=start.tolist(), lo_index=lo.tolist(), crop_shape=crop.shape,
              mask_voxels=int(len(Q)), y_profile=yp, kept=kept,
              hops={k_: dict(A=Ab[k_][0].tolist(), b_um=Ab[k_][1].tolist()) for k_ in ("start", "rigid", "shear")},
              frames="u = A q + b; q = anat0 index-um, u = anat1 index-um (origin 0, LSP, spacing from master_2P.csv)")
    BM.dump(F_, out / "fit.json")
    BM.dump(val, out / "validation.json")
    log("  {} kept {}: centre fit - meta {} um; rotation {} deg; depth map a {:+.2f} um k {:+.2f} % ty {:+.2f}; "
        "flags {} ({:.0f} s)".format(fly, kept, np.round(dmeta, 2).tolist(),
                                     np.round(F.decompose(A_k)["euler_deg"], 2).tolist(),
                                     dmap[kept]["tiles"].get("a_um", np.nan), dmap[kept]["tiles"].get("k_pct", np.nan),
                                     dmap[kept]["tiles"].get("ty_um_per100", np.nan),
                                     [k_ for k_, v in flags.items() if v is True], time.time() - t0))
    # ---- figure: same planes as step 0 (step0/checks.json overlay_anat1_planes)
    ck = (a.meta.parent if a.meta else a.fly_dir / "step0") / "checks.json"
    zs = json.load(open(str(ck)))["overlay_anat1_planes"] if ck.exists() else \
        [int(round((st[2] + f * (sh0[2] - 1) * sp0[2]) / sp1[2])) for f in (0.25, 0.5, 0.75)]
    figure(fly, a1, a0, sp0, sp1, [Ab["start"], Ab[kept]], ["metadata (step 0)", "fitted ({})".format(kept)], zs,
           out / "overlay.png",
           "{} step 1: metadata vs fitted anat0 -> anat1 (fit - meta at the anat0 centre {} um; rotation {} deg)".format(
               fly, np.round(dmeta, 2).tolist(), np.round(F.decompose(A_k)["euler_deg"], 2).tolist()))
    log("  wrote overlay.png (anat1 planes {}); done".format(zs))


if __name__ == "__main__":
    main()
