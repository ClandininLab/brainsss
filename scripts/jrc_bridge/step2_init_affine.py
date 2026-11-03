"""Step 2: initial transform meanbrain -> JRC2018F by two routes, scored with masked MI.

    python step2_init_affine.py --config config_local.json [--routes A,B]
    python step2_init_affine.py --config config_local.json --choose A_fx0 --reason "..."

Route A (direct): meanbrain CLAHE -> JRC2018F similarity transform. Multi-start grid at 4 um over
pitch (rotation about the L-R axis, default +/-90 deg), yaw, roll and uniform scale, ranked by NMI over
the JRC neuropil mask; the best starts are refined with a masked ants Similarity registration
(Mattes MI). Run once per x option (fx=0/1); z-flip is fixed by cfg step2.required_flips.

Route B (via luke): B1 meanbrain -> luke affine (same modality, Mattes MI, masked), for fx=0/1;
B2 luke -> JRC2018F reproducing brezovec-dataflow sherlock_scripts/20230117_warp_all_raw_data_to_FDA.py
(raw luke array z-flipped, spacing (0.65,0.65,1), nearest-neighbour resample to 256x128x49 voxels,
ants 'Affine' with defaults) against the stripped 2 um JRC; then compose B1 . flip . B2.

Scores: MI / NMI over the JRC neuropil mask, the warped meanbrain set to 0 outside its trimmed brain
mask (so poor coverage is penalised), plus coverage of the neuropil mask. No candidate is chosen
automatically while the x direction is unconfirmed (cfg step2.x_confirmed false); use --choose.
"""
import argparse
import csv
import itertools
import json
import os
import shutil
import sys
import time

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from skimage import segmentation  # noqa: E402

DEFAULTS = {
    "required_flips": {"fz": 1, "fy": 0},
    "x_confirmed": False,
    "x_value": None,
    # metric masks
    "neuropil_close_um": 6.0,
    "neuropil_dilate_um": 4.0,
    "fov_erode_um": 4.0,
    # scoring
    "mi_bins": 32,
    # route A search
    "A_search_spacing_um": 4.0,
    "A_pitch_deg": [-90, 90, 15],
    "A_yaw_deg": [-30, 30, 15],
    "A_roll_deg": [-20, 20, 10],
    "A_scales": [0.95, 1.1, 1.25],
    "A_n_refine": 4,
    "A_refine_iterations": [500, 250, 100],
    "A_refine_shrink": [4, 2, 1],
    "A_refine_smooth": [2, 1, 0],
    "A_refine_sampling": 32,
    # route B
    "luke_spacing": [0.65, 0.65, 1.0],
    "B2_lowres_voxels": [256, 128, 49],
    "B1_iterations": [500, 250, 100],
    "random_seed": 1,
    "qc_ids": {"AL_L": 70, "AL_R": 24, "MED_L": 71, "MED_R": 25, "LO_L": 53, "LO_R": 3},
}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--routes", default="A,B")
    ap.add_argument("--choose", default=None, help="candidate id to finalise (A_fx0, A_fx1, B_fx0, B_fx1)")
    ap.add_argument("--reason", default="")
    ap.add_argument("--variant", default=None,
                    help="recompute route B only (B1 with --variant-mask, B2 reused) into files suffixed _<variant>")
    ap.add_argument("--variant-mask", default="meanbrain_brainmask_2um.nii.gz",
                    help="meanbrain brain mask (in outdir) for --variant")
    ap.add_argument("--seed", type=int, default=None, help="override random_seed (registrations are seeded via "
                    "C.register; bit-reproducible only with ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1)")
    return ap.parse_args()


# --------------------------------------------------------------------------- masks / scoring

def ball(r_vox):
    r = int(np.ceil(r_vox))
    zz = np.ogrid[(slice(-r, r + 1),) * 3]
    return sum(z ** 2 for z in zz) <= r_vox ** 2


def neuropil_mask(lab, spacing, P):
    m = lab > 0
    pad = 8
    m = np.pad(m, pad)
    m = ndi.binary_closing(m, ball(P["neuropil_close_um"] / spacing[0]))
    m = ndi.binary_dilation(m, ball(P["neuropil_dilate_um"] / spacing[0]))
    m = C.fill_holes_3d(m[pad:-pad, pad:-pad, pad:-pad])
    return m


def trimmed_moving_mask(mmask, moving_native_path, mov2, P):
    """Brain mask minus a margin at the edges of the template's valid field of view."""
    raw = C.load_stripped(moving_native_path)
    valid = raw.new_image_like((raw.numpy() > 0).astype(np.float32))
    v2 = ants.resample_image_to_target(valid, mov2, interp_type="nearestNeighbor").numpy() > 0.5
    v2 = ndi.binary_erosion(np.pad(v2, 1), ball(P["fov_erode_um"] / mov2.spacing[0]))[1:-1, 1:-1, 1:-1]
    return (mmask.numpy() > 0) & v2


class Scorer:
    def __init__(self, fix, region, P):
        self.fix = fix
        self.region = region
        self.f = fix.numpy()[region]
        self.bins = P["mi_bins"]

    def __call__(self, H, mov_masked, mov_mask):
        w = C.warp_h(H, mov_masked, self.fix).numpy()
        wm = C.warp_h(H, mov_mask, self.fix, "nearestNeighbor").numpy() > 0.5
        mi, nmi = C.mutual_information(self.f, w[self.region], self.bins)
        cov = float((wm & self.region).sum() / self.region.sum())
        return {"mi": mi, "nmi": nmi, "coverage": cov}


def score_full(scorer, H, movc_masked, mmask_img):
    s = scorer(H, movc_masked, mmask_img)
    return {k: round(v, 5) for k, v in s.items()}


# --------------------------------------------------------------------------- route A

def route_A(fix, movc, mmask_t, region, P, out, log):
    sp = (P["A_search_spacing_um"],) * 3
    fix_s = C.antialias_resample(fix, sp)
    reg_s = ants.resample_image_to_target(fix.new_image_like(region.astype(np.float32)), fix_s,
                                          interp_type="nearestNeighbor").numpy() > 0.5
    scorer_s = Scorer(fix_s, reg_s, P)
    cf = np.argwhere(region).mean(0) * np.asarray(fix.spacing)
    angles = [np.arange(a, b + 1e-6, s) for a, b, s in (P["A_pitch_deg"], P["A_yaw_deg"], P["A_roll_deg"])]
    results = {}
    for fx in (0, 1):
        flips = (fx, P["required_flips"].get("fy", 0), P["required_flips"].get("fz", 1))
        Hf = C.flip_matrix(movc, flips)
        mf = C.flip_image(movc, flips)
        mmf = C.flip_image(mmask_t, flips)
        mf_masked = mf * mmf
        mf_s = C.antialias_resample(mf_masked, sp)
        mmf_s = ants.resample_image(mmf, sp, use_voxels=False, interp_type=1)
        cm = C.mask_centroid_um(mmf)
        rows = []
        t0 = time.time()
        for p, y, r, s in itertools.product(*angles, P["A_scales"]):
            H = np.eye(4)
            H[:3, :3] = s * C.euler_h(p, y, r)
            H[:3, 3] = cm - H[:3, :3] @ cf
            sc = scorer_s(H, mf_s, mmf_s)
            rows.append(dict(pitch=p, yaw=y, roll=r, scale=s, **sc, H=H))
        log(f"A fx{fx}: {len(rows)} starts in {time.time() - t0:.0f}s")
        rows.sort(key=lambda d: -d["nmi"])
        with open(os.path.join(out, f"init_A_search_fx{fx}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pitch", "yaw", "roll", "scale", "mi", "nmi", "coverage"])
            for d in rows:
                w.writerow([d["pitch"], d["yaw"], d["roll"], d["scale"], round(d["mi"], 5), round(d["nmi"], 5),
                            round(d["coverage"], 4)])
        # refine the best few distinct starts
        picked = []
        for d in rows:
            if all(abs(d["pitch"] - q["pitch"]) > 15 or abs(d["yaw"] - q["yaw"]) > 15 or abs(d["roll"] - q["roll"]) > 10
                   for q in picked):
                picked.append(d)
            if len(picked) >= P["A_n_refine"]:
                break
        refined = []
        fmask_img = fix.new_image_like(region.astype(np.float32))
        tmp = os.path.join(out, "_tmp_A")
        os.makedirs(tmp, exist_ok=True)
        for i, d in enumerate(picked):
            init = C.write_h(d["H"], os.path.join(tmp, f"start_fx{fx}_{i}.mat"))
            reg = C.register(fix, mf_masked, type_of_transform="Similarity", initial_transform=[init],
                                    aff_metric="mattes", aff_sampling=P["A_refine_sampling"],
                                    aff_iterations=tuple(P["A_refine_iterations"]),
                                    aff_shrink_factors=tuple(P["A_refine_shrink"]),
                                    aff_smoothing_sigmas=tuple(P["A_refine_smooth"]),
                                    mask=fmask_img, moving_mask=mmf, random_seed=P["random_seed"],
                                    outprefix=os.path.join(tmp, f"ref_fx{fx}_{i}_"))
            Hr = C.registration_h(reg, mf_masked, fix, d["H"])
            H_full = Hf @ Hr
            refined.append(dict(start=(d["pitch"], d["yaw"], d["roll"], d["scale"]), start_nmi=d["nmi"],
                                Hr=Hr, H=H_full))
            log(f"  A fx{fx} start p{d['pitch']:+.0f} y{d['yaw']:+.0f} r{d['roll']:+.0f} s{d['scale']} "
                f"nmi4um={d['nmi']:.4f} -> refined")
        shutil.rmtree(tmp, ignore_errors=True)
        results[fx] = refined
    return results


# --------------------------------------------------------------------------- route B

def luke_b1_inputs(cfg, P):
    """luke.nii header-stripped (native), its 2 um CLAHE (B1 fixed image) and brain mask."""
    larr = np.asarray(nib.load(cfg["luke"]).dataobj).squeeze().astype(np.float32)
    luke_native = ants.from_numpy(larr, origin=(0., 0., 0.), spacing=tuple(P["luke_spacing"]), direction=np.eye(3))
    luke2 = C.antialias_resample(luke_native, (2.0,) * 3)
    luke2 = luke2.new_image_like(np.clip(luke2.numpy(), 0, None))
    lukec, _ = C.clahe(luke2, 10.0, 0.02)
    lukd, _, _ = C.depth_normalise(luke2)
    lmask, _ = C.brain_mask(lukd, 4.0, "otsu", 8.0, min_component_frac=1.0)
    return luke_native, lukec, lmask


def b1_affine(lukec, lmask, movc, mmask_t, fx, P, out, tag):
    """B1: meanbrain -> luke (2 um, CLAHE both, masked Mattes affine; moving mask = mmask_t) for one x-flip.
    Returns H1 (luke -> meanbrain point map, flip folded in) and B1 scores."""
    o = lambda n: os.path.join(out, n)  # noqa: E731
    flips = (fx, 0, 0)
    Hf = C.flip_matrix(movc, flips)
    mf = C.flip_image(movc, flips)
    mmf = C.flip_image(mmask_t, flips)
    H0 = np.eye(4)
    H0[:3, 3] = C.mask_centroid_um(mmf) - C.mask_centroid_um(lmask)
    pre = f"_tmp_B1{tag}_fx{fx}_"
    init = C.write_h(H0, o(pre + "init.mat"))
    reg1 = C.register(lukec, mf, type_of_transform="Affine", initial_transform=[init],
                             aff_metric="mattes", aff_iterations=tuple(P["B1_iterations"]),
                             aff_shrink_factors=(4, 2, 1), aff_smoothing_sigmas=(2, 1, 0),
                             mask=lmask, moving_mask=mmf, random_seed=P["random_seed"], outprefix=o(pre))
    H1 = Hf @ C.registration_h(reg1, mf, lukec, H0)          # luke -> meanbrain
    for f in os.listdir(out):
        if f.startswith(pre):
            os.remove(o(f))
    lm = lmask.numpy() > 0
    w = C.warp_h(H1, movc, lukec).numpy()
    wm = C.warp_h(H1, mmask_t, lukec, "nearestNeighbor").numpy() > 0.5
    r = float(np.corrcoef(lukec.numpy()[lm], w[lm])[0, 1])
    mi, nmi = C.mutual_information(lukec.numpy()[lm], (w * wm)[lm], P["mi_bins"])
    return dict(H1=H1, b1_pearson=round(r, 4), b1_nmi=round(nmi, 5), b1_mi=round(mi, 5),
                b1_det=round(float(np.linalg.det(H1[:3, :3])), 4), b1_warp=w)


def variant_B(cfg, P, out, variant, mask_file, log):
    """Recompute route B's B1 (fx0, fx1) with a different meanbrain brain mask, reusing the stored B2; everything
    else as in route B. Writes meanbrain_brainmask_trimmed_2um_<v>, B1_..._fx<k>_<v>.txt,
    init_affine_B_via_luke_fx<k>_<v>.txt, init_route_scores_<v>.csv. Nothing of the main run is overwritten."""
    o = lambda n: os.path.join(out, n)  # noqa: E731
    v = "_" + variant
    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    movc = ants.image_read(o("meanbrain_2um_clahe.nii.gz"))
    mmask = ants.image_read(o(mask_file))
    lab = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz")).numpy().astype(np.uint8)
    mt = trimmed_moving_mask(mmask, cfg["moving"], movc, P)
    mmask_t = mmask.new_image_like(mt.astype(np.float32))
    C.write(mmask_t, o(f"meanbrain_brainmask_trimmed_2um{v}.nii.gz"))
    H2 = C.read_h(o("B2_luke_zflip_to_jrc_affine_brezovec.txt"))
    luke_native, lukec, lmask = luke_b1_inputs(cfg, P)
    Hflip_l = C.flip_matrix(luke_native, (0, 0, 1))
    scorer = Scorer(fix, neuropil_mask(lab, fix.spacing, P), P)
    rows, files = [], {}
    for fx in (0, 1):
        d = b1_affine(lukec, lmask, movc, mmask_t, fx, P, out, v)
        H = d["H1"] @ Hflip_l @ H2
        C.write_h(d["H1"], o(f"B1_meanbrain_to_luke_affine_fx{fx}{v}.txt"))
        C.write_h(H, o(f"init_affine_B_via_luke_fx{fx}{v}.txt"))
        sc = score_full(scorer, H, movc * mmask_t, mmask_t)
        rows.append(dict(candidate=f"B_fx{fx}{v}", fx=fx, **sc, det=round(float(np.linalg.det(H[:3, :3])), 4),
                         b1_pearson=d["b1_pearson"], b1_nmi=d["b1_nmi"], b1_det=d["b1_det"], mask=mask_file))
        log(f"[{variant}] B fx{fx}: {sc}; B1 pearson {d['b1_pearson']} nmi {d['b1_nmi']} det {d['b1_det']}")
        files[f"init_affine_B_via_luke_fx{fx}{v}.txt"] = (f"Variant {variant}: route-B init with B1 recomputed using "
                                                          f"{mask_file} (trimmed) as moving mask; B2 reused.")
        files[f"B1_meanbrain_to_luke_affine_fx{fx}{v}.txt"] = f"Variant {variant}: B1, fx={fx}."
    with open(o(f"init_route_scores{v}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    files[f"meanbrain_brainmask_trimmed_2um{v}.nii.gz"] = f"Variant {variant}: {mask_file} minus the FOV-edge margin."
    files[f"init_route_scores{v}.csv"] = f"Variant {variant}: route-B scores (same scoring as init_route_scores.csv)."
    C.update_manifest(out, f"step2_variant{v}", params={"variant": variant, "brain_mask": mask_file, "scores": rows,
                                                        "random_seed": P["random_seed"],
                                                        "itk_threads": P["itk_threads"]},
                      files=files, notes=[f"Route B recomputed with brain mask {mask_file} (B1 moving mask and "
                                          "scoring); B2 reused from the main run. Main-run files untouched."])


def route_B(cfg, fix, movc, mmask_t, P, out, log):
    o = lambda n: os.path.join(out, n)  # noqa: E731
    lsp = tuple(P["luke_spacing"])
    # ---- B2: exactly the Brezovec recipe (luke.nii given here instead of luke_exp_thresh)
    larr = np.asarray(nib.load(cfg["luke"]).dataobj).squeeze().astype(np.float32)
    lflip = ants.from_numpy(np.ascontiguousarray(larr[:, :, ::-1]))   # flipz
    lflip.set_spacing(lsp)
    l_low = ants.resample_image(lflip, tuple(P["B2_lowres_voxels"]), use_voxels=True)  # default interp (NN)
    t0 = time.time()
    reg2 = C.register(fix, l_low, type_of_transform="Affine", random_seed=P["random_seed"],
                             outprefix=o("_tmp_B2_"))
    H2 = C.registration_h(reg2, l_low, fix)
    C.write_h(H2, o("B2_luke_zflip_to_jrc_affine_brezovec.txt"))
    for f in reg2["fwdtransforms"] + reg2["invtransforms"]:
        if os.path.exists(f) and "_tmp_B2_" in f:
            os.remove(f)
    log(f"B2 luke->JRC (Brezovec recipe) in {time.time() - t0:.0f}s; lowres spacing {np.round(l_low.spacing, 4)}")
    luke_native, lukec, lmask = luke_b1_inputs(cfg, P)
    Hflip_l = C.flip_matrix(luke_native, (0, 0, 1))   # z-flipped luke coords -> luke coords
    C.write(lukec, o("luke_2um_clahe.nii.gz"))
    C.write(lmask, o("luke_brainmask_2um.nii.gz"))
    out_B = {}
    for fx in (0, 1):
        d = b1_affine(lukec, lmask, movc, mmask_t, fx, P, out, "")
        C.write_h(d["H1"], o(f"B1_meanbrain_to_luke_affine_fx{fx}.txt"))
        d["H"] = d["H1"] @ Hflip_l @ H2                     # JRC -> luke_zflip -> luke -> meanbrain
        out_B[fx] = d
        log(f"B1 meanbrain->luke fx{fx}: pearson {d['b1_pearson']:.4f} nmi {d['b1_nmi']:.4f} det {d['b1_det']}")
    # composition self-check: chain of files == composed matrix
    # ants.apply_transforms applies the first-listed transform to the fixed point first
    chk = ants.apply_transforms(fix, movc, transformlist=[o("B2_luke_zflip_to_jrc_affine_brezovec.txt"),
                                                         C.write_h(Hflip_l, o("_tmp_flip.mat")),
                                                         o("B1_meanbrain_to_luke_affine_fx0.txt")])
    diff = np.abs(chk.numpy() - C.warp_h(out_B[0]["H"], movc, fix).numpy()).mean() / (np.abs(chk.numpy()).max() + 1e-9)
    os.remove(o("_tmp_flip.mat"))
    log(f"B composition self-check (file chain vs composed matrix), mean rel diff {diff:.2e}")
    if diff > 1e-3:
        raise RuntimeError("route B composition check failed")
    return out_B, lukec, lmask, l_low


# --------------------------------------------------------------------------- QC

def rgb(f2, w2):
    return np.stack([w2, f2, w2], -1)


def qc_routes(out, fix, lab, cands, P, tags):
    """cands: list of (name, warped array)."""
    fa = C._norm(fix.numpy())
    ids = P["qc_ids"]
    zc = {k: np.argwhere(lab == v).mean(0) for k, v in ids.items() if np.any(lab == v)}
    z_al = int(round((zc["AL_L"][2] + zc["AL_R"][2]) / 2))
    zs = sorted(set([max(z_al - 4, 0), z_al, z_al + 6] +
                    [int(round(f * (fix.shape[2] - 1))) for f in (0.35, 0.5, 0.65, 0.8)]))
    files = {}
    n = len(cands) + 1
    fig, axs = plt.subplots(n, len(zs), figsize=(3.1 * len(zs), 2.0 * n + 0.6))
    for c, z in enumerate(zs):
        for r, (name, w) in enumerate(cands):
            ax = axs[r, c]
            ax.imshow(rgb(C.take(fa, "cor", z), C.take(C._norm(w), "cor", z)))
            C.annotate_lr(ax, tags, f"{name}  axis2={z}")
            ax.axis("off")
        ax = axs[-1, c]
        sl = C.take(lab, "cor", z)
        ax.imshow(C.take(fa, "cor", z), cmap="gray", vmin=0, vmax=1)
        b = segmentation.find_boundaries(sl, mode="inner")
        ax.imshow(np.ma.masked_where(~b, np.ones_like(sl)), cmap="autumn", vmin=0, vmax=1, interpolation="nearest")
        for nm, v in ids.items():
            yy, xx = np.nonzero(sl == v)
            if xx.size > 15:
                ax.text(xx.mean(), yy.mean(), nm, color="white", fontsize=7, ha="center",
                        bbox=dict(facecolor="black", alpha=0.5, pad=0.5, lw=0))
        C.annotate_lr(ax, tags, f"JRC + labels axis2={z}" + ("  (AL level)" if z == z_al else ""))
        ax.axis("off")
    fig.suptitle("Initial transforms: JRC2018F green, warped meanbrain magenta (white = overlap). "
                 "Planes along JRC axis2 (A->P), first planes at the antennal lobes. L/R from JRC label names.",
                 color="white")
    files["qc_init_routes_cor.png"] = C.save_fig(fig, os.path.join(out, "qc_init_routes_cor.png")) and \
        f"Route A/B x fx0/fx1 overlays on JRC at axis2 planes {zs} (AL centroid plane {z_al}); bottom row JRC with label outlines and AL/MED/LO _L/_R names."
    # horizontal (two levels) + sagittal (through AL_R and through midline)
    y_al = int(round((zc["AL_L"][1] + zc["AL_R"][1]) / 2))
    y_mid = fix.shape[1] // 2 - 15
    x_alr = int(round(zc["AL_R"][0]))
    x_mid = fix.shape[0] // 2
    views = [("hor", y_al, f"horizontal axis1={y_al} (AL level)"),
             ("hor", y_mid, f"horizontal axis1={y_mid} (dorsal)"),
             ("sag", x_alr, f"sagittal axis0={x_alr} (through AL_R)"),
             ("sag", x_mid, f"sagittal axis0={x_mid} (midline)")]
    fig, axs = plt.subplots(n, len(views), figsize=(4.6 * len(views), 2.4 * n + 0.6))
    for c, (v, i, title) in enumerate(views):
        for r, (name, w) in enumerate(cands + [("JRC", None)]):
            ax = axs[r, c]
            f2 = C.take(fa, v, i)
            if w is None:
                ax.imshow(f2, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(rgb(f2, C.take(C._norm(w), v, i)))
            if v == "hor":
                C.annotate_lr(ax, tags, f"{name}: {title}; A at top")
            else:
                C.annotate_lr(ax, ("A <- -> P", ""), f"{name}: {title}; dorsal up")
            ax.axis("off")
    fig.suptitle("Horizontal and sagittal views (JRC green, meanbrain magenta). L/R from JRC label names.", color="white")
    files["qc_init_routes_hor_sag.png"] = C.save_fig(fig, os.path.join(out, "qc_init_routes_hor_sag.png")) and \
        "Same candidates: horizontal planes at AL level and dorsal, sagittal through AL_R and through the midline."
    return files


def qc_b1(out, lukec, lmask, b1, tags_note):
    la = C._norm(lukec.numpy())
    zs = [int(round(f * (lukec.shape[2] - 1))) for f in (0.15, 0.35, 0.55, 0.75)]
    fig, axs = plt.subplots(2, len(zs) + 1, figsize=(3.4 * (len(zs) + 1), 4.6))
    for r, fx in enumerate((0, 1)):
        w = C._norm(b1[fx]["b1_warp"])
        for c, z in enumerate(zs):
            axs[r, c].imshow(rgb(C.take(la, "cor", z), C.take(w, "cor", z)))
            C.annotate_lr(axs[r, c], ("x=0", "x=max"), f"B1 fx{fx} axis2={z} r={b1[fx]['b1_pearson']:.3f}")
            axs[r, c].axis("off")
        i = lukec.shape[1] // 2
        axs[r, -1].imshow(rgb(C.take(la, "hor", i), C.take(w, "hor", i)))
        C.annotate_lr(axs[r, -1], ("x=0", "x=max"), f"B1 fx{fx} horizontal axis1={i}")
        axs[r, -1].axis("off")
    fig.suptitle("B1 meanbrain -> luke (luke green, meanbrain magenta), luke array space. " + tags_note, color="white")
    return {"qc_init_B1_meanbrain_on_luke.png": C.save_fig(fig, os.path.join(out, "qc_init_B1_meanbrain_on_luke.png")) and
            "B1 check: meanbrain warped onto luke (same in vivo modality), fx0 vs fx1, in luke's array space."}


# --------------------------------------------------------------------------- main

def main():
    a = parse()
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("step2", {}))
    if a.seed is not None:
        P["random_seed"] = a.seed
    P["itk_threads"] = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default")
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    logs = []

    def log(s):
        print(s, flush=True)
        logs.append(s)

    if a.choose:
        return finalise(out, a.choose, a.reason)
    if a.variant:
        return variant_B(cfg, P, out, a.variant, a.variant_mask, log)

    fix = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    movc = ants.image_read(o("meanbrain_2um_clahe.nii.gz"))
    mmask = ants.image_read(o("meanbrain_brainmask_2um.nii.gz"))
    lab = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz")).numpy().astype(np.uint8)
    s1 = json.load(open(o("params_step1.json")))
    tags = C.lr_tags(s1["labels"]["jrc_axis0_toward_by_labels"])
    files, notes = {}, []

    region = neuropil_mask(lab, fix.spacing, P)
    C.write(fix.new_image_like(region.astype(np.float32)), o("init_metric_mask_neuropil_2um.nii.gz"))
    files["init_metric_mask_neuropil_2um.nii.gz"] = (
        f"Step-2 metric/scoring mask in JRC: all neuropil labels > 0, closed {P['neuropil_close_um']} um, dilated "
        f"{P['neuropil_dilate_um']} um, holes filled ({int(region.sum())} vox).")
    mt = trimmed_moving_mask(mmask, cfg["moving"], movc, P)
    mmask_t = mmask.new_image_like(mt.astype(np.float32))
    C.write(mmask_t, o("meanbrain_brainmask_trimmed_2um.nii.gz"))
    files["meanbrain_brainmask_trimmed_2um.nii.gz"] = (
        f"Meanbrain brain mask minus a {P['fov_erode_um']} um margin at the edges of the template's valid field of "
        f"view (cut planes 0/~120 and lateral borders): {int(mt.sum())} of {int((mmask.numpy() > 0).sum())} vox kept.")
    log(f"neuropil mask {int(region.sum())} vox; trimmed meanbrain mask {int(mt.sum())} vox")
    movc_masked = movc * mmask_t
    scorer = Scorer(fix, region, P)

    routes = a.routes.split(",")
    cands, rows = [], []
    if "A" in routes:
        resA = route_A(fix, movc, mmask_t, region, P, out, log)
        for fx, lst in resA.items():
            for d in lst:
                d["score"] = score_full(scorer, d["H"], movc_masked, mmask_t)
            lst.sort(key=lambda d: -d["score"]["nmi"])
            for k, d in enumerate(lst):
                log(f"A fx{fx} refined from start {d['start']}: {d['score']}")
            best = lst[0]
            name = f"A_fx{fx}"
            C.write_h(best["H"], o(f"init_affine_A_similarity_mi_fx{fx}.txt"))
            Hr = best["Hr"]
            s = float(np.cbrt(abs(np.linalg.det(Hr[:3, :3]))))
            rows.append(dict(candidate=name, route="A direct similarity+MI", fx=fx, **best["score"],
                             det=round(float(np.linalg.det(best["H"][:3, :3])), 4), scale=round(s, 4),
                             start="p{:+.0f} y{:+.0f} r{:+.0f} s{}".format(*best["start"]),
                             file=f"init_affine_A_similarity_mi_fx{fx}.txt"))
            cands.append((name, C.warp_h(best["H"], movc, fix).numpy()))
            files[f"init_affine_A_similarity_mi_fx{fx}.txt"] = (
                f"Route A, fx={fx}: JRC->meanbrain similarity (ITK, stripped coords, flips folded in); best of "
                f"{len(lst)} refined starts by NMI.")
            files[f"init_A_search_fx{fx}.csv"] = f"Route A, fx={fx}: every grid start (pitch/yaw/roll/scale) and its 4 um NMI/MI/coverage."
    if "B" in routes:
        resB, lukec, lmask, l_low = route_B(cfg, fix, movc, mmask_t, P, out, log)
        for fx, d in resB.items():
            sc = score_full(scorer, d["H"], movc_masked, mmask_t)
            name = f"B_fx{fx}"
            C.write_h(d["H"], o(f"init_affine_B_via_luke_fx{fx}.txt"))
            rows.append(dict(candidate=name, route="B via luke (B1 . zflip . B2)", fx=fx, **sc,
                             det=round(float(np.linalg.det(d["H"][:3, :3])), 4),
                             scale=round(float(np.cbrt(abs(np.linalg.det(d["H"][:3, :3])))), 4),
                             start=f"B1 pearson {d['b1_pearson']} nmi {d['b1_nmi']} det {d['b1_det']}",
                             file=f"init_affine_B_via_luke_fx{fx}.txt"))
            cands.append((name, C.warp_h(d["H"], movc, fix).numpy()))
            log(f"B fx{fx}: {sc}")
            files[f"init_affine_B_via_luke_fx{fx}.txt"] = f"Route B, fx={fx}: composed JRC->meanbrain affine = B1(fx{fx}) . luke z-flip . B2."
            files[f"B1_meanbrain_to_luke_affine_fx{fx}.txt"] = f"B1, fx={fx}: luke->meanbrain affine (masked Mattes, 2 um CLAHE both)."
        files["B2_luke_zflip_to_jrc_affine_brezovec.txt"] = (
            "B2: JRC->z-flipped-luke affine reproducing 20230117_warp_all_raw_data_to_FDA.py (flipz, spacing "
            f"{tuple(P['luke_spacing'])}, NN resample to {tuple(P['B2_lowres_voxels'])} voxels, ants 'Affine' defaults, "
            f"seed {P['random_seed']}); fixed = stripped 2 um JRC.")
        files["luke_2um_clahe.nii.gz"] = "luke.nii stripped, 2 um, CLAHE (B1 fixed image)."
        files["luke_brainmask_2um.nii.gz"] = "luke brain mask (same depth-normalised recipe as the meanbrain)."
        files.update(qc_b1(out, lukec, lmask, resB, "x tags are array ends, not anatomy"))
        notes.append("Route B deviations from the Brezovec script: luke.nii (local copy) instead of "
                     "20210310_luke_exp_thresh.nii; fixed = JRC2018_FEMALE_2um_iso (stripped) instead of the 0.38 um "
                     "JRC NN-resampled to 2 um; a fixed random seed. Otherwise identical (flipz, (0.65,0.65,1), NN "
                     "resample to 256x128x49, ants 'Affine' defaults).")

    with open(o("init_route_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    files["init_route_scores.csv"] = ("Route A/B x fx0/fx1: MI, NMI (JRC vs warped CLAHE meanbrain, zero outside its trimmed "
                                      "mask, over the neuropil mask), neuropil coverage, det, scale.")
    files.update(qc_routes(out, fix, lab, cands, P, tags))
    params = dict(P, scores=rows, log=logs, needs_decision=True)
    with open(o("params_step2.json"), "w") as f:
        json.dump(params, f, indent=2, default=str)
    files["params_step2.json"] = "Step-2 parameters, scores and run log."
    files["superseded_step2_v1/"] = "First step-2 attempt (Pearson-scored 8-flip search, poor alignment); kept for reference only."
    notes += ["z-flip fixed (template author: meanbrain axis2 P->A, JRC2018F A->P); y not flipped.",
              "**Not finalised: x (L/R) awaits the template author.** Both fx0 and fx1 kept for routes A and B; "
              "finalise with `step2_init_affine.py --choose <A_fx0|A_fx1|B_fx0|B_fx1> --reason ...`."]
    C.update_manifest(out, "step2_init_affine", params={k: v for k, v in params.items() if k not in ("log",)},
                      files=files, notes=notes)
    print("\n" + "\n".join(f"{r['candidate']}: mi {r['mi']} nmi {r['nmi']} cov {r['coverage']} det {r['det']} "
                           f"scale {r['scale']} [{r['start']}]" for r in rows))


def finalise(out, cid, reason):
    rows = {r["candidate"]: r for r in csv.DictReader(open(os.path.join(out, "init_route_scores.csv")))}
    if cid not in rows:
        raise SystemExit(f"unknown candidate {cid}; have {list(rows)}")
    with open(os.path.join(out, "init_affine_CHOSEN.json"), "w") as f:
        json.dump({"candidate": cid, "file": rows[cid]["file"], "reason": reason or "chosen by user"}, f, indent=2)
    man = C.load_manifest(out)["steps"].get("step2_init_affine", {})
    files = dict(man.get("files", {}), **{"init_affine_CHOSEN.json": f"Chosen initial transform: {rows[cid]['file']}."})
    notes = [n for n in man.get("notes", []) if "Not finalised" not in n] + [f"Chosen: `{rows[cid]['file']}` — {reason}."]
    params = dict(man.get("params", {}), needs_decision=False, chosen=cid)
    C.update_manifest(out, "step2_init_affine", params=params, files=files, notes=notes)
    print("chosen:", rows[cid]["file"])


if __name__ == "__main__":
    main()
