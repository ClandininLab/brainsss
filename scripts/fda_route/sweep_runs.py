"""Phase 1, step 2: sweep of moving-image preparation x init x registration settings, meanbrain -> FDA (2 um).

    python sweep_runs.py --config config_local.json --all --jobs 5        # every run not yet done, in parallel
    python sweep_runs.py --config config_local.json --run r01_base        # one run (in-process)
    python sweep_runs.py --config config_local.json --list

Needs prepare_inits.py first. Every run: prepared meanbrain (fda_common.prepare_moving) -> initial affine
(init_<luke|direct>.txt, flips folded in) -> 1 affine stage (Affine) or 2 (Similarity, then Affine), Mattes MI ->
SyNOnly with CC; seeded (affine seed 1, similarity seed 1, SyN seed 2) and single-threaded (the launcher sets
ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1), so each run is bit-reproducible. The transforms are then applied to the
raw meanbrain and to its depth-normalised copy (display). Outputs in <outdir>/<run>/ (see run_summary.json).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BASE = {"prep": {"mask": "li"}, "init": "luke", "affine_stages": 1, "crop_syn": False,
        "syn": {"cc_radius": 4, "flow_sigma": 3.0, "total_sigma": 0.0, "iterations": [60, 40, 20], "grad_step": 0.2}}
AFF = {"aff_metric": "mattes", "aff_sampling": 32, "aff_random_sampling_rate": 0.25,
       "aff_iterations": (1000, 500, 250, 100), "aff_shrink_factors": (6, 4, 2, 1),
       "aff_smoothing_sigmas": (3, 2, 1, 0)}


def variant(**kw):
    d = json.loads(json.dumps(BASE))
    for k, v in kw.items():
        if k in ("prep", "syn"):
            d[k].update(v)
        else:
            d[k] = v
    return d


RUNS = {
    "r01_base": variant(),
    "r02_initDirect": variant(init="direct"),
    "r03_aff2": variant(affine_stages=2),
    "r04_thrStep25": variant(prep={"thr": ("step", 0.25)}),
    "r05_thrStep35": variant(prep={"thr": ("step", 0.35)}),
    "r06_thrStep45": variant(prep={"thr": ("step", 0.45)}),
    "r07_thrGrad20to40": variant(prep={"thr": ("grad", 0.20, 0.40)}),
    "r08_thrGrad30to55": variant(prep={"thr": ("grad", 0.30, 0.55)}),
    "r09_dim40div8": variant(prep={"dim": (40, 8)}),
    "r10_dim40div5": variant(prep={"dim": (40, 5)}),
    "r11_dim60div8": variant(prep={"dim": (60, 8)}),
    "r12_trimAnt10": variant(prep={"trim_ant": 10}),
    "r13_trimPost6": variant(prep={"trim_post": 6}),
    "r14_noOL": variant(prep={"no_ol": True}),
    "r15_cropSyN": variant(crop_syn=True),
    "r16_clahe": variant(prep={"clahe": True}),
    "r17_cc2": variant(syn={"cc_radius": 2}),
    "r18_flow5": variant(syn={"flow_sigma": 5.0}),
    "r19_total1": variant(syn={"total_sigma": 1.0}),
    "r20_its100": variant(syn={"iterations": [100, 70, 40]}),
}

LEVELS = [("AL", "AL_L"), ("MB lobes", "MB_ML_L"), ("EB", "EB"), ("FB", "FB"), ("PB", "PB"), ("LO/LP", "LP_L")]


def levels(cfg):
    """Display planes in FDA space, from JRC2018F label centroids (FDA raster = JRC2018F-shaped)."""
    _, lab, ids = F.region_patches(cfg)
    cz = lambda n: int(round(np.argwhere(lab == ids[n]).mean(0)[2]))  # noqa: E731
    cor = [(nm, cz(lb)) for nm, lb in LEVELS]
    y_hor = int(round(np.argwhere(lab == ids["EB"]).mean(0)[1]))
    x_sag = int(round(np.argwhere(np.isin(lab, [ids["MB_ML_L"], ids["AL_L"]])).mean(0)[0]))
    return cor, ("horizontal", y_hor), ("sagittal", x_sag)


def display_scales(cfg):
    fda = F.fda_2um(cfg).numpy()
    fm = F.fda_mask(cfg).numpy() > 0
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz")).numpy()
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    return {"fda": tuple(np.percentile(fda[fm], (1, 99.5))), "mb": tuple(np.percentile(dn[li], (1, 99.5)))}


def scale(a, lohi):
    return np.clip((a - lohi[0]) / (lohi[1] - lohi[0]), 0, 1)


def view(a, kind, i):
    """2-D display with the fly's left on the image left (FDA axis0 -> fly's left, so mirror axis0)."""
    if kind == "coronal":
        return a[::-1, :, i].T                    # dorsal up
    if kind == "horizontal":
        return a[::-1, i, :].T                    # anterior up (axis2 -> posterior, increasing downward)
    return a[i, :, ::-1]                          # sagittal: dorsal up, anterior on the left


def gallery(cfg, run, fda, dn_w, sc, path, title):
    cor, hor, sag = levels(cfg)
    rows = [("coronal", nm, z) for nm, z in cor] + [("horizontal", f"EB level", hor[1]), ("sagittal", "AL/MB_ML L", sag[1])]
    fig, axs = plt.subplots(len(rows), 3, figsize=(16, 3.0 * len(rows) + 0.8), facecolor="black")
    for r, (kind, nm, i) in enumerate(rows):
        f2 = scale(view(fda, kind, i), sc["fda"])
        m2 = scale(view(dn_w, kind, i), sc["mb"])
        for c, (img, lab) in enumerate(((f2, "FDA"), (m2, "meanbrain"), (np.stack([m2, f2, m2], -1), "overlay"))):
            ax = axs[r, c]
            ax.imshow(img, cmap=None if img.ndim == 3 else "gray", vmin=0, vmax=1, interpolation="bilinear")
            ax.set_title(f"{lab}: {nm} ({kind}, index {i})", color="white", fontsize=9)
            if kind != "sagittal":
                ax.text(0.01, 0.98, "L", transform=ax.transAxes, color="yellow", va="top", fontweight="bold")
                ax.text(0.99, 0.98, "R", transform=ax.transAxes, color="yellow", va="top", ha="right", fontweight="bold")
            else:
                ax.text(0.01, 0.98, "A", transform=ax.transAxes, color="yellow", va="top", fontweight="bold")
                ax.text(0.99, 0.98, "P", transform=ax.transAxes, color="yellow", va="top", ha="right", fontweight="bold")
            ax.axis("off")
    fig.suptitle(title + "\nFDA green / meanbrain magenta; identical contrast for every run (global percentiles); "
                 "L/R = fly's left/right", color="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80, facecolor="black")
    plt.close(fig)


def offsets(cfg, fda, warped, R=8):
    patches, _, _ = F.region_patches(cfg, pad=5, R=R)
    J = F.lnorm(fda, 1.0)
    T = F.lnorm(warped, 0.5)
    rows = []
    for (reg, side), sel in patches.items():
        s, n0, nb = F.best_shift(J, T, sel, R)
        lat, ven, ant = F.anat(s, side)
        rows.append({"region": reg, "side": side, "lateral_um": lat, "ventral_um": ven, "anterior_um": ant,
                     "dist_um": round(float(np.linalg.norm(s * 2.0)), 1), "ncc_at_0": round(n0, 3),
                     "ncc_best": round(nb, 3), "at_edge": bool(np.abs(s).max() == R)})
    return rows


def run_one(cfg, name):
    spec = RUNS[name]
    out = os.path.join(cfg["outdir"], name)
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    t0 = time.time()
    fda = F.fda_2um(cfg)
    fmask = F.fda_mask(cfg)
    mov, desc = F.prepare_moving(cfg, spec["prep"])
    C.write(mov, o("moving_prepared.nii.gz"))
    H0 = C.read_h(os.path.join(cfg["outdir"], f"init_{spec['init']}.txt"))
    C.write_h(H0, o("init.mat"))
    H = H0
    if spec["affine_stages"] == 2:
        reg = C.register(fda, mov, random_seed=1, type_of_transform="Similarity", initial_transform=[o("init.mat")],
                         outprefix=o("_tmp_sim_"), **AFF)
        H = C.registration_h(reg, mov, fda, H)
        C.write_h(H, o("similarity_stage.mat"))
    reg = C.register(fda, mov, random_seed=1, type_of_transform="Affine",
                     initial_transform=[o("similarity_stage.mat" if spec["affine_stages"] == 2 else "init.mat")],
                     outprefix=o("_tmp_aff_"), **AFF)
    H = C.registration_h(reg, mov, fda, H)
    C.write_h(H, o("affine_stage.mat"))
    for f in os.listdir(out):
        if f.startswith("_tmp_"):
            os.remove(o(f))
    s = spec["syn"]
    kw = {}
    if spec["crop_syn"]:
        valid = mov.new_image_like((ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz")).numpy() > 0)
                                   .astype(np.float32))
        vw = C.warp_h(H, valid, fda, "nearestNeighbor").numpy() > 0.5
        vw = ndi.binary_erosion(vw, iterations=2)
        cm = vw & ndi.binary_dilation(fmask.numpy() > 0, iterations=3)
        C.write(fda.new_image_like(cm.astype(np.float32)), o("syn_metric_mask.nii.gz"))
        kw["mask"] = fda.new_image_like(cm.astype(np.float32))
    reg = C.register(fda, mov, random_seed=2, type_of_transform="SyNOnly", initial_transform=[o("affine_stage.mat")],
                     syn_metric="CC", syn_sampling=s["cc_radius"], reg_iterations=tuple(s["iterations"]),
                     flow_sigma=s["flow_sigma"], total_sigma=s["total_sigma"], grad_step=s["grad_step"],
                     outprefix=o("syn_"), **kw)
    fwd = [t for t in reg["fwdtransforms"]]
    inv = [t for t in reg["invtransforms"]]
    warp = [t for t in fwd if t.endswith("Warp.nii.gz")][0]
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    dn = ants.image_read(F.bridge(cfg, "meanbrain_2um_depthnorm.nii.gz"))
    tl = [warp, o("affine_stage.mat")]
    raw_w = ants.apply_transforms(fda, raw, transformlist=tl)
    dn_w = ants.apply_transforms(fda, dn, transformlist=tl)
    aff_w = C.warp_h(H, raw, fda)
    C.write(raw_w, o("meanbrain_raw_in_fda.nii.gz"))
    C.write(dn_w, o("meanbrain_depthnorm_in_fda.nii.gz"))
    C.write(aff_w, o("meanbrain_raw_in_fda_affine.nii.gz"))
    jac = ants.create_jacobian_determinant_image(fda, warp).numpy()
    fm = fmask.numpy() > 0
    jj = jac[fm]
    fa = fda.numpy()
    J, T = F.lnorm(fa, 1.0), F.lnorm(dn_w.numpy(), 0.5)
    Ja = F.lnorm(fa, 1.0)
    Ta = F.lnorm(C.warp_h(H, dn, fda).numpy(), 0.5)
    valid = raw.new_image_like((raw.numpy() > 0).astype(np.float32))
    cov = ants.apply_transforms(fda, valid, transformlist=tl, interpolator="nearestNeighbor").numpy() > 0.5
    offs = offsets(cfg, fa, dn_w.numpy())
    with open(o("offsets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(offs[0]))
        w.writeheader()
        w.writerows(offs)
    sv = np.linalg.svd(H[:3, :3], compute_uv=False)
    summ = {"run": name, "spec": spec, "prep": desc,
            "lncc_syn": round(F.ncc(J[fm], T[fm]), 4), "lncc_affine": round(F.ncc(Ja[fm], Ta[fm]), 4),
            "fda_mask_covered_by_meanbrain_fov": round(float(cov[fm].mean()), 4),
            "affine_det": round(float(np.linalg.det(H[:3, :3])), 4), "affine_singular_values": np.round(sv, 3).tolist(),
            "jac_min": round(float(jj.min()), 3), "jac_p01": round(float(np.percentile(jj, 1)), 3),
            "jac_median": round(float(np.median(jj)), 3), "jac_frac_below_0.5": round(float((jj < 0.5).mean()), 5),
            "offset_median_dist_um": float(np.median([r["dist_um"] for r in offs])),
            "offsets": offs, "fwdtransforms": [os.path.basename(t) for t in tl],
            "invtransforms": [os.path.basename(t) for t in inv], "seconds": round(time.time() - t0),
            "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default"),
            "seeds": {"similarity": 1, "affine": 1, "syn": 2}}
    gallery(cfg, name, fa, dn_w.numpy(), display_scales(cfg), o(f"gallery_{name}.png"),
            f"{name}: {'; '.join(desc) or 'no prep'} | init {spec['init']}, {spec['affine_stages']} affine stage(s), "
            f"SyN CC r{s['cc_radius']} flow {s['flow_sigma']} total {s['total_sigma']} its {s['iterations']}"
            f"{', SyN masked to the overlap' if spec['crop_syn'] else ''} | LNCC {summ['lncc_syn']}")
    with open(o("run_summary.json"), "w") as f:
        json.dump(summ, f, indent=2, default=str)
    print(f"{name} done in {summ['seconds']} s: LNCC {summ['lncc_syn']} (affine {summ['lncc_affine']}), "
          f"jac min {summ['jac_min']}, median offset {summ['offset_median_dist_um']} um", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    if a.list:
        for k, v in RUNS.items():
            print(k, json.dumps(v))
        return
    if a.run:
        return run_one(cfg, a.run)
    todo = [r for r in RUNS if a.redo or not os.path.exists(os.path.join(cfg["outdir"], r, "run_summary.json"))]
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1", OMP_NUM_THREADS="1")
    procs = {}
    logdir = os.path.join(cfg["outdir"], "logs")
    os.makedirs(logdir, exist_ok=True)
    while todo or procs:
        while todo and len(procs) < a.jobs:
            r = todo.pop(0)
            if a.redo and os.path.isdir(os.path.join(cfg["outdir"], r)):
                shutil.rmtree(os.path.join(cfg["outdir"], r))
            lf = open(os.path.join(logdir, f"{r}.log"), "w")
            procs[r] = (subprocess.Popen([sys.executable, os.path.abspath(__file__), "--config", a.config, "--run", r],
                                         env=env, stdout=lf, stderr=subprocess.STDOUT), lf)
            print("started", r, flush=True)
        time.sleep(5)
        for r in list(procs):
            p, lf = procs[r]
            if p.poll() is not None:
                lf.close()
                print(f"finished {r} (exit {p.returncode})", flush=True)
                del procs[r]


if __name__ == "__main__":
    main()
