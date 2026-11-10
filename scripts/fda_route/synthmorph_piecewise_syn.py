"""Piecewise route p02, part 1: as p01, but ANTs SyN (r18 settings) on the lobe crops instead of SynthMorph.

    python synthmorph_piecewise_syn.py --config config_synthmorph.json
    python synthmorph_piecewise_blend.py --config config_synthmorph.json --run p02

Left lobe affine: as p01 (Affine from affine B on B's CLAHE images, metric mask = lobe mask dilated 10 um, one ITK thread), seeds 1-5.
Seed picked: map the lobe-mask points through all seeds, per-point median position, smallest mean distance to it. The p01 rule
(smallest summed mean distance to the other seeds) is also evaluated. Right lobe affine: p01's chosen seed 3, copied.
Lobe SyN: SyNOnly from the lobe affine, r18 settings (CC radius 4, grad step 0.2, flow sigma 5, total sigma 0, iterations 60/40/20, seed 2,
one ITK thread), no CLAHE, no metric mask: moving = s01 moving_prepared (Li mask), fixed = s01 fixed_prepared on p01's crop, keeping FDA
physical coordinates. The ANTs output, with its parameters, is kept in lobe_<side>/syn_ants.log.
Lobe masks and crops are read from p01/. Outputs in <synthmorph_outdir>/p02/.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fda_common import C  # noqa: E402
from synthmorph_prepare import AFF, config  # noqa: E402

GRID_UM = 2.0
SEEDS = (1, 2, 3, 4, 5)
SYN = {"syn_metric": "CC", "syn_sampling": 4, "reg_iterations": (60, 40, 20), "flow_sigma": 5.0, "total_sigma": 0.0, "grad_step": 0.2}
SYN_SEED = 2


def fit(root, out, seed):
    d = os.path.join(out, "lobe_L", f"seed_{seed}")
    os.makedirs(d, exist_ok=True)
    o = lambda n: os.path.join(d, n)  # noqa: E731
    fix = ants.image_read(os.path.join(root, "s03", "fixed_prepared.nii.gz"))
    mov = ants.image_read(os.path.join(root, "s03", "moving_prepared.nii.gz"))
    H0 = C.read_h(os.path.join(root, "s03", "affine_stage.mat"))
    C.write_h(H0, o("init.mat"))
    m = ants.image_read(os.path.join(root, "p01", "lobe_mask_L.nii.gz")).numpy() > 0
    m = ndi.binary_dilation(m, C._ellipsoid((5, 5, 5)))
    reg = C.register(fix, mov, random_seed=seed, type_of_transform="Affine", initial_transform=[o("init.mat")],
                     mask=fix.new_image_like(m.astype(np.float32)), outprefix=o("_tmp_"), **AFF)
    H = C.registration_h(reg, mov, fix, H0)
    C.write_h(H, o("affine_stage.mat"))
    for f in os.listdir(d):
        if f.startswith("_tmp_"):
            os.remove(o(f))


def run_syn(root, out, side):
    d = os.path.join(out, f"lobe_{side}")
    o = lambda n: os.path.join(d, n)  # noqa: E731
    p01_info = json.load(open(os.path.join(root, "p01", f"lobe_{side}", "run_info.json")))
    lo, hi = np.array(p01_info["crop_vox_lo"]), np.array(p01_info["crop_vox_hi"])
    sel = tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi))
    fix_all = ants.image_read(os.path.join(root, "s01", "fixed_prepared.nii.gz"))
    mov = ants.image_read(os.path.join(root, "s01", "moving_prepared.nii.gz"))
    fix = ants.from_numpy(fix_all.numpy()[sel].astype(np.float32), origin=tuple((lo * GRID_UM).tolist()), spacing=(GRID_UM,) * 3,
                          direction=np.eye(3))
    C.write(fix, o("fixed_crop.nii.gz"))
    C.write_h(C.read_h(o("affine_stage.mat")), o("init.mat"))
    reg = C.register(fix, mov, random_seed=SYN_SEED, type_of_transform="SyNOnly", initial_transform=[o("init.mat")],
                     outprefix=o("syn_"), verbose=True, printArgs=True, **SYN)
    C.write(reg["warpedmovout"], o("syn_warped.nii.gz"))
    print("FWD", reg["fwdtransforms"], "INV", reg["invtransforms"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fit", type=int, default=None, help="internal: left-lobe affine seed")
    ap.add_argument("--syn", default=None, help="internal: L or R")
    a = ap.parse_args()
    _, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "p02")
    if a.fit:
        return fit(root, out, a.fit)
    if a.syn:
        return run_syn(root, out, a.syn)
    for s in "LR":
        os.makedirs(os.path.join(out, f"lobe_{s}"), exist_ok=True)
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    me = [sys.executable, os.path.abspath(__file__), "--config", a.config]
    procs = [subprocess.Popen(me + ["--fit", str(k)], env=env) for k in SEEDS]
    if any(p.wait() != 0 for p in procs):
        sys.exit("a left-lobe affine failed")

    # ---- left-lobe seed choice and spread
    pts = np.argwhere(ants.image_read(os.path.join(root, "p01", "lobe_mask_L.nii.gz")).numpy() > 0)[::4] * GRID_UM
    Hs = {k: C.read_h(os.path.join(out, "lobe_L", f"seed_{k}", "affine_stage.mat")) for k in SEEDS}
    mapped = {k: pts @ H[:3, :3].T + H[:3, 3] for k, H in Hs.items()}
    med = np.median(np.stack([mapped[k] for k in SEEDS]), axis=0)
    to_med = {k: np.linalg.norm(mapped[k] - med, axis=1) for k in SEEDS}
    pair = {}
    for k in SEEDS:
        for j in SEEDS:
            if j > k:
                dd = np.linalg.norm(mapped[k] - mapped[j], axis=1)
                pair[f"{k}-{j}"] = {"mean_um": round(float(dd.mean()), 2), "median_um": round(float(np.median(dd)), 2),
                                    "max_um": round(float(dd.max()), 2)}
    pick = min(SEEDS, key=lambda k: to_med[k].mean())
    p01_score = {k: sum(v["mean_um"] for p, v in pair.items() if str(k) in p.split("-")) for k in SEEDS}
    pick_p01 = min(p01_score, key=p01_score.get)
    from synthmorph_affine_report import decompose  # noqa: E402
    rows = []
    for k in SEEDS:
        dec = decompose(Hs[k])
        same = None
        pp = os.path.join(root, "p01", "lobe_L", f"seed_{k}", "affine_stage.mat")
        if os.path.exists(pp):
            same = bool(np.allclose(C.read_h(pp), Hs[k], atol=1e-9))
        rows.append({"seed": k, "picked": k == pick, "mean_um_to_median": round(float(to_med[k].mean()), 2),
                     "max_um_to_median": round(float(to_med[k].max()), 2), "p01_rule_summed_mean_um": round(p01_score[k], 2),
                     "det": round(dec["det"], 4), **{f"scale_{ax}": round(float(dec["scale"][i]), 3) for i, ax in enumerate("xyz")},
                     **{f"rot_{ax}_deg": round(float(dec["rotation_deg_xyz"][i]), 2) for i, ax in enumerate("xyz")},
                     "same_as_p01_seed": same})
    with open(os.path.join(out, "left_lobe_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"picked_seed_median_rule": pick, "picked_seed_p01_rule": pick_p01, "pairwise": pair,
            "pairwise_mean_um_range": [min(v["mean_um"] for v in pair.values()), max(v["mean_um"] for v in pair.values())],
            "pairwise_max_um": max(v["max_um"] for v in pair.values())}
    with open(os.path.join(out, "left_lobe_seed_spread.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=1), flush=True)
    for r in rows:
        print(r, flush=True)
    C.write_h(Hs[pick], os.path.join(out, "lobe_L", "affine_stage.mat"))
    shutil.copy(os.path.join(root, "p01", "lobe_R", "affine_stage.mat"), os.path.join(out, "lobe_R", "affine_stage.mat"))
    for s, seed in (("L", pick), ("R", 3)):
        p01_info = json.load(open(os.path.join(root, "p01", f"lobe_{s}", "run_info.json")))
        with open(os.path.join(out, f"lobe_{s}", "run_info.json"), "w") as f:
            json.dump({"lobe": s, "seed": seed, "affine_source": "seeds 1-5, this run" if s == "L" else "p01 lobe_R (seed 3), copied",
                       "crop_vox_lo": p01_info["crop_vox_lo"], "crop_vox_hi": p01_info["crop_vox_hi"], "crop_um_lo": p01_info["crop_um_lo"],
                       "crop_um_hi": p01_info["crop_um_hi"], "syn": {k: list(v) if isinstance(v, tuple) else v for k, v in SYN.items()},
                       "syn_seed": SYN_SEED, "itk_threads": 1, "images": "s01 moving_prepared / fixed_prepared (no CLAHE), no metric mask"},
                      f, indent=2)
    # ---- lobe SyN, parallel, one thread each
    logs = {s: open(os.path.join(out, f"lobe_{s}", "syn_ants.log"), "w") for s in "LR"}
    syn = {s: subprocess.Popen(me + ["--syn", s], env=env, stdout=logs[s], stderr=subprocess.STDOUT) for s in "LR"}
    for s, p in syn.items():
        rc = p.wait()
        logs[s].close()
        print("SyN", s, "exit", rc, flush=True)
        if rc:
            sys.exit(f"SyN {s} failed")


if __name__ == "__main__":
    main()
