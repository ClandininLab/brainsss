"""SynthMorph route, part 1 (no weights needed): CLAHE variants and seeded ANTs affine, meanbrain -> FDA at 2 um.

    python synthmorph_prepare.py --config config_synthmorph.json --all     # every run, one process each
    python synthmorph_prepare.py --config config_synthmorph.json --run s01

Order per run, as in bifrost register.py but with a seeded affine that starts from the sweep's init_luke (the
meanbrain needs an x-flip and a z-flip to reach the FDA, which bifrost's own affine has no way to start from):
  Li brain mask (same moving image as r18) -> min-max rescale -> CLAHE (skimage, as register.py:243-258) ->
  affine (settings of sweep_runs.AFF, seed 1, one ITK thread) -> moving image resampled onto the FDA 2 um grid.
Kernels are in voxels on the 2 um grid, array axes (L/R, D/V, A/P) in both images:
  (21, 21, 32) = 42 x 42 x 64 um = 64 voxels on the native meanbrain grid (0.6528, 0.6528, 1 um); 32 = 64 um.
Outputs in <synthmorph_outdir>/<run>/ (run_info.json has every parameter and path).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import ants
import numpy as np
import skimage
from skimage.exposure import equalize_adapthist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402

AFF = {"aff_metric": "mattes", "aff_sampling": 32, "aff_random_sampling_rate": 0.25,
       "aff_iterations": (1000, 500, 250, 100), "aff_shrink_factors": (6, 4, 2, 1),
       "aff_smoothing_sigmas": (3, 2, 1, 0)}
CLIP = 0.03
PHYS = (21, 21, 32)
RUNS = {
    "s01": {"moving_kernel": None, "fixed_kernel": None, "mirror_warp": False},
    "s02": {"moving_kernel": PHYS, "fixed_kernel": None, "mirror_warp": False},
    "s03": {"moving_kernel": PHYS, "fixed_kernel": PHYS, "mirror_warp": False},
    "s04": {"moving_kernel": (32, 32, 32), "fixed_kernel": (32, 32, 32), "mirror_warp": False},
    "s05": {"moving_kernel": None, "fixed_kernel": None, "mirror_warp": True},
    # affine taken from another run, not re-registered; preparation of the SynthMorph input as named
    "s06": {"moving_kernel": PHYS, "fixed_kernel": PHYS, "mirror_warp": False, "affine_from": "s01"},
    "s07": {"moving_kernel": None, "fixed_kernel": None, "mirror_warp": False, "affine_from": "s03"},
}


def config(path):
    cfg = F.load_config(path)
    base = os.path.dirname(os.path.abspath(path))
    absp = lambda k: os.path.normpath(os.path.join(base, cfg[k]))  # noqa: E731
    return cfg, absp


def prep(img, kernel):
    """Min-max rescale (register.py:229-234), then CLAHE if a kernel is given (register.py:243-258)."""
    a = img.numpy().astype(np.float64)
    a = (a - a.min()) / (a.max() - a.min())
    if kernel is not None:
        a = equalize_adapthist(a, kernel_size=list(kernel), clip_limit=CLIP)
    return img.new_image_like(a.astype(np.float32))


def run_one(cfg, absp, name):
    spec = RUNS[name]
    out = os.path.join(absp("synthmorph_outdir"), name)
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    t0 = time.time()
    fda = F.fda_2um(cfg)
    li_masked, desc = F.prepare_moving(cfg, {"mask": "li"})
    mov = prep(li_masked, spec["moving_kernel"])
    fix = prep(fda, spec["fixed_kernel"])
    C.write(mov, o("moving_prepared.nii.gz"))
    C.write(fix, o("fixed_prepared.nii.gz"))
    if spec.get("affine_from"):
        H = C.read_h(os.path.join(absp("synthmorph_outdir"), spec["affine_from"], "affine_stage.mat"))
    else:
        H0 = C.read_h(os.path.join(cfg["outdir"], "init_luke.txt"))
        C.write_h(H0, o("init.mat"))
        reg = C.register(fix, mov, random_seed=1, type_of_transform="Affine", initial_transform=[o("init.mat")],
                         outprefix=o("_tmp_aff_"), **AFF)
        H = C.registration_h(reg, mov, fix, H0)
    C.write_h(H, o("affine_stage.mat"))
    for f in os.listdir(out):
        if f.startswith("_tmp_"):
            os.remove(o(f))
    C.write(C.warp_h(H, mov, fix), o("moving_affine_in_fda.nii.gz"))
    info = {"run": name, "spec": spec, "prep": desc, "clip_limit": CLIP, "min_max_rescale": True,
            "kernel_units": "voxels at 2 um, array axes (L/R, D/V, A/P)",
            "affine": {"seed": 1, "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default"),
                       "init": "init_luke.txt", **{k: list(v) if isinstance(v, tuple) else v for k, v in AFF.items()}},
            "affine_det": round(float(np.linalg.det(H[:3, :3])), 4),
            "affine_singular_values": np.round(np.linalg.svd(H[:3, :3], compute_uv=False), 3).tolist(),
            "versions": {"antspyx": ants.__version__, "skimage": skimage.__version__, "numpy": np.__version__},
            "command_prepare": " ".join([sys.executable] + sys.argv)}
    # same FDA point through this affine vs r18's: distance on the meanbrain, inside the FDA mask (um)
    pts = np.argwhere(F.fda_mask(cfg).numpy() > 0) * 2.0
    Hr = C.read_h(os.path.join(cfg["outdir"], cfg["fda_route_run"], "affine_stage.mat"))
    d = np.linalg.norm((pts @ (H - Hr)[:3, :3].T) + (H - Hr)[:3, 3], axis=1)
    info["affine_vs_r18_um_in_fda_mask"] = {"median": round(float(np.median(d)), 2), "max": round(float(d.max()), 2)}
    info["seconds_prepare"] = round(time.time() - t0)
    with open(o("run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(name, json.dumps({k: info[k] for k in ("affine_det", "affine_singular_values",
                                                  "affine_vs_r18_um_in_fda_mask", "seconds_prepare")}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    if a.run:
        return run_one(cfg, absp, a.run)
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1", OMP_NUM_THREADS="1")
    for derived in (False, True):                # runs that reuse an affine start after the runs that compute it
        procs = {r: subprocess.Popen([sys.executable, os.path.abspath(__file__), "--config", a.config, "--run", r], env=env)
                 for r, s in RUNS.items() if bool(s.get("affine_from")) == derived}
        bad = [r for r, p in procs.items() if p.wait() != 0]
        if bad:
            sys.exit(f"failed: {bad}")


if __name__ == "__main__":
    main()
