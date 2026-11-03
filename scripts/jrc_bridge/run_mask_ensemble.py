"""Seed ensemble of the withOL_fx1 chain (step 2 route-B B1 -> step 3 -> step 4) for two meanbrain brain masks.

    python run_mask_ensemble.py --config config_local.json [--seeds 1 2 3] [--jobs 5] [--skip-done]

Why: ANTsPy 0.6.x ignored the random_seed= passed so far, so every registration ran unseeded and B1 lands in
different local optima from run to run. A mask effect is only meaningful against seed-to-seed variation, so each
mask is run with several seeds. Every run is seeded (C.register) and single-threaded
(ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1), hence bit-reproducible.
Variants: Otsu_s<k> (step-1 mask meanbrain_brainmask_2um) and Limask_s<k> (meanbrain_brainmask_2um_withOL);
step 2 uses seed k, step 4 seed 41 + k (k = 1 -> 42, the config value). Run names withOL_fx1_<variant>.
Steps 2 and 3 run one after another (fast); the step-4 runs (~10 min each) in parallel.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MASKS = {"Otsu": "meanbrain_brainmask_2um.nii.gz", "Limask": "meanbrain_brainmask_2um_withOL.nii.gz"}


def run(args):
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1")
    p = subprocess.run([sys.executable] + args, env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--skip-done", action="store_true", help="skip variants whose Composite already exists")
    a = ap.parse_args()
    out = C.load_config(a.config)["outdir"]
    cfg = os.path.abspath(a.config)
    s2, s3, s4 = (os.path.join(HERE, f) for f in ("step2_init_affine.py", "step3_metric_mask.py", "step4_register.py"))
    todo = []
    for m, mfile in MASKS.items():
        for k in a.seeds:
            v = f"{m}_s{k}"
            if a.skip_done and os.path.exists(os.path.join(out, f"Composite_withOL_fx1_{v}.h5")):
                print("skip", v, flush=True)
                continue
            print(run([s2, "--config", cfg, "--variant", v, "--variant-mask", mfile, "--seed", str(k)]), flush=True)
            print(run([s3, "--config", cfg, "--init", "B_fx1", "--variant", v]), flush=True)
            todo.append((v, k))
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {v: ex.submit(run, [s4, "--config", cfg, "--init", "B_fx1", "--mask", "withOL", "--variant", v,
                                   "--seed", str(41 + k)]) for v, k in todo}
        for v, f in futs.items():
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
