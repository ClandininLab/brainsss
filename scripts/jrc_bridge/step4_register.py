"""Step 4: masked Affine then masked SyN (meanbrain -> cropped JRC2018F), one run per (mask, init).

    python step4_register.py --config config_local.json --init B_fx0 --mask withOL

Affine: fixed = jrc_crop_<mask>_<fx>, mask on all stages, initial = step-2 init, Mattes, sampling 32,
grad step 0.05, aff_iterations 250/100/50 (shrink 4/2/1, smoothing 2/1/0).
NOTE Minseung's reg_mean2jrc.py passes (250,100,50) as reg_iterations, which ANTs ignores for 'Affine',
so his affine actually ran with the default aff_iterations; here they are applied as affine iterations.
SyN: as Minseung's call — type 'SyN' (re-optimises an affine stage, default aff params, then SyN),
mask_all_stages, initial = affine stage, CC, sampling 4, flow sigma 6, total sigma 2, iterations
60/30/5, composite transform written.
Outputs are suffixed _<mask>_<fx>.
"""
import argparse
import json
import os
import shutil
import sys
import time

import ants
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DEFAULTS = {
    "aff_metric": "mattes",
    "aff_sampling": 32,
    "aff_grad_step": 0.05,
    "aff_iterations": [250, 100, 50],
    "aff_shrink": [4, 2, 1],
    "aff_smooth": [2, 1, 0],
    "syn_type": "SyN",
    "syn_metric": "CC",
    "syn_sampling": 4,
    "flow_sigma": 6,
    "total_sigma": 2,
    "syn_iterations": [60, 30, 5],
    "random_seed": 42,
    "moving": "meanbrain_2um_clahe.nii.gz",
    "init_files": {"B_fx0": "init_affine_B_via_luke_fx0.txt", "B_fx1": "init_affine_B_via_luke_fx1.txt",
                   "A_fx0": "init_affine_A_similarity_mi_fx0.txt", "A_fx1": "init_affine_A_similarity_mi_fx1.txt"},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--mask", required=True, choices=["withOL", "noOL"])
    ap.add_argument("--variant", default="", help="use the step-2/3 variant files suffixed _<variant>; run name "
                                                  "<mask>_<fx>_<variant>")
    ap.add_argument("--seed", type=int, default=None, help="override random_seed (affine uses seed+1, SyN seed+2; "
                    "bit-reproducible only with ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1)")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    P = dict(DEFAULTS, **cfg.get("step4", {}))
    if a.seed is not None:
        P["random_seed"] = a.seed
    P["itk_threads"] = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default")
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    v = f"_{a.variant}" if a.variant else ""
    fx = a.init.split("_", 1)[1] + v
    run = f"{a.mask}_{fx}"
    tmp = o(f"_tmp_step4_{run}")
    os.makedirs(tmp, exist_ok=True)
    t_all = time.time()

    fix_full = ants.image_read(o("jrc2018f_2um_stripped.nii.gz"))
    fix = ants.image_read(o(f"jrc_crop_{a.mask}_{fx}.nii.gz"))
    mask = ants.image_read(o(f"jrc_mask_crop_{a.mask}_{fx}.nii.gz"))
    mov = ants.image_read(o(P["moving"]))
    init = o(P["init_files"][a.init].replace(".txt", f"{v}.txt"))
    H0 = C.read_h(init)

    # ---------------------------------------------------------------- affine
    t0 = time.time()
    ra = C.register(fix, mov, type_of_transform="Affine", initial_transform=[init], mask=mask,
                           mask_all_stages=True, aff_metric=P["aff_metric"], aff_sampling=P["aff_sampling"],
                           grad_step=P["aff_grad_step"], aff_iterations=tuple(P["aff_iterations"]),
                           aff_shrink_factors=tuple(P["aff_shrink"]), aff_smoothing_sigmas=tuple(P["aff_smooth"]),
                           random_seed=P["random_seed"] + 1, outprefix=os.path.join(tmp, "aff_"))
    Ha = C.registration_h(ra, mov, fix, H0)
    aff_name = f"affine_stage_{run}.txt"
    C.write_h(Ha, o(aff_name))
    t_aff = time.time() - t0
    print(f"[{run}] affine done in {t_aff:.0f}s; det {np.linalg.det(Ha[:3, :3]):.3f}", flush=True)

    # ---------------------------------------------------------------- SyN
    t0 = time.time()
    prefix = os.path.join(tmp, "syn_")
    rs = C.register(fix, mov, type_of_transform=P["syn_type"], initial_transform=[o(aff_name)], mask=mask,
                           mask_all_stages=True, syn_metric=P["syn_metric"], syn_sampling=P["syn_sampling"],
                           flow_sigma=P["flow_sigma"], total_sigma=P["total_sigma"],
                           reg_iterations=tuple(P["syn_iterations"]), write_composite_transform=True,
                           random_seed=P["random_seed"] + 2, outprefix=prefix)
    t_syn = time.time() - t0
    comp, icomp = o(f"Composite_{run}.h5"), o(f"InverseComposite_{run}.h5")
    shutil.move(prefix + "Composite.h5", comp)
    shutil.move(prefix + "InverseComposite.h5", icomp)
    print(f"[{run}] SyN done in {t_syn:.0f}s", flush=True)

    # composite alone must reproduce the registration output (i.e. it includes the initial transforms)
    chk = ants.apply_transforms(fix, mov, [comp]).numpy()
    ref = rs["warpedmovout"].numpy()
    comp_err = float(np.abs(chk - ref).mean() / (np.abs(ref).max() + 1e-9))
    if comp_err > 1e-3:
        raise RuntimeError(f"Composite_{run}.h5 does not reproduce the SyN output (rel err {comp_err:.2e})")

    # ---------------------------------------------------------------- outputs on the full JRC grid
    C.write(C.warp_h(H0, mov, fix_full), o(f"meanbrain_in_jrc_init_{fx}.nii.gz"))
    C.write(C.warp_h(Ha, mov, fix_full), o(f"meanbrain_in_jrc_affine_{run}.nii.gz"))
    C.write(ants.apply_transforms(fix_full, mov, [comp]), o(f"meanbrain_in_jrc_syn_{run}.nii.gz"))
    shutil.rmtree(tmp, ignore_errors=True)

    info = dict(P, init=a.init + v, mask=a.mask, variant=a.variant, affine_seconds=round(t_aff), syn_seconds=round(t_syn),
                composite_check_rel_err=comp_err, affine_det=float(np.linalg.det(Ha[:3, :3])),
                fixed_crop_shape=list(fix.shape), total_seconds=round(time.time() - t_all))
    with open(o(f"params_step4_{run}.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    man = C.load_manifest(out)["steps"].get("step4_register", {})
    files = dict(man.get("files", {}))
    files.update({
        aff_name: f"Run {run}: affine stage (JRC->meanbrain, ITK, stripped coords; includes the {a.init} init).",
        f"Composite_{run}.h5": f"Run {run}: full forward transform JRC->meanbrain (init + affine + SyN affine + warp); "
                               "use alone with ants.apply_transforms to bring meanbrain-space images into JRC.",
        f"InverseComposite_{run}.h5": f"Run {run}: inverse (meanbrain->JRC point map); use alone to pull JRC images "
                                      "(e.g. labels, genericLabel) into meanbrain space.",
        f"meanbrain_in_jrc_init_{fx}.nii.gz": f"CLAHE meanbrain in full JRC with the {a.init} init only.",
        f"meanbrain_in_jrc_affine_{run}.nii.gz": f"Run {run}: meanbrain in full JRC after the affine stage.",
        f"meanbrain_in_jrc_syn_{run}.nii.gz": f"Run {run}: meanbrain in full JRC after SyN (Composite_{run}.h5).",
        f"params_step4_{run}.json": f"Run {run}: parameters, timings, composite self-check.",
    })
    notes = [n for n in man.get("notes", []) if not n.startswith("Affine iterations")] + [
        "Affine iterations 250/100/50 are applied as aff_iterations here; Minseung's code passes them as "
        "reg_iterations (ignored for 'Affine'), so his affine stage ran with ANTs' default aff_iterations."]
    C.update_manifest(out, "step4_register", params={k: v for k, v in P.items() if k != "init_files"},
                      files=files, notes=notes)
    print(f"[{run}] done: composite check {comp_err:.1e}, total {info['total_seconds']}s")


if __name__ == "__main__":
    main()
