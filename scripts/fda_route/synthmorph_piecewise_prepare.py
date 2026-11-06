"""Piecewise route p01, part 1: FDA lobe masks, per-lobe affines (seeds 1-3), seed choice, SynthMorph crops.

    python synthmorph_piecewise_prepare.py --config config_synthmorph.json

Lobe masks: published FDA lobe mask (/synthmorph_mask of the FDA -> JRC2018F h5), overlap-weighted block average to the FDA
2 um grid, > 0.5, two largest components; L = the component at high x (FDA axis0 -> fly's left).
Lobe affine: Affine from affine B (s03), on B's CLAHE images (s03 moving_prepared / fixed_prepared), settings of
synthmorph_prepare.AFF, one ITK thread; fixed-space metric mask = the lobe mask dilated 10 um.
Seed choice: per lobe, each H is applied to the lobe-mask points; the seed with the smallest summed mean point distance to
the other two seeds is taken as the median result.
SynthMorph input: no CLAHE (s07's input: s01 moving_prepared / fixed_prepared), moving resampled with the chosen H; crop =
lobe mask box + 30 um, clipped to the FDA grid. Outputs in <synthmorph_outdir>/p01/.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import ants
import h5py
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from synthmorph_prepare import AFF, config  # noqa: E402

GRID_UM = 2.0
SEEDS = (1, 2, 3)
MARGIN_VOX = 15


def lobe_masks(cfg, absp, fda, out):
    paths = {s: os.path.join(out, f"lobe_mask_{s}.nii.gz") for s in "LR"}
    if all(os.path.exists(p) for p in paths.values()):
        return {s: ants.image_read(p).numpy() > 0 for s, p in paths.items()}
    with h5py.File(absp("bifrost_h5"), "r") as f:
        ds = f["synthmorph_mask"]
        src = ds.shape
        Wx, Wy, Wz = (F.overlap_matrix(n, cfg["fda_spacing_um"], m, GRID_UM) for n, m in zip(src, fda.shape))
        xy = np.zeros((fda.shape[0], fda.shape[1], src[2]), np.float32)
        for k in range(src[2]):
            xy[:, :, k] = Wx @ (ds[:, :, k] > 0).astype(np.float32) @ Wy.T
    lobe = np.tensordot(xy, Wz, axes=([2], [1])) > 0.5
    lab, n = ndi.label(lobe)
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(sizes)[::-1][:2] + 1
    cx = [np.argwhere(lab == i)[:, 0].mean() for i in order]
    res = {"L": lab == order[int(np.argmax(cx))], "R": lab == order[int(np.argmin(cx))]}
    for s, m in res.items():
        C.write(fda.new_image_like(m.astype(np.float32)), paths[s])
    print("lobe mask components", n, "sizes", np.sort(sizes)[::-1][:4].tolist(), flush=True)
    return res


def fit_one(absp, out, side, seed):
    root = absp("synthmorph_outdir")
    d = os.path.join(out, f"lobe_{side}", f"seed_{seed}")
    os.makedirs(d, exist_ok=True)
    o = lambda n: os.path.join(d, n)  # noqa: E731
    fix = ants.image_read(os.path.join(root, "s03", "fixed_prepared.nii.gz"))
    mov = ants.image_read(os.path.join(root, "s03", "moving_prepared.nii.gz"))
    H0 = C.read_h(os.path.join(root, "s03", "affine_stage.mat"))
    C.write_h(H0, o("init.mat"))
    m = ants.image_read(os.path.join(out, f"lobe_mask_{side}.nii.gz")).numpy() > 0
    m = ndi.binary_dilation(m, C._ellipsoid((5, 5, 5)))
    mask = fix.new_image_like(m.astype(np.float32))
    reg = C.register(fix, mov, random_seed=seed, type_of_transform="Affine", initial_transform=[o("init.mat")],
                     mask=mask, outprefix=o("_tmp_"), **AFF)
    H = C.registration_h(reg, mov, fix, H0)
    C.write_h(H, o("affine_stage.mat"))
    for f in os.listdir(d):
        if f.startswith("_tmp_"):
            os.remove(o(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fit", default=None, help="internal: side,seed")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(root, "p01")
    os.makedirs(out, exist_ok=True)
    if a.fit:
        side, seed = a.fit.split(",")
        return fit_one(absp, out, side, int(seed))
    fda = F.fda_2um(cfg)
    masks = lobe_masks(cfg, absp, fda, out)
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1", OMP_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--config", a.config, "--fit", f"{s},{k}"], env=env)
             for s in "LR" for k in SEEDS]
    if any(p.wait() != 0 for p in procs):
        sys.exit("a lobe affine failed")
    from synthmorph_affine_report import decompose  # noqa: E402
    HB = C.read_h(os.path.join(root, "s03", "affine_stage.mat"))
    rows = []
    fix = ants.image_read(os.path.join(root, "s01", "fixed_prepared.nii.gz"))
    mov = ants.image_read(os.path.join(root, "s01", "moving_prepared.nii.gz"))
    for side in "LR":
        pts = np.argwhere(masks[side])[::4] * GRID_UM
        Hs = {k: C.read_h(os.path.join(out, f"lobe_{side}", f"seed_{k}", "affine_stage.mat")) for k in SEEDS}
        mapped = {k: pts @ H[:3, :3].T + H[:3, 3] for k, H in Hs.items()}
        mapped_b = pts @ HB[:3, :3].T + HB[:3, 3]
        pair = {}
        for k in SEEDS:
            for j in SEEDS:
                if j > k:
                    d = np.linalg.norm(mapped[k] - mapped[j], axis=1)
                    pair[(k, j)] = (float(d.mean()), float(np.median(d)), float(d.max()))
        score = {k: sum(v[0] for p, v in pair.items() if k in p) for k in SEEDS}
        chosen = min(score, key=score.get)
        for k in SEEDS:
            dec = decompose(Hs[k])
            db = np.linalg.norm(mapped[k] - mapped_b, axis=1)
            rows.append({"lobe": side, "seed": k, "chosen": k == chosen, "det": round(dec["det"], 4),
                         **{f"scale_{ax}": round(float(dec["scale"][i]), 3) for i, ax in enumerate("xyz")},
                         **{f"rot_{ax}_deg": round(float(dec["rotation_deg_xyz"][i]), 2) for i, ax in enumerate("xyz")},
                         **{f"shear_{n}": round(float(dec["shear_xy_xz_yz"][i]), 3) for i, n in enumerate(("xy", "xz", "yz"))},
                         "mean_um_to_other_seeds": round(score[k] / 2, 2), "median_um_vs_B": round(float(np.median(db)), 2),
                         "max_um_vs_B": round(float(db.max()), 2)})
        print(side, "pairwise (mean, median, max um)", {f"{p[0]}-{p[1]}": np.round(v, 2).tolist() for p, v in pair.items()},
              "chosen seed", chosen, flush=True)
        # ---- SynthMorph input for the chosen seed: crop of the no-CLAHE images
        H = Hs[chosen]
        d = os.path.join(out, f"lobe_{side}")
        C.write_h(H, os.path.join(d, "affine_stage.mat"))
        idx = np.argwhere(masks[side])
        lo = np.maximum(idx.min(0) - MARGIN_VOX, 0)
        hi = np.minimum(idx.max(0) + MARGIN_VOX, np.array(fda.shape) - 1)
        sel = tuple(slice(int(a0), int(b0) + 1) for a0, b0 in zip(lo, hi))
        for nm, arr in (("moving_affine_in_fda", C.warp_h(H, mov, fix).numpy()), ("fixed_prepared", fix.numpy())):
            im = ants.from_numpy(arr[sel].astype(np.float32), origin=(0.0,) * 3, spacing=(GRID_UM,) * 3, direction=np.eye(3))
            C.write(im, os.path.join(d, f"{nm}.nii.gz"))
        with open(os.path.join(d, "run_info.json"), "w") as f:
            json.dump({"lobe": side, "seed": chosen, "seeds_tested": list(SEEDS), "crop_vox_lo": lo.tolist(),
                       "crop_vox_hi": hi.tolist(), "crop_um_lo": (lo * GRID_UM).tolist(), "crop_um_hi": (hi * GRID_UM).tolist(),
                       "affine": {"start": "s03 affine_stage.mat", "images": "s03 moving_prepared / fixed_prepared (CLAHE)",
                                  "metric_mask": "lobe mask dilated 10 um", "itk_threads": 1,
                                  **{k: list(v) if isinstance(v, tuple) else v for k, v in AFF.items()}},
                       "synthmorph_input": "s01 moving_prepared / fixed_prepared (no CLAHE), moving resampled with the affine"},
                      f, indent=2)
        print(side, "crop um", (lo * GRID_UM).tolist(), (hi * GRID_UM).tolist(), "shape", [s.stop - s.start for s in sel], flush=True)
    with open(os.path.join(out, "lobe_affine_seeds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
