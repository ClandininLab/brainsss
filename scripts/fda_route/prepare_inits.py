"""Phase 1, step 1: FDA 2 um target + mask, and the two initial affines meanbrain -> FDA.

    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 python prepare_inits.py --config config_local.json

Target: published thresholded_FDA block-averaged to 2 um (fda_common.fda_2um), header-stripped.
Orientation: meanbrain x-flip + z-flip (fx1) folded into both inits.
Init (i)  'luke': B1 (meanbrain -> luke affine of the chosen JRC bridge, cfg b1_file) composed with a luke -> FDA
          affine (luke 2 um stripped, z-flipped, centroid start, Mattes affine 500/250/100 at shrink 4/2/1, seed 1;
          as in the C1 inspection, r 0.91 over the FDA support).
Init (ii) 'direct': grid search on 4 um images (pitch/yaw/roll/scale around the centroid alignment, NMI over the
          dilated FDA support), the 3 best distinct starts refined by a Mattes Similarity registration (seed 1);
          best by NMI at 2 um.
Writes init_luke.txt, init_direct.txt (H: FDA point -> meanbrain point, flips folded in), init_scores.csv and
qc_inits.png into outdir.
"""
import argparse
import csv
import itertools
import os
import sys
import time

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import step2_init_affine as S2  # noqa: E402  (scripts/jrc_bridge, on sys.path via fda_common)
import matplotlib.pyplot as plt  # noqa: E402

FLIPS = (1, 0, 1)
GRID = {"pitch": np.arange(-45, 46, 15), "yaw": np.arange(-20, 21, 10), "roll": np.arange(-20, 21, 10),
        "scale": [1.0, 1.15, 1.3]}


def nmi_score(fix_arr, region, warped):
    return C.mutual_information(fix_arr[region], warped[region], 32)[1]


def init_luke(cfg, fda, fmask, out, log):
    luke = ants.image_read(F.bridge(cfg, "luke_2um_stripped.nii.gz"))
    lk = C.flip_image(luke, (0, 0, 1))
    lm = lk.new_image_like((lk.numpy() > 0.05 * lk.numpy().max()).astype(np.float32))
    H0 = np.eye(4)
    H0[:3, 3] = C.mask_centroid_um(lm) - C.mask_centroid_um(fmask)
    tmp = os.path.join(out, "_tmp_lf_")
    reg = C.register(fda, lk, random_seed=1, type_of_transform="Affine",
                     initial_transform=[C.write_h(H0, tmp + "init.mat")], aff_metric="mattes",
                     aff_iterations=(500, 250, 100), aff_shrink_factors=(4, 2, 1), aff_smoothing_sigmas=(2, 1, 0),
                     outprefix=tmp)
    Hr = C.registration_h(reg, lk, fda, H0)
    for f in os.listdir(out):
        if f.startswith("_tmp_lf_"):
            os.remove(os.path.join(out, f))
    H_fl = C.flip_matrix(luke, (0, 0, 1)) @ Hr                      # FDA -> luke
    m = fmask.numpy() > 0
    r_l = float(np.corrcoef(fda.numpy()[m], reg["warpedmovout"].numpy()[m])[0, 1])
    C.write_h(H_fl, os.path.join(out, "luke_to_fda_affine.txt"))
    H1 = C.read_h(F.bridge(cfg, cfg["b1_file"]))                   # luke -> meanbrain (fx1 folded in)
    H = H1 @ H_fl
    # B1 folds in the x-flip only; the z-flip comes from luke's z-flip. Check the composed det sign = flips.
    log(f"luke -> FDA affine r(FDA support) {r_l:.3f}; composed init det {np.linalg.det(H[:3, :3]):.3f}")
    return H, {"luke_to_fda_r": round(r_l, 4)}


def init_direct(fda, fmask, mov, mmask, out, log):
    sp = (4.0,) * 3
    region = ndi.binary_dilation(fmask.numpy() > 0, iterations=2)
    fix_s = C.antialias_resample(fda, sp)
    reg_s = ants.resample_image_to_target(fda.new_image_like(region.astype(np.float32)), fix_s,
                                          interp_type="nearestNeighbor").numpy() > 0.5
    Hf = C.flip_matrix(mov, FLIPS)
    mf = C.flip_image(mov, FLIPS)
    mmf = C.flip_image(mmask, FLIPS)
    mf_s = C.antialias_resample(mf, sp)
    cf = np.argwhere(region).mean(0) * 2.0
    cm = C.mask_centroid_um(mmf)
    fa_s = fix_s.numpy()
    rows = []
    t0 = time.time()
    for p, y, r, s in itertools.product(GRID["pitch"], GRID["yaw"], GRID["roll"], GRID["scale"]):
        H = np.eye(4)
        H[:3, :3] = s * C.euler_h(p, y, r)
        H[:3, 3] = cm - H[:3, :3] @ cf
        w = C.warp_h(H, mf_s, fix_s).numpy()
        rows.append(dict(pitch=int(p), yaw=int(y), roll=int(r), scale=s, nmi=nmi_score(fa_s, reg_s, w), H=H))
    rows.sort(key=lambda d: -d["nmi"])
    log(f"direct search: {len(rows)} starts in {time.time() - t0:.0f}s; best {rows[0]['nmi']:.4f} "
        f"p{rows[0]['pitch']} y{rows[0]['yaw']} r{rows[0]['roll']} s{rows[0]['scale']}")
    picked = []
    for d in rows:
        if all(abs(d["pitch"] - q["pitch"]) > 15 or abs(d["yaw"] - q["yaw"]) > 10 or abs(d["roll"] - q["roll"]) > 10
               for q in picked):
            picked.append(d)
        if len(picked) >= 3:
            break
    fa = fda.numpy()
    best = None
    for i, d in enumerate(picked):
        tmp = os.path.join(out, f"_tmp_dir{i}_")
        reg = C.register(fda, mf, random_seed=1, type_of_transform="Similarity",
                         initial_transform=[C.write_h(d["H"], tmp + "init.mat")], aff_metric="mattes",
                         aff_iterations=(500, 250, 100), aff_shrink_factors=(4, 2, 1), aff_smoothing_sigmas=(2, 1, 0),
                         outprefix=tmp)
        Hr = C.registration_h(reg, mf, fda, d["H"])
        for f in os.listdir(out):
            if f.startswith(f"_tmp_dir{i}_"):
                os.remove(os.path.join(out, f))
        n = nmi_score(fa, region, reg["warpedmovout"].numpy())
        log(f"  start p{d['pitch']} y{d['yaw']} r{d['roll']} s{d['scale']} -> refined NMI {n:.4f}")
        if best is None or n > best[0]:
            best = (n, Hf @ Hr, d)
    with open(os.path.join(out, "init_direct_search.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pitch", "yaw", "roll", "scale", "nmi_4um"])
        for d in rows:
            w.writerow([d["pitch"], d["yaw"], d["roll"], d["scale"], round(d["nmi"], 5)])
    return best[1], {"direct_start": f"p{best[2]['pitch']} y{best[2]['yaw']} r{best[2]['roll']} s{best[2]['scale']}",
                     "direct_refined_nmi": round(best[0], 5)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    out = cfg["outdir"]
    fda = F.fda_2um(cfg)
    fmask = F.fda_mask(cfg)
    mov, _ = F.prepare_moving(cfg, {"mask": "li"})
    mmask = mov.new_image_like((mov.numpy() > 0).astype(np.float32))
    logs = []

    def log(s):
        print(s, flush=True)
        logs.append(s)

    H_l, info_l = init_luke(cfg, fda, fmask, out, log)
    H_d, info_d = init_direct(fda, fmask, mov, mmask, out, log)
    region = ndi.binary_dilation(fmask.numpy() > 0, iterations=2)
    rows = []
    warped = {}
    for name, H in (("luke", H_l), ("direct", H_d)):
        C.write_h(H, os.path.join(out, f"init_{name}.txt"))
        w = C.warp_h(H, mov, fda).numpy()
        warped[name] = w
        sv = np.linalg.svd(H[:3, :3], compute_uv=False)
        rows.append({"init": name, "nmi_2um": round(nmi_score(fda.numpy(), region, w), 5),
                     "det": round(float(np.linalg.det(H[:3, :3])), 4), "singular_values": np.round(sv, 3).tolist()})
        log(f"init {name}: {rows[-1]}")
    with open(os.path.join(out, "init_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fa = C._norm(fda.numpy())
    zs = [21, 30, 42, 55, 70]
    fig, axs = plt.subplots(2, len(zs), figsize=(4 * len(zs), 5.4), facecolor="black")
    for r, name in enumerate(("luke", "direct")):
        wn = C._norm(warped[name])
        for c, z in enumerate(zs):
            ax = axs[r, c]
            ax.imshow(np.stack([wn[::-1, :, z].T, fa[::-1, :, z].T, wn[::-1, :, z].T], -1))
            ax.set_title(f"init {name}, FDA axis2={z}", color="white", fontsize=9)
            ax.text(0.01, 0.99, "L", transform=ax.transAxes, color="yellow", va="top")
            ax.text(0.99, 0.99, "R", transform=ax.transAxes, color="yellow", va="top", ha="right")
            ax.axis("off")
    fig.suptitle("Initial affines: FDA green, meanbrain (Li-masked) magenta", color="white")
    C.save_fig(fig, os.path.join(out, "qc_inits.png"))
    import json
    with open(os.path.join(out, "params_inits.json"), "w") as f:
        json.dump({"flips": FLIPS, "grid": {k: list(map(float, v)) for k, v in GRID.items()}, "scores": rows,
                   **info_l, **info_d, "b1_file": cfg["b1_file"], "log": logs,
                   "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default")}, f, indent=2)


if __name__ == "__main__":
    main()
