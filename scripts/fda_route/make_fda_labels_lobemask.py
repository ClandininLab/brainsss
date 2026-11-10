"""JRC2018F labels in FDA space through the published bridge with the lobe mask on; checks; old vs new outlines on the FDA.

    python make_fda_labels_lobemask.py --config config_synthmorph.json

FDA point x (same 1 um grid as jrc_labels_in_fda_space_1um) -> JRC point: affine inverses + /syn/inverse_warp; outside /synthmorph_mask also the
SynthMorph inverse (damped Newton), inside it SynthMorph is skipped. Mask test at x, on the full-resolution h5 mask (FDA space). Nearest neighbour
in jrc2018f_neuropil_labels_2um. Fields as in BifrostMap (2x subsampled, validated in bifrost_verify).
Writes <bifrost_fwd_check>/jrc_labels_in_fda_space_1um_lobemask.nii.gz, lobemask_label_changes.csv, lobemask_label_checks.json and
<synthmorph_outdir>/figures/panelC_FDA_labels_old_vs_new.png (FDA row of panel C: same plane and crop as the share figure). The old file is read only.
"""
import argparse
import csv
import json
import os
import sys
import time

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from bifrost_map import SP, BifrostMap  # noqa: E402
from synthmorph_prepare import config  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GRID_JRC = 2.0
CH = 4_000_000
OL = ("LO_L", "LO_R", "LP_L", "LP_R", "MED_L", "MED_R", "unnamed_2", "unnamed_52")


class FullMaskMap(BifrostMap):
    """BifrostMap with the lobe-mask test on the full-resolution mask (no subsampling at the border)."""

    def __init__(self, path):
        super().__init__(path)
        with h5py.File(path, "r") as f:
            ds = f["synthmorph_mask"]
            self.full = np.zeros(ds.shape, bool)
            for a in range(0, ds.shape[0], 104):
                self.full[a:a + 104] = ds[a:a + 104] > 0

    def in_lobe_mask(self, x):
        v = np.rint(x / SP).astype(int)
        ok = np.all((v >= 0) & (v < np.array(self.full.shape)), axis=1)
        out = np.zeros(len(x), bool)
        out[ok] = self.full[tuple(v[ok].T)]
        return out


def dice_by_label(a, b, ids_):
    out = {}
    for i in ids_:
        A, B = a == i, b == i
        out[int(i)] = float(2 * (A & B).sum() / max(A.sum() + B.sum(), 1))
    return out


def largest_share(m):
    lab, n = ndi.label(m)
    if n == 0:
        return 0.0, 0
    return float(np.bincount(lab.ravel())[1:].max() / m.sum()), int(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
    V = absp("bifrost_fwd_check")
    old_im = nib.load(os.path.join(V, "jrc_labels_in_fda_space_1um.nii.gz"))
    Lold = np.asarray(old_im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ old_im.affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    gsh = Lold.shape
    lab = np.asarray(nib.load(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).dataobj).astype(np.int32)
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}
    BM = FullMaskMap(absp("bifrost_h5"))
    log(f"fields in memory; grid {gsh} at {G} um, origin {lo.tolist()}")

    # ---- new labels, plus the points needed for the checks
    n = int(np.prod(gsh))
    Lnew = np.zeros(n, np.int32)
    inm = np.zeros(n, bool)
    resid = np.zeros(n, np.float32)
    jshape = np.array(lab.shape)
    hit_in, hit_out = np.zeros(lab.shape, bool), np.zeros(lab.shape, bool)
    for s in range(0, n, CH):
        ii = np.arange(s, min(s + CH, n))
        x = lo + np.stack(np.unravel_index(ii, gsh), 1) * G
        p, r = BM.inverse(x, lobe_mask=True)
        m = BM.in_lobe_mask(x)
        Lnew[ii] = ndi.map_coordinates(lab, (p / GRID_JRC).T, order=0, mode="constant", cval=0)
        inm[ii], resid[ii] = m, r
        v = np.rint(p / GRID_JRC).astype(int)
        ok = np.all((v >= 0) & (v < jshape), axis=1)
        hit_in[tuple(v[ok & m].T)] = True
        hit_out[tuple(v[ok & ~m].T)] = True
        if (s // CH) % 5 == 0:
            log(f"pulled {ii[-1] + 1}/{n}")
    Lnew = Lnew.reshape(gsh)
    inm = inm.reshape(gsh)
    resid = resid.reshape(gsh)
    out_path = os.path.join(V, "jrc_labels_in_fda_space_1um_lobemask.nii.gz")
    nib.save(nib.Nifti1Image(Lnew.astype(np.int16), old_im.affine), out_path)
    log("labels written")

    checks = {"grid": list(gsh), "voxels_in_mask_pct": round(float(inm.mean() * 100), 2),
              "inverse_residual_um": {"median": float(np.median(resid)), "p99": float(np.percentile(resid, 99)), "max": float(resid.max())}}
    all_ids = [i for i in np.unique(lab) if i > 0]
    ol_ids = {ids[k] for k in OL}

    # ---- check 1: round-trip Dice, JRC label voxels -> FDA -> label
    idx = np.argwhere(lab > 0)
    p = idx * GRID_JRC

    def round_trip(L, masked):
        L2 = np.zeros(lab.shape, np.int32)
        for s in range(0, len(p), CH):
            xx = BM.forward(p[s:s + CH], lobe_mask=masked)
            L2[tuple(idx[s:s + CH].T)] = ndi.map_coordinates(L, ((xx - lo) / G).T, order=0, mode="constant", cval=0)
        d = dice_by_label(lab, L2, all_ids)
        vals = lambda f: [v for k, v in d.items() if f(k)]  # noqa: E731
        return {"mean_all": round(float(np.mean(list(d.values()))), 4), "min_all": round(float(min(d.values())), 4),
                "min_label": names.get(min(d, key=d.get), ""), "mean_optic": round(float(np.mean(vals(lambda k: k in ol_ids))), 4),
                "mean_central": round(float(np.mean(vals(lambda k: k not in ol_ids))), 4),
                "per_optic": {names[k]: round(d[k], 4) for k in sorted(ol_ids)}}
    checks["round_trip_dice"] = {"new_labels_with_masked_forward": round_trip(Lnew, True),
                                 "old_labels_with_masked_forward": round_trip(Lold, True),
                                 "old_labels_with_unmasked_forward": round_trip(Lold, False)}
    log("round trips done")

    # ---- check 2: voxels changed per label, and where
    diff = Lold != Lnew
    fg = (Lold > 0) | (Lnew > 0)
    checks["changed"] = {"pct_of_label_voxels": round(float(diff[fg].mean() * 100), 2),
                         "pct_of_label_voxels_inside_mask": round(float(diff[fg & inm].mean() * 100), 2),
                         "voxels_changed_outside_mask": int((diff & ~inm).sum()), "label_voxels_outside_mask": int((fg & ~inm).sum())}
    rows = []
    for i in all_ids:
        A, B = Lold == i, Lnew == i
        ca = np.argwhere(A).mean(0) * G if A.any() else np.full(3, np.nan)
        cb = np.argwhere(B).mean(0) * G if B.any() else np.full(3, np.nan)
        sa, na = largest_share(A)
        sb, nb = largest_share(B)
        rows.append({"id": int(i), "name": names.get(int(i), ""), "vox_old": int(A.sum()), "vox_new": int(B.sum()), "vox_changed": int((A ^ B).sum()),
                     "pct_changed_of_old": round(float((A ^ B).sum() / max(A.sum(), 1) * 100), 1),
                     "dice_old_new": round(float(2 * (A & B).sum() / max(A.sum() + B.sum(), 1)), 4),
                     "centroid_shift_um": round(float(np.linalg.norm(cb - ca)), 2), "pct_in_mask_new": round(float(inm[B].mean() * 100), 1) if B.any() else 0.0,
                     "largest_component_share_old": round(sa, 3), "n_components_old": na,
                     "largest_component_share_new": round(sb, 3), "n_components_new": nb})
    rows.sort(key=lambda r: -r["vox_changed"])
    with open(os.path.join(V, "lobemask_label_changes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log("per-label changes done")

    # ---- check 3: the mask border. Map jump across it, and JRC voxels reached from neither side or from both
    fda = np.asarray(nib.load(os.path.join(cfg["outdir"], "fda_2um_blockavg.nii.gz")).dataobj)
    shell = ndi.binary_erosion(inm, iterations=2) ^ inm      # inside the mask, within 2 voxels (2 um) of its border
    sv = np.argwhere(shell)
    sx = lo + sv * G
    tissue = ndi.map_coordinates(fda, (sx / GRID_JRC).T, order=0, mode="constant", cval=0) > 0
    sx = sx[tissue]
    p_in = BM.inverse(sx, lobe_mask=True)[0]
    p_no = BM.inverse(sx, lobe_mask=False)[0]
    jump = np.linalg.norm(p_in - p_no, axis=1)
    checks["mask_border"] = {"tissue_voxels_in_2um_shell": int(len(sx)), "jump_um_median": round(float(np.median(jump)), 2),
                             "jump_um_p95": round(float(np.percentile(jump, 95)), 2), "jump_um_max": round(float(jump.max()), 2)}
    labelled = lab > 0
    is_ol = np.isin(lab, list(ol_ids))
    for nm, sel in (("optic_lobe_labels", is_ol), ("central_labels", labelled & ~is_ol)):
        v_in, v_out = hit_in[sel], hit_out[sel]
        checks["mask_border"][nm] = {"jrc_voxels": int(sel.sum()), "gap_pct_reached_from_neither": round(float((~v_in & ~v_out).mean() * 100), 3),
                                     "overlap_pct_reached_from_both": round(float((v_in & v_out).mean() * 100), 3)}
    with open(os.path.join(V, "lobemask_label_checks.json"), "w") as f:
        json.dump(checks, f, indent=2)
    print(json.dumps(checks, indent=1))
    for r in rows[:12]:
        print(r)
    for r in rows:
        if r["name"] in OL:
            print("OL", r)

    # ---- FDA row of panel C: same plane and crop as the share figure, old vs new outlines
    y_um, box = 173.8, (415.0, 616.0, 29.0, 180.0)
    k = int(round((y_um - lo[1]) / G))
    us = lo[0] + np.arange(gsh[0]) * G
    vs = lo[2] + np.arange(gsh[2]) * G
    img = fda[:, int(round(y_um / GRID_JRC)), :]
    i0, i1, j0, j1 = int(box[0] / 2), int(box[1] / 2) + 1, int(box[2] / 2), int(box[3] / 2) + 1
    crop = img[i0:i1, j0:j1]
    lim = np.percentile(crop[crop > 0], (1, 99.5))
    fig, axs = plt.subplots(1, 2, figsize=(14.0, 6.4), facecolor="black")
    for ax, (ttl, L) in zip(axs, (("Old: without the lobe mask\njrc_labels_in_fda_space_1um", Lold), ("New: with the lobe mask\njrc_labels_in_fda_space_1um_lobemask", Lnew))):
        sl = L[:, k, :]
        ax.imshow(img.T, cmap="gray", vmin=lim[0], vmax=lim[1], interpolation="bilinear",
                  extent=(-1, GRID_JRC * img.shape[0] - 1, GRID_JRC * img.shape[1] - 1, -1))
        for i in np.unique(sl):
            if i > 0:
                ax.contour(us, vs, (sl == i).astype(float).T, levels=[0.5], colors="yellow", linewidths=1.0)
        for nm, txt in (("LO_L", "LO"), ("LP_L", "LP"), ("MED_L", "MED")):
            m = sl == ids[nm]
            if m.any():
                dt = ndi.distance_transform_edt(m)
                a0, a1 = np.unravel_index(np.argmax(dt), dt.shape)
                ax.text(us[a0], vs[a1], txt, color="yellow", fontsize=13, fontweight="bold", ha="center", va="center",
                        bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.0))
        ax.set_xlim(box[1], box[0])
        ax.set_ylim(box[3], box[2])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(ttl, color="white", fontsize=13)
        ax.plot([box[1] - 6, box[1] - 56], [box[3] - 6, box[3] - 6], color="white", lw=2.5)
        ax.text(box[1] - 31, box[3] - 10, "50 um", color="white", fontsize=11, ha="center", va="bottom")
    fig.suptitle(f"FDA (reference), horizontal plane y = {y_um:.0f} um, left optic lobe. Anterior up, fly's left on the left. Yellow: JRC2018F neuropil outlines",
                 color="white", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png = os.path.join(absp("synthmorph_outdir"), "figures", "panelC_FDA_labels_old_vs_new.png")
    fig.savefig(png, dpi=150, facecolor="black")
    log(png)


if __name__ == "__main__":
    main()
