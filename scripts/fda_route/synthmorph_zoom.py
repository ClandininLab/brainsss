"""SynthMorph route, part 4: zoom crops, one panel per crop, one row per image (positions, not overlay colour).

    python synthmorph_zoom.py --config config_synthmorph.json --runs s01,s02,s03,s04,s05 [--work DIR]

Crops: the 4 of zoom_rings.py (same detection, same centres: EB_ring and FB_dot, L and R), plus MB_PED_L/R and a midline
EB crop centred on the JRC2018F label centroids (FDA crop: the centroid through the BIFROST forward map, lobe mask on).
Feature centres use zoom_rings' per-plane |LoG| detector in each image separately; offsets are centre to centre in the
coronal plane, plus its contrast-insensitive gradient-NCC 3-D search. On the EB midline crop the detector has no stable
target, so its red + is the label centroid and only the images and gradient-NCC apply. Outputs in <work>/zoom_structures/.
"""
import argparse
import csv
import os
import sys

import ants
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
import zoom_rings as ZR  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

LABEL_CROPS = [("MB_PED", "L", "MB_PED_L"), ("MB_PED", "R", "MB_PED_R"), ("EB_midline", "M", "EB")]
RED = {"m": "+", "c": "red", "ms": 9}
ORANGE = {"m": "o", "c": "orange", "ms": 8}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--outsub", default="zoom_structures", help="output subfolder of work")
    ap.add_argument("--skip-midline", action="store_true", help="leave out the EB midline crop")
    ap.add_argument("--jrc-only", action="store_true", help="JRC2018F-space panels only (runs without an FDA-space image)")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    runs = a.runs.split(",")
    work = os.path.abspath(a.work) if a.work else absp("synthmorph_outdir")
    out = os.path.join(work, a.outsub)
    os.makedirs(out, exist_ok=True)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    route, brun, cdir = cfg["fda_route_run"], cfg["compare_bridge_run"], absp("compose_outdir")
    rd = lambda n: ants.image_read(n).numpy()  # noqa: E731

    fda2 = F.fda_2um(cfg).numpy()
    fda_nat = np.asarray(nib.load(cfg["fda"]).dataobj, np.float32)
    sp_n = cfg["fda_spacing_um"]
    fimgs = {"r18": rd(os.path.join(cfg["outdir"], route, "meanbrain_depthnorm_in_fda.nii.gz"))}
    jimgs = {"JRC2018F": rd(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz")),
             "a": np.asarray(nib.load(absp("old_fda_in_jrc")).dataobj, np.float32),
             "b": rd(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_via_fda_{route}.nii.gz")),
             "c": rd(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz"))}
    for r in runs:
        if not a.jrc_only:
            fimgs[r] = rd(os.path.join(work, r, "meanbrain_depthnorm_in_fda.nii.gz"))
        jimgs[r] = rd(os.path.join(work, r, "meanbrain_depthnorm_in_jrc.nii.gz"))
    if a.jrc_only:
        fimgs = {}
    jlab = {"JRC2018F": "JRC2018F", "a": "(a) old FDA", "b": f"(b) {route}", "c": "(c) direct bridge",
            **{r: r for r in runs}}
    sig = lambda k: 1.0 if k in ("FDA", "JRC2018F", "a") else 0.5  # noqa: E731
    G = {"FDA": ZR.gradmag(fda2, 1.0), **{k: ZR.gradmag(v, sig(k)) for k, v in fimgs.items()},
         **{f"J:{k}": ZR.gradmag(v, sig(k)) for k, v in jimgs.items()}}
    bv = absp("bifrost_fwd_check")
    x_full = np.asarray(nib.load(os.path.join(bv, "fwd_map_jrc2um_to_fda_um.nii.gz")).dataobj, np.float32)
    x_nosm = np.load(os.path.join(bv, "fwd_map_nosm_jrc2um_to_fda_um.npy"))
    lm = np.asarray(nib.load(os.path.join(bv, "lobe_mask_in_jrc_2um.nii.gz")).dataobj) > 0
    xmap = np.where(lm[..., None], x_nosm, x_full)
    del x_full, x_nosm
    lab = np.rint(rd(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz"))).astype(np.int32)
    ids = F.label_ids(cfg)

    def fda_plane(c_um, z_um):
        return np.mean([ZR.crop2d(fda_nat, sp_n, c_um, z_um + dz) for dz in np.arange(-2, 3) * sp_n], 0)

    rows_out = []

    def rec(space, feat, side, ref_name, mov_name, ref_c, det, planes, gref, gmov, zc):
        mov_c, pol, lim = det
        lat_ven = np.array([ZR.inplane(x, side) for x in (mov_c - ref_c)])
        ok = ~lim
        med = np.median(lat_ven[ok], 0) if ok.any() else np.array([np.nan, np.nan])
        pol = [p for p, k in zip(pol, ok) if k] or ["none"]
        s, g0, gb, ge = ZR.shift_search(G[gref], G[gmov], np.r_[ref_c.mean(0), zc], list(planes))
        lg, vg, ag = F.anat(s, side)
        rows_out.append({"space": space, "feature": feat, "side": side, "reference": ref_name, "moving": mov_name,
                         "planes": f"{planes[0]}-{planes[-1]}", "moving_polarity": max(set(pol), key=pol.count),
                         "planes_found": f"{ok.sum()}/{len(ok)}", "centre_dist_um": round(float(np.hypot(*med)), 1),
                         "centre_lateral_um": round(float(med[0]), 1), "centre_ventral_um": round(float(med[1]), 1),
                         "gradNCC_dist_um": round(float(np.linalg.norm(s) * 2), 1), "gradNCC_lateral_um": lg,
                         "gradNCC_ventral_um": vg, "gradNCC_anterior_um": ag, "gradNCC_at0": round(g0, 3),
                         "gradNCC_best": round(gb, 3), "gradNCC_at_edge": ge})

    feats = [(n, s, ("fda", g, list(p))) for n, s, g, p in ZR.FEATURES]
    for n, s, label in LABEL_CROPS:
        if a.skip_midline and s == "M":
            continue
        feats.append((n, s, ("label", np.argwhere(lab == ids[label]).mean(0), None)))

    for feat, side, (kind, val, planes) in feats:
        if kind == "fda":
            g0 = ZR.to_array(*val)
            c_fda, _, lim_f = ZR.detect_planes(fda2, planes, [g0] * len(planes), 6)
            c0_um = c_fda.mean(0) * 2.0
        else:
            xc = xmap[tuple(np.rint(val).astype(int))]
            c0_um = np.asarray(xc[:2], float)
            zf = int(round(float(xc[2]) / 2.0))
            planes = list(range(zf - 4, zf + 5))
            c_fda, _, lim_f = ZR.detect_planes(fda2, planes, [c0_um / 2.0] * len(planes), 6)
            if side == "M":      # the blob detector has no stable target on the EB: the reference is the mapped centroid
                c_fda, lim_f = np.tile(c0_um / 2.0, (len(planes), 1)), np.zeros(len(planes), bool)
        zf_c = int(np.mean(planes))
        if not a.jrc_only:
            crops_f = [ZR.norm(fda_plane(c0_um, 2.0 * z)) for z in planes]
            prow = [("FDA (native 0.38 um)", crops_f, (c_fda, lim_f), [])]
            for k, img in fimgs.items():
                det = ZR.detect_planes(img, planes, list(c_fda), ZR.R_NEAR)
                rec("FDA", feat, side, "FDA", k, c_fda, det, planes, "FDA", k, zf_c)
                prow.append((k, [ZR.norm(ZR.crop2d(img, 2.0, c0_um, 2.0 * z)) for z in planes], (det[0], det[2]),
                             [(c_fda, RED)]))
            ZR.panel(prow, planes, c0_um, f"FDA space, {feat} fly's {side}: plain meanbrain, each crop own contrast. "
                     "red + FDA centre, cyan x own centre within 15 um (grey x = none found)",
                     o(f"zoom_FDAspace_{feat}_{side}.png"))
        # ---- JRC space
        if kind == "fda":
            cz_um = np.r_[c0_um, 2.0 * np.mean(planes)]
            cj = np.array(np.unravel_index(np.argmin(np.linalg.norm(xmap - cz_um, axis=-1)), xmap.shape[:3]), float)
            zc = int(cj[2])
        else:
            cj = np.asarray(val, float)
            zc = int(round(cj[2]))
        jpl = list(range(zc - 4, zc + 5))
        cen = {"JRC2018F": ZR.detect_planes(jimgs["JRC2018F"], jpl, [cj[:2]] * len(jpl), ZR.R_NEAR)}
        if side == "M":
            cen["JRC2018F"] = (np.tile(cj[:2], (len(jpl), 1)), ["none"] * len(jpl), np.zeros(len(jpl), bool))
        for k, img in jimgs.items():
            if k != "JRC2018F":
                cen[k] = ZR.detect_planes(img, jpl, list(cen["JRC2018F"][0]), ZR.R_NEAR)
                rec("JRC2018F", feat, side, "JRC2018F", k, cen["JRC2018F"][0], cen[k], jpl, "J:JRC2018F", f"J:{k}", zc)
                if k != "a":
                    d2 = ZR.detect_planes(img, jpl, list(cen["a"][0]), ZR.R_NEAR)
                    rec("JRC2018F", feat, side, "a", k, cen["a"][0], d2, jpl, "J:a", f"J:{k}", zc)
        cj0 = (cen["JRC2018F"][0].mean(0) if kind == "fda" else cj[:2]) * 2.0
        prow = []
        for k, img in jimgs.items():
            marks = [] if k == "JRC2018F" else [(cen["JRC2018F"][0], RED)]
            if k not in ("JRC2018F", "a"):
                marks.append((cen["a"][0], ORANGE))
            prow.append((jlab[k], [ZR.norm(ZR.crop2d(img, 2.0, cj0, 2.0 * z)) for z in jpl], (cen[k][0], cen[k][2]), marks))
        ZR.panel(prow, jpl, cj0, f"JRC2018F space, {feat} fly's {side} (plane {zc}): plain meanbrain, each crop own contrast. "
                 "red + JRC2018F centre, orange o (a) centre, cyan x own centre within 15 um (grey x = none found)",
                 o(f"zoom_JRCspace_{feat}_{side}.png"))
        print(f"{feat} {side} done", flush=True)

    with open(o("structure_offsets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)


if __name__ == "__main__":
    main()
