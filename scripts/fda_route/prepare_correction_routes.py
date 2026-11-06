"""Landmark correction files for one route at a time: predicted meanbrain points from s07, p01 and d01.

    python prepare_correction_routes.py --config config_synthmorph.json

Same landmarks as prepare_correction_fda.py: the FDA points of fda_landmarks_auto.csv (auto and provisional; the manual
MB_gamma_tip_L/R have no FDA point, so no prediction). Nothing in <landmarks_outdir>/ is overwritten; each route gets
<landmarks_outdir>/predicted_<route>/ with the same file names as the r18 workflow:
  meanbrain_landmarks_predicted.csv / .mrk.json, <route>_mb_to_fda_map_um.npy, jrc_labels.ctbl,
  meanbrain_jrc_labels_predicted_<route>.nii.gz, slicer_check_meanbrain.py
Maps: s07 FDA point -> H_B(p + u_s07(p)); p01 FDA point -> blended map (p01/fda_to_meanbrain_um.npy).
d01 has no FDA step: FDA point -> JRC2018F point through BifrostMap.inverse (published bridge, lobe mask on) -> d01 map ->
meanbrain point. Also written for d01: jrc_landmarks_d01.csv / .mrk.json, the JRC points mapped back to FDA through
BifrostMap.forward (JRC point -> FDA point, the direction `bifrost transform` pulls with) with fda_landmarks_from_d01_jrc.mrk.json,
and Slicer reference scripts for both spaces.
Labels helper: s07 / p01: meanbrain voxel -> route's numerical inverse -> FDA point -> jrc_labels_in_fda_space_1um (nearest), as
the r18 workflow. d01: meanbrain voxel -> numerical inverse -> JRC point -> jrc2018f_neuropil_labels_2um (nearest).
Also writes <landmarks_outdir>/predicted_routes_summary.csv and predicted_routes_README.md.
"""
import argparse
import csv
import json
import os
import shutil
import sys

import ants
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
from bifrost_map import BifrostMap  # noqa: E402
from prepare_correction_fda import Labels, markups_json, write_slicer_script  # noqa: E402
from slicer_to_landmarks_fda import OL_PREFIX  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_piecewise_blend import apply_h, invert  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

GRID_UM = 2.0
ROUTES = ("s07", "p01", "d01")


def save_label(arr, A, path):
    im = nib.Nifti1Image(arr.astype(np.uint16), A)
    im.set_qform(A, code=1)
    im.set_sform(A, code=1)
    nib.save(im, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    d = absp("landmarks_outdir")
    info = json.load(open(os.path.join(d, "display_images.json")))
    A_mb, A_fda = np.array(info["mb"]["affine_ras"]), np.array(info["fda"]["affine_ras"])
    auto = [r for r in csv.DictReader(open(os.path.join(d, "fda_landmarks_auto.csv"))) if r["status"] != "manual" and r["fda_x"]]
    names = [r["name"] for r in auto]
    status = {r["name"]: r["status"] for r in auto}
    P = np.array([[float(r[f"fda_{c}"]) for c in "xyz"] for r in auto])
    ids = F.label_ids(cfg)
    fda = F.fda_2um(cfg)
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    lab = Labels(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um.nii.gz"), ids)
    jlab = np.rint(ants.image_read(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(np.int32)
    hi_m = (np.array(raw.shape) - 1) * GRID_UM
    sel = ndi.binary_dilation(li, iterations=6)
    tg = np.argwhere(sel).astype(np.float64) * GRID_UM
    BM = BifrostMap(absp("bifrost_h5"))
    lobes = {s: ants.image_read(os.path.join(root, "p01", f"lobe_mask_{s}.nii.gz")).numpy() > 0 for s in "LR"}
    lobe_any = lobes["L"] | lobes["R"]
    in_lobe = CF.sample(lobe_any.astype(np.float32), P, GRID_UM, order=0) > 0.5
    is_ol = np.array([n.startswith(OL_PREFIX) for n in names])

    idx = np.moveaxis(np.indices(fda.shape).astype(np.float32), 0, -1)
    HB = C.read_h(os.path.join(root, "s07", "affine_stage.mat"))
    Hd = C.read_h(os.path.join(root, "d01", "affine_stage.mat"))
    _, u07 = warp_in_array_axes(os.path.join(root, "s07", "bifrost", "transform.h5"), fda.shape)
    fields = {"s07": ("fda", apply_h(HB, idx + u07), HB),
              "p01": ("fda", np.load(os.path.join(root, "p01", "fda_to_meanbrain_um.npy")), HB),
              "d01": ("jrc", np.load(os.path.join(root, "d01", "jrc_to_meanbrain_um.npy")), Hd)}
    Pj, inv_res = BM.inverse(P, lobe_mask=True)
    Xback = BM.forward(Pj, lobe_mask=True)
    back_d = np.linalg.norm(Xback - P, axis=1)

    summary = {n: {"name": n, "status": status[n], "optic_lobe_by_name": bool(i), "in_fda_lobe_mask": bool(k)}
               for n, i, k in zip(names, is_ol, in_lobe)}
    for i, n in enumerate(names):
        summary[n].update({f"fda_{c}": round(float(P[i, j]), 2) for j, c in enumerate("xyz")})
    r18 = {r["name"]: r for r in csv.DictReader(open(os.path.join(d, "meanbrain_landmarks_predicted.csv")))}
    for n in names:
        summary[n].update({f"r18_mb_{c}": r18[n][f"mb_pred_{c}"] for c in "xyz"})
    report = {}
    for route in ROUTES:
        kind, phi, H0 = fields[route]
        sd = os.path.join(d, f"predicted_{route}")
        os.makedirs(sd, exist_ok=True)
        o = lambda nm: os.path.join(sd, nm)  # noqa: E731, B023
        src = P if kind == "fda" else Pj
        Mp = np.stack([CF.sample(phi[..., k], src, GRID_UM) for k in range(3)], 1)
        ok = np.all((Mp >= 0) & (Mp <= hi_m), axis=1)
        inb = CF.sample(li.astype(np.float32), Mp, GRID_UM, order=0) > 0
        # meanbrain voxel -> route space, numerically
        p0 = (tg - H0[:3, 3]) @ np.linalg.inv(H0[:3, :3]).T / GRID_UM
        pv, rn = invert(phi.astype(np.float32), tg, p0)
        grid = np.array(phi.shape[:3])
        inside = np.all((pv >= 0) & (pv <= grid - 1), axis=1)
        q = pv[inside] * GRID_UM
        if kind == "jrc":
            q_fda = BM.forward(q, lobe_mask=True)
        else:
            q_fda = q
        mp = np.full(raw.shape + (3,), np.nan, np.float32)
        vox = np.argwhere(sel)[inside]
        mp[tuple(vox.T)] = q_fda
        np.save(o(f"{route}_mb_to_fda_map_um.npy"), mp)
        filled = np.nan_to_num(mp)
        back = np.stack([CF.sample(filled[..., k], Mp, GRID_UM) for k in range(3)], 1)
        rt = np.linalg.norm(back - P, axis=1)
        L = np.zeros(raw.shape, np.int32)
        if kind == "jrc":
            L[tuple(vox.T)] = ndi.map_coordinates(jlab.astype(np.float32), pv[inside].T, order=0).astype(np.int32)
        else:
            L[tuple(vox.T)] = ndi.map_coordinates(lab.L, ((q_fda - lab.lo) / lab.sp).T, order=0, mode="constant", cval=0)
        save_label(L, A_mb, o(f"meanbrain_jrc_labels_predicted_{route}.nii.gz"))
        tag = f"predicted_{route}/{route}"       # slicer_to_landmarks_fda.py finds <tag>_mb_to_fda_map_um.npy under landmarks_outdir
        with open(o("meanbrain_landmarks_predicted.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "status", "fda_x", "fda_y", "fda_z", "mb_pred_x", "mb_pred_y", "mb_pred_z", "map_valid",
                        "in_brain", "roundtrip_um", "route"])
            for n, p, m, k, ib, r in zip(names, P, Mp, ok, inb, rt):
                w.writerow([n, status[n]] + [f"{v:.2f}" for v in p] + [f"{v:.2f}" for v in m] + [bool(k), bool(ib), f"{r:.2f}", tag])
        json.dump(markups_json(dict(zip(names, Mp)), A_mb, GRID_UM, "meanbrain_landmarks_predicted"),
                  open(o("meanbrain_landmarks_predicted.mrk.json"), "w"), indent=1)
        shutil.copy(os.path.join(d, "jrc_labels.ctbl"), o("jrc_labels.ctbl"))
        write_slicer_script(o("slicer_check_meanbrain.py"), sd, f"meanbrain check, route {route}", "../" + info["mb"]["file"],
                            f"meanbrain_jrc_labels_predicted_{route}.nii.gz", f"JRC_labels_predicted_{route}",
                            "meanbrain_landmarks_predicted.mrk.json", f"meanbrain_landmarks_corrected_{route}",
                            extra=f'raw = slicer.util.loadVolume(D + "/../{info["mb_raw"]["file"]}")  '
                                  f'# raw intensities, select as background to compare\n')
        for i, n in enumerate(names):
            summary[n].update({f"{route}_mb_{c}": round(float(Mp[i, j]), 2) for j, c in enumerate("xyz")})
            summary[n][f"{route}_in_li"] = bool(inb[i])
        report[route] = {"n": len(names), "map_valid": int(ok.sum()), "in_li": int(inb.sum()),
                         "in_li_optic_lobe": int(inb[is_ol].sum()), "roundtrip_um_median": round(float(np.median(rt)), 3),
                         "roundtrip_um_max": round(float(rt.max()), 2), "not_in_li": [n for n, b in zip(names, inb) if not b]}
        if route == "d01":
            bridge_lm = os.path.normpath(os.path.join(F.bridge(cfg, "landmarks")))
            j_info = json.load(open(os.path.join(bridge_lm, "display_images.json")))
            A_j = np.array(j_info["jrc"]["affine_ras"])
            with open(o("jrc_landmarks_d01.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["name", "status", "fda_x", "fda_y", "fda_z", "jrc_x", "jrc_y", "jrc_z", "in_fda_lobe_mask",
                            "fda_back_x", "fda_back_y", "fda_back_z", "fda_back_dist_um", "bifrost_inverse_residual_um"])
                for i, n in enumerate(names):
                    w.writerow([n, status[n]] + [f"{v:.2f}" for v in P[i]] + [f"{v:.2f}" for v in Pj[i]] + [bool(in_lobe[i])] +
                               [f"{v:.2f}" for v in Xback[i]] + [f"{back_d[i]:.3f}", f"{inv_res[i]:.4f}"])
            json.dump(markups_json(dict(zip(names, Pj)), A_j, GRID_UM, "jrc_landmarks_d01"),
                      open(o("jrc_landmarks_d01.mrk.json"), "w"), indent=1)
            json.dump(markups_json(dict(zip(names, Xback)), A_fda, GRID_UM, "fda_landmarks_from_d01_jrc"),
                      open(o("fda_landmarks_from_d01_jrc.mrk.json"), "w"), indent=1)
            rel = os.path.relpath(bridge_lm, sd)
            write_slicer_script(o("slicer_jrc_reference.py"), sd, "JRC2018F reference, route d01", f"{rel}/{j_info['jrc']['file']}",
                                f"{rel}/jrc2018f_labels_2um_display.nii.gz", "JRC_labels", "jrc_landmarks_d01.mrk.json",
                                "jrc_landmarks_d01")
            write_slicer_script(o("slicer_fda_reference.py"), sd, "FDA reference, route d01", "../" + info["fda"]["file"],
                                "../fda_jrc_labels_display.nii.gz", "JRC_labels_in_FDA", "fda_landmarks_from_d01_jrc.mrk.json",
                                "fda_landmarks_from_d01_jrc")
            for i, n in enumerate(names):
                summary[n].update({f"d01_jrc_{c}": round(float(Pj[i, j]), 2) for j, c in enumerate("xyz")})
                summary[n].update({f"d01_fda_back_{c}": round(float(Xback[i, j]), 2) for j, c in enumerate("xyz")})
        print(route, report[route], flush=True)

    rows = [summary[n] for n in names]
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(d, "predicted_routes_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ol_names = [n for n, i in zip(names, is_ol) if i]
    counts = {"predicted": len(names), "optic_lobe_by_name": int(is_ol.sum()),
              "optic_lobe_L": sum(n.endswith("_L") for n in ol_names), "optic_lobe_R": sum(n.endswith("_R") for n in ol_names),
              "in_fda_lobe_mask": int(in_lobe.sum()), "in_mask_not_named_ol": [n for n, i, k in zip(names, is_ol, in_lobe) if k and not i],
              "named_ol_not_in_mask": [n for n, i, k in zip(names, is_ol, in_lobe) if i and not k],
              "d01_fda_back_um_median": round(float(np.median(back_d)), 4), "d01_fda_back_um_max": round(float(back_d.max()), 3),
              "d01_bifrost_inverse_residual_um_max": round(float(inv_res.max()), 4)}
    print(json.dumps(counts, indent=1))
    print(json.dumps(report, indent=1))
    with open(os.path.join(d, "predicted_routes_summary.json"), "w") as f:
        json.dump({"counts": counts, "routes": report}, f, indent=2)
    print("template names", len(list(csv.DictReader(open(os.path.join(d, "landmarks_template_fda.csv"))))))


if __name__ == "__main__":
    main()
