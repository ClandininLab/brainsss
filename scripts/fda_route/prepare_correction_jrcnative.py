"""JRC-native landmarks: the same definitions as fda_landmarks_auto.csv, computed on the JRC2018F labels, through each full route.

    python prepare_correction_jrcnative.py --config config_synthmorph.json

Labels: jrc2018f_neuropil_labels_2um (the labels of the bridge; 2 um grid, JRC axes = FDA axes: left, ventral, posterior).
Rules: prepare_correction_fda.fda_landmarks, unchanged. EB_ring / FB_dot have no label: |LoG| blob in the JRC2018F image, in the
plane where the EB / FB label is largest, within 15 um of the guess; the guess is that landmark's FDA point through the
published bridge (BifrostMap.inverse), since zoom_rings' guess positions are FDA raster positions.
Full routes to the meanbrain: s07 / p01: JRC point -> BifrostMap.forward (lobe mask on) -> FDA point -> route's FDA map;
d01: JRC point -> d01 map. Writes <landmarks_outdir>/jrc_native_landmarks.csv / .mrk.json, slicer_jrc_native_reference.py,
predicted_jrcnative_summary.csv and predicted_jrcnative_<route>/ (meanbrain_landmarks_predicted.csv / .mrk.json,
slicer_check_meanbrain.py, jrc_labels.ctbl). The inverse map and label helper are those of predicted_<route>/. Run after
prepare_correction_routes.py.
"""
import argparse
import csv
import json
import os
import shutil
import sys

import ants
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
from fda_common import C  # noqa: E402
import zoom_rings as ZR  # noqa: E402
from bifrost_map import BifrostMap  # noqa: E402
from prepare_correction_fda import Labels, fda_landmarks, markups_json, write_slicer_script  # noqa: E402
from slicer_to_landmarks_fda import OL_PREFIX  # noqa: E402
from synthmorph_compose import warp_in_array_axes  # noqa: E402
from synthmorph_piecewise_blend import apply_h  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

GRID_UM = 2.0
ROUTES = ("s07", "p01", "d01")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    d = absp("landmarks_outdir")
    info = json.load(open(os.path.join(d, "display_images.json")))
    A_mb = np.array(info["mb"]["affine_ras"])
    template = [r["name"] for r in csv.DictReader(open(os.path.join(d, "landmarks_template_fda.csv")))]
    auto = {r["name"]: r for r in csv.DictReader(open(os.path.join(d, "fda_landmarks_auto.csv")))}
    ids = F.label_ids(cfg)
    jrc_img = ants.image_read(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    jrc = jrc_img.numpy()
    fda = F.fda_2um(cfg)
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    li = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    BM = BifrostMap(absp("bifrost_h5"))

    # guess of the image-detected points: FDA point through the published bridge, as a view position on the JRC raster
    feats = []
    for feat, side, _, planes in ZR.FEATURES:
        r = auto[f"{feat}_{side}"]
        p = BM.inverse(np.array([[float(r[f"fda_{c}"]) for c in "xyz"]]), lobe_mask=True)[0][0]
        feats.append((feat, side, (ZR.NX - 1 - p[0] / GRID_UM, p[1] / GRID_UM), planes))
    ZR.FEATURES = feats
    lab = Labels(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz"), ids)
    pts, planes = fda_landmarks(lab, jrc, template)

    names = [n for n in template if pts[n][2] is not None]
    Pj = np.array([pts[n][2] for n in names])
    from_auto = BM.inverse(np.array([[float(auto[n][f"fda_{c}"]) for c in "xyz"] if auto[n]["fda_x"] else [np.nan] * 3 for n in names]),
                           lobe_mask=True)[0]
    dist = np.linalg.norm(Pj - from_auto, axis=1)
    X = BM.forward(Pj, lobe_mask=True)
    in_lobe = BM.in_lobe_mask(X)
    bridge_lm = F.bridge(cfg, "landmarks")
    j_info = json.load(open(os.path.join(bridge_lm, "display_images.json")))
    A_j = np.array(j_info["jrc"]["affine_ras"])
    with open(os.path.join(d, "jrc_native_landmarks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "status", "method", "jrc_x", "jrc_y", "jrc_z", "fda_x", "fda_y", "fda_z", "in_lobe_mask",
                    "dist_um_to_fda_auto_point_through_bridge", "notes"])
        for n, p, x, il, ds in zip(names, Pj, X, in_lobe, dist):
            method = pts[n][1].replace("in FDA plane", "in JRC2018F plane").replace("zoom-check position", "landmark's FDA point through the bridge")
            w.writerow([n, pts[n][0], method] + [f"{v:.2f}" for v in p] + [f"{v:.2f}" for v in x] + [bool(il), f"{ds:.2f}",
                                                                                                      pts[n][3].replace("check in the FDA", "check in JRC2018F")])
    json.dump(markups_json(dict(zip(names, Pj)), A_j, GRID_UM, "jrc_native_landmarks"),
              open(os.path.join(d, "jrc_native_landmarks.mrk.json"), "w"), indent=1)
    rel = os.path.relpath(bridge_lm, d)
    write_slicer_script(os.path.join(d, "slicer_jrc_native_reference.py"), d, "JRC2018F + JRC-native landmarks",
                        f"{rel}/{j_info['jrc']['file']}", f"{rel}/jrc2018f_labels_2um_display.nii.gz", "JRC_labels",
                        "jrc_native_landmarks.mrk.json", "jrc_native_landmarks")

    idx = np.moveaxis(np.indices(fda.shape).astype(np.float32), 0, -1)
    HB = C.read_h(os.path.join(root, "s07", "affine_stage.mat"))
    _, u07 = warp_in_array_axes(os.path.join(root, "s07", "bifrost", "transform.h5"), fda.shape)
    fields = {"s07": ("fda", apply_h(HB, idx + u07)),
              "p01": ("fda", np.load(os.path.join(root, "p01", "fda_to_meanbrain_um.npy"))),
              "d01": ("jrc", np.load(os.path.join(root, "d01", "jrc_to_meanbrain_um.npy")))}
    hi = (np.array(raw.shape) - 1) * GRID_UM
    is_ol = np.array([n.startswith(OL_PREFIX) for n in names])
    summary = {n: {"name": n, "status": pts[n][0], "optic_lobe_by_name": bool(i), "in_lobe_mask": bool(il),
                   **{f"jrc_{c}": round(float(p[j]), 2) for j, c in enumerate("xyz")},
                   "dist_um_to_fda_auto_point_through_bridge": round(float(ds), 2)}
               for n, i, il, p, ds in zip(names, is_ol, in_lobe, Pj, dist)}
    report = {}
    for route in ROUTES:
        kind, phi = fields[route]
        src = X if kind == "fda" else Pj
        Mp = np.stack([CF.sample(phi[..., k], src, GRID_UM) for k in range(3)], 1)
        ok = np.all((Mp >= 0) & (Mp <= hi), axis=1)
        inb = CF.sample(li.astype(np.float32), Mp, GRID_UM, order=0) > 0
        sd = os.path.join(d, f"predicted_jrcnative_{route}")
        os.makedirs(sd, exist_ok=True)
        o = lambda nm: os.path.join(sd, nm)  # noqa: E731, B023
        tag = f"predicted_{route}/{route}"
        mp = np.nan_to_num(np.load(os.path.join(d, f"predicted_{route}", f"{route}_mb_to_fda_map_um.npy")))
        back = np.stack([CF.sample(mp[..., k], Mp, GRID_UM) for k in range(3)], 1)
        rt = np.linalg.norm(back - X, axis=1)
        with open(o("meanbrain_landmarks_predicted.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "status", "fda_x", "fda_y", "fda_z", "mb_pred_x", "mb_pred_y", "mb_pred_z", "map_valid", "in_brain",
                        "roundtrip_um", "route"])
            for n, x, m, k, ib, r in zip(names, X, Mp, ok, inb, rt):
                w.writerow([n, pts[n][0]] + [f"{v:.2f}" for v in x] + [f"{v:.2f}" for v in m] + [bool(k), bool(ib), f"{r:.2f}", tag])
        json.dump(markups_json(dict(zip(names, Mp)), A_mb, GRID_UM, "meanbrain_landmarks_predicted"),
                  open(o("meanbrain_landmarks_predicted.mrk.json"), "w"), indent=1)
        shutil.copy(os.path.join(d, "jrc_labels.ctbl"), o("jrc_labels.ctbl"))
        write_slicer_script(o("slicer_check_meanbrain.py"), sd, f"meanbrain check, JRC-native, route {route}",
                            "../" + info["mb"]["file"], f"../predicted_{route}/meanbrain_jrc_labels_predicted_{route}.nii.gz",
                            f"JRC_labels_predicted_{route}", "meanbrain_landmarks_predicted.mrk.json",
                            f"meanbrain_landmarks_corrected_jrcnative_{route}",
                            extra=f'raw = slicer.util.loadVolume(D + "/../{info["mb_raw"]["file"]}")  '
                                  f'# raw intensities, select as background to compare\n')
        for i, n in enumerate(names):
            summary[n].update({f"{route}_mb_{c}": round(float(Mp[i, j]), 2) for j, c in enumerate("xyz")})
            summary[n][f"{route}_in_li"] = bool(inb[i])
        report[route] = {"n": len(names), "map_valid": int(ok.sum()), "in_li": int(inb.sum()),
                         "in_li_optic_lobe": int(inb[is_ol].sum()), "roundtrip_um_median": round(float(np.median(rt)), 3),
                         "roundtrip_um_max": round(float(rt.max()), 2), "not_in_li": [n for n, b in zip(names, inb) if not b]}
        print(route, report[route], flush=True)
    rows = [summary[n] for n in names]
    with open(os.path.join(d, "predicted_jrcnative_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    st = [pts[n][0] for n in template]
    print(f"template {len(template)}; auto {st.count('auto')}, provisional {st.count('provisional')}, manual {st.count('manual')}: "
          f"{[n for n in template if pts[n][0] == 'manual']}; optic lobe by name {int(is_ol.sum())}; in lobe mask {int(in_lobe.sum())}; "
          f"largest planes {planes}")
    for grp, m in (("central", ~is_ol), ("optic", is_ol)):
        print(f"distance JRC-native vs FDA auto point through the bridge, {grp}: median {np.nanmedian(dist[m]):.2f} max {np.nanmax(dist[m]):.2f} um")
    print("largest distances:", sorted(zip(np.round(dist, 1).tolist(), names), key=lambda t: -(t[0] if t[0] == t[0] else -1))[:8])
    with open(os.path.join(d, "predicted_jrcnative_summary.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
