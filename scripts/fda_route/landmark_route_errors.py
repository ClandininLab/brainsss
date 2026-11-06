"""Error of each route's predicted landmark positions against the corrected session points, in the meanbrain.

    python landmark_route_errors.py --config config_synthmorph.json [--session FILE] [--out DIR]

Routes: s07, p01, d01, each FDA-route (predicted_<route>/) and JRC-native (predicted_jrcnative_<route>/). Error = 3-D distance in
meanbrain um between the route's point and the corrected point of the same name. Points marked "unsure" (description field)
and points deleted from the session are left out and listed. Region: optic lobe = LP_, LO_, MED_, LOLP_ names; central = the rest.
Side: L, R, M (midline names without _L/_R). Writes into <landmarks_outdir>/session/ (or --out):
  route_errors_by_landmark.csv, route_errors_summary.csv, route_errors_summary.md,
  meanbrain_landmarks_session_confident.mrk.json (the session without unsure points, for slicer_to_landmarks_fda.py).
Unmoved = session point within 0.5 um of its starting position (the p01 FDA-route prediction): the p01 FDA-route error is 0 there.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fda_common  # noqa: E402, F401  (puts scripts/jrc_bridge on the path)
from slicer_to_landmarks import read_markups  # noqa: E402
from slicer_to_landmarks_fda import OL_PREFIX  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

ROUTES = ("s07", "p01", "d01")
UNSURE = "unsure"
GRID_UM = 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--session", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    _, absp = config(a.config)
    d = absp("landmarks_outdir")
    path = a.session or os.path.join(d, "session", "meanbrain_landmarks_session.mrk.json")
    out = a.out or os.path.join(d, "session")
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(d, "display_images.json")))
    A = np.array(info["mb"]["affine_ras"])
    ras = read_markups(path)
    js = json.load(open(path))
    cps = [cp for mk in js["markups"] for cp in mk["controlPoints"]]
    desc = {cp["label"]: str(cp.get("description", "")).strip().lower() for cp in cps}
    corrected = {n: (np.linalg.inv(A) @ np.append(p, 1))[:3] * GRID_UM for n, p in ras.items()}
    unsure = sorted(n for n in corrected if desc.get(n) == UNSURE)
    use = {n: p for n, p in corrected.items() if n not in unsure}

    pred = {}
    for route in ROUTES:
        for frame, folder in (("FDA-route", f"predicted_{route}"), ("JRC-native", f"predicted_jrcnative_{route}")):
            with open(os.path.join(d, folder, "meanbrain_landmarks_predicted.csv")) as f:
                pred[(route, frame)] = {r["name"]: np.array([float(r[f"mb_pred_{c}"]) for c in "xyz"]) for r in csv.DictReader(f)}
    start = pred[("p01", "FDA-route")]
    all_names = sorted(start)
    deleted = sorted(set(all_names) - set(corrected))
    added = sorted(set(corrected) - set(all_names))
    unmoved = sorted(n for n in use if n in start and np.linalg.norm(use[n] - start[n]) < 0.5)
    moved_um = {n: float(np.linalg.norm(use[n] - start[n])) for n in use if n in start}

    def region(n):
        return "optic" if n.startswith(OL_PREFIX) else "central"

    def side(n):
        return n[-1] if n[-2:] in ("_L", "_R") else "M"

    rows = []
    for (route, frame), pts in pred.items():
        for n in sorted(set(use) & set(pts)):
            rows.append({"route": route, "frame": frame, "name": n, "region": region(n), "side": side(n),
                         "error_um": round(float(np.linalg.norm(pts[n] - use[n])), 2), "moved_from_start_um": round(moved_um[n], 2)})
    with open(os.path.join(out, "route_errors_by_landmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = [("central", "all"), ("central", "L"), ("central", "R"), ("central", "M"), ("optic", "all"), ("optic", "L"), ("optic", "R"),
              ("all", "all")]
    summ = []
    for route, frame in pred:
        for reg, sd in groups:
            v = [r["error_um"] for r in rows if r["route"] == route and r["frame"] == frame and (reg == "all" or r["region"] == reg)
                 and (sd == "all" or r["side"] == sd)]
            if v:
                summ.append({"route": route, "frame": frame, "region": reg, "side": sd, "n": len(v),
                             "median_um": round(float(np.median(v)), 1), "max_um": round(float(np.max(v)), 1)})
    with open(os.path.join(out, "route_errors_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    lines = [f"# Route errors against {os.path.basename(path)}", "",
             f"{len(use)} points used; unsure ({len(unsure)}): {unsure}; deleted ({len(deleted)}): {deleted}; added without a "
             f"prediction: {added}. Unmoved from the p01 FDA-route start ({len(unmoved)}): {unmoved}.", "",
             "Error = 3-D distance in the meanbrain (um). The session starts from the p01 FDA-route points, so the p01 FDA-route error "
             "is 0 at unmoved points.", "",
             "| route | frame | region | side | n | median um | max um |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['route']} | {r['frame']} | {r['region']} | {r['side']} | {r['n']} | {r['median_um']} | {r['max_um']} |" for r in summ]
    open(os.path.join(out, "route_errors_summary.md"), "w").write("\n".join(lines) + "\n")
    conf = json.loads(json.dumps(js))
    for mk in conf["markups"]:
        mk["controlPoints"] = [cp for cp in mk["controlPoints"] if str(cp.get("description", "")).strip().lower() != UNSURE]
    with open(os.path.join(out, "meanbrain_landmarks_session_confident.mrk.json"), "w") as f:
        json.dump(conf, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
