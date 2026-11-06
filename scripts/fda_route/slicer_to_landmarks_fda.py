"""Convert the 3D Slicer point lists (meanbrain, FDA) into the landmark table in header-stripped physical um.

    python slicer_to_landmarks_fda.py --config config_local.json --mb meanbrain_points.mrk.json --fda fda_points.mrk.json
    correction workflow (prepare_correction_fda.py):
    python slicer_to_landmarks_fda.py --config config_local.json --mb meanbrain_landmarks_corrected.mrk.json \
        --fda-auto --predicted [--fda fda_landmarks_checked.mrk.json]

Each markups file (.mrk.json or .fcsv) holds control points labelled with names from landmarks_template_fda.csv
(e.g. AL_L). The coordinate system declared in the file (RAS or LPS) is honoured. Points go through the display
image's NIfTI affine (display_images.json) to voxel indices, then to stripped um (index * spacing), the frame of
meanbrain_2um_stripped and of the FDA 2 um target.
Checks (printed, and written to landmarks_fda_checks.txt):
  - labels not in the template, landmarks clicked in only one image, duplicate labels;
  - points outside the image or on background (display value < 2% of max);
  - side: for every _L/_R pair, the _L point must lie on the fly's left in that image (meanbrain axis0 -> fly's right,
    FDA axis0 -> fly's left), and the L-R vector must agree in the two images after the known orientation change;
  - distance from the midline for midline landmarks (EB, FB_dorsal_mid), as a sanity number.
Writes <landmarks_outdir>/landmarks_fda_filled.csv (all rows) and landmarks_fda.csv (rows with both points; read by
landmark_route.py). Existing files are overwritten (re-run after every clicking session).
Correction workflow:
  --fda-auto [csv]   FDA positions from fda_landmarks_auto.csv (status auto/provisional); points in --fda (if given)
                     override them (the shift from the automatic position is reported); 'manual' rows need a click
  --predicted [csv]  meanbrain_landmarks_predicted.csv: writes meanbrain_corrections.csv/.md, how far each meanbrain
                     point was moved from the route's prediction (= the current route's error at that landmark), in
                     the meanbrain frame (+lateral, +ventral, +anterior um) and mapped to FDA space through the
                     route's inverse (<run>_mb_to_fda_map_um.npy): fda_shift = m2f(corrected) - m2f(predicted)
"""
import argparse
import csv
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fda_common as F  # noqa: E402
from slicer_to_landmarks import read_markups  # noqa: E402  (scripts/jrc_bridge)

IMAGES = ["mb", "fda"]
LEFT_IS_HIGH_AXIS0 = {"mb": False, "fda": True}     # meanbrain axis0 -> fly's right; FDA axis0 -> fly's left
MIDLINE = ("EB", "FB_dorsal_mid")


def read_labels_with_duplicates(path):
    if not path.endswith(".json"):
        return []
    js = json.load(open(path))
    labs = [cp["label"] for mk in js["markups"] for cp in mk["controlPoints"]]
    return sorted({x for x in labs if labs.count(x) > 1})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mb", default=None, help="markups file clicked on meanbrain_2um_display.nii.gz")
    ap.add_argument("--fda", default=None, help="markups file clicked on fda_2um_display.nii.gz")
    ap.add_argument("--out", default=None, help="output folder (default: landmarks_outdir)")
    ap.add_argument("--fda-auto", nargs="?", const="fda_landmarks_auto.csv", default=None,
                    help="automatic FDA positions (default file in landmarks_outdir)")
    ap.add_argument("--predicted", nargs="?", const="meanbrain_landmarks_predicted.csv", default=None,
                    help="predicted meanbrain points: write the corrections table")
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    d = os.path.normpath(os.path.join(base, cfg["landmarks_outdir"]))
    info = json.load(open(os.path.join(d, "display_images.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "landmarks_template_fda.csv"))))
    names = {r["name"] for r in rows}
    msgs = []
    say = lambda s: (print(s), msgs.append(s))  # noqa: E731
    src = {}
    if a.fda_auto:
        auto = {r["name"]: r for r in csv.DictReader(open(os.path.join(d, a.fda_auto)))}
        for r in rows:
            ar = auto.get(r["name"])
            if ar and ar["status"] != "manual" and ar["fda_x"]:
                for c in "xyz":
                    r[f"fda_{c}"] = ar[f"fda_{c}"]
                src[r["name"]] = ar["status"]
        say(f"fda: {len(src)} automatic positions from {a.fda_auto} "
            f"({sum(v == 'provisional' for v in src.values())} provisional); manual: "
            f"{[nm for nm, ar in auto.items() if ar['status'] == 'manual']}")
    for k in IMAGES:
        path = getattr(a, k)
        if not path:
            continue
        A = np.array(info[k]["affine_ras"])
        sp = np.array(info[k]["spacing_um"])
        shape = np.array(info[k]["shape"])
        vol = np.asarray(nib.load(os.path.join(d, info[k]["file"])).dataobj, np.float32)
        pts = read_markups(path)
        dup = read_labels_with_duplicates(path)
        if dup:
            say(f"{k}: DUPLICATE labels (last one kept): {dup}")
        unknown = sorted(set(pts) - names)
        if unknown:
            say(f"{k}: labels not in the template (ignored): {unknown}")
        for r in rows:
            if r["name"] not in pts:
                continue
            ijk = (np.linalg.inv(A) @ np.append(pts[r["name"]], 1))[:3]
            if np.any(ijk < -0.5) or np.any(ijk > shape - 0.5):
                say(f"{k}: {r['name']} is OUTSIDE the image (voxel {np.round(ijk, 1)})")
            else:
                v = vol[tuple(np.clip(np.rint(ijk).astype(int), 0, shape - 1))]
                if v < 0.02 * vol.max():
                    say(f"{k}: {r['name']} lies on background (display value {v:.0f})")
            if k == "fda" and r["name"] in src:
                prev = np.array([float(r[f"fda_{c}"]) for c in "xyz"])
                say(f"fda: {r['name']} clicked, overrides the {src[r['name']]} position "
                    f"(moved {np.linalg.norm(ijk * sp - prev):.1f} um)")
            if k == "fda":
                src[r["name"]] = "clicked"
            for c, val in zip("xyz", ijk * sp):
                r[f"{k}_{c}"] = f"{val:.2f}"
        say(f"{k}: {sum(r['name'] in pts for r in rows)} of {len(rows)} landmarks read from {os.path.basename(path)}")
    get = {(r["name"], k): np.array([float(r[f"{k}_{c}"]) for c in "xyz"]) for r in rows for k in IMAGES
           if all(r[f"{k}_{c}"] for c in "xyz")}
    for r in rows:
        nm = r["name"]
        if nm.endswith("_L"):
            mate = nm[:-2] + "_R"
            for k in IMAGES:
                if (nm, k) in get and (mate, k) in get:
                    dx = get[(nm, k)][0] - get[(mate, k)][0]
                    if abs(dx) < 3.0:
                        say(f"{k}: {nm}/{mate} within {abs(dx):.1f} um of each other along L-R (midline pair; "
                            f"side not checked)")
                    elif (dx > 0) != LEFT_IS_HIGH_AXIS0[k]:
                        say(f"{k}: SIDE CHECK FAILED for {nm}/{mate}: the _L point is on the fly's right "
                            f"(axis0 difference {dx:.1f} um)")
        have = [k for k in IMAGES if (nm, k) in get]
        if len(have) == 1:
            say(f"{nm}: clicked only in {have[0]}")
    for k in IMAGES:
        pairs = [(r["name"], r["name"][:-2] + "_R") for r in rows if r["name"].endswith("_L")]
        mids = [(get[(l, k)] + get[(rr, k)]) / 2 for l, rr in pairs if (l, k) in get and (rr, k) in get]
        if mids:
            mid_x = np.median([m[0] for m in mids])
            for nm in MIDLINE:
                if (nm, k) in get:
                    say(f"{k}: {nm} is {get[(nm, k)][0] - mid_x:+.1f} um from the median L/R midpoint along axis0")
    for r in rows:
        if r["name"] in src:
            r["notes"] = (r["notes"] + "; " if r["notes"] else "") + f"fda:{src[r['name']]}"
    od = a.out or d
    if a.predicted and a.mb:
        corrections(d, od, a.predicted, rows, say)
    with open(os.path.join(od, "landmarks_fda_filled.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    both = [r for r in rows if all(r[f"{i}_{c}"] for i in IMAGES for c in "xyz")]
    with open(os.path.join(od, "landmarks_fda.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(both)
    say(f"landmarks_fda.csv: {len(both)} landmarks with both a meanbrain and an FDA point")
    open(os.path.join(od, "landmarks_fda_checks.txt"), "w").write("\n".join(msgs) + "\n")


def side_of(name):
    return name[-1] if name[-2:] in ("_L", "_R") else "M"


OL_PREFIX = ("LP_", "LO_", "MED_", "LOLP_")


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    res = np.sqrt((np.linalg.norm((A - ca) @ R.T + cb - B, axis=1) ** 2).mean())
    return R, cb - ca, res


# meanbrain axes (axis0 -> right, axis1 -> ventral, axis2 -> anterior) -> FDA-convention axes (left, ventral, posterior)
MB_TO_FDA_AXES = np.diag([-1.0, 1.0, -1.0])


def ol_rotation(pairs, say):
    """Optic-lobe orientation error, per side: rigid (Kabsch) fit of the route's predicted optic-lobe landmark
    positions onto the corrected ones. R = how the true meanbrain optic lobe is rotated relative to where the route put
    it. Two frames: the meanbrain itself (exact; the route's local non-rigidity does not enter), and FDA space (points
    mapped through the route's inverse, as the error appears in FDA/JRC). Angles as in ol_orientation.py."""
    from ol_orientation import anat_angles
    lines = ["", "## Optic-lobe orientation from the corrected points", "",
             "Rigid fit predicted -> corrected over the optic-lobe landmarks of each side (LP/LO ends, MED, LO-LP "
             "band, LO_antventral, LP_medpost). + coronal = dorsal end swings lateral, + horizontal = anterior end "
             "swings lateral, + sagittal = dorsal end tips anterior. 'meanbrain' = in the meanbrain's own frame; "
             "'FDA' = mapped through the route's inverse into FDA space.", "",
             "| side | frame | n points | coronal deg | horizontal deg | sagittal deg | total deg | translation um | "
             "rigid residual RMS um | mean moved um |", "|---|---|---|---|---|---|---|---|---|---|"]
    for side in "LR":
        nms = [nm for nm in pairs if nm.startswith(OL_PREFIX) and nm.endswith("_" + side)]
        if len(nms) < 4:
            lines.append(f"| {side} | | {len(nms)} | (need >= 4 points) | | | | | | |")
            continue
        for frame, i0, i1, conv in (("meanbrain", 2, 3, MB_TO_FDA_AXES), ("FDA", 0, 1, np.eye(3))):
            A = np.array([pairs[nm][i0] for nm in nms])
            B = np.array([pairs[nm][i1] for nm in nms])
            R, t, res = kabsch(A, B)
            cor, hor, sag, tot = anat_angles(conv @ R @ conv, side)
            mv = np.linalg.norm(B - A, axis=1).mean()
            lines.append(f"| {side} | {frame} | {len(nms)} | {cor} | {hor} | {sag} | {tot} | {np.linalg.norm(t):.1f} | "
                         f"{res:.1f} | {mv:.1f} |")
            say(f"optic lobe {side} ({frame} frame): rotation cor {cor:+.1f} hor {hor:+.1f} sag {sag:+.1f} total "
                f"{tot:.1f} deg ({len(nms)} points, rigid residual {res:.1f} um)")
    return lines


def corrections(d, od, pred_csv, rows, say):
    """How far each meanbrain point was moved from the route's prediction."""
    pred = {r["name"]: r for r in csv.DictReader(open(os.path.join(d, pred_csv)))}
    run = next(iter(pred.values()))["route"]
    mp = np.load(os.path.join(d, f"{run}_mb_to_fda_map_um.npy"), mmap_mode="r")
    mp = np.asarray(mp)

    def m2f(x):
        q = [ndi.map_coordinates(mp[..., k], (np.asarray(x)[None] / 2.0).T, order=1, mode="nearest")[0]
             for k in range(3)]
        return np.array(q)
    out = []
    pairs = {}
    corrected = {r["name"]: r for r in rows if all(r[f"mb_{c}"] for c in "xyz")}
    for nm, pr in pred.items():
        if nm not in corrected:
            say(f"corrections: {nm} predicted but not in the corrected file (deleted?): left out")
            continue
        m0 = np.array([float(pr[f"mb_pred_{c}"]) for c in "xyz"])
        m1 = np.array([float(corrected[nm][f"mb_{c}"]) for c in "xyz"])
        dm = m1 - m0
        side = side_of(nm)
        # meanbrain axes: axis0 -> fly's right, axis1 -> ventral, axis2 -> anterior
        lat = dm[0] if side in ("R", "M") else -dm[0]
        q0, q1 = m2f(m0), m2f(m1)
        dq = q1 - q0
        pairs[nm] = (q0, q1, m0, m1)
        flat, fven, fant = F.anat(dq / 2.0, side)
        out.append({"name": nm, "fda_status": pr["status"], "moved_um": round(float(np.linalg.norm(dm)), 1),
                    "lateral_um": round(float(lat), 1), "ventral_um": round(float(dm[1]), 1),
                    "anterior_um": round(float(dm[2]), 1), "fda_equiv_um": round(float(np.linalg.norm(dq)), 1),
                    "fda_lateral_um": flat, "fda_ventral_um": fven, "fda_anterior_um": fant,
                    "accepted_unmoved": bool(np.linalg.norm(dm) < 0.5)})
    added = sorted(set(corrected) - set(pred))
    if added:
        say(f"corrections: clicked without a prediction (added): {added}")
    out.sort(key=lambda r: -r["moved_um"])
    with open(os.path.join(od, "meanbrain_corrections.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    mv = np.array([r["moved_um"] for r in out])
    fe = np.array([r["fda_equiv_um"] for r in out])
    lines = [f"# Meanbrain landmark corrections vs the {run} prediction", "",
             f"{len(out)} landmarks; moved (meanbrain um): median {np.median(mv):.1f}, mean {mv.mean():.1f}, "
             f"max {mv.max():.1f}; {int((mv < 0.5).sum())} left where predicted. FDA-space equivalent: median "
             f"{np.median(fe):.1f}, mean {fe.mean():.1f} um.", "",
             "Signs: +lateral = away from the midline (midline landmarks: toward the fly's right), +ventral, "
             "+anterior; meanbrain frame first, then the same shift expressed in FDA space.", "",
             "| landmark | FDA point | moved um | lat | ven | ant | FDA-equiv um | lat | ven | ant |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        lines.append(f"| {r['name']} | {r['fda_status']} | {r['moved_um']} | {r['lateral_um']} | {r['ventral_um']} | "
                     f"{r['anterior_um']} | {r['fda_equiv_um']} | {r['fda_lateral_um']} | {r['fda_ventral_um']} | "
                     f"{r['fda_anterior_um']} |")
    lines += ol_rotation(pairs, say)
    open(os.path.join(od, "meanbrain_corrections.md"), "w").write("\n".join(lines) + "\n")
    say(f"corrections: moved median {np.median(mv):.1f} mean {mv.mean():.1f} max {mv.max():.1f} um "
        f"(meanbrain_corrections.md)")


if __name__ == "__main__":
    main()
