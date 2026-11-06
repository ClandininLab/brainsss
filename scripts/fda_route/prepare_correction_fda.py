"""Landmark CORRECTION workflow, step 1 (meanbrain <-> FDA): automatic FDA landmarks and predicted meanbrain points.

    python prepare_correction_fda.py --config config_local.json [--run r18_flow5]

Instead of clicking both images, the FDA side is computed and the meanbrain side is pre-placed by the current best
route. You only drag the meanbrain points that are wrong; how far you move them is the route's error.

1. FDA side, automatic: the JRC2018F neuropil labels pulled into FDA space through the published BIFROST bridge
   (<bifrost_fwd_check>/jrc_labels_in_fda_space_1um.nii.gz, 1 um grid, ITK physical = FDA um) give each landmark as a
   label centroid, a label extreme point (mean of the label voxels within 2 um of the extreme along a direction) or a
   junction. Every label is reduced to its largest connected component first. Status per landmark:
     auto         well defined by the labels (AL / MB calyx / EB / MED centroids, MB alpha tip, MB heel (peduncle
                  voxels touching the lobes), MB ML midpoint, FB dorsal midpoint, PB lateral ends, LO / LP corners)
     provisional  computed, but not what the label strictly defines: MB_beta_tip (the medial extreme of MB_ML, which
                  merges beta, beta' and gamma), EB_ring / FB_dot (no label: detected in the FDA image as the
                  strongest |LoG| blob within 15 um of the zoom-check position, in the plane where the EB / FB label
                  is largest); check these in the FDA (slicer_fda_reference.py)
     manual       not derivable: MB_gamma_tip (the gamma lobe is not separated from beta in the JRC labels) and any
                  detection that hit its search limit; click in both images or leave out
2. Meanbrain side, predicted: each FDA point mapped to the meanbrain by the sweep run (default cfg fda_route_run,
   r18: tl = [syn_1Warp, affine_stage]) through its coordinate map; saved as Slicer markups in the meanbrain display
   space (meanbrain_2um_display.nii.gz), names as in landmarks_template_fda.csv.
3. Helpers: JRC labels in the meanbrain predicted by the same route (each meanbrain voxel -> FDA point -> label,
   nearest) and the JRC labels on the FDA display grid, a Slicer colour table, and two Slicer loader scripts.

Writes into <landmarks_outdir>/:
  fda_landmarks_auto.csv               name, status, method, fda_x/_y/_z (FDA um), notes
  fda_landmarks_auto.mrk.json          the same in the FDA display space (for checking; LPS)
  meanbrain_landmarks_predicted.csv    name, status, fda_x/_y/_z, mb_pred_x/_y/_z (meanbrain um), in_brain
  meanbrain_landmarks_predicted.mrk.json
  meanbrain_jrc_labels_predicted_<run>.nii.gz   (meanbrain display grid)   fda_jrc_labels_display.nii.gz
  jrc_labels.ctbl                      Slicer colour table (JRC neuropil names)
  <run>_mb_to_fda_map_um.npy           meanbrain voxel -> FDA um under the route (NaN outside), for the corrections table
  slicer_check_meanbrain.py            Slicer: meanbrain display + predicted points + label outlines (30%)
  slicer_fda_reference.py              Slicer: FDA display + automatic FDA points + label outlines (reference)
  SLICER_CORRECTION.md                 instructions (copy of scripts/fda_route/SLICER_CORRECTION.md)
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
import fda_common as F  # noqa: E402
import compose_fda_route as CF  # noqa: E402
import zoom_rings as ZR  # noqa: E402

# FDA um axes: axis0 -> fly's left, axis1 -> ventral, axis2 -> posterior
E0, E1, E2 = np.eye(3)
VENTRAL, DORSAL, ANTERIOR, POSTERIOR = E1, -E1, -E2, E2


def medial(side):
    return -E0 if side == "L" else E0


def lateral(side):
    return -medial(side)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# --------------------------------------------------------------------------- label geometry
class Labels:
    def __init__(self, path, ids):
        im = nib.load(path)
        self.L = np.asarray(im.dataobj).astype(np.int32)
        self.to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine        # voxel -> ITK physical (= FDA um)
        A = self.to_um[:3, :3]
        if not np.allclose(A, np.diag(np.diag(A))) or np.any(np.diag(A) <= 0):
            raise RuntimeError(f"unexpected label-grid affine {self.to_um}")
        self.sp = np.diag(A)
        self.lo = self.to_um[:3, 3]
        self.ids = ids
        self.objs = ndi.find_objects(self.L)
        self._cache = {}

    def mask(self, name):
        """Largest connected component of the label, as (bool crop, crop origin voxel)."""
        lid = self.ids[name]
        sl = self.objs[lid - 1]
        m = self.L[sl] == lid
        cc, n = ndi.label(m)
        if n > 1:
            m = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        return m, np.array([s.start for s in sl])

    def pts(self, name):
        if name not in self._cache:
            m, o = self.mask(name)
            self._cache[name] = self.lo + (np.argwhere(m) + o) * self.sp
        return self._cache[name]

    def centroid(self, name):
        return self.pts(name).mean(0)

    def extreme(self, name, d, slab=2.0, X=None):
        X = self.pts(name) if X is None else X
        s = X @ unit(d)
        return X[s >= s.max() - slab].mean(0)

    def junction(self, a, bs, dist=2.0):
        """Centroid of the voxels of label a within `dist` um of any label in bs."""
        Xa = self.pts(a)
        Xb = np.vstack([self.pts(b) for b in bs])
        lo = np.minimum(Xa.min(0), Xb.min(0)) - 4
        hi = np.maximum(Xa.max(0), Xb.max(0)) + 4
        shp = np.ceil((hi - lo) / self.sp).astype(int) + 1
        mb = np.zeros(shp, bool)
        mb[tuple(np.rint((Xb - lo) / self.sp).astype(int).T)] = True
        dt = ndi.distance_transform_edt(~mb, sampling=self.sp)
        da = dt[tuple(np.rint((Xa - lo) / self.sp).astype(int).T)]
        sel = da <= dist
        if sel.sum() < 5:
            sel = da <= np.sort(da)[min(49, len(da) - 1)]
        return Xa[sel].mean(0), int(sel.sum())


def nearest_point(X, p):
    return X[np.argmin(np.linalg.norm(X - p, axis=1))]


def dv_axis(X):
    """Unit first principal axis of X, signed to point ventrally; it must be mostly dorso-ventral (named ends)."""
    c = X.mean(0)
    w, v = np.linalg.eigh(np.cov((X - c).T))
    a = v[:, -1] * np.sign(v[1, -1])
    if abs(a[1]) < max(abs(a[0]), abs(a[2])):
        raise RuntimeError(f"long axis {a.round(2)} is not mostly dorso-ventral: dorsal/ventral names would be wrong")
    return a, float(np.sqrt(w[-1]))


def axis_ends(X, slab=2.0):
    """(dorsal end, ventral end) of the long axis: mean of the points within slab um of each PC1 extreme."""
    a, _ = dv_axis(X)
    s = X @ a
    return X[s <= s.min() + slab].mean(0), X[s >= s.max() - slab].mean(0), a


def gap_band(lab, la, lb, maxd=8.0):
    """Mid-surface of the gap between labels la and lb: points (1 um grid) about equidistant from both
    (|d_a - d_b| <= 1 um) and within maxd um of each. This is the LO-LP dark band; the labels barely touch."""
    Xa, Xb = lab.pts(la), lab.pts(lb)
    lo = np.minimum(Xa.min(0), Xb.min(0)) - maxd
    hi = np.maximum(Xa.max(0), Xb.max(0)) + maxd
    shp = np.ceil((hi - lo) / lab.sp).astype(int) + 1
    da, db = (ndi.distance_transform_edt(~_raster(X, lo, lab.sp, shp), sampling=lab.sp) for X in (Xa, Xb))
    sel = (np.abs(da - db) <= 1.0) & (da <= maxd) & (db <= maxd)
    return lo + np.argwhere(sel) * lab.sp


def _raster(X, lo, sp, shp):
    m = np.zeros(shp, bool)
    m[tuple(np.rint((X - lo) / sp).astype(int).T)] = True
    return m


def band_points(B, slab=2.0):
    """Dorsal end, middle, ventral end of a band point cloud along its long axis (each snapped onto the band)."""
    a, _ = dv_axis(B)
    s = B @ a
    dors = nearest_point(B, B[s <= s.min() + slab].mean(0))
    ven = nearest_point(B, B[s >= s.max() - slab].mean(0))
    mid = nearest_point(B, B[np.abs(s - np.median(s)) <= slab].mean(0))
    return dors, mid, ven, a


def fda_landmarks(lab, fda_arr, template_names):
    """-> {name: (status, method, xyz um or None, notes)}"""
    out = {}
    mid_x = (lab.centroid("EB")[0] + lab.centroid("PB")[0]) / 2      # FDA midline (axis0)

    def put(nm, status, method, p, notes=""):
        out[nm] = (status, method, None if p is None else np.asarray(p, float), notes)

    for s in "LR":
        put(f"AL_{s}", "auto", f"centroid AL_{s}", lab.centroid(f"AL_{s}"))
        put(f"MB_calyx_{s}", "auto", f"centroid MB_CA_{s}", lab.centroid(f"MB_CA_{s}"))
        put(f"MB_alpha_tip_{s}", "auto", f"dorsal extreme of MB_VL_{s}", lab.extreme(f"MB_VL_{s}", DORSAL))
        Xml = lab.pts(f"MB_ML_{s}")
        own = Xml[(Xml[:, 0] >= mid_x) if s == "L" else (Xml[:, 0] <= mid_x)]
        tip = lab.extreme(f"MB_ML_{s}", medial(s), X=own)
        put(f"MB_beta_tip_{s}", "provisional", f"medial extreme of MB_ML_{s} (own side of the midline)", tip,
            "MB_ML merges beta, beta' and gamma, and the two ML labels meet at the midline: the medial extreme may "
            "be the gamma tip; check in the FDA")
        heel, nv = lab.junction(f"MB_PED_{s}", [f"MB_VL_{s}", f"MB_ML_{s}"])
        put(f"MB_heel_{s}", "auto", f"MB_PED_{s} voxels within 2 um of MB_VL/MB_ML ({nv} voxels), centroid", heel)
        put(f"MB_ML_mid_{s}", "auto", f"MB_ML_{s} voxel nearest the midpoint of heel and ML medial extreme",
            nearest_point(lab.pts(f"MB_ML_{s}"), (heel + tip) / 2))
        put(f"MB_gamma_tip_{s}", "manual", "not derivable (gamma lobe not separated in the JRC labels)", None)
        put(f"PB_end_{s}", "auto", f"lateral extreme of PB toward the fly's {'left' if s == 'L' else 'right'}",
            lab.extreme("PB", lateral(s)))
        put(f"MED_centre_{s}", "auto", f"centroid MED_{s}", lab.centroid(f"MED_{s}"))
        put(f"LO_antventral_{s}", "auto", f"extreme of LO_{s} along anterior+ventral", lab.extreme(f"LO_{s}",
                                                                                                VENTRAL + ANTERIOR))
        put(f"LP_medpost_{s}", "auto", f"extreme of LP_{s} along medial+posterior", lab.extreme(f"LP_{s}",
                                                                                              medial(s) + POSTERIOR))
        for reg in ("LP", "LO"):
            d_, v_, ax = axis_ends(lab.pts(f"{reg}_{s}"))
            m = f"{reg}_{s} long axis (PCA, {np.round(ax, 2).tolist()} in left/ventral/posterior), mean of the 2 um end slab"
            put(f"{reg}_end_dorsal_{s}", "auto", "dorsal end of " + m, d_)
            put(f"{reg}_end_ventral_{s}", "auto", "ventral end of " + m, v_)
        put(f"MED_edge_dorsal_{s}", "auto", f"dorsal extreme of MED_{s}", lab.extreme(f"MED_{s}", DORSAL))
        B = gap_band(lab, f"LO_{s}", f"LP_{s}")
        bd, bm, bv, ax = band_points(B)
        m = (f"LO_{s}/LP_{s} gap mid-surface ({len(B)} points equidistant within 8 um), long axis "
             f"{np.round(ax, 2).tolist()}")
        put(f"LOLP_band_dorsal_{s}", "auto", "dorsal end of " + m, bd)
        put(f"LOLP_band_mid_{s}", "auto", "middle of " + m, bm)
        put(f"LOLP_band_ventral_{s}", "auto", "ventral end of " + m, bv)
    put("EB", "auto", "centroid EB", lab.centroid("EB"))
    Xfb = lab.pts("FB")
    cfb = Xfb.mean(0)
    put("FB_dorsal_mid", "auto", "dorsal extreme of the FB voxels within 4 um of the FB centroid (axis0)",
        lab.extreme("FB", DORSAL, X=Xfb[np.abs(Xfb[:, 0] - cfb[0]) <= 4.0]))
    # image-detected structures (no label): plane where the EB / FB label is largest, |LoG| blob near the zoom guess
    planes = {}
    for ref in ("EB", "FB"):
        X = lab.pts(ref)
        zz, cnt = np.unique(np.rint(X[:, 2] / 2.0).astype(int), return_counts=True)
        planes[ref] = int(zz[np.argmax(cnt)])
    for feat, s, guess, _ in ZR.FEATURES:
        ref = "EB" if feat == "EB_ring" else "FB"
        z = planes[ref]
        c, pol, lim = ZR.detect(fda_arr, z, ZR.to_array(*guess), ZR.R_NEAR)
        p = np.array([c[0] * 2.0, c[1] * 2.0, z * 2.0])
        method = (f"|LoG| blob ({pol}) in FDA plane {z} (largest {ref} plane), within 15 um of the zoom-check "
                  f"position")
        if lim:
            put(f"{feat}_{s}", "manual", method + ": NOT FOUND (search limit)", None)
        else:
            put(f"{feat}_{s}", "provisional", method, p, "image-detected, not label-defined; check in the FDA")
    missing = [nm for nm in template_names if nm not in out]
    if missing:
        raise RuntimeError(f"no rule for template landmarks {missing}")
    return out, planes


# --------------------------------------------------------------------------- Slicer files
def markups_json(points, A_ras, sp, name, locked=False):
    """points: {label: um (header-stripped)} -> Slicer markups dict (LPS) in the display space with RAS affine A."""
    cps = []
    for i, (nm, p) in enumerate(points.items()):
        ras = (A_ras @ np.r_[np.asarray(p) / sp, 1.0])[:3]
        cps.append({"id": str(i + 1), "label": nm, "description": "", "associatedNodeID": "",
                    "position": (ras * [-1, -1, 1]).round(3).tolist(),
                    "orientation": [-1.0, -0.0, -0.0, -0.0, -1.0, -0.0, 0.0, 0.0, 1.0],
                    "selected": True, "locked": locked, "visibility": True, "positionStatus": "defined"})
    return {"@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/"
                       "Schema/markups-schema-v1.0.3.json#",
            "markups": [{"type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm", "locked": False,
                         "labelFormat": "%N-%d", "controlPoints": cps}]}


def colour_table(path, names):
    import matplotlib
    cm = matplotlib.colormaps["tab20"]
    with open(path, "w") as f:
        f.write("# JRC2018F neuropil labels\n0 background 0 0 0 0\n")
        for i, (lid, nm) in enumerate(sorted(names.items())):
            r, g, b, _ = cm(i % 20)
            f.write(f"{lid} {nm} {int(r * 255)} {int(g * 255)} {int(b * 255)} 255\n")


SLICER_SCRIPT = '''"""3D Slicer loader ({what}). Run in Slicer's Python console:
    exec(open(r"{self}").read())
or start Slicer with:  Slicer --python-script "{self}"
"""
import slicer
D = r"{d}"
vol = slicer.util.loadVolume(D + "/{image}")
{extra}ct = slicer.util.loadColorTable(D + "/jrc_labels.ctbl")
lab = slicer.util.loadLabelVolume(D + "/{labels}")
lab.SetName("{labels_name}")
lab.GetDisplayNode().SetAndObserveColorNodeID(ct.GetID())
pts = slicer.util.loadMarkups(D + "/{points}")
pts.SetName("{points_name}")
dn = pts.GetDisplayNode()
dn.SetTextScale(3.0)
dn.SetGlyphScale(2.0)
dn.SetSelectedColor(1.0, 1.0, 0.0)
slicer.util.setSliceViewerLayers(background=vol, label=lab, labelOpacity=0.3, fit=True)
lm = slicer.app.layoutManager()
for v in ("Red", "Yellow", "Green"):
    lm.sliceWidget(v).mrmlSliceNode().SetUseLabelOutline(True)
try:
    slicer.modules.markups.logic().SetActiveList(pts)
except AttributeError:
    slicer.modules.markups.logic().SetActiveListID(pts)
slicer.util.selectModule("Markups")
print("loaded {what}: %d points in '%s'" % (pts.GetNumberOfControlPoints(), pts.GetName()))
'''


def write_slicer_script(path, d, what, image, labels, labels_name, points, points_name, extra=""):
    with open(path, "w") as f:
        f.write(SLICER_SCRIPT.format(what=what, self=path, d=d, image=image, labels=labels, labels_name=labels_name,
                                     points=points, points_name=points_name, extra=extra))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="sweep run giving the current best route (default cfg fda_route_run)")
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    absp = lambda k: os.path.normpath(os.path.join(base, cfg[k]))  # noqa: E731
    d = absp("landmarks_outdir")
    o = lambda n: os.path.join(d, n)  # noqa: E731
    run = a.run or cfg["fda_route_run"]
    info = json.load(open(o("display_images.json")))
    template = list(csv.DictReader(open(o("landmarks_template_fda.csv"))))
    tnames = [r["name"] for r in template]
    ids = F.label_ids(cfg)
    names = {v: k for k, v in ids.items()}

    # ---- 1. FDA landmarks from the labels in FDA space
    lab = Labels(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um.nii.gz"), ids)
    fda = F.fda_2um(cfg)
    fa = fda.numpy()
    auto, planes = fda_landmarks(lab, fa, tnames)
    # sanity: label-derived points must sit on FDA signal (sample the FDA 2 um image)
    fmask = F.fda_mask(cfg).numpy() > 0
    with open(o("fda_landmarks_auto.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "status", "method", "fda_x", "fda_y", "fda_z", "in_fda_mask", "notes"])
        for nm in tnames:
            st, meth, p, notes = auto[nm]
            inm = "" if p is None else bool(CF.sample(fmask.astype(np.float32), p[None], 2.0, order=0)[0] > 0)
            w.writerow([nm, st, meth] + ([""] * 3 if p is None else [f"{v:.2f}" for v in p]) + [inm, notes])
            print(f"{nm:16s} {st:11s} {'' if p is None else np.round(p, 1)}  {'' if inm in ('', True) else 'OUTSIDE FDA MASK'}")
    fpts = {nm: v[2] for nm, v in auto.items() if v[2] is not None}
    json.dump(markups_json({nm: fpts[nm] for nm in tnames if nm in fpts}, np.array(info["fda"]["affine_ras"]), 2.0,
                           "fda_landmarks_auto"), open(o("fda_landmarks_auto.mrk.json"), "w"), indent=1)

    # ---- 2. predicted meanbrain points through the route
    rd = os.path.join(cfg["outdir"], run)
    raw = ants.image_read(F.bridge(cfg, "meanbrain_2um_stripped.nii.gz"))
    warp, aff = os.path.join(rd, "syn_1Warp.nii.gz"), os.path.join(rd, "affine_stage.mat")
    iwarp = os.path.join(rd, "syn_1InverseWarp.nii.gz")
    f2m, f2m_ok = CF.warp_coords(fda, raw, [warp, aff])
    m2f, m2f_ok = CF.warp_coords(raw, fda, [aff, iwarp], inv=[True, False])
    brain = ants.image_read(F.bridge(cfg, "meanbrain_brainmask_2um_withOL.nii.gz")).numpy() > 0
    names_p = [nm for nm in tnames if nm in fpts]
    P = np.array([fpts[nm] for nm in names_p])
    Mp = np.stack([CF.sample(f2m[..., k], P, 2.0) for k in range(3)], 1)
    okp = CF.sample(f2m_ok.astype(np.float32), P, 2.0, order=0) > 0
    inb = CF.sample(brain.astype(np.float32), Mp, 2.0, order=0) > 0
    back = np.stack([CF.sample(m2f[..., k], Mp, 2.0) for k in range(3)], 1)
    rt = np.linalg.norm(back - P, axis=1)
    with open(o("meanbrain_landmarks_predicted.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "status", "fda_x", "fda_y", "fda_z", "mb_pred_x", "mb_pred_y", "mb_pred_z", "map_valid",
                    "in_brain", "roundtrip_um", "route"])
        for nm, p, m, ok, ib, r in zip(names_p, P, Mp, okp, inb, rt):
            w.writerow([nm, auto[nm][0]] + [f"{v:.2f}" for v in p] + [f"{v:.2f}" for v in m] +
                       [bool(ok), bool(ib), f"{r:.2f}", run])
    json.dump(markups_json(dict(zip(names_p, Mp)), np.array(info["mb"]["affine_ras"]), 2.0,
                           "meanbrain_landmarks_predicted"), open(o("meanbrain_landmarks_predicted.mrk.json"), "w"),
              indent=1)
    mp = np.where(m2f_ok[..., None], m2f, np.nan).astype(np.float32)
    np.save(o(f"{run}_mb_to_fda_map_um.npy"), mp)

    # ---- 3. helper label maps + colour table + Slicer scripts
    def labels_at(Q):
        return ndi.map_coordinates(lab.L, ((Q - lab.lo) / lab.sp).reshape(-1, 3).T, order=0, mode="constant",
                                   cval=0).reshape(Q.shape[:-1])
    Lmb = np.where(m2f_ok, labels_at(m2f), 0).astype(np.uint16)
    Lf = labels_at(np.moveaxis(np.indices(fa.shape).astype(np.float32) * 2.0, 0, -1)).astype(np.uint16)
    for arr, key, fn in ((Lmb, "mb", f"meanbrain_jrc_labels_predicted_{run}.nii.gz"),
                         (Lf, "fda", "fda_jrc_labels_display.nii.gz")):
        A = np.array(info[key]["affine_ras"])
        im = nib.Nifti1Image(arr, A)
        im.set_qform(A, code=1)
        im.set_sform(A, code=1)
        nib.save(im, o(fn))
    colour_table(o("jrc_labels.ctbl"), names)
    write_slicer_script(o("slicer_check_meanbrain.py"), d, "meanbrain check", info["mb"]["file"],
                        f"meanbrain_jrc_labels_predicted_{run}.nii.gz", f"JRC_labels_predicted_{run}",
                        "meanbrain_landmarks_predicted.mrk.json", "meanbrain_landmarks_corrected",
                        extra=f'raw = slicer.util.loadVolume(D + "/{info["mb_raw"]["file"]}")  '
                              f'# raw intensities, select as background to compare\n')
    write_slicer_script(o("slicer_fda_reference.py"), d, "FDA reference", info["fda"]["file"],
                        "fda_jrc_labels_display.nii.gz", "JRC_labels_in_FDA", "fda_landmarks_auto.mrk.json",
                        "fda_landmarks_checked")
    shutil.copy(os.path.join(HERE, "SLICER_CORRECTION.md"), o("SLICER_CORRECTION.md"))

    st = [auto[nm][0] for nm in tnames]
    print(f"\nFDA landmarks: {st.count('auto')} auto, {st.count('provisional')} provisional, "
          f"{st.count('manual')} manual ({', '.join(nm for nm in tnames if auto[nm][0] == 'manual')})")
    print(f"planes (2 um): largest EB {planes['EB']}, largest FB {planes['FB']}")
    print(f"predicted meanbrain points ({run}): {len(names_p)}; map valid {okp.sum()}/{len(okp)}; in brain mask "
          f"{inb.sum()}/{len(inb)}; FDA->mb->FDA round trip median {np.median(rt):.2f} max {rt.max():.2f} um")
    for nm, ib, ok in zip(names_p, inb, okp):
        if not (ib and ok):
            print(f"  WARNING {nm}: map valid {ok}, in brain {ib}")
    print(f"written to {d}")


if __name__ == "__main__":
    main()
