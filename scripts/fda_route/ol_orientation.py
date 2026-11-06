"""Optic-lobe orientation of the meanbrain (current route) relative to the FDA, in 3-D, per side.

    python ol_orientation.py --config config_local.json [--run r18_flow5]

For each region, a rigid transform (3 rotations about the region centroid + translation) is found that best maps
the FDA's structure onto the warped meanbrain's. The metric is NCC of the Gaussian gradient magnitude of the
local-normalised images, which is insensitive to inverted contrast, computed inside the region mask.

Search:
  - exhaustive grid over rotations: coronal +/-90 deg in steps of 10, horizontal and sagittal +/-60 deg in steps of
    15; translation 0; every 2nd mask voxel;
  - the 3 best grid points refined (Powell, 6 parameters, every 2nd mask voxel); final NCC on all voxels.

Regions per side (JRC labels, dilated 8 um):
  - LO+LP, LO, LP and MED;
  - control: the central-brain MB lobes + calyx of that side (expected ~0 deg).

Comparisons:
  - FDA space: published FDA vs the meanbrain warped by the run's affine stage only, and by the full run (r18);
  - JRC space: old FDA via BIFROST (a) vs the meanbrain via run + BIFROST (b).

Plus a synthetic check: the FDA rotated by a known rotation must be recovered.

Angles: rotation R of the meanbrain structure relative to the FDA's (where the FDA's directions point in the
meanbrain).
  - coronal    = tilt of the dorsal direction toward lateral (+ = dorsal end swings lateral), in the coronal plane;
  - horizontal = swing of the anterior direction toward lateral (+ = anterior end swings lateral);
  - sagittal   = tilt of the dorsal direction toward anterior (+ = dorsal end tips anterior);
  - total      = the axis-angle magnitude.
Midline regions use the fly's right as "lateral".

Writes <compose_outdir>/ol_orientation/ol_orientation.csv/.md and an overlay figure per side, showing the FDA
gradient edges on the meanbrain before/after undoing the rotation, in three planes.
"""
import argparse
import csv
import itertools
import os
import sys

import ants
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fda_common as F  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REGIONS = {"LO+LP": ["LO", "LP"], "LO": ["LO"], "LP": ["LP"], "MED": ["MED"], "control MB": ["MB_ML", "MB_VL",
                                                                                                "MB_CA", "MB_PED"]}
GRID = (np.arange(-90, 91, 10), np.arange(-60, 61, 15), np.arange(-60, 61, 15))   # coronal, horizontal, sagittal


def rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def R_of(p):
    """p = (coronal: about axis2, horizontal: about axis1, sagittal: about axis0) in degrees."""
    return rot(2, p[0]) @ rot(1, p[1]) @ rot(0, p[2])


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


class Matcher:
    def __init__(self, Fg, Mg, mask):
        self.X = np.argwhere(mask).astype(np.float64)
        self.c = self.X.mean(0)
        self.f = Fg[mask]
        self.Mg = Mg
        self.sub = (np.argwhere(mask) % 2 == 0).all(1)

    def score(self, p, t=(0, 0, 0), sub=False):
        X = self.X[self.sub] if sub else self.X
        f = self.f[self.sub] if sub else self.f
        Y = self.c + (X - self.c) @ R_of(p).T + np.asarray(t)
        return ncc(f, ndi.map_coordinates(self.Mg, Y.T, order=1, mode="constant", cval=0.0))

    def search(self):
        grid = []
        for p in itertools.product(*GRID):
            grid.append((self.score(p, sub=True), p))
        grid.sort(key=lambda g: -g[0])
        best = None
        for s0, p0 in grid[:3]:
            r = minimize(lambda q: -self.score(q[:3], q[3:], sub=True), np.r_[p0, 0, 0, 0], method="Powell",
                         options={"xtol": 0.2, "ftol": 1e-4, "maxfev": 500})
            if best is None or -r.fun > best[0]:
                best = (-r.fun, r.x)
        return (self.score(best[1][:3], best[1][3:]), best[1]), self.score((0, 0, 0)), grid[0]


def anat_angles(R, side):
    lat = np.array([1.0, 0, 0]) if side == "L" else np.array([-1.0, 0, 0])   # axis0 -> fly's left
    dor, ant = np.array([0, -1.0, 0]), np.array([0, 0, -1.0])
    Rd, Ra = R @ dor, R @ ant
    cor = np.degrees(np.arctan2(Rd @ lat, Rd @ dor))
    hor = np.degrees(np.arctan2(Ra @ lat, Ra @ ant))
    sag = np.degrees(np.arctan2(Rd @ ant, Rd @ dor))
    tot = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return round(float(cor), 1), round(float(hor), 1), round(float(sag), 1), round(float(tot), 1)


def region_mask(lab, ids, bases, side):
    m = np.isin(lab, [ids[f"{b}_{side}"] for b in bases])
    return ndi.binary_dilation(m, iterations=4) if m.any() else m


def figure(fixed, moving, mask, p, t, title, png):
    """Three orthogonal planes through the region centroid: meanbrain with FDA edges, before and after undoing R."""
    X = np.argwhere(mask)
    c = X.mean(0)
    lo, hi = X.min(0), X.max(0) + 1
    R = R_of(p)
    # resample the meanbrain into the FDA frame with the rigid transform: moving(c + R (x - c) + t)
    idx = np.indices(fixed.shape).reshape(3, -1).T.astype(np.float64)
    sel = np.all((idx >= lo - 6) & (idx < hi + 6), 1)
    Y = c + (idx[sel] - c) @ R.T + t
    unrot = np.zeros(fixed.shape, np.float32)
    unrot.reshape(-1)[sel] = ndi.map_coordinates(moving, Y.T, order=1, mode="constant")
    edges = F.gradmag(fixed, 1.0)
    ci = np.rint(c).astype(int)
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for row, (img, lab_) in enumerate(((moving, "meanbrain as warped"), (unrot, "after undoing the fitted rotation"))):
        for col, (ax_, name) in enumerate(((2, "coronal"), (1, "horizontal"), (0, "sagittal"))):
            sl = [slice(max(int(l) - 6, 0), int(h) + 6) for l, h in zip(lo, hi)]
            sl[ax_] = ci[ax_]
            im2 = img[tuple(sl)].astype(np.float32)
            e2 = edges[tuple(sl)]
            v = im2[im2 > 0]
            lo_, hi_ = (np.percentile(v, (1, 99.5)) if v.size else (0, 1))
            ax = axs[row, col]
            ax.imshow(np.clip((im2 - lo_) / (hi_ - lo_ + 1e-9), 0, 1).T, cmap="gray", origin="upper")
            ax.contour(e2.T, levels=[np.percentile(e2, 85)], colors="orange", linewidths=0.5)
            ax.set_title(f"{lab_}: {name}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title + "  (orange = FDA gradient edges)", fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    cfg = F.load_config(a.config)
    base = os.path.dirname(os.path.abspath(a.config))
    absp = lambda k: os.path.normpath(os.path.join(base, cfg[k]))  # noqa: E731
    run = a.run or cfg["fda_route_run"]
    out = os.path.join(absp("compose_outdir"), "ol_orientation")
    os.makedirs(out, exist_ok=True)
    ids = F.label_ids(cfg)
    rd = os.path.join(cfg["outdir"], run)
    lab_fda = np.rint(ants.image_read(os.path.join(absp("landmarks_outdir"), "fda_jrc_labels_display.nii.gz"))
                      .numpy()).astype(int)
    lab_jrc = np.rint(ants.image_read(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz")).numpy()).astype(int)
    fda = F.fda_2um(cfg).numpy()
    comps = [
        ("FDA space", f"{run} affine stage only", fda, ants.image_read(os.path.join(rd, "meanbrain_raw_in_fda_affine.nii.gz")).numpy(), lab_fda),
        ("FDA space", f"{run} full", fda, ants.image_read(os.path.join(rd, "meanbrain_depthnorm_in_fda.nii.gz")).numpy(), lab_fda),
        ("JRC space", f"(a) old FDA vs (b) meanbrain via {run} + BIFROST",
         ants.image_read(absp("old_fda_in_jrc")).numpy(),
         ants.image_read(os.path.join(absp("compose_outdir"), f"meanbrain_depthnorm_in_jrc_via_fda_{run}.nii.gz")).numpy(),
         lab_jrc),
    ]
    rows = []

    def run_one(space, comp, Fg, Mg, lab, reg, side, fixed=None, moving=None, png=None):
        m = region_mask(lab, ids, REGIONS[reg], side)
        mt = Matcher(Fg, Mg, m)
        (sb, x), s0, (sg, pg) = mt.search()
        R = R_of(x[:3])
        cor, hor, sag, tot = anat_angles(R, side)
        t_um = x[3:] * 2.0
        r = {"space": space, "comparison": comp, "region": reg, "side": side, "coronal_deg": cor,
             "horizontal_deg": hor, "sagittal_deg": sag, "total_deg": tot,
             "translation_um": round(float(np.linalg.norm(t_um)), 1), "ncc_at_identity": round(s0, 3),
             "ncc_best": round(sb, 3), "grid_best": "/".join(str(int(v)) for v in pg)}
        rows.append(r)
        print(f"{space:9s} | {comp:42s} | {reg:10s} {side}: cor {cor:+6.1f} hor {hor:+6.1f} sag {sag:+6.1f} "
              f"total {tot:5.1f} deg, t {r['translation_um']:5.1f} um; NCC {s0:.3f} -> {sb:.3f}", flush=True)
        if png is not None:
            figure(fixed, moving, m, x[:3], x[3:], f"{space}, {comp}, {reg} {side}: cor {cor:+.0f}, hor {hor:+.0f}, "
                   f"sag {sag:+.0f}, total {tot:.0f} deg", png)
        return x

    # synthetic check: FDA rotated by a known rotation about the LO+LP (L) centroid must be recovered
    Ff = F.gradmag(fda, 1.0)
    m = region_mask(lab_fda, ids, ["LO", "LP"], "L")
    c = np.argwhere(m).mean(0)
    p_true, t_true = np.array([40.0, -15.0, 10.0]), np.array([3.0, -2.0, 1.0])
    idx = np.indices(fda.shape).reshape(3, -1).T.astype(np.float64)
    # synthetic meanbrain whose structure is R_true applied to the FDA: Ms(c + R (x - c) + t) = FDA(x)
    Rt = R_of(p_true)
    src = c + (idx - c - t_true) @ Rt          # = R^-1 (y - c - t) + c for row vectors
    Ms = ndi.map_coordinates(fda, src.T, order=1, mode="constant").reshape(fda.shape)
    x = run_one("synthetic", f"FDA rotated by cor/hor/sag-axis params {p_true.tolist()}", Ff, F.gradmag(Ms, 1.0),
                lab_fda, "LO+LP", "L")
    print(f"   synthetic: true params {p_true} t {t_true} -> fitted {np.round(x[:3], 1)} t {np.round(x[3:], 1)}; "
          f"true anat angles {anat_angles(Rt, 'L')}")
    for space, comp, fixed, moving, lab in comps:
        Fg, Mg = F.gradmag(fixed, 1.0), F.gradmag(moving, 0.5)
        for side in "LR":
            for reg in REGIONS:
                png = (os.path.join(out, f"ol_{space.split()[0]}_{comp.split()[1] if space.startswith('FDA') else 'jrc'}_"
                                         f"{side}.png") if reg == "LO+LP" else None)
                run_one(space, comp, Fg, Mg, lab, reg, side, fixed, moving, png)
    with open(os.path.join(out, "ol_orientation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    open(os.path.join(out, "ol_orientation.md"), "w").write("\n".join(md) + "\n")
    print("written to", out)


if __name__ == "__main__":
    main()
