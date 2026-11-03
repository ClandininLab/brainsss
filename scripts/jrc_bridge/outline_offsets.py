"""Residual offset between each template's own structures and the JRC2018F regions, old FDA (luke, affine-only
bridge) vs new template (chosen bridge), measured image-to-image in JRC space.

    python outline_offsets.py --config config_local.json [--run <step-4 run>] [--search-um 16]

Method: the JRC labels are defined on the JRC2018F image, so a label offset = the offset between the warped
template and JRC2018F around that region. For each region (and side) a patch = the region's bounding box padded
by `pad` voxels is cut from JRC2018F; the warped template is shifted by integer voxels (+/- search) and the shift
maximising the normalised cross-correlation (NCC) is the offset. Both images are locally normalised (I / Gaussian
(I, 30 um)); JRC2018F (ex vivo, sharper) is blurred with sigma_jrc voxels toward in-vivo resolution.
Estimates: 3D per region, plus 2D in-plane at 5 coronal planes. Sensitivity: pad in {5, 10} voxels x sigma_jrc in
{1.0, 1.5}. Offsets are anatomical um: +lateral (midline regions: + = toward the fly's right), +ventral, +anterior;
they say where the template's structure lies relative to the JRC outline. 'at_edge' = best shift on the search
border (no optimum inside the window). Cross-modality (in vivo vs ex vivo nc82) can bias absolute offsets the
same way for both templates, so compare new against old.
(An earlier version shifted the pulled-back outline over the template's own gradient / contrast; it locked onto
the strongest nearby edge, e.g. the dorsal brain surface, even for well-placed outlines, and was dropped.)
Outputs: outline_offsets.csv (all estimates), outline_offsets_summary.csv (median over sensitivity variants),
outline_offsets_MB.png/.pdf (JRC space, EB/FB level: JRC2018F, old FDA, new template with the JRC MB outlines,
and the outline moved by the 2D offset).
"""
import argparse
import csv
import itertools
import os
import sys

import ants
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from slide_figure import tags  # noqa: E402

REGIONS = {"MB_VL": ["MB_VL"], "MB_ML": ["MB_ML"], "MB_PED": ["MB_PED"], "MB lobes": ["MB_VL", "MB_ML", "MB_PED"],
           "AL": ["AL"], "EB": ["EB"], "FB": ["FB"]}
MIDLINE = {"EB", "FB"}
VARIANTS = [(5, 1.0), (10, 1.0), (5, 1.5), (10, 1.5)]   # (pad voxels, JRC blur sigma voxels)


def norm(a, sigma):
    a = ndi.gaussian_filter(np.clip(a.astype(np.float32), 0, None), sigma)
    return a / (ndi.gaussian_filter(a, 15.0) + 1e-3 * a.max())       # 15 vox = 30 um local normalisation


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def best_shift(J, T, sel, R):
    """sel: slices (2D or 3D) of the JRC patch. Returns best shift (vox), NCC at 0, NCC best."""
    rng = range(-R, R + 1)
    ref = J[sel]
    best, bs, n0 = -2.0, None, None
    for s in itertools.product(*([rng] * len(sel))):
        v = ncc(ref, T[tuple(slice(sl.start + o, sl.stop + o) for sl, o in zip(sel, s))])
        if not any(s):
            n0 = v
        if v > best:
            best, bs = v, s
    return np.array(bs), n0, best


def anat(s_vox, side, sp=2.0):
    """JRC axes: axis0 -> fly's left, axis1 -> ventral, axis2 -> posterior."""
    d = np.zeros(3)
    d[:len(s_vox)] = np.asarray(s_vox) * sp
    toward_left = d[0]
    lateral = toward_left if side == "L" else -toward_left           # R side and midline: + = toward the right
    return round(float(lateral), 1), round(float(d[1]), 1), round(float(-d[2]), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--search-um", type=float, default=16.0)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    a.run = a.run or C.chosen_run(out)
    o = lambda n: os.path.join(out, n)  # noqa: E731
    inv = {r["name"]: int(r["id"]) for r in csv.DictReader(open(o("jrc2018f_neuropil_label_names.csv")))}
    rd = lambda n: ants.image_read(o(n)).numpy()  # noqa: E731
    jrc = rd("jrc2018f_2um_stripped.nii.gz")
    lab = np.rint(rd("jrc2018f_neuropil_labels_2um.nii.gz")).astype(np.int32)
    raw = {"old": rd("old_fda_in_jrc_2um_stripped.nii.gz"), "new": rd(f"meanbrain_raw_in_jrc_syn_{a.run}.nii.gz")}
    T = {k: norm(v, 0.5) for k, v in raw.items()}
    R = int(round(a.search_um / 2.0))
    rows = []
    for pad, sj in VARIANTS:
        J = norm(jrc, sj)
        for reg, bases in REGIONS.items():
            for side in (("M",) if reg in MIDLINE else ("L", "R")):
                m = np.isin(lab, [inv[b if side == "M" else f"{b}_{side}"] for b in bases])
                idx = np.argwhere(m)
                lo = np.maximum(idx.min(0) - pad, R)
                hi = np.minimum(idx.max(0) + pad + 1, np.array(m.shape) - R)
                sel3 = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
                zs = np.nonzero(m.any((0, 1)))[0]
                planes = sorted(set(int(round(np.percentile(zs, p))) for p in (15, 32, 50, 68, 85)))
                for tpl in ("old", "new"):
                    ests = [("3D", sel3)] + [(f"z{z}", (sel3[0], sel3[1], z)) for z in planes]
                    for plane, sel in ests:
                        if plane == "3D":
                            s, n0, nb = best_shift(J, T[tpl], sel, R)
                        else:
                            z = sel[2]
                            s, n0, nb = best_shift(J[:, :, z], T[tpl][:, :, z], sel[:2], R)
                        lat, ven, ant = anat(s, side)
                        rows.append({"template": tpl, "region": reg, "side": side, "plane": plane, "pad_vox": pad,
                                     "jrc_sigma_vox": sj, "lateral_um": lat, "ventral_um": ven, "anterior_um": ant,
                                     "dist_um": round(float(np.linalg.norm(s * 2.0)), 1), "ncc_at_0": round(n0, 3),
                                     "ncc_best": round(nb, 3), "at_edge": bool(np.abs(s).max() == R)})
        print("variant done", pad, sj, flush=True)
    with open(o("outline_offsets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    for reg in REGIONS:
        for side in (("M",) if reg in MIDLINE else ("L", "R")):
            row = {"region": reg, "side": side}
            for tpl in ("old", "new"):
                sel = [r for r in rows if (r["region"], r["side"], r["template"]) == (reg, side, tpl)]
                d3 = [r for r in sel if r["plane"] == "3D"]
                d2 = [r for r in sel if r["plane"] != "3D"]
                for k in ("lateral_um", "ventral_um", "anterior_um"):
                    row[f"{tpl}_3D_{k}"] = float(np.median([r[k] for r in d3]))
                    row[f"{tpl}_3D_{k}_range"] = f"{min(r[k] for r in d3)}..{max(r[k] for r in d3)}"
                for k in ("lateral_um", "ventral_um"):
                    row[f"{tpl}_2D_{k}"] = float(np.median([r[k] for r in d2]))
                row[f"{tpl}_3D_dist_um"] = float(np.median([r["dist_um"] for r in d3]))
                row[f"{tpl}_ncc_0_to_best"] = (f"{np.median([r['ncc_at_0'] for r in d3]):.2f}->"
                                               f"{np.median([r['ncc_best'] for r in d3]):.2f}")
                row[f"{tpl}_at_edge"] = f"{sum(r['at_edge'] for r in sel)}/{len(sel)}"
            summ.append(row)
            print(row, flush=True)
    with open(o("outline_offsets_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    # ---- figure: JRC space, the slide's EB/FB plane (max EB area); JRC2018F | old FDA | new template;
    # JRC MB-lobe outlines (pink) and moved by the 2D offset at that plane (cyan, pad 5, sigma 1)
    ebz = int(np.isin(lab, [inv["EB"]]).sum((0, 1)).argmax())
    J = norm(jrc, 1.0)
    mbm = {s: np.isin(lab[:, :, ebz], [inv[f"{b}_{s}"] for b in REGIONS["MB lobes"]]) for s in "LR"}
    allm = np.isin(lab, list(inv.values())).any(2)
    idx = np.argwhere(allm)
    x0, x1 = max(idx[:, 0].min() - 4, 0), idx[:, 0].max() + 5
    y0, y1 = max(idx[:, 1].min() - 4, 0), idx[:, 1].max() + 5
    fig, axs = plt.subplots(1, 3, figsize=(27, 6.6), facecolor="black")
    for ax, (key, img) in zip(axs, (("JRC2018F", J), ("Old FDA (affine)", T["old"]), ("New template", T["new"]))):
        s = img[x0:x1, y0:y1, ebz].T[:, ::-1]                               # JRC axis0 -> L: mirror so L is left
        lo_, hi_ = np.percentile(s, (1, 99.5))
        ax.imshow(np.clip((s - lo_) / (hi_ - lo_), 0, 1), cmap="gray", interpolation="bilinear")
        txt = []
        for side, m2 in mbm.items():
            ax.contour(m2[x0:x1, y0:y1].T[:, ::-1], [0.5], colors="#e377c2", linewidths=2)
            if key != "JRC2018F":
                tpl = "old" if key.startswith("Old") else "new"
                idx2 = np.argwhere(m2)
                lo2 = np.maximum(idx2.min(0) - 5, R)
                hi2 = np.minimum(idx2.max(0) + 6, np.array(m2.shape) - R)
                sv, _, _ = best_shift(J[:, :, ebz], T[tpl][:, :, ebz],
                                      tuple(slice(int(p), int(q)) for p, q in zip(lo2, hi2)), R)
                moved = ndi.shift(m2.astype(float), sv, order=0) > 0.5
                ax.contour(moved[x0:x1, y0:y1].T[:, ::-1], [0.5], colors="#00e5ff", linewidths=1.6,
                           linestyles="--")
                lat, ven, _ = anat(sv, side)
                txt.append(f"{side} {lat:+.0f} lat / {ven:+.0f} ventr")
        tags(ax, "L", "R")
        ax.set_title(f"{key}" + (f": MB offset (um) " + ", ".join(txt) if txt else " (blurred to in-vivo resolution)"),
                     color="white", fontsize=15)
        ax.axis("off")
    fig.suptitle(f"JRC2018F space, EB level (axis2 = {ebz}): JRC MB-lobe outlines (pink) and moved to the best "
                 "2D NCC match of each template (cyan)", color="white", fontsize=17)
    fig.tight_layout()
    fig.savefig(o("outline_offsets_MB.png"), dpi=170, facecolor="black")
    fig.savefig(o("outline_offsets_MB.pdf"), facecolor="black")
    plt.close(fig)
    C.update_manifest(out, "step19_outline_offsets", params={"run": a.run, "search_um": a.search_um,
                                                             "variants_pad_sigma": VARIANTS, "eb_plane": ebz,
                                                             "summary": summ},
                      files={"outline_offsets.csv": "Every estimate: template x region x side x plane (3D or 2D "
                                                    "coronal) x sensitivity variant; offset um, NCC at 0 and best.",
                             "outline_offsets_summary.csv": "Per region/side, old vs new: median 3D offset over the 4 "
                                                            "variants (with range), median 2D offset, NCC gain.",
                             "outline_offsets_MB.png": "JRC space, EB plane: JRC2018F / old FDA / new template with the "
                                                       "JRC MB outlines and the outline moved by the 2D offset; +pdf."},
                      notes=["Offset = where the template's structure lies relative to the JRC outline (+lateral, "
                             "+ventral, +anterior um), by image-to-image NCC in JRC space (labels live on the JRC "
                             "image). Cross-modality bias affects both templates; compare new with old."])


if __name__ == "__main__":
    main()
