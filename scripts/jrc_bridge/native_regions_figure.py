"""Matching figures of the old FDA (luke) and the new template, each in its OWN native space, with JRC2018F regions
pulled back onto it, plus a per-region table (fraction inside the template's brain mask, outline edge score).

    python native_regions_figure.py --config config_local.json [--run withOL_fx1]

Old: luke.nii at 2 um (anti-aliased, as in step 2), JRC labels pulled back through the lab's affine-only bridge:
     luke point -> JRC point = inverse(Hflip_luke @ H_B2) (B2 = Brezovec recipe, recomputed in step 2; Hflip_luke =
     her z-flip), nearest neighbour.
New: our meanbrain at 2 um with jrc_labels_in_meanbrain_<run> (affine + SyN, step 5); brain mask
     meanbrain_brainmask_2um_withOL (Li, includes the optic lobes; from optic_coverage_check.py) unless --tmpl-mask.
Both: depth-normalised with the same function (common.depth_normalise, defaults) and per-panel contrast; 4 coronal
levels = planes of maximal cross-section of AL, MB lobes, EB, LP in each template's own pulled-back labels; same 7
outlined regions and colours as slide_bridge_withOL_fx1; fly's left on the left (axis0 -> R per both headers;
for the meanbrain confirmed by the template's author, for luke from its header only).
Outputs: old_FDA_regions.png/.pdf, new_template_regions.png/.pdf, old_vs_new_regions.png/.pdf,
jrc_labels_in_luke_B2.nii.gz, luke_2um_stripped.nii.gz, native_regions_table.csv.
"""
import argparse
import csv
import os
import sys

import ants
import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from old_fda_compare import CENTRAL, OPTIC, REGIONS, edge_peak, edge_scores  # noqa: E402
from slide_figure import GROUPS, SHOW, bbox2, level_planes, outlines, panel, tags  # noqa: E402

LUKE_SPACING = (0.65, 0.65, 1.0)
TITLES = {"old": "Old FDA (luke) + JRC2018F regions (affine bridge)",
          "new": "New-line template (YS300YS500) + JRC2018F regions (affine+SyN bridge, provisional)"}
ROWNAMES = {"old": "Old FDA (luke)\naffine bridge", "new": "New template\naffine+SyN"}


def luke_inputs(cfg, o):
    larr = np.asarray(nib.load(cfg["luke"]).dataobj).squeeze().astype(np.float32)
    native = ants.from_numpy(larr, origin=(0., 0., 0.), spacing=LUKE_SPACING, direction=np.eye(3))
    l2 = C.antialias_resample(native, (2.0,) * 3)
    l2 = l2.new_image_like(np.clip(l2.numpy(), 0, None))
    C.write(l2, o("luke_2um_stripped.nii.gz"))
    H_jl = C.flip_matrix(native, (0, 0, 1)) @ C.read_h(o("B2_luke_zflip_to_jrc_affine_brezovec.txt"))  # JRC -> luke
    lab_img = ants.image_read(o("jrc2018f_neuropil_labels_2um.nii.gz"))
    lab = C.warp_h(np.linalg.inv(H_jl), lab_img, l2, "nearestNeighbor")
    C.write(lab, o("jrc_labels_in_luke_B2.nii.gz"))
    mask = ants.image_read(o("luke_brainmask_2um.nii.gz")).numpy() > 0
    return l2, np.rint(lab.numpy()).astype(np.uint8), mask


def new_inputs(o, run, mask_name):
    mb = ants.image_read(o("meanbrain_2um_stripped.nii.gz"))
    lab = np.rint(ants.image_read(o(f"jrc_labels_in_meanbrain_{run}.nii.gz")).numpy()).astype(np.uint8)
    mask = ants.image_read(o(mask_name)).numpy() > 0
    return mb, lab, mask


def draw_row(fig, gs, r, disp, lab, mask, rowname, show_titles):
    zs = level_planes(lab, low_index_is_anterior=False)   # luke and meanbrain: axis2 increases toward anterior
    bb = bbox2(mask)
    for c, (name, z) in enumerate(zs):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(panel(disp, z, bb, False, norm=True), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        outlines(ax, panel(lab, z, bb, False))
        tags(ax, "L", "R")
        ax.set_title(f"{name} level" if show_titles else "", color="white", fontsize=20, pad=6)
        ax.axis("off")
        if c == 0:
            ax.text(-0.03, 0.5, rowname, transform=ax.transAxes, rotation=90, color="white", fontsize=17,
                    ha="right", va="center")
    return zs, bb


def legend(fig, note):
    handles = [plt.matplotlib.lines.Line2D([], [], color=GROUPS[g][1], lw=4, label=g) for g in SHOW]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor="white", fontsize=16,
               handlelength=1.6, columnspacing=1.4, bbox_to_anchor=(0.5, 0.3 / fig.get_figheight()))
    fig.text(0.995, 0.005, note, color="#aaaaaa", fontsize=12, ha="right", va="bottom")


def figure(rows, title, path, note):
    """rows: list of (key, disp, lab, mask)."""
    hw = []
    for _, _, _, mask in rows:
        bb = bbox2(mask)
        hw.append((bb[1].stop - bb[1].start) / (bb[0].stop - bb[0].start))
    W = 26
    H = W / 4 * sum(hw) + 1.0 + 1.6 * (len(rows) == 1) + 1.0
    fig = plt.figure(figsize=(W, H), facecolor="black")
    top = 1 - 1.5 / H
    gs = fig.add_gridspec(len(rows), 4, height_ratios=hw, hspace=0.16, wspace=0.03, left=0.045, right=0.995,
                          top=top, bottom=1.1 / H)
    planes = {}
    for r, (key, disp, lab, mask) in enumerate(rows):
        planes[key] = draw_row(fig, gs, r, disp, lab, mask, ROWNAMES[key], True)[0]
    fig.suptitle(title, color="white", fontsize=26 if len(rows) == 1 else 28, y=1 - 0.35 / H)
    legend(fig, note)
    fig.savefig(path + ".png", dpi=200, facecolor="black")
    fig.savefig(path + ".pdf", facecolor="black")
    plt.close(fig)
    return planes


def table(items):
    rows = []
    res = {}
    for key, (img, lab, mask) in items.items():
        arr = img.numpy()
        sup = arr > 0
        es, pk = edge_scores(arr, sup, lab, mask), edge_peak(arr, sup, lab, mask)
        ins = {}
        for nm, ids in REGIONS.items():
            m = np.isin(lab, ids)
            ins[nm] = round(float((m & mask).sum() / m.sum()), 3) if m.any() else None
        for grp, names in (("central", CENTRAL), ("optic", OPTIC)):
            m = np.isin(lab, sum((REGIONS[n] for n in names), []))
            ins[grp] = round(float((m & mask).sum() / m.sum()), 3)
        res[key] = (ins, es, pk)
    for r in list(REGIONS) + ["central", "optic"]:
        row = {"region": r}
        for key in items:
            ins, es, pk = res[key]
            row.update({f"{key}_inside_brainmask": ins[r], f"{key}_edge": es[r]["score"],
                        f"{key}_edge_peak": pk[r], f"{key}_edge_cover": es[r]["cover"]})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="step-4 run (default: the chosen bridge, bridge_CHOSEN.json)")
    ap.add_argument("--tmpl-mask", default="meanbrain_brainmask_2um_withOL.nii.gz",
                    help="meanbrain brain mask (in outdir); the default includes the optic lobes "
                         "(optic_coverage_check.py); meanbrain_brainmask_2um.nii.gz is the step-1 Otsu mask")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    a.run = a.run or C.chosen_run(out)
    o = lambda n: os.path.join(out, n)  # noqa: E731

    l2, lab_l, mask_l = luke_inputs(cfg, o)
    mb, lab_m, mask_m = new_inputs(o, a.run, a.tmpl_mask)
    disp = {"old": C._norm(C.depth_normalise(l2)[0].numpy(), (1, 99.7)),
            "new": C._norm(C.depth_normalise(mb)[0].numpy(), (1, 99.7))}
    note = ("Native template space; JRC2018F outlines pulled back; depth-normalised, per-panel contrast; "
            "L/R from headers (luke: header only)")
    p_old = figure([("old", disp["old"], lab_l, mask_l)], TITLES["old"], o("old_FDA_regions"), note)
    p_new = figure([("new", disp["new"], lab_m, mask_m)], TITLES["new"], o("new_template_regions"), note)
    figure([("old", disp["old"], lab_l, mask_l), ("new", disp["new"], lab_m, mask_m)],
           "Old FDA vs new-line template, each with JRC2018F regions in its own space", o("old_vs_new_regions"), note)

    rows = table({"old": (l2, lab_l, mask_l), "new": (mb, lab_m, mask_m)})
    with open(o("native_regions_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("planes", p_old, p_new)
    C.update_manifest(out, "step12_native_regions", params={"run": a.run, "planes_axis2": {**p_old, **p_new},
                                                            "tmpl_mask": a.tmpl_mask, "table": rows},
                      files={"old_FDA_regions.png": "Luke (old FDA) native, JRC regions pulled back through the inverse "
                                                    "of the affine-only luke->JRC bridge (B2 + z-flip); 4 levels; +pdf.",
                             "new_template_regions.png": f"Our meanbrain native with jrc_labels_in_meanbrain_{a.run} "
                                                         "(affine+SyN); same layout; +pdf.",
                             "old_vs_new_regions.png": "The two stacked (old above new); +pdf.",
                             "jrc_labels_in_luke_B2.nii.gz": "JRC2018F labels on luke's 2 um grid via the inverse affine "
                                                             "bridge (NN).",
                             "luke_2um_stripped.nii.gz": "luke.nii anti-aliased to 2 um, header-stripped (no CLAHE).",
                             "native_regions_table.csv": "Per region and pooled central/optic, old vs new: fraction of the "
                                                         "pulled-back region inside the template's brain mask, edge "
                                                         "score, shift-peak control, edge coverage."},
                      notes=[f"Brain masks: luke_brainmask_2um (step 2) and {a.tmpl_mask} for the meanbrain. The step-1 "
                             "Otsu mask (meanbrain_brainmask_2um) cuts through the dim but present medulla and lobula "
                             "plate (optic_coverage_check.py), so the default is the Li mask that includes them.",
                             "Luke L/R: its header says axis0 -> R like the meanbrain, but the lab's B2 bridge has no "
                             "x-flip while ours does; the luke L/R tags are from the header only (open handedness "
                             "question, see step 5)."])


if __name__ == "__main__":
    main()
