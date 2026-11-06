"""Compare figures with a chosen subset of rows: same planes, crops, style and normalisation as synthmorph_compose.py.

    python synthmorph_compare_subset.py --config config_synthmorph.json --rows b,s03,s07 --levels "MB lobes,LO-LP" --tag 4rows

Row names: a = old FDA, b = r18, c = direct bridge, s01-s07 = SynthMorph runs; the JRC2018F reference row is always first.
Writes <synthmorph_outdir>/figures/compare_<tag>_<level>.png; needs the runs' meanbrain_depthnorm_in_jrc.nii.gz.
"""
import argparse
import os
import sys

import ants
import nibabel as nib
import numpy as np
from skimage import feature

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_fda_route as CF  # noqa: E402
import fda_common as F  # noqa: E402
import sweep_runs as SR  # noqa: E402
from synthmorph_compose import RUN_TITLE  # noqa: E402
from synthmorph_prepare import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root, cdir = absp("synthmorph_outdir"), absp("compose_outdir")
    route, brun = cfg["fda_route_run"], cfg["compare_bridge_run"]
    rows = a.rows.split(",")
    rd = lambda p: ants.image_read(p).numpy()  # noqa: E731
    jr = rd(F.bridge(cfg, "jrc2018f_2um_stripped.nii.gz"))
    lab = np.rint(rd(F.bridge(cfg, "jrc2018f_neuropil_labels_2um.nii.gz"))).astype(np.int32)
    jmask = rd(F.bridge(cfg, "jrc2018f_brainmask_2um.nii.gz")) > 0
    ids = F.label_ids(cfg)
    source = {"a": lambda: np.asarray(nib.load(absp("old_fda_in_jrc")).dataobj, np.float32),
              "b": lambda: rd(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_via_fda_{route}.nii.gz")),
              "c": lambda: rd(os.path.join(cdir, f"meanbrain_depthnorm_in_jrc_bridge_{brun}.nii.gz"))}
    imgs = {k: source[k]() if k in source else rd(os.path.join(root, k, "meanbrain_depthnorm_in_jrc.nii.gz")) for k in rows}
    titles = {"ref": CF.ROW_TITLE["ref"]}
    for k in rows:
        t = CF.ROW_TITLE[k].format(route=f"FDA route, {route}", bridge=brun) if k in source else RUN_TITLE[k]
        titles[k] = f"{t}  r={np.corrcoef(jr[jmask], imgs[k][jmask])[0, 1]:.3f}"
    disp = {"ref": CF.disp_norm(jr, jmask), **{k: CF.disp_norm(v, jmask) for k, v in imgs.items()}}
    CF.ROWS = tuple(rows)
    want = a.levels.split(",")
    for name, plane_labels, box_labels, pad in CF.LEVELS:
        if name not in want:
            continue
        z = int(round(np.mean([np.argwhere(lab == ids[n])[:, 2].mean() for n in plane_labels])))
        lab2d = SR.view(lab, "coronal", z)
        yy, xx = np.nonzero(np.isin(lab2d, [ids[n] for n in box_labels]))
        H, W = lab2d.shape
        box = (max(yy.min() - pad, 0), min(yy.max() + pad + 1, H), max(xx.min() - pad, 0), min(xx.max() + pad + 1, W))
        edges = feature.canny(SR.view(disp["ref"], "coronal", z), sigma=1.2, low_threshold=0.08, high_threshold=0.18)
        png = os.path.join(root, "figures", f"compare_{a.tag}_{name.replace(' ', '_')}.png")
        CF.figure_level(name, z, box, {k: SR.view(disp[k], "coronal", z) for k in disp}, lab2d, edges, png, titles,
                        [i for i in np.unique(lab2d) if i > 0])
        print(name, "plane", z, "box", box, png)


if __name__ == "__main__":
    main()
