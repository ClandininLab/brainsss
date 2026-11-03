"""Package the chosen bridge (bridge_CHOSEN.json) into a clean, self-contained folder.

    python package_bridge.py --config config_local.json --version v0.1 [--note "extra limitation" ...] [--force]

Writes <outdir>/../NewLineFDA_YS300YS500_<version>/ by COPYING (never moving) from the working folder:
  template/  meanbrain_2um_stripped.nii.gz, meanbrain_brainmask_2um_withOL.nii.gz
  bridge/    Composite_<run>.h5, InverseComposite_<run>.h5, bridge_CHOSEN.json
  regions/   jrc_labels_in_meanbrain_<run>.nii.gz, jrc2018f_neuropil_label_names.csv
  jrc/       jrc2018f_2um_stripped.nii.gz, meanbrain_in_jrc_syn_<run>.nii.gz,
             jrc2018f_neuropil_labels_2um.nii.gz (needed to pull labels back in the example)
  figures/   slide_bridge_<run>.png, atlas_overview_<run>.png, slide_old_vs_new_FDA.png
plus README.md (generated: provenance, status + QC numbers, conventions, usage, limitations, record location),
apply_bridge_example.py (both directions + a self-test against the packaged labels) and checksums.txt (sha256).
Refuses to overwrite an existing package unless --force. The working folder is not modified.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

NAME = "NewLineFDA_YS300YS500"


def layout(run):
    return {
        "template/meanbrain_2um_stripped.nii.gz": "meanbrain_2um_stripped.nii.gz",
        "template/meanbrain_brainmask_2um_withOL.nii.gz": "meanbrain_brainmask_2um_withOL.nii.gz",
        f"bridge/Composite_{run}.h5": f"Composite_{run}.h5",
        f"bridge/InverseComposite_{run}.h5": f"InverseComposite_{run}.h5",
        "bridge/bridge_CHOSEN.json": "bridge_CHOSEN.json",
        f"regions/jrc_labels_in_meanbrain_{run}.nii.gz": f"jrc_labels_in_meanbrain_{run}.nii.gz",
        "regions/jrc2018f_neuropil_label_names.csv": "jrc2018f_neuropil_label_names.csv",
        "jrc/jrc2018f_2um_stripped.nii.gz": "jrc2018f_2um_stripped.nii.gz",
        f"jrc/meanbrain_in_jrc_syn_{run}.nii.gz": f"meanbrain_in_jrc_syn_{run}.nii.gz",
        "jrc/jrc2018f_neuropil_labels_2um.nii.gz": "jrc2018f_neuropil_labels_2um.nii.gz",
        f"figures/slide_bridge_{run}.png": f"slide_bridge_{run}.png",
        f"figures/atlas_overview_{run}.png": f"atlas_overview_{run}.png",
        "figures/slide_old_vs_new_FDA.png": "slide_old_vs_new_FDA.png",
    }


EXAMPLE = '''"""Apply the NewLineFDA_YS300YS500 bridge in both directions (needs antspyx, nibabel, numpy).

    python apply_bridge_example.py

1. template-space image -> JRC2018F   (forward composite)
2. JRC2018F labels -> template space  (inverse composite, genericLabel)
Self-test: step 2 must reproduce regions/jrc_labels_in_meanbrain_*.nii.gz.
All images live in the bridge's frame: raw array, real spacing (um), origin 0, identity direction
("header-stripped"). Use load_stripped() for any other image in template or JRC space.
"""
import json
import os

import ants
import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)  # noqa: E731
B = json.load(open(P("bridge", "bridge_CHOSEN.json")))
FWD = P("bridge", B["files"]["forward_composite"])     # JRC point -> template point: template images into JRC
INV = P("bridge", B["files"]["inverse_composite"])     # template point -> JRC point: JRC images/labels into template


def load_stripped(path, spacing=None):
    """NIfTI -> ANTs image in the bridge's frame. The array must be in template orientation (axis0 -> fly's right,
    axis1 -> ventral, axis2 -> anterior) or JRC2018F orientation; headers are ignored except for the voxel size."""
    im = nib.load(path)
    arr = np.asarray(im.dataobj).squeeze().astype(np.float32)
    sp = tuple(float(s) for s in (spacing or im.header.get_zooms()[:3]))
    return ants.from_numpy(arr, origin=(0.0, 0.0, 0.0), spacing=sp, direction=np.eye(3))


OUT = P("example_output")          # outputs go here (not part of checksums.txt)
os.makedirs(OUT, exist_ok=True)
jrc = ants.image_read(P("jrc", "jrc2018f_2um_stripped.nii.gz"))
tmpl = ants.image_read(P("template", "meanbrain_2um_stripped.nii.gz"))

# 1) template space -> JRC2018F (any template-space image, e.g. a fly already mapped into the template)
tmpl_in_jrc = ants.apply_transforms(fixed=jrc, moving=tmpl, transformlist=[FWD])
ants.image_write(tmpl_in_jrc, os.path.join(OUT, "template_in_jrc.nii.gz"))

# 2) JRC2018F labels -> template space (output grid = the template grid)
jrc_labels = ants.image_read(P("jrc", "jrc2018f_neuropil_labels_2um.nii.gz"))
labels_in_tmpl = ants.apply_transforms(fixed=tmpl, moving=jrc_labels, transformlist=[INV],
                                       interpolator="genericLabel")
ants.image_write(labels_in_tmpl, os.path.join(OUT, "jrc_labels_in_template.nii.gz"))

# self-test against the packaged pulled-back labels
ref = ants.image_read(P("regions", os.path.basename(B["files"]["labels_in_meanbrain"]))).numpy()
same = float((np.rint(labels_in_tmpl.numpy()) == np.rint(ref)).mean())
print(f"labels identical to the packaged ones in {100 * same:.3f} % of voxels")
corr = np.corrcoef(jrc.numpy()[jrc.numpy() > 0], tmpl_in_jrc.numpy()[jrc.numpy() > 0])[0, 1]
print(f"template in JRC written; correlation with JRC2018F inside JRC tissue: {corr:.3f}")

# A fly (link A, not in this package): register the fly to the template first, e.g.
#   reg = ants.registration(fixed=tmpl, moving=fly, type_of_transform="SyN")    # both header-stripped
# then chain (ANTs order: the transforms of the last hop first):
#   fly_in_jrc = ants.apply_transforms(fixed=jrc, moving=fly, transformlist=[FWD] + reg["fwdtransforms"])
#   labels_in_fly = ants.apply_transforms(fixed=fly, moving=jrc_labels,
#                       transformlist=reg["invtransforms"] + [INV],
#                       whichtoinvert=[True, False, False], interpolator="genericLabel")
'''


def readme(name, ver, rec, qc, jac, notes, commit, work_rel, files):
    run = rec["run"]
    g = rec["qc_gate"]
    inside = ", ".join(f"{k} {v:.2f}" for k, v in g["inside"].items())
    lim = "\n".join(f"- {x}" for x in rec["status_lines"][1:] + notes)
    tree = "\n".join(f"    {f}" for f in sorted(files))
    return f"""# {name} {ver}

JRC2018F regions for the **YS300YS500 in-vivo meanbrain**: the template plus a registration bridge to JRC2018F
(female, 2 um). Packaged {datetime.date.today().isoformat()} from run `{run}`.

- **Template**: David Tadres's YS300YS500 meanbrain (15 flies + their mirror images), used **unmodified**
  (`template_syn2_channel_1_centred.nii`, 1024 x 480 x 241 voxels, 0.653 x 0.653 x 1.0 um). Packaged here
  anti-aliased to 2 um and header-stripped; the transforms are in physical um, so they apply equally to the
  full-resolution template loaded header-stripped.
- **Bridge** (built here): route-B initial affine (template -> old FDA "luke" -> JRC2018F, Brezovec recipe for
  the luke step), then masked ANTs affine + SyN against JRC2018F (CC, optic lobes included in the metric mask).
  Seeded and single-threaded, so it is bit-reproducible.

## Status: {rec['status']}

- {rec['status_lines'][0]}
- QC gate passed: fraction of each pulled-back MED / LP inside the template brain mask (Li, includes the optic
  lobes): {inside} (threshold {g['threshold']}).
- SyN Jacobian in the metric mask: min {jac['min']}, median {jac['median']}, {jac['pct_lt0.5']} % < 0.5, no
  folding ({jac['pct_le0']} % <= 0). Edge-alignment and old-vs-new comparisons: `figures/`.

## Conventions

- Every image is **header-stripped**: the array as stored, real voxel size in um, origin (0,0,0), identity
  direction. The NIfTI headers of these files do not encode anatomy; do not let a viewer reorient them.
- Template array: axis0 -> fly's **right** (confirmed by the template's author), axis1 -> ventral, axis2 ->
  anterior (= imaging depth). JRC2018F array: axis0 -> fly's **left**, axis1 -> ventral, axis2 -> posterior.
- So the bridge contains an **x-flip and a z-flip** (y unchanged). Both are inside the composite transforms:
  never flip images yourself.

## Use (ANTsPy; see `apply_bridge_example.py`)

```python
# template-space image -> JRC2018F
ants.apply_transforms(fixed=jrc2018f_2um_stripped, moving=img, transformlist=["bridge/Composite_{run}.h5"])
# JRC2018F labels -> template space
ants.apply_transforms(fixed=template_grid, moving=labels, transformlist=["bridge/InverseComposite_{run}.h5"],
                      interpolator="genericLabel")
```

**A fly gets in via link A (fly -> template), which is not part of this package**: register the fly's
anatomy (header-stripped, same array orientation as the template) to `template/meanbrain_2um_stripped.nii.gz`,
then chain `transformlist=[bridge Composite] + fly_to_template_fwdtransforms` (see the example script).

## Known limitations

{lim}

## Contents

{tree}

`checksums.txt`: sha256 of every file (`apply_bridge_example.py` writes into `example_output/`, which is not
covered). `regions/jrc_labels_in_meanbrain_{run}.nii.gz`: JRC2018F neuropils
already pulled back onto the template grid (names in `jrc2018f_neuropil_label_names.csv`).
`jrc/meanbrain_in_jrc_syn_{run}.nii.gz`: the CLAHE-processed template (the registration image) warped into JRC.

## Full record

Working folder `{work_rel}/` (README.md and manifest.json: every step, parameters, QC, archived runs); code in
`scripts/jrc_bridge/` of the brainsss repo, branch atlas-registration, commit {commit}. Regenerate this package
with `scripts/jrc_bridge/package_bridge.py`.
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--version", required=True, help="e.g. v0.1")
    ap.add_argument("--note", action="append", default=[], help="extra known-limitation line (repeatable)")
    ap.add_argument("--force", action="store_true", help="replace an existing package folder of this version")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    rec = json.load(open(os.path.join(out, "bridge_CHOSEN.json")))
    run = rec["run"]
    pkg = os.path.join(os.path.dirname(out), f"{NAME}_{a.version}")
    if os.path.exists(pkg):
        if not a.force:
            raise SystemExit(f"{pkg} exists; use --force to replace it")
        shutil.rmtree(pkg)
    files = layout(run)
    missing = [s for s in files.values() if not os.path.exists(os.path.join(out, s))]
    if missing:
        raise SystemExit(f"missing in the working folder: {missing}")
    for dst, src in files.items():
        os.makedirs(os.path.dirname(os.path.join(pkg, dst)), exist_ok=True)
        shutil.copy2(os.path.join(out, src), os.path.join(pkg, dst))
    jac = json.load(open(os.path.join(out, "qc_step5_summary.json")))[run]["jacobian"]["det_in_mask"]
    try:
        commit = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short",
                                 "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    work_rel = os.path.relpath(out, os.path.dirname(pkg))
    listing = list(files) + ["README.md", "apply_bridge_example.py", "checksums.txt"]
    with open(os.path.join(pkg, "README.md"), "w") as f:
        f.write(readme(NAME, a.version, rec, rec["qc_gate"], jac, a.note, commit, work_rel, listing))
    with open(os.path.join(pkg, "apply_bridge_example.py"), "w") as f:
        f.write(EXAMPLE)
    sums = []
    for root, _, fs in os.walk(pkg):
        for fn in sorted(fs):
            if fn == "checksums.txt":
                continue
            p = os.path.join(root, fn)
            sums.append(f"{sha256(p)}  {os.path.relpath(p, pkg)}")
    with open(os.path.join(pkg, "checksums.txt"), "w") as f:
        f.write("\n".join(sorted(sums, key=lambda s: s.split("  ", 1)[1])) + "\n")
    size = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(pkg) for fn in fs)
    C.update_manifest(out, f"package_{a.version}", params={"run": run, "folder": pkg, "commit": commit,
                                                           "bytes": size, "notes": a.note},
                      notes=[f"Packaged run {run} as {os.path.basename(pkg)} (copies; checksums.txt inside)."])
    print(pkg, f"{size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
