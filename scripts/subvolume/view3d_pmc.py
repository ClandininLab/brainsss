"""view3d_pmc.py -- one interactive 3D HTML page: the FDA template brain (faint), Bella's six pre-motor-centre (PMC)
pieces (solid) and each fly's anat0 subvolume footprint in FDA space (translucent, one colour per fly), on the
brainsss template grid (2 um, identity, origin 0: um = index x 2).

Read-only on data. No plotly Python package needed: meshes come from skimage marching cubes, and the page loads
plotly.js from the CDN (the page needs internet the first time it is opened).

Frames (bella_coverage.py, step4_fda.py): the brainsss template '20220301_luke_2_jfrc_affine_zflip_2umiso' is the
published FDA with z reversed, so z = 0 is posterior (the objective side in our flies, imaged from the back of the head)
and z grows toward anterior; y grows dorsal -> ventral; x low = Bella's left (ids <= offset; her note: +offset = right,
x index >= 157; the JRC atlas side check disagrees, see bella_coverage.py). Bella's id map is in the published-FDA
orientation: --flip-z (default) reverses its z, as bella_coverage.py does.

Usage:
  python scripts/subvolume/view3d_pmc.py \
      --template subvolume_work/fda/20220301_luke_2_jfrc_affine_zflip_2umiso.nii \
      --ids subvolume_work/bella/bella_SC_ids_FDA.npy \
      --footprint fly_009=subvolume_work/fly_009_new/step4_fda/anat0_footprint_in_FDA.nii \
      --footprint fly_010=subvolume_work/fly_010_new/step4_fda/anat0_footprint_in_FDA.nii ... \
      --out subvolume_work/view3d/pmc_subvolumes_3d.html
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
from skimage.measure import marching_cubes

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
PMC_COLOURS = {0: "#d62728", 1: "#ff7f0e", 2: "#e377c2"}          # 77/327 red, 185/435 orange, 227/477 magenta
FLY_COLOURS = ["#1f77b4", "#2ca02c", "#17becf", "#8c564b", "#bcbd22", "#7f7f7f", "#9467bd"]


def mesh(vol, level, spacing, step, sigma, name, colour, opacity, hover, visible=True):
    """Marching-cubes surface of a (smoothed) volume as a plotly mesh3d trace; coordinates in um, 0.1 um precision."""
    v = gaussian_filter(vol.astype(np.float32), sigma) if sigma > 0 else vol.astype(np.float32)
    v = np.pad(v, 1)                                           # close surfaces at the grid edge
    verts, faces, _, _ = marching_cubes(v, level=level, spacing=tuple(spacing), step_size=step)
    verts -= np.asarray(spacing)                               # undo the pad
    r = lambda a: np.round(a, 1).tolist()
    return dict(type="mesh3d", name=name, x=r(verts[:, 0]), y=r(verts[:, 1]), z=r(verts[:, 2]),
                i=faces[:, 0].tolist(), j=faces[:, 1].tolist(), k=faces[:, 2].tolist(),
                color=colour, opacity=opacity, flatshading=False, showlegend=True, visible=visible,
                hovertemplate=hover + "<extra></extra>", lighting=dict(ambient=0.6, diffuse=0.6, specular=0.1)), \
        len(verts), len(faces)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", required=True, type=Path)
    ap.add_argument("--ids", required=True, type=Path, help="Bella's supercluster id map (.npy, published-FDA grid)")
    ap.add_argument("--footprint", required=True, action="append",
                    help="NAME=PATH of a step4_fda anat0_footprint_in_FDA.nii (repeat per fly)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--flip-z", dest="flip_z", action="store_true", default=True)
    ap.add_argument("--no-flip-z", dest="flip_z", action="store_false")
    ap.add_argument("--flip-x", action="store_true", help="mirror the id map in x (bella_coverage.py --flip-x)")
    ap.add_argument("--pmc", default="77,185,227", help="PMC ids on the <= offset side (twins = + offset)")
    ap.add_argument("--offset", type=int, default=250)
    ap.add_argument("--spacing", type=float, nargs=3, default=(2.0, 2.0, 2.0), help="template grid spacing (um)")
    ap.add_argument("--brain-step", type=int, default=3, help="marching-cubes step for the brain (decimation)")
    ap.add_argument("--footprint-step", type=int, default=2)
    a = ap.parse_args()
    sp = np.asarray(a.spacing, float)

    tmpl = np.asarray(nib.load(str(a.template)).dataobj, dtype=np.float32).squeeze()
    ids = np.load(str(a.ids))
    if a.flip_z:
        ids = ids[:, :, ::-1]
    if a.flip_x:
        ids = ids[::-1]
    if ids.shape != tmpl.shape:
        raise ValueError("ids {} != template {}".format(ids.shape, tmpl.shape))

    traces, stats = [], []
    sm = gaussian_filter(tmpl, 1.5)
    thr = threshold_otsu(sm[sm > 0]) * 0.5                      # a generous brain outline
    t, nv, nf = mesh(sm, thr, sp, a.brain_step, 0, "FDA template", "#9a9a9a", 0.08, "FDA template brain")
    t["showlegend"] = True
    traces.append(t)
    stats.append(("brain", nv, nf))

    left = [int(v) for v in a.pmc.split(",")]
    for n, k in enumerate(left):
        for kk, side in ((k, "Bella left"), (k + a.offset, "Bella right")):
            m = ids == kk
            if not m.any():
                raise ValueError("id {} not in the map".format(kk))
            t, nv, nf = mesh(m, 0.5, sp, 1, 0.6, "PMC {}".format(kk), PMC_COLOURS[n % 3], 1.0,
                             "PMC piece {} ({}, pair {}/{})<br>%{{x:.0f}}, %{{y:.0f}}, %{{z:.0f}} um".format(
                                 kk, side, k, k + a.offset))
            traces.append(t)
            stats.append(("PMC {}".format(kk), nv, nf))

    n_fixed = len(traces)
    flies = []
    for n, spec in enumerate(a.footprint):
        name, path = spec.split("=", 1)
        fp = np.asarray(nib.load(path).dataobj).squeeze() > 0
        if fp.shape != tmpl.shape:
            raise ValueError("{} footprint {} != template {}".format(name, fp.shape, tmpl.shape))
        t, nv, nf = mesh(fp, 0.5, sp, a.footprint_step, 1.0, "{} subvolume".format(name),
                         FLY_COLOURS[n % len(FLY_COLOURS)], 0.25,
                         "{} subvolume footprint<br>%{{x:.0f}}, %{{y:.0f}}, %{{z:.0f}} um".format(name))
        traces.append(t)
        flies.append(name)
        stats.append((name, nv, nf))

    def vis(sel):
        return [True] * n_fixed + [sel is None or f == sel for f in flies]

    buttons = [dict(label="all flies", method="restyle", args=[{"visible": vis(None)}])]
    buttons += [dict(label=f, method="restyle", args=[{"visible": vis(f)}]) for f in flies]
    ext = (np.asarray(tmpl.shape) - 1) * sp
    ax = lambda title, rng, rev=False: dict(title=dict(text=title), range=list(rng)[::-1] if rev else list(rng),
                                            backgroundcolor="white", gridcolor="#ddd", zeroline=False)
    note = lambda x, y, z, text: dict(x=x, y=y, z=z, text=text, showarrow=False, font=dict(size=12, color="#333"),
                                      bgcolor="rgba(255,255,255,0.7)")
    layout = dict(
        title=dict(text="Bella's PMC pieces and each fly's anat0 subvolume in FDA space (brainsss template, um)",
                   font=dict(size=15)),
        scene=dict(aspectmode="data",
                   xaxis=ax("x (um): low = Bella's left, high = Bella's right", (0, ext[0])),
                   yaxis=ax("y (um): dorsal -> ventral", (0, ext[1])),
                   zaxis=ax("z (um): 0 = posterior (objective side) -> anterior", (0, ext[2])),
                   camera=dict(up=dict(x=0, y=-1, z=0), eye=dict(x=0.5, y=-0.9, z=-1.6)),
                   annotations=[note(ext[0] / 2, 0, 0, "posterior (near objective)"),
                                note(ext[0] / 2, 0, ext[2], "anterior"),
                                note(0, ext[1], ext[2] / 2, "Bella's left"),
                                note(ext[0], ext[1], ext[2] / 2, "Bella's right")]),
        updatemenus=[dict(type="buttons", direction="right", x=0.0, xanchor="left", y=1.06, yanchor="bottom",
                          buttons=buttons, showactive=True)],
        legend=dict(x=1.0, xanchor="right", y=0.95, bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(l=0, r=0, t=70, b=0), paper_bgcolor="white")

    html = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PMC pieces and subvolume footprints (FDA)</title>
<script src="{cdn}"></script>
<style>html,body{{margin:0;height:100%;font-family:sans-serif}}#plot{{width:100%;height:calc(100% - 28px)}}
#cap{{height:28px;line-height:28px;padding:0 10px;font-size:12px;color:#555}}</style></head>
<body><div id="plot"></div>
<div id="cap">Buttons: one fly's subvolume or all; brain and PMC pieces stay on. Drag to rotate, scroll to zoom,
legend click hides a layer. Red 77/327, orange 185/435, magenta 227/477. L/R per Bella's note (JRC atlas disagrees).</div>
<script>Plotly.newPlot("plot", {data}, {layout}, {{responsive: true, displaylogo: false}});</script>
</body></html>
""".format(cdn=PLOTLY_CDN, data=json.dumps(traces, separators=(",", ":")),
           layout=json.dumps(layout, separators=(",", ":")))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    for s, nv, nf in stats:
        print("{:>14}: {:6d} vertices {:6d} faces".format(s, nv, nf))
    print("wrote {} ({:.2f} MB)".format(a.out, a.out.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
