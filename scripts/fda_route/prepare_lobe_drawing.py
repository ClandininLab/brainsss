"""Files for drawing MED, LO and LP by hand in the meanbrain, both lobes, in 3D Slicer. Reads s07/p02 outputs, changes none of them.

    python prepare_lobe_drawing.py --config config_synthmorph.json

Writes <jrc_bridge_work>/meanbrain_lobe_drawing/ (refuses to run if prefill_p02_labels.nii.gz is already there):
  prefill_p02_labels.nii.gz    p02's guess on every plane. Reference only, never edited.
  prefill_p02_planes.nii.gz    the same labels kept only on z = 0, 10, 20 ... um and on each region's first and last plane; starts the segmentation.
  prefill_plane_areas.csv      area (um2) of each region on each plane, and which planes are start planes.
  lobe_planes.json             planes, view boxes and label values, read by the Slicer script.
  prefill_report.json          residuals, removed pieces, enclosed holes.
  lobe_colours.ctbl, lobe_reference.ctbl, slicer_lobe_drawing.py

Grid: 1 um isotropic, 668 x 313 x 241 voxels, axes R, I, A, voxel (i, j, k) = meanbrain point (i, j, k) um. Planes k are the native imaging slices, which are 1 um apart.
Guess: 1 um voxel -> damped Newton inverse of p02/fda_to_meanbrain_um.npy, started at the nearest forward-mapped FDA voxel -> FDA point -> nearest neighbour in
bifrost_verify/jrc_labels_in_fda_space_1um_lobemask. Voxels with inverse residual > MAX_RESIDUAL_UM get no label. Largest 6-connected piece per region; holes are counted, not filled.
"""
import argparse
import csv
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fda_common as F  # noqa: E402
from prepare_correction_routes import save_label  # noqa: E402
from synthmorph_piecewise_blend import invert  # noqa: E402
from synthmorph_prepare import config  # noqa: E402

GRID_FDA_UM = 2.0
SHAPE = (668, 313, 241)
AFFINE = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])   # same frame as the native and 2 um meanbrain images
PLANE_STEP = 10
MAX_RESIDUAL_UM = 0.5
MAX_START_DIST_UM = 8.0
FDA_PAD_VOX = 6
VIEW_PAD_UM = 15
# value, name, colour. Values are this folder's own, not JRC ids; lobe_planes.json holds the JRC ids.
SEGMENTS = [(1, "MED_L", (0.90, 0.10, 0.29)), (2, "LO_L", (0.24, 0.71, 0.29)), (3, "LP_L", (0.26, 0.39, 0.85)),
            (4, "MED_R", (0.96, 0.51, 0.19)), (5, "LO_R", (1.00, 0.88, 0.10)), (6, "LP_R", (0.26, 0.83, 0.96))]

SLICER = r'''"""3D Slicer setup for drawing MED, LO, LP in the meanbrain. In Slicer's Python console:
    exec(open(r"__D__/slicer_lobe_drawing.py").read())
Editable node: meanbrain_lobes_EDIT. Use the "Lobe drawing" panel; Save writes your files and running this again resumes from them.
"""
import json
import os
import shutil
import time

import numpy as np
import qt
import slicer
import vtk

D = r"__D__"
OUT = os.environ.get("LOBE_DRAWING_OUT", D)
SEG_FILE = OUT + "/meanbrain_lobes_drawn.seg.nrrd"
LAB_FILE = OUT + "/meanbrain_lobes_drawn_labels.nii.gz"
PLAN = json.load(open(D + "/lobe_planes.json"))
if slicer.mrmlScene.GetFirstNodeByName("meanbrain_lobes_EDIT"):
    raise RuntimeError("The lobe drawing is already loaded in this Slicer window. Keep working there.")


def percentile_window(node, lo, hi):
    a = slicer.util.arrayFromVolume(node)[::3, ::3, ::3]
    a = a[a > 0]
    dn = node.GetDisplayNode()
    dn.AutoWindowLevelOff()
    dn.SetWindowLevelMinMax(*np.percentile(a, (lo, hi)))


BACKGROUNDS = {}
for title, path, name in (("Native (0.65 x 0.65 x 1 um)", PLAN["native"], "meanbrain_native"),
                          ("Depth-normalised (2 um)", PLAN["depthnorm_2um"], "meanbrain_depthnorm_2um"),
                          ("Raw (2 um)", PLAN["raw_2um"], "meanbrain_raw_2um")):
    node = slicer.util.loadVolume(path)
    node.SetName(name)
    percentile_window(node, 1, 99.8)
    BACKGROUNDS[title] = node
native = BACKGROUNDS["Native (0.65 x 0.65 x 1 um)"]

ref_colours = slicer.util.loadColorTable(D + "/lobe_reference.ctbl")
reference = slicer.util.loadLabelVolume(D + "/prefill_p02_labels.nii.gz")
reference.SetName("p02_full_guess_reference")
reference.GetDisplayNode().SetAndObserveColorNodeID(ref_colours.GetID())
reference.SetSelected(False)

if os.path.exists(SEG_FILE):
    seg = slicer.util.loadSegmentation(SEG_FILE)
    started_from = os.path.basename(SEG_FILE)
else:
    start = slicer.util.loadLabelVolume(D + "/prefill_p02_planes.nii.gz")
    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
    seg.CreateDefaultDisplayNodes()
    seg.SetReferenceImageGeometryParameterFromVolumeNode(start)
    a = slicer.util.arrayFromVolume(start)
    for s in PLAN["segments"]:
        seg.GetSegmentation().AddEmptySegment(s["name"], s["name"], s["colour"])
        slicer.util.updateSegmentBinaryLabelmapFromArray((a == s["value"]).astype(np.uint8), seg, s["name"], start)
    slicer.mrmlScene.RemoveNode(start)
    started_from = "prefill_p02_planes.nii.gz"
seg.SetName("meanbrain_lobes_EDIT")
seg_display = seg.GetDisplayNode()
seg_display.SetVisibility2DFill(False)
seg_display.SetVisibility2DOutline(True)
seg_display.SetSliceIntersectionThickness(2)

lm = slicer.app.layoutManager()
lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpGreenSliceView)
green = lm.sliceWidget("Green")
slice_node = green.mrmlSliceNode()
slice_node.SetUseLabelOutline(True)
slicer.util.setSliceViewerLayers(background=native, label=reference, labelOpacity=0.0, fit=True)
NATIVE_SPACING = native.GetSpacing()


def one_plane_brush(*_):
    """Paint and Erase change every plane inside one slice spacing of the view. Left to Slicer, the spacing follows the background
    (2 um backgrounds -> 2 planes per stroke). Fixed here at 1 um, the drawing grid's plane spacing, on every background."""
    slice_node.SetSliceSpacingModeToPrescribed()
    slice_node.SetPrescribedSliceSpacing(NATIVE_SPACING[0], NATIVE_SPACING[1], 1.0)


one_plane_brush()

slicer.util.selectModule("SegmentEditor")
editor = slicer.modules.segmenteditor.widgetRepresentation().self().editor
editor.setAutoShowSourceVolumeNode(False)
editor.setSegmentationNode(seg)
editor.setSourceVolumeNode(native)
editor.setCurrentSegmentID("MED_L")
editor_node = editor.mrmlSegmentEditorNode()
editor_node.SetMaskMode(slicer.vtkMRMLSegmentationNode.EditAllowedEverywhere)
editor_node.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteAllSegments)
editor_node.SourceVolumeIntensityMaskOff()
paint = editor.effectByName("Paint")
paint.setCommonParameter("BrushSphere", 0)

panel = qt.QWidget()
form = qt.QFormLayout(panel)
lobe_combo = qt.QComboBox()
lobe_combo.addItems(["Left lobe (appears on screen right)", "Right lobe (appears on screen left)"])
form.addRow("Lobe", lobe_combo)
row = qt.QHBoxLayout()
prev_btn, next_btn = qt.QPushButton("Previous plane"), qt.QPushButton("Next plane")
row.addWidget(prev_btn)
row.addWidget(next_btn)
form.addRow(row)
plane_label = qt.QLabel("")
plane_label.setWordWrap(True)
form.addRow(plane_label)
bg_combo = qt.QComboBox()
bg_combo.addItems(list(BACKGROUNDS))
form.addRow("Background", bg_combo)
ref_box = qt.QCheckBox("Show p02 full guess (white, reference)")
form.addRow(ref_box)
mine_box = qt.QCheckBox("Show my outlines")
mine_box.checked = True
form.addRow(mine_box)
save_btn = qt.QPushButton("Save")
form.addRow(save_btn)
save_label = qt.QLabel("Started from " + started_from)
save_label.setWordWrap(True)
form.addRow(save_label)


def lobe():
    return "L" if lobe_combo.currentIndex == 0 else "R"


def plane_text(*_):
    z = slice_node.GetSliceOffset()
    on_plane = abs(z - round(z)) < 1e-3
    regions = PLAN["start_planes"][lobe()].get(str(int(round(z)))) if on_plane else None
    text = "z = %.1f um. " % z
    text += ("Start plane; p02 gave: " + ", ".join(regions) + ".") if regions else "Not a start plane for this lobe."
    if not on_plane:
        text += " WARNING: between two planes; press Next or Previous plane before drawing."
    if slice_node.GetSliceSpacingMode() != slicer.vtkMRMLSliceNode.PrescribedSliceSpacingMode or abs(slice_node.GetPrescribedSliceSpacing()[2] - 1.0) > 1e-6:
        text += " WARNING: slice spacing is not 1 um; the brush may paint more than one plane. Change the background once to reset it."
    plane_label.text = text


def go_plane(step):
    planes = sorted(int(k) for k in PLAN["start_planes"][lobe()])
    z = slice_node.GetSliceOffset()
    if step > 0:
        later = [p for p in planes if p > z + 1e-3]
        target = later[0] if later else planes[-1]
    else:
        earlier = [p for p in planes if p < z - 1e-3]
        target = earlier[-1] if earlier else planes[0]
    slice_node.SetSliceOffset(target)


def go_lobe(*_):
    v = PLAN["view_boxes"][lobe()]
    x0, x1, y0, y1 = v["x"][0], v["x"][1], v["y"][0], v["y"][1]
    dims = slice_node.GetDimensions()
    aspect = float(dims[0]) / max(dims[1], 1)
    w, h = x1 - x0, y1 - y0
    fov = slice_node.GetFieldOfView()
    if w / h > aspect:
        slice_node.SetFieldOfView(w, w / aspect, fov[2])
    else:
        slice_node.SetFieldOfView(h * aspect, h, fov[2])
    slice_node.JumpSliceByCentering((x0 + x1) / 2.0, PLAN["default_plane"][lobe()], -(y0 + y1) / 2.0)
    slice_node.SetSliceOffset(PLAN["default_plane"][lobe()])
    plane_text()


def set_background(*_):
    slicer.util.setSliceViewerLayers(background=BACKGROUNDS[bg_combo.currentText], fit=False)
    one_plane_brush()


def set_reference(on):
    slicer.util.setSliceViewerLayers(label=reference, labelOpacity=1.0 if on else 0.0, fit=False)


def set_mine(on):
    seg_display.SetVisibility2DOutline(on)


def save_all():
    """Previous save is kept as *.previous.*; returns True only when both files were written."""
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(SEG_FILE):
        shutil.copy2(SEG_FILE, OUT + "/meanbrain_lobes_drawn.previous.seg.nrrd")
    ok = slicer.util.saveNode(seg, SEG_FILE)
    names = vtk.vtkStringArray()
    for s in PLAN["segments"]:
        names.InsertNextValue(s["name"])
    label = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "lobes_export")
    done = slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(seg, names, label, reference, slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY)
    ok = ok and done and slicer.util.saveNode(label, LAB_FILE)
    slicer.mrmlScene.RemoveNode(label)
    save_label.text = ("Saved %s to %s" % (time.strftime("%H:%M:%S"), OUT)) if ok else "SAVE FAILED, see the Python console"
    return ok


lobe_combo.currentIndexChanged.connect(go_lobe)
prev_btn.clicked.connect(lambda: go_plane(-1))
next_btn.clicked.connect(lambda: go_plane(1))
bg_combo.currentIndexChanged.connect(set_background)
ref_box.toggled.connect(set_reference)
mine_box.toggled.connect(set_mine)
save_btn.clicked.connect(save_all)
plane_observer = slice_node.AddObserver(vtk.vtkCommand.ModifiedEvent, plane_text)

dock = qt.QDockWidget("Lobe drawing")
dock.setWidget(panel)
mw = slicer.util.mainWindow()
if mw:
    mw.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
    mw.showMaximized()
slicer.util.setDataProbeVisible(False)            # room for the Segment Editor tools
slicer.util.setModuleHelpSectionVisible(False)
slicer.util.setApplicationLogoVisible(False)
dock.show()
slicer.app.processEvents()
slicer.app.processEvents()
go_lobe()
print("lobe drawing: started from %s; saves to %s" % (started_from, OUT))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--slicer-script-only", action="store_true", help="rewrite slicer_lobe_drawing.py only; the prefill and plan files stay as they are")
    a = ap.parse_args()
    cfg, absp = config(a.config)
    root = absp("synthmorph_outdir")
    out = os.path.join(os.path.dirname(root), "meanbrain_lobe_drawing")
    if a.slicer_script_only:
        with open(os.path.join(out, "slicer_lobe_drawing.py"), "w") as f:
            f.write(SLICER.replace("__D__", out))
        print(os.path.join(out, "slicer_lobe_drawing.py"))
        return
    if os.path.exists(os.path.join(out, "prefill_p02_labels.nii.gz")):
        sys.exit(f"{out} already has prefill_p02_labels.nii.gz; not overwriting")
    os.makedirs(out, exist_ok=True)
    ids = F.label_ids(cfg)
    im = nib.load(os.path.join(absp("bifrost_fwd_check"), "jrc_labels_in_fda_space_1um_lobemask.nii.gz"))
    L = np.asarray(im.dataobj).astype(np.int32)
    to_um = np.diag([-1.0, -1.0, 1.0, 1.0]) @ im.affine
    lo, G = to_um[:3, 3], float(to_um[0, 0])
    phi = np.asarray(np.load(os.path.join(root, "p02", "fda_to_meanbrain_um.npy")))
    out_lab = np.zeros(SHAPE, np.uint16)
    rep = {"grid_shape": list(SHAPE), "max_residual_um": MAX_RESIDUAL_UM, "sides": {}, "regions": {}}

    for side in "LR":
        vals = {n: v for v, n, _ in SEGMENTS if n.endswith(side)}
        mask = np.isin(L, [ids[n] for n in vals])
        i = np.argwhere(mask)
        v0 = np.maximum(np.floor((lo + i.min(0) * G) / GRID_FDA_UM).astype(int) - FDA_PAD_VOX, 0)
        v1 = np.minimum(np.ceil((lo + i.max(0) * G) / GRID_FDA_UM).astype(int) + FDA_PAD_VOX + 1, phi.shape[:3])
        sub = phi[v0[0]:v1[0], v0[1]:v1[1], v0[2]:v1[2]].reshape(-1, 3)
        src = np.indices(tuple(v1 - v0)).reshape(3, -1).T + v0
        b0 = np.maximum(np.floor(sub.min(0)).astype(int), 0)
        b1 = np.minimum(np.ceil(sub.max(0)).astype(int) + 1, SHAPE)
        tgt = np.indices(tuple(b1 - b0)).reshape(3, -1).T + b0
        print(side, "FDA box vox", v0.tolist(), v1.tolist(), "meanbrain box", b0.tolist(), b1.tolist(), "targets", len(tgt), flush=True)
        dist, near = cKDTree(sub).query(tgt, k=1, workers=-1)
        cand = dist <= MAX_START_DIST_UM    # no forward-mapped FDA voxel this close: no preimage in the box, no solve
        p, res = invert(phi, tgt[cand].astype(np.float64), src[near[cand]].astype(np.float64))
        print(side, "solved", int(cand.sum()), "residual > limit", int((res > MAX_RESIDUAL_UM).sum()), "max", float(res.max()), flush=True)
        q = np.rint((p * GRID_FDA_UM - lo) / G).astype(int)
        ok = np.all((q >= 0) & (q < np.array(L.shape)), axis=1)
        got = np.zeros(len(q), np.int32)
        got[ok] = L[q[ok, 0], q[ok, 1], q[ok, 2]]
        keep = res <= MAX_RESIDUAL_UM
        t = tgt[cand]
        by_id = {ids[n]: v for n, v in vals.items()}
        n_dropped_in_label = int(np.isin(got[~keep], list(by_id)).sum())
        rep["sides"][side] = {"targets": int(len(tgt)), "solved": int(cand.sum()), "residual_gt_limit": int((~keep).sum()), "residual_max_um": float(res.max()),
                              "residual_gt_limit_with_a_lobe_label": n_dropped_in_label}
        for jid, value in by_id.items():
            m = keep & (got == jid)
            out_lab[t[m, 0], t[m, 1], t[m, 2]] = value

    plane_rows, per_side = {}, {"L": {}, "R": {}}
    full = np.zeros(SHAPE, np.uint16)
    for value, name, _ in SEGMENTS:
        m = out_lab == value
        cc, k = ndi.label(m)
        sizes = np.bincount(cc.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        kept = cc == big
        holes = int(ndi.binary_fill_holes(kept).sum() - kept.sum())
        full[kept] = value
        zz = np.nonzero(kept.any((0, 1)))[0]
        rep["regions"][name] = {"jrc_id": ids[name], "voxels_before": int(m.sum()), "voxels_kept_um3": int(kept.sum()), "pieces_before": int(k), "voxels_removed": int(m.sum() - kept.sum()),
                                "enclosed_hole_voxels": holes, "first_plane": int(zz[0]), "last_plane": int(zz[-1]),
                                "x_um": [int(np.nonzero(kept.any((1, 2)))[0][[0, -1]][i]) for i in (0, 1)], "y_um": [int(np.nonzero(kept.any((0, 2)))[0][[0, -1]][i]) for i in (0, 1)]}
        plane_rows[name] = kept.sum((0, 1))

    # start planes: multiples of PLANE_STEP where the region exists, plus its first and last plane
    planes = np.zeros(SHAPE, np.uint16)
    n_seed = {}
    for value, name, _ in SEGMENTS:
        area = plane_rows[name]
        zs = np.nonzero(area)[0]
        chosen = sorted({int(z) for z in zs if z % PLANE_STEP == 0} | {int(zs[0]), int(zs[-1])})
        n_seed[name] = chosen
        rep["regions"][name]["start_planes"] = len(chosen)
        for z in chosen:
            sl = planes[:, :, z]
            sl[full[:, :, z] == value] = value
    start_planes = {s: {} for s in "LR"}
    for _, name, _c in SEGMENTS:
        s = name[-1]
        for z in n_seed[name]:
            start_planes[s].setdefault(str(z), []).append(name.split("_")[0])
    view, default_plane = {}, {}
    for s in "LR":
        names = [n for _, n, _c in SEGMENTS if n.endswith(s)]
        xs = [v for n in names for v in rep["regions"][n]["x_um"]]
        ys = [v for n in names for v in rep["regions"][n]["y_um"]]
        view[s] = {"x": [min(xs) - VIEW_PAD_UM, max(xs) + VIEW_PAD_UM], "y": [min(ys) - VIEW_PAD_UM, max(ys) + VIEW_PAD_UM]}
        common = np.min(np.stack([plane_rows[n] for n in names]), 0)    # plane where the smallest of the three regions is largest
        multiples = np.arange(0, SHAPE[2], PLANE_STEP)
        default_plane[s] = int(multiples[np.argmax(common[multiples])])

    save_label(full, AFFINE, os.path.join(out, "prefill_p02_labels.nii.gz"))
    save_label(planes, AFFINE, os.path.join(out, "prefill_p02_planes.nii.gz"))
    with open(os.path.join(out, "prefill_plane_areas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        names = [n for _, n, _c in SEGMENTS]
        w.writerow(["z_um"] + [f"{n}_um2" for n in names] + ["start_plane_regions"])
        for z in range(SHAPE[2]):
            starts = [n for n in names if z in n_seed[n]]
            if any(plane_rows[n][z] for n in names):
                w.writerow([z] + [int(plane_rows[n][z]) for n in names] + [" ".join(starts)])
    for nm, colour_of in (("lobe_colours.ctbl", lambda c: c), ("lobe_reference.ctbl", lambda c: (1.0, 1.0, 1.0))):
        with open(os.path.join(out, nm), "w") as f:
            f.write("# Color table for meanbrain_lobe_drawing\n0 background 0 0 0 0\n")
            for value, name, c in SEGMENTS:
                r, g, b = (int(round(x * 255)) for x in colour_of(c))
                f.write(f"{value} {name} {r} {g} {b} 255\n")
    meta = {"native": os.path.join(os.path.dirname(root), "inputs", "template_syn2_channel_1_centred.nii"), "depthnorm_2um": os.path.join(absp("landmarks_outdir"), "meanbrain_2um_display.nii.gz"),
            "raw_2um": os.path.join(absp("landmarks_outdir"), "meanbrain_2um_raw_display.nii.gz"),
            "segments": [{"value": v, "name": n, "colour": list(c), "jrc_id": ids[n]} for v, n, c in SEGMENTS],
            "start_planes": start_planes, "view_boxes": view, "default_plane": default_plane, "plane_step_um": PLANE_STEP}
    json.dump(meta, open(os.path.join(out, "lobe_planes.json"), "w"), indent=1)
    json.dump(rep, open(os.path.join(out, "prefill_report.json"), "w"), indent=1)
    with open(os.path.join(out, "slicer_lobe_drawing.py"), "w") as f:
        f.write(SLICER.replace("__D__", out))
    print(json.dumps(rep, indent=1))
    print("default planes", default_plane, "view", view)
    print("start planes", {s: len(start_planes[s]) for s in "LR"}, "planes image voxels", int((planes > 0).sum()), "full voxels", int((full > 0).sum()))
    print(out)


if __name__ == "__main__":
    main()
