"""Bridge review in 3D Slicer: meanbrain <-> published FDA through s07, plane by plane. Copied into slicer_review/ as slicer_review.py.

In Slicer (5.x): View > Python Console, paste one line (with this folder's real path):
    p = r"/path/to/slicer_review/slicer_review.py"; exec(open(p).read(), {"__file__": p})

Two side-by-side views always show the same plane (same slice, zoom and pan) and a shared crosshair that follows the mouse.
Space "FDA": left = published thresholded FDA, right = meanbrain pulled into FDA by s07; JRC labels (lobe-masked) as outlines on both;
the bridge's optic-lobe mask as a thick white outline. Space "meanbrain": left = native meanbrain, right = FDA pulled into the meanbrain by the
inverse of s07; meanbrain_combined_labels as outlines on both. Region names under the mouse: panel line and Slicer's Data Probe (bottom left).
Running the line again in the same window replaces the previous review session (other nodes are left alone).
"""
import glob
import json
import os

import numpy as np
import qt
import slicer
import vtk

D = os.path.dirname(os.path.abspath(__file__))
IDX = json.load(open(os.path.join(D, "region_index.json")))
OL_COLOUR = (1.0, 1.0, 1.0)
HL_COLOUR = (1.0, 1.0, 0.0)


def one(pattern):
    hits = sorted(glob.glob(os.path.join(D, pattern)))
    if len(hits) != 1:
        raise RuntimeError("expected one file for %s in %s, found %d" % (pattern, D, len(hits)))
    return hits[0]


def remove(node):
    """The node and its display and storage nodes."""
    extra = []
    for get in ("GetNumberOfDisplayNodes", "GetNumberOfStorageNodes"):
        if hasattr(node, get):
            nth = node.GetNthDisplayNode if "Display" in get else node.GetNthStorageNode
            extra += [nth(i) for i in range(getattr(node, get)())]
    slicer.mrmlScene.RemoveNode(node)
    for e in extra:
        if e is not None and slicer.mrmlScene.IsNodePresent(e):
            slicer.mrmlScene.RemoveNode(e)


# ---- replace a previous review session in this window
prev = getattr(slicer, "_bridge_review", None)
if prev:
    for obj, tag in prev["observers"]:
        try:
            obj.RemoveObserver(tag)
        except Exception:
            pass
    try:
        prev["dock"].close()
        prev["dock"].deleteLater()
    except Exception:
        pass
    for nid in prev["nodes"]:
        n = slicer.mrmlScene.GetNodeByID(nid)
        if n:
            remove(n)
STATE = {"observers": [], "nodes": [], "dock": None}
slicer._bridge_review = STATE


def keep(node):
    STATE["nodes"].append(node.GetID())
    return node


def load(pattern, name, label=False):
    path = one(pattern)
    node = slicer.util.loadLabelVolume(path) if label else slicer.util.loadVolume(path)
    node.SetName(name)
    return keep(node)


def window(node, lo=1.0, hi=99.8):
    a = slicer.util.arrayFromVolume(node)[::2, ::2, ::2]
    a = a[a > 0]
    dn = node.GetDisplayNode()
    dn.AutoWindowLevelOff()
    dn.SetWindowLevelMinMax(*np.percentile(a, (lo, hi)))


slicer.app.pauseRender()
try:
    vols = {
        "fda": (load("fda_space/FDA_published_thresholded_*.nii.gz", "FDA"),
                load("fda_space/meanbrain_s07_in_FDA_*.nii.gz", "meanbrain via s07")),
        "meanbrain": (load("meanbrain_space/meanbrain_[0-9]*um.nii.gz", "meanbrain"),
                      load("meanbrain_space/FDA_in_meanbrain_inverse_s07_*.nii.gz", "FDA via inv s07")),
    }
    for pair in vols.values():
        for v in pair:
            window(v)
    colours = {"fda": keep(slicer.util.loadColorTable(one("fda_labels.ctbl"))),
               "meanbrain": keep(slicer.util.loadColorTable(one("combined_labels.ctbl")))}
    labels = {"fda": load("fda_space/JRC_labels_lobemask_FDA_1um.nii.gz", "JRC labels", label=True),
              "meanbrain": load("meanbrain_space/meanbrain_combined_labels_1um.nii.gz", "combined labels", label=True)}
    for s, node in labels.items():
        node.GetDisplayNode().SetAndObserveColorNodeID(colours[s].GetID())
        for line in open(one(("fda_labels" if s == "fda" else "combined_labels") + ".ctbl")):      # Slicer reads '_' in names as spaces
            f = line.split()
            if f and not line.startswith("#"):
                colours[s].SetColorName(int(f[0]), f[1])
    LAB = {s: slicer.util.arrayFromVolume(n) for s, n in labels.items()}          # K, J, I

    olm_node = load("fda_space/bridge_optic_lobe_mask_FDA_*.nii.gz", "bridge optic-lobe mask", label=True)
    OLM = slicer.util.arrayFromVolume(olm_node).copy()
    OLM_R2I = vtk.vtkMatrix4x4()
    olm_node.GetRASToIJKMatrix(OLM_R2I)
    ol_seg = keep(slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "bridge optic-lobe mask (outline)"))
    ol_seg.CreateDefaultDisplayNodes()
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(olm_node, ol_seg)
    STATE["nodes"].remove(olm_node.GetID())
    remove(olm_node)
    seg0 = ol_seg.GetSegmentation().GetNthSegment(0)
    seg0.SetName("bridge optic-lobe mask")
    seg0.SetColor(*OL_COLOUR)
    od = ol_seg.GetDisplayNode()
    od.SetVisibility3D(False)
    od.SetVisibility2DFill(False)
    od.SetVisibility2DOutline(True)
    od.SetSliceIntersectionThickness(3)
    od.SetOpacity2DOutline(0.85)
finally:
    slicer.app.resumeRender()

HL = {}
for s in ("fda", "meanbrain"):
    h = keep(slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "highlight (%s)" % s))
    h.CreateDefaultDisplayNodes()
    h.SetReferenceImageGeometryParameterFromVolumeNode(labels[s])
    hd = h.GetDisplayNode()
    hd.SetVisibility3D(False)
    hd.SetOpacity2DFill(0.35)
    hd.SetSliceIntersectionThickness(3)
    HL[s] = h

# ---- layout: two linked views
lm = slicer.app.layoutManager()
lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutSideBySideView)
VIEWS = ("Red", "Yellow")
SN = {v: lm.sliceWidget(v).mrmlSliceNode() for v in VIEWS}
CN = {v: lm.sliceWidget(v).mrmlSliceCompositeNode() for v in VIEWS}
for v in VIEWS:
    CN[v].SetLinkedControl(False)          # Slicer's own linking would also copy the volumes; the views are synchronised below
    SN[v].SetUseLabelOutline(True)
    SN[v].SetOrientation("Coronal")
_syncing = [False]


def sync(caller, event=None):
    if _syncing[0]:
        return
    src = caller
    dst = SN["Yellow"] if src.GetID() == SN["Red"].GetID() else SN["Red"]
    _syncing[0] = True
    try:
        dst.GetSliceToRAS().DeepCopy(src.GetSliceToRAS())
        f = src.GetFieldOfView()
        dst.SetFieldOfView(f[0], f[1], f[2])
        o = src.GetXYZOrigin()
        dst.SetXYZOrigin(o[0], o[1], o[2])
        dst.UpdateMatrices()
    finally:
        _syncing[0] = False


for v in VIEWS:
    STATE["observers"].append((SN[v], SN[v].AddObserver(vtk.vtkCommand.ModifiedEvent, sync)))

XH = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
XH.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.ShowBasic)

# ---- panel
panel = qt.QWidget()
form = qt.QFormLayout(panel)
space_combo = qt.QComboBox()
space_combo.addItems(["FDA space (left: FDA, right: meanbrain via s07)", "Meanbrain space (left: meanbrain, right: FDA via inverse s07)"])
form.addRow("Space", space_combo)
orient_combo = qt.QComboBox()
orient_combo.addItems(["Coronal", "Axial", "Sagittal"])
form.addRow("Plane", orient_combo)
lab_box = qt.QCheckBox("Label outlines")
lab_box.checked = True
form.addRow(lab_box)
ol_box = qt.QCheckBox("Bridge optic-lobe mask (thick white outline; FDA space only)")
ol_box.checked = True
form.addRow(ol_box)
follow_box = qt.QCheckBox("Crosshair follows the mouse")
follow_box.checked = True
form.addRow(follow_box)
under = qt.QLabel("")
under.setWordWrap(True)
under.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
form.addRow("Under mouse", under)

region_combo = qt.QComboBox()
region_combo.setEditable(True)
region_combo.setInsertPolicy(qt.QComboBox.NoInsert)


def base(n):
    n = n.replace(" (both)", "")
    return n[:-2] if n[-2:] in ("_L", "_R") else n


NAMES = sorted(set(IDX["fda"]) | set(IDX["meanbrain"]), key=lambda n: (base(n), n))
region_combo.addItems(NAMES)
try:
    comp = region_combo.completer()
    comp.setCompletionMode(qt.QCompleter.PopupCompletion)
    comp.setFilterMode(qt.Qt.MatchContains)
    comp.setCaseSensitivity(qt.Qt.CaseInsensitive)
except Exception:
    pass
form.addRow("Region", region_combo)
row = qt.QHBoxLayout()
jump_btn, clear_btn = qt.QPushButton("Jump + highlight"), qt.QPushButton("Clear highlight")
row.addWidget(jump_btn)
row.addWidget(clear_btn)
form.addRow(row)
region_info = qt.QLabel("Type a name (e.g. IPS, MB_PED, AL); '(both)' entries show left and right on one coronal plane.")
region_info.setWordWrap(True)
form.addRow(region_info)
help_text = qt.QLabel("Fly's left is on screen right in every view. 1 Slicer mm = 1 um. Scroll/zoom/pan in either view; the other follows. "
                      "Shift + mouse also moves the slices of other orientations to the crosshair.")
help_text.setWordWrap(True)
form.addRow(help_text)

CURRENT = {"space": "fda", "region": None}


def space():
    return "fda" if space_combo.currentIndex == 0 else "meanbrain"


def show_layers(*_):
    s = space()
    for i, v in enumerate(VIEWS):
        CN[v].SetBackgroundVolumeID(vols[s][i].GetID())
        CN[v].SetForegroundVolumeID(None)
        CN[v].SetLabelVolumeID(labels[s].GetID() if lab_box.checked else None)
        CN[v].SetLabelOpacity(1.0)
    ol_seg.GetDisplayNode().SetVisibility(s == "fda" and ol_box.checked)
    for k, h in HL.items():
        h.GetDisplayNode().SetVisibility(k == s)


def fit(*_):
    lm.sliceWidget("Red").sliceLogic().FitSliceToAll()
    sync(SN["Red"])


def set_space(*_):
    show_layers()
    fit()
    if CURRENT["region"]:
        jump(CURRENT["region"])


def set_orientation(*_):
    for v in VIEWS:
        SN[v].SetOrientation(orient_combo.currentText)
    fit()


def space_um(s, ras):
    """RAS -> this space's own um coordinates (FDA: x left, y ventral, z posterior; meanbrain: x right, y ventral, z anterior)."""
    r, a, sup = ras
    return (-r, -sup, -a) if s == "fda" else (r, -sup, a)


def label_at(s, ras):
    m = vtk.vtkMatrix4x4()
    labels[s].GetRASToIJKMatrix(m)
    i, j, k = (int(round(c)) for c in m.MultiplyPoint(list(ras) + [1.0])[:3])
    a = LAB[s]
    if 0 <= k < a.shape[0] and 0 <= j < a.shape[1] and 0 <= i < a.shape[2]:
        v = int(a[k, j, i])
        return colours[s].GetColorName(v) if v else "-"
    return "-"


def olm_at(ras):
    i, j, k = (int(round(c)) for c in OLM_R2I.MultiplyPoint(list(ras) + [1.0])[:3])
    if 0 <= k < OLM.shape[0] and 0 <= j < OLM.shape[1] and 0 <= i < OLM.shape[2]:
        return "inside" if OLM[k, j, i] else "outside"
    return "outside"


def on_mouse(caller=None, event=None):
    ras = [0.0, 0.0, 0.0]
    if not XH.GetCursorPositionRAS(ras):
        return
    if follow_box.checked:
        XH.SetCrosshairRAS(ras)
    s = space()
    x, y, z = space_um(s, ras)
    text = "%s  |  %s x, y, z = %.0f, %.0f, %.0f um" % (label_at(s, ras), "FDA" if s == "fda" else "meanbrain", x, y, z)
    if s == "fda":
        text += "  |  optic-lobe mask: " + olm_at(ras)
    under.text = text


STATE["observers"].append((XH, XH.AddObserver(slicer.vtkMRMLCrosshairNode.CursorPositionModifiedEvent, on_mouse)))


def jump(name):
    s = space()
    e = IDX[s].get(name)
    if e is None:
        other = "meanbrain" if s == "fda" else "FDA"
        region_info.text = "%s is not in the %s labels%s." % (name, "FDA" if s == "fda" else "meanbrain",
                                                             (" (it is in the %s labels)" % other) if name in IDX["meanbrain" if s == "fda" else "fda"] else "")
        HL[s].GetSegmentation().RemoveAllSegments()
        return
    seg = HL[s].GetSegmentation()
    seg.RemoveAllSegments()
    sid = seg.AddEmptySegment("highlight", name, HL_COLOUR)
    slicer.util.updateSegmentBinaryLabelmapFromArray(np.isin(LAB[s], e["ids"]).astype(np.uint8), HL[s], sid, labels[s])
    x, y, z = e["point_ras"]
    red = SN["Red"]
    lo, hi = np.array(e["box_ras"][0]), np.array(e["box_ras"][1])
    ext = hi - lo
    m = red.GetSliceToRAS()
    w = sum(abs(m.GetElement(r, 0)) * ext[r] for r in range(3)) * 1.4 + 20
    h = sum(abs(m.GetElement(r, 1)) * ext[r] for r in range(3)) * 1.4 + 20
    dims = red.GetDimensions()
    aspect = float(dims[0]) / max(dims[1], 1)
    fov = (w, w / aspect) if w / h > aspect else (h * aspect, h)
    red.SetFieldOfView(fov[0], fov[1], red.GetFieldOfView()[2])
    red.JumpSliceByCentering(x, y, z)
    XH.SetCrosshairRAS([x, y, z])
    plane = ", ".join("%s %.0f um" % (k.replace("_um", "").replace("_", " "), v) for k, v in e["coronal_plane"].items())
    region_info.text = "%s: centred on its largest coronal section (%s); %d voxels (1 um^3 each)." % (name, plane, e["voxels"])
    CURRENT["region"] = name


def do_jump(*_):
    name = region_combo.currentText.strip()
    if name not in NAMES:
        hits = [n for n in NAMES if n.lower() == name.lower()] or [n for n in NAMES if n.lower().startswith(name.lower())]
        if not hits:
            region_info.text = "No region called '%s'." % name
            return
        name = hits[0]
        region_combo.setCurrentText(name)
    jump(name)


def clear(*_):
    for h in HL.values():
        h.GetSegmentation().RemoveAllSegments()
    CURRENT["region"] = None
    region_info.text = "Highlight cleared."


space_combo.currentIndexChanged.connect(set_space)
orient_combo.currentIndexChanged.connect(set_orientation)
lab_box.toggled.connect(show_layers)
ol_box.toggled.connect(show_layers)
jump_btn.clicked.connect(do_jump)
clear_btn.clicked.connect(clear)
region_combo.lineEdit().returnPressed.connect(do_jump)

dock = qt.QDockWidget("Bridge review")
dock.setWidget(panel)
STATE["dock"] = dock
mw = slicer.util.mainWindow()
if mw:
    mw.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
dock.show()
slicer.util.setDataProbeVisible(True)
show_layers()
slicer.app.processEvents()
fit()
print("bridge review loaded from %s" % D)
