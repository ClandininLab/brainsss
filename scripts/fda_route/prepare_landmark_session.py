"""Write the Slicer session script: one editable point set (p01 FDA route), other routes as locked, toggleable markers.

    python prepare_landmark_session.py --config config_synthmorph.json

Writes <landmarks_outdir>/session/slicer_session_landmarks.py. Run prepare_correction_routes.py and
prepare_correction_jrcnative.py first. The script resumes from session/meanbrain_landmarks_session.mrk.json if that exists.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synthmorph_prepare import config  # noqa: E402

SCRIPT = r'''"""3D Slicer landmark session. In Slicer's Python console:
    exec(open(r"@SELF@").read())
Editable node: landmarks_EDIT. Marker sets are locked. Use the "Landmark session" panel; Save writes the session file.
"""
import os
import qt
import slicer

D = r"@D@"
SAVE = os.environ.get("LANDMARK_SESSION_SAVE", D + "/session/meanbrain_landmarks_session.mrk.json")
START = D + "/predicted_p01/meanbrain_landmarks_predicted.mrk.json"
# name: (file, colour, glyph)
MARKERS = {
    "p01_FDAroute_start": ("predicted_p01", (1.0, 0.55, 0.0), "Cross2D"),
    "s07_FDAroute": ("predicted_s07", (0.0, 1.0, 1.0), "Cross2D"),
    "d01_FDAroute": ("predicted_d01", (0.2, 1.0, 0.2), "Cross2D"),
    "p01_JRCnative": ("predicted_jrcnative_p01", (1.0, 0.55, 0.0), "Circle2D"),
    "s07_JRCnative": ("predicted_jrcnative_s07", (0.0, 1.0, 1.0), "Circle2D"),
    "d01_JRCnative": ("predicted_jrcnative_d01", (0.2, 1.0, 0.2), "Circle2D"),
}
UNSURE = "unsure"

vol = slicer.util.loadVolume(D + "/meanbrain_2um_display.nii.gz")
raw = slicer.util.loadVolume(D + "/meanbrain_2um_raw_display.nii.gz")   # raw intensities, pick as background to compare
ct = slicer.util.loadColorTable(D + "/jrc_labels.ctbl")
lab = slicer.util.loadLabelVolume(D + "/predicted_p01/meanbrain_jrc_labels_predicted_p01.nii.gz")
lab.SetName("JRC_labels_predicted_p01")
lab.GetDisplayNode().SetAndObserveColorNodeID(ct.GetID())
slicer.util.setSliceViewerLayers(background=vol, label=lab, labelOpacity=0.0, fit=True)
lm = slicer.app.layoutManager()
for v in ("Red", "Yellow", "Green"):
    lm.sliceWidget(v).mrmlSliceNode().SetUseLabelOutline(True)

fixed = {}
for name, (folder, colour, glyph) in MARKERS.items():
    n = slicer.util.loadMarkups(D + "/" + folder + "/meanbrain_landmarks_predicted.mrk.json")
    n.SetName(name)
    n.SetLocked(True)
    d = n.GetDisplayNode()
    d.SetSelectedColor(*colour)
    d.SetColor(*colour)
    d.SetGlyphType(getattr(slicer.vtkMRMLMarkupsDisplayNode, glyph))
    d.SetUseGlyphScale(True)
    d.SetGlyphScale(1.5)
    d.SetPointLabelsVisibility(False)
    d.SetVisibility(False)
    fixed[name] = n

pts = slicer.util.loadMarkups(SAVE if os.path.exists(SAVE) else START)
pts.SetName("landmarks_EDIT")
dn = pts.GetDisplayNode()
dn.SetTextScale(3.0)
dn.SetUseGlyphScale(True)
dn.SetGlyphScale(2.5)
dn.SetSelectedColor(1.0, 1.0, 0.0)       # normal points
dn.SetColor(1.0, 0.1, 0.1)                # points marked unsure
for i in range(pts.GetNumberOfControlPoints()):
    pts.SetNthControlPointSelected(i, pts.GetNthControlPointDescription(i) != UNSURE)
try:
    slicer.modules.markups.logic().SetActiveList(pts)
except AttributeError:
    slicer.modules.markups.logic().SetActiveListID(pts)

panel = qt.QWidget()
form = qt.QFormLayout(panel)
combo = qt.QComboBox()
for i in range(pts.GetNumberOfControlPoints()):
    combo.addItem(pts.GetNthControlPointLabel(i))
form.addRow("Landmark", combo)
row = qt.QHBoxLayout()
prev_btn, next_btn = qt.QPushButton("Previous"), qt.QPushButton("Next")
row.addWidget(prev_btn)
row.addWidget(next_btn)
form.addRow(row)
unsure_box = qt.QCheckBox("Unsure (cannot identify this point)")
form.addRow(unsure_box)
status = qt.QLabel("")
form.addRow(status)
checks = {}
for name, (folder, colour, glyph) in MARKERS.items():
    cb = qt.QCheckBox("%s (%s)" % (name, "x" if glyph == "Cross2D" else "o"))
    cb.setStyleSheet("color: rgb(%d,%d,%d)" % tuple(int(c * 255) for c in colour))
    cb.toggled.connect(lambda on, nd=fixed[name]: nd.GetDisplayNode().SetVisibility(on))
    form.addRow(cb)
    checks[name] = cb
all_on = qt.QPushButton("All markers on")
all_off = qt.QPushButton("All markers off")
form.addRow(all_on, all_off)
save_btn = qt.QPushButton("Save session")
form.addRow(save_btn)


def index_of(label):
    for i in range(pts.GetNumberOfControlPoints()):
        if pts.GetNthControlPointLabel(i) == label:
            return i
    return -1


def refresh_combo():
    have = {pts.GetNthControlPointLabel(i) for i in range(pts.GetNumberOfControlPoints())}
    combo.blockSignals(True)
    for j in reversed(range(combo.count)):
        if combo.itemText(j) not in have:
            combo.removeItem(j)
    combo.blockSignals(False)


def show_current(*_):
    i = index_of(combo.currentText)
    if i < 0:
        return
    unsure_box.blockSignals(True)
    unsure_box.checked = pts.GetNthControlPointDescription(i) == UNSURE
    unsure_box.blockSignals(False)
    slicer.modules.markups.logic().JumpSlicesToNthPointInMarkup(pts.GetID(), i, True)
    n_unsure = sum(pts.GetNthControlPointDescription(k) == UNSURE for k in range(pts.GetNumberOfControlPoints()))
    status.text = "%d of %d, %d marked unsure" % (combo.currentIndex + 1, combo.count, n_unsure)


def set_unsure(on):
    i = index_of(combo.currentText)
    if i >= 0:
        pts.SetNthControlPointDescription(i, UNSURE if on else "")
        pts.SetNthControlPointSelected(i, not on)
    show_current()


def step(k):
    refresh_combo()
    combo.currentIndex = (combo.currentIndex + k) % combo.count


def set_all(on):
    for cb in checks.values():
        cb.checked = on


def save_session():
    os.makedirs(os.path.dirname(SAVE), exist_ok=True)
    ok = slicer.util.saveNode(pts, SAVE)
    status.text = ("saved " if ok else "SAVE FAILED ") + SAVE
    return ok


combo.currentIndexChanged.connect(show_current)
unsure_box.toggled.connect(set_unsure)
prev_btn.clicked.connect(lambda: step(-1))
next_btn.clicked.connect(lambda: step(1))
all_on.clicked.connect(lambda: set_all(True))
all_off.clicked.connect(lambda: set_all(False))
save_btn.clicked.connect(save_session)

dock = qt.QDockWidget("Landmark session")
dock.setWidget(panel)
mw = slicer.util.mainWindow()
if mw:
    mw.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
dock.show()
show_current()
print("session: %d editable points in landmarks_EDIT, from %s; %d locked marker sets" %
      (pts.GetNumberOfControlPoints(), os.path.basename(SAVE if os.path.exists(SAVE) else START), len(fixed)))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    _, absp = config(a.config)
    d = absp("landmarks_outdir")
    sd = os.path.join(d, "session")
    os.makedirs(sd, exist_ok=True)
    p = os.path.join(sd, "slicer_session_landmarks.py")
    with open(p, "w") as f:
        f.write(SCRIPT.replace("@SELF@", p).replace("@D@", d))
    print(p)


if __name__ == "__main__":
    main()
