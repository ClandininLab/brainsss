"""
bruker_meta.py -- Bruker / PrairieView metadata placement of a sub-stack (anat0, func0) inside a whole-brain stack
(anat1), ported from David Tadres's whole_brain_imaging_2 (read-only copy in ~/Projects/refs/whole_brain_imaging_2;
"WBI" below). Ported, not imported: David's modules hardcode K:\\ paths and open log files on import.

Sources (WBI file:line), kept as close to the original as the port allows:
  bruker_geometry ............ subvolume_4/sv4_common.py:297-344
  dump_json .................. subvolume_4/sv4_common.py:287-289
  master_geometry ............ subvolume_4/sv4_common.py:70-89   (C.master / C.geometry)
  load_mean .................. subvolume_4/sv4_common.py:101-113, 145-147   (C.load_scan / C.load_np)
  _flat_state, _zxy .......... subvolume_4.2/s42_14a_bruker_placement.py:190-216
  parse_xml, z_table ......... subvolume_4.2/s42_14a_bruker_placement.py:219-279
  scan_meta .................. subvolume_4.2/s42_15_a0a1_metadata_rigid.py:208-244
  meta_offset ................ subvolume_4.2/s42_15_a0a1_metadata_rigid.py:247-265
  fly_meta ................... subvolume_4.2/s42_15_a0a1_metadata_rigid.py:268-283
  jsonable / dump ............ subvolume_4.2/s42_15_a0a1_metadata_rigid.py:186-204

Conventions (David's): every position is "index-um" = voxel index x spacing, origin 0, in the array frame of the
stack ('LSP': axis 0 starts at the fly's left, axis 1 superior, axis 2 posterior). Voxel sizes and shapes come from
master_2P.csv, never from the NIfTI headers (WBI subvolume_4/sv4_common.py:4-6).

Paths: nothing here knows a dataset root. Every function takes the fly directory (<fly_dir>/<scan>/imaging/...,
<fly_dir>/<scan>/moco/...) and the master_2P.csv path from the caller.

Layouts (set_layout, once per process; default "david", which is the code path above, unchanged):
  david ..... <fly>/{anat0,anat1,func0}/imaging/recording_metadata.xml, moco/channel_1_moco_mean_{struct,func}.nii(.gz);
              shape and spacing from master_2P.csv.
  brainsss .. a fly built by brainsss (fly_builder + make_mean_brain): <fly>/{anat_0,anat_1,func_0}/imaging/
              {anatomy,anatomy,functional}.xml, moco/{anatomy,anatomy,functional}_channel_1_moc_mean.nii; shape and
              spacing from the scan's own XML (geometry_from_xml); no master_2P.csv, no scan.json.
func0 is optional in both: scans() lists it only if its XML exists, and every func0 result is NA ("n/a") without it.
"""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

SCANS = ("anat0", "anat1", "func0")
# relative path (no extension) of the ch1 moco mean per scan (WBI subvolume_4/sv4_common.py:56-60, func0 default
# FUNC_MOCO = "func0/moco", :55)
MEAN_FILES = {
    "anat0": "anat0/moco/channel_1_moco_mean_struct",
    "anat1": "anat1/moco/channel_1_moco_mean_struct",
    "func0": "func0/moco/channel_1_moco_mean_func",
}
NII_EXT = (".nii.gz", ".nii")                       # WBI sv4_common.py:63 (prefers .nii.gz)

NA = "n/a"                                          # a result that does not apply (no func0): reported, never a failure
LAYOUTS = {
    "david": dict(
        dirs={"anat0": "anat0", "anat1": "anat1", "func0": "func0"},
        xml={"anat0": "recording_metadata.xml", "anat1": "recording_metadata.xml", "func0": "recording_metadata.xml"},
        means=MEAN_FILES,
        geometry="master_2P.csv"),
    "brainsss": dict(                               # fly_builder.py:251-280 names, make_mean_brain.py:63 '<file>_mean.nii'
        dirs={"anat0": "anat_0", "anat1": "anat_1", "func0": "func_0"},
        xml={"anat0": "anatomy.xml", "anat1": "anatomy.xml", "func0": "functional.xml"},
        means={"anat0": "anat_0/moco/anatomy_channel_1_moc_mean",
               "anat1": "anat_1/moco/anatomy_channel_1_moc_mean",
               "func0": "func_0/moco/functional_channel_1_moc_mean"},
        geometry="xml"),
}
LAYOUT_NAME = "david"
LAYOUT = LAYOUTS[LAYOUT_NAME]
FUNC0_XML_FRAMES = 2000                             # brainsss func0 geometry: enough frames for several volumes


def set_layout(name):
    global LAYOUT_NAME, LAYOUT
    LAYOUT_NAME, LAYOUT = name, LAYOUTS[name]


def scans(fly_dir):
    """The scans of this fly: anat0 and anat1 always (missing files raise where they are read), func0 if its XML exists."""
    return tuple(s for s in SCANS if s != "func0" or xml_path(fly_dir, s).is_file())


# ----------------------------------------------------------------------------------------------- json helpers
def jsonable(o):
    """WBI s42_15:186-199."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def dump(obj, path):
    """WBI s42_15:202-204."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as fh:
        json.dump(jsonable(obj), fh, indent=1)


def dump_json(obj, path):
    """WBI sv4_common.py:287-289 (the format of David's bruker_geometry.json)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ----------------------------------------------------------------------------------------------- files / geometry
def xml_path(fly_dir, scan):
    return Path(fly_dir) / LAYOUT["dirs"][scan] / "imaging" / LAYOUT["xml"][scan]


GEOMETRY_JSON_DIR = None                            # None: <scan>/imaging/ (David's place); else <dir>/bruker_geometry_<scan>.json


def geometry_json_path(fly_dir, scan):
    """WBI sv4_common.py:347-348; redirected to GEOMETRY_JSON_DIR when set (step 0 --geometry-dir)."""
    if GEOMETRY_JSON_DIR is not None:
        return Path(GEOMETRY_JSON_DIR) / "bruker_geometry_{}.json".format(scan)
    return Path(fly_dir) / LAYOUT["dirs"][scan] / "imaging" / "bruker_geometry.json"


def mean_path(fly_dir, scan):
    """WBI sv4_common.py:92-98 (find_file)."""
    for ext in NII_EXT:
        p = Path(fly_dir) / (LAYOUT["means"][scan] + ext)
        if p.is_file():
            return p
    return None


def master_geometry(master_csv, fly, scan):
    """WBI sv4_common.py:70-89: {'shape', 'spacing', 'rate_hz', 't_dim'} of one row of master_2P.csv."""
    import pandas as pd
    df = pd.read_csv(str(master_csv), index_col=0)
    row = df[(df["Fly ID"] == fly) & (df["Expt ID"] == scan)]
    if len(row) != 1:
        raise KeyError("{} {}: {} rows in master_2P.csv".format(fly, scan, len(row)))
    r = row.iloc[0]
    t = r.get("t_dim", np.nan)
    return dict(shape=(int(r["x_dim"]), int(r["y_dim"]), int(r["z_dim"])),
                spacing=(float(r["x_voxel_size"]), float(r["y_voxel_size"]), float(r["z_voxel_size"])),
                rate_hz=float(r["acquisition rate"]), t_dim=None if np.isnan(t) else int(t),
                spectra_physics=float(r["Spectra-Physics Laser"]), fidelity=float(r["Fidelity Laser"]),
                wavelength_sp=float(r["Spectra-Physics laser wavelength"]))


_XML_GEOMETRY = {}


def geometry_from_xml(fly_dir, scan):
    """brainsss layout: master_geometry's dict from the scan's own XML. shape = (pixelsPerLine, linesPerFrame, planes
    per volume from z_table), spacing = (micronsPerPixel X, Y, |piezo step|). The master_2P.csv-only fields (rate,
    t_dim, laser) are None: they are recorded, never used. A negative piezo step still fails scan_meta's
    step_equals_master check, as it would for a David fly."""
    p = xml_path(fly_dir, scan)
    key = str(p.resolve())
    if key not in _XML_GEOMETRY:
        h, hpos, frames, seqs = parse_xml(p, max_frames=FUNC0_XML_FRAMES if scan == "func0" else None)
        zt = z_table(hpos, frames, seqs, full=False)
        _XML_GEOMETRY[key] = dict(
            shape=(int(h["pixelsPerLine"]), int(h["linesPerFrame"]), int(zt["n_planes"])),
            spacing=(float(h["micronsPerPixel[XAxis]"]), float(h["micronsPerPixel[YAxis]"]), abs(float(zt["step_um"]))),
            rate_hz=None, t_dim=None, spectra_physics=None, fidelity=None, wavelength_sp=None)
    return dict(_XML_GEOMETRY[key])


def geometry(fly_dir, fly, scan, master_csv=None):
    """Shape / spacing of one scan: master_2P.csv (david layout) or the scan's XML (brainsss layout)."""
    if LAYOUT["geometry"] == "xml":
        return geometry_from_xml(fly_dir, scan)
    return master_geometry(master_csv, fly, scan)


def load_mean(fly_dir, scan, geo):
    """WBI sv4_common.py:101-113 + 145-147: float32 volume of the moco mean; header ignored, shape checked against
    master_2P.csv. Returns (volume, path, nibabel image)."""
    import nibabel as nib
    p = mean_path(fly_dir, scan)
    if p is None:
        raise FileNotFoundError("{}: no {}.nii(.gz)".format(fly_dir, LAYOUT["means"][scan]))
    img = nib.load(str(p))
    v = np.asarray(img.dataobj, dtype=np.float32)
    if v.ndim == 4:
        v = v[..., 0]
    if tuple(v.shape) != tuple(geo["shape"]):
        raise ValueError("{}: shape {} != master_2P.csv {}".format(p, v.shape, geo["shape"]))
    return v, p, img


# ----------------------------------------------------------------------------------------------- XML parsing
def bruker_geometry(xml_path_):
    """WBI sv4_common.py:297-344, unchanged: scanner volts per voxel (x, y), scan-centre voltages (x, y), Z Focus and
    piezo of the first frame WITH a positionCurrent (usually frame 2: +1 um for anat, +5 um for func0 -- the plane-0
    piezo is taken from z_table instead, WBI s42_15:19-21), pixels per line / lines per frame, microns per pixel."""
    out = {}
    want_top = {"maxVoltage", "minVoltage", "currentScanCenter", "pixelsPerLine", "linesPerFrame", "micronsPerPixel"}
    top_done, z_done = False, False
    for ev, el in ET.iterparse(str(xml_path_), events=("end",)):
        tag = el.tag
        if tag == "PVStateShard":
            if not top_done:
                for pv in el.findall("PVStateValue"):
                    key = pv.get("key")
                    if key in want_top:
                        if pv.get("value") is not None:
                            out[key] = float(pv.get("value"))
                        else:
                            out[key] = {iv.get("index"): float(iv.get("value")) for iv in pv.findall("IndexedValue")}
                if all(k in out for k in want_top):
                    top_done = True
            if z_done or not el.find("PVStateValue[@key='positionCurrent']"):
                el.clear()
        elif tag == "Frame":
            if not z_done:
                pc = el.find("./PVStateShard/PVStateValue[@key='positionCurrent']")
                if pc is not None:
                    z = {sv.get("description"): float(sv.get("value"))
                         for sv in pc.findall("./SubindexedValues[@index='ZAxis']/SubindexedValue")}
                    out["z_focus_um"] = z.get("Z Focus")
                    out["piezo_um"] = z.get("Bruker 400 \u03bcm Piezo")
                    xy = {ax: pc.find("./SubindexedValues[@index='{}']/SubindexedValue".format(ax))
                          for ax in ("XAxis", "YAxis")}
                    out["stage_xy"] = {ax: (float(e.get("value")) if e is not None else None) for ax, e in xy.items()}
                    z_done = True
            el.clear()
        elif tag == "Sequence":
            el.clear()
        if top_done and z_done:
            break
    if not (top_done and z_done):
        raise ValueError("{}: missing fields, got {}".format(xml_path_, sorted(out)))
    vx = abs(out["maxVoltage"]["XAxis"] - out["minVoltage"]["XAxis"]) / out["pixelsPerLine"]
    vy = abs(out["maxVoltage"]["YAxis"] - out["minVoltage"]["YAxis"]) / out["linesPerFrame"]
    return dict(volt_per_voxel=(vx, vy), scan_center_volt=(out["currentScanCenter"]["XAxis"], out["currentScanCenter"]["YAxis"]),
                z_focus_um=out["z_focus_um"], piezo_um=out["piezo_um"], stage_xy=out["stage_xy"],
                pixels_per_line=out["pixelsPerLine"], lines_per_frame=out["linesPerFrame"],
                microns_per_pixel=out["micronsPerPixel"])


def _flat_state(shard):
    """WBI s42_14a:190-203."""
    out = {}
    for pv in shard.findall("PVStateValue"):
        k = pv.get("key")
        if pv.get("value") is not None:
            out[k] = pv.get("value")
            continue
        for iv in pv.findall("IndexedValue"):
            out["{}[{}]".format(k, iv.get("index")) + ("({})".format(iv.get("description")) if iv.get("description") else "")] = iv.get("value")
        for sv in pv.findall("SubindexedValues"):
            for s in sv.findall("SubindexedValue"):
                d = s.get("description")
                out["{}[{}][{}]".format(k, sv.get("index"), s.get("subindex")) + ("({})".format(d) if d else "")] = s.get("value")
    return out


def _zxy(pc):
    """WBI s42_14a:206-216: positionCurrent element -> (z_focus, piezo, stage_x, stage_y)."""
    z = {s.get("description") or s.get("subindex"): float(s.get("value"))
         for s in pc.findall("./SubindexedValues[@index='ZAxis']/SubindexedValue")}
    zf = z.get("Z Focus")
    pz = next((v for k, v in z.items() if k and "Piezo" in k), None)
    xy = []
    for ax in ("XAxis", "YAxis"):
        e = pc.find("./SubindexedValues[@index='{}']/SubindexedValue".format(ax))
        xy.append(None if e is None else float(e.get("value")))
    return zf, pz, xy[0], xy[1]


def parse_xml(path, max_frames=None):
    """WBI s42_14a:219-244: (header dict, header (zf, pz, sx, sy), frames list, sequence attribs)."""
    header, hpos, frames, seqs, cyc = {}, None, [], [], None
    for ev, el in ET.iterparse(str(path), events=("start", "end")):
        if ev == "start":
            if el.tag == "Sequence":
                if max_frames == 0:
                    break
                cyc = int(el.get("cycle"))
                seqs.append(dict(el.attrib))
            continue
        if el.tag == "PVStateShard" and cyc is None and not header:
            header = _flat_state(el)
            pc = el.find("PVStateValue[@key='positionCurrent']")
            hpos = _zxy(pc) if pc is not None else None
        elif el.tag == "Frame":
            pc = el.find("./PVStateShard/PVStateValue[@key='positionCurrent']")
            zf, pz, sx, sy = _zxy(pc) if pc is not None else (None,) * 4
            frames.append(dict(cycle=cyc, index=int(el.get("index")), abs_t=float(el.get("absoluteTime")),
                               zf=zf, pz=pz, sx=sx, sy=sy))
            el.clear()
            if max_frames and len(frames) >= max_frames:
                break
        elif el.tag == "Sequence":
            el.clear()
    return header, hpos, frames, seqs


def z_table(hpos, frames, seqs, full=True):
    """WBI s42_14a:247-279: plane -> piezo table of one stack. Rule R: a frame without positionCurrent is at the header
    position; bidirectional volumes: even cycles reversed (as tiff_to_nii does)."""
    import pandas as pd
    hz, hp = hpos[0], hpos[1]
    df = pd.DataFrame(frames)
    df["explicit"] = df["pz"].notna()
    df["pz_f"] = df["pz"].fillna(hp)
    df["zf_f"] = df["zf"].fillna(hz)
    n = int(df.groupby("cycle").size().mode()[0])
    bidir = seqs[0].get("bidirectionalZ") == "True"
    cyc = sorted(df["cycle"].unique())
    tab = []
    for c in cyc:
        v = df[df["cycle"] == c]["pz_f"].to_numpy()
        if len(v) != n:
            continue
        tab.append(v[::-1] if (bidir and c % 2 == 0) else v)
    tab = np.array(tab)
    step = np.diff(tab[0])
    first_explicit = df[(df["cycle"] == cyc[0]) & df["explicit"]].iloc[0]
    line = tab[0][0] + np.arange(n) * step[0]
    out = dict(header_piezo=hp, header_zfocus=hz, n_planes=n, n_volumes_checked=len(tab), bidirectional=bidir,
               plane0_piezo=float(tab[0][0]), last_piezo=float(tab[0][-1]), step_um=float(step[0]),
               constant_step=bool(np.all(step == step[0])), all_volumes_identical=bool(np.all(tab == tab[0])),
               rule_R_consistent=bool(np.all(tab == line)),
               frames_without_position=int((~df["explicit"]).sum()),
               first_explicit_frame=int(first_explicit["index"]), first_explicit_piezo=float(first_explicit["pz"]),
               z_focus_values=sorted(set(df["zf_f"].round(3))),
               stage_xy_values=sorted(set(zip(df["sx"].dropna(), df["sy"].dropna()))))
    if full:
        t = df[df["cycle"] == cyc[0]]["abs_t"].to_numpy()
        out["plane_period_s"] = float(np.median(np.diff(t)))
    return out


# ----------------------------------------------------------------------------------------------- placement
def scan_meta(fly_dir, fly, scan, master_csv):
    """WBI s42_15:208-244: XML plane table + header of one stack, with David's assertions; geometry fields from
    bruker_geometry.json (which must exist: s42_15 reads it with a plain json.load, :215)."""
    geo = geometry(fly_dir, fly, scan, master_csv)
    xml = xml_path(fly_dir, scan)
    max_frames = 3 * geo["shape"][2] if scan == "func0" else None    # func0 XMLs are 220-340 MB: 3 volumes suffice
    h, hpos, frames, seqs = parse_xml(xml, max_frames=max_frames)
    zt = z_table(hpos, frames, seqs, full=False)
    g = json.load(open(str(geometry_json_path(fly_dir, scan))))
    m = dict(scan=scan, xml=str(xml), plane0=zt["plane0_piezo"], last_piezo=zt["last_piezo"], step_um=zt["step_um"],
             n_planes=zt["n_planes"], n_volumes_checked=zt["n_volumes_checked"], bidirectional=zt["bidirectional"],
             zfocus=zt["z_focus_values"][0], header_piezo=zt["header_piezo"], json_piezo=g["piezo_um"],
             json_zfocus=g["z_focus_um"], cx=g["scan_center_volt"][0], cy=g["scan_center_volt"][1],
             dvx=g["volt_per_voxel"][0], dvy=g["volt_per_voxel"][1], ppl=g["pixels_per_line"], lpf=g["lines_per_frame"],
             mpp=g["microns_per_pixel"]["XAxis"], mpp_y=g["microns_per_pixel"]["YAxis"],
             minVx=float(h["minVoltage[XAxis]"]), maxVx=float(h["maxVoltage[XAxis]"]),
             minVy=float(h["minVoltage[YAxis]"]), maxVy=float(h["maxVoltage[YAxis]"]),
             zoom=float(h["opticalZoom"]), rotation=float(h["rotation"]))
    stage = [v for v in zt["stage_xy_values"]] + ([(hpos[2], hpos[3])] if hpos[2] is not None else [])
    checks = dict(
        all_volumes_identical=bool(zt["all_volumes_identical"]),
        rule_R_consistent=bool(zt["rule_R_consistent"]),
        constant_step=bool(zt["constant_step"]),
        step_equals_master=abs(zt["step_um"] - geo["spacing"][2]) < 1e-6,
        n_planes_equals_master=zt["n_planes"] == geo["shape"][2],
        constant_z_focus=len(zt["z_focus_values"]) == 1,
        stage_xy_zero=all(abs(x) < 1e-9 and abs(y) < 1e-9 for x, y in stage if x is not None and y is not None),
        y_galvo_descending=m["minVy"] > m["maxVy"],
        x_galvo_ascending=m["minVx"] < m["maxVx"],
        json_matches_header=(int(h["pixelsPerLine"]) == m["ppl"] and int(h["linesPerFrame"]) == m["lpf"]
                             and abs(float(h["micronsPerPixel[XAxis]"]) - m["mpp"]) < 1e-9),
        json_centre_matches_voltages=(abs((m["minVx"] + m["maxVx"]) / 2 - m["cx"]) < 1e-4
                                      and abs((m["minVy"] + m["maxVy"]) / 2 - m["cy"]) < 1e-4),
        rotation_zero=abs(m["rotation"]) < 1e-9,
        mpp_isotropic=abs(m["mpp"] - m["mpp_y"]) < 1e-9)
    m["checks"] = checks
    m["json_piezo_minus_plane0"] = m["json_piezo"] - m["plane0"]
    return m


def meta_offset(m0, m1):
    """WBI s42_15:247-265, unchanged: index-um of the sub-stack's voxel (0,0,0) in the reference stack m1 (origin 0).
    Pixel i covers galvo voltages [minV + i dV, minV + (i + 1) dV] (dV signed), so its centre is minV + (i + 1/2) dV;
    for equal pixel sizes the half-pixel terms cancel; for func0 (2.61 vs 0.65 um pixels) they matter by ~1 um.
    y uses a MINUS: the y galvo voltage falls as the line index rises (WBI s42_15:13-18)."""
    mpp0, mpp1 = m0["mpp"], m1["mpp"]
    vpu_x, vpu_y = m1["dvx"] / mpp1, m1["dvy"] / mpp1               # V per um (the json stores magnitudes)
    half = (mpp0 - mpp1) / 2
    x0 = (m1["ppl"] * mpp1 - m0["ppl"] * mpp0) / 2 + half + (m0["cx"] - m1["cx"]) / vpu_x
    y0 = (m1["lpf"] * mpp1 - m0["lpf"] * mpp0) / 2 + half - (m0["cy"] - m1["cy"]) / vpu_y   # MINUS
    z0 = (m0["zfocus"] + m0["plane0"]) - (m1["zfocus"] + m1["plane0"])
    dV = lambda m, ax, n: (m["maxV" + ax] - m["minV" + ax]) / m[n]  # signed V per pixel, from the XML
    vc = lambda m, ax, n: m["minV" + ax] + 0.5 * dV(m, ax, n)       # voltage at the centre of pixel 0
    vx0 = (vc(m0, "x", "ppl") - vc(m1, "x", "ppl")) / dV(m1, "x", "ppl") * mpp1
    vy0 = (vc(m0, "y", "lpf") - vc(m1, "y", "lpf")) / dV(m1, "y", "lpf") * mpp1
    old_y0 = (m1["lpf"] * mpp1 - m0["lpf"] * mpp0) / 2 + half + (m0["cy"] - m1["cy"]) / vpu_y  # sv4_03 SIGN_Y = +1 (wrong)
    old_z0 = (m0["json_zfocus"] + m0["json_piezo"]) - (m1["json_zfocus"] + m1["json_piezo"])
    return dict(x0=x0, y0=y0, z0=z0, volt_x0=vx0, volt_y0=vy0, dVy_signed=dV(m1, "y", "lpf"), old_y0_sv4_03=old_y0,
                old_z0_json=old_z0, pan_y_um=(m0["cy"] - m1["cy"]) / vpu_y)


VOLT_TOL_UM = 0.05                                     # WBI s42_15:277


def fly_meta(fly_dir, fly, master_csv):
    """WBI s42_15:268-283: the three scans' metadata, anat0 / func0 voxel (0,0,0) in anat1 and func0 in anat0, the
    protocol (A = Z Focus moved > 1 um between anat0 and anat1) and the start (x0, y0, z0). Raises like David's on any
    failed assertion or a formula / voltage-match disagreement > 0.05 um. Without func0, its two offsets are NA."""
    m = {s: scan_meta(fly_dir, fly, s, master_csv) for s in scans(fly_dir)}
    off = meta_offset(m["anat0"], m["anat1"])
    off_f = meta_offset(m["func0"], m["anat1"]) if "func0" in m else NA
    off_f0 = meta_offset(m["func0"], m["anat0"]) if "func0" in m else NA
    bad = {"{}.{}".format(s, k): v for s in m for k, v in m[s]["checks"].items() if not v}
    if bad:
        raise AssertionError("{}: metadata assertions failed: {}".format(fly, bad))
    for o, name in ((off, "anat0"), (off_f, "func0")):
        if o is NA:
            continue
        if abs(o["x0"] - o["volt_x0"]) > VOLT_TOL_UM or abs(o["y0"] - o["volt_y0"]) > VOLT_TOL_UM:
            raise AssertionError("{} {}: scan-centre formula != voltage match ({:.3f}/{:.3f}, {:.3f}/{:.3f})".format(
                fly, name, o["x0"], o["volt_x0"], o["y0"], o["volt_y0"]))
    dzf = m["anat0"]["zfocus"] - m["anat1"]["zfocus"]
    return dict(fly=fly, scans=m, anat0_in_anat1=off, func0_in_anat1=off_f, func0_in_anat0=off_f0,
                z_focus_move_um=dzf, protocol="A" if abs(dzf) > 1.0 else "B",
                start=[off["x0"], off["y0"], off["z0"]])
