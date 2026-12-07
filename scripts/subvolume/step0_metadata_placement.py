"""
step0_metadata_placement.py -- STEP 0 of placing a fly's subvolume (anat0, func0) into its own whole brain (anat1)
with David Tadres's method (whole_brain_imaging_2, subvolume_4.2/s42_15_a0a1_metadata_rigid.py, METHOD step 1,
:23-27): Bruker-metadata placement ONLY. No registration, no fitting, no search.

  1. bruker_geometry.json for anat0 / anat1 / func0 from the XMLs (WBI sv4_common.py:297-360) into
     <fly_dir>/<scan>/imaging/ (David's s42_15 reads them, :215; they are not kept on Oak), or with --geometry-dir
     into <geometry-dir>/bruker_geometry_<scan>.json (leaves the scan folders untouched; run_subvolume_fly.sbatch).
  2. Checks: XML vs master_2P.csv vs scan.json vs .nii.gz headers (shape, voxel size); David's per-scan assertions
     (s42_15:226-241); formula vs sign-free voltage match < 0.05 um (s42_15:276-279) for anat0-in-anat1,
     func0-in-anat1 and func0-in-anat0.
  3. <out>/meta.json = David's fly_meta (s42_15:268-283), same fields.
  4. anat0 mean resampled into the anat1 grid by the metadata translation (u = q + start, trilinear, 0 outside):
     <out>/anat0_in_anat1_meta.nii.gz, header copied from the anat1 mean so the two overlay in any viewer.
  5. <out>/overlay.png: 3 anat1 planes through the subvolume (25 / 50 / 75 % of the anat0 depth); per plane, left =
     anat1 with the anat0 footprint outline, right = anat1 (magenta) + placed anat0 (green), cropped to the footprint.
  6. <out>/checks.json: every check with pass / fail.

Frames (David's): index-um = voxel index x spacing, origin 0, array axes 'LSP' (0: left->right, 1: superior->
inferior, 2: posterior->anterior). Spacing from master_2P.csv; the NIfTI headers are not trusted.

Usage (local; paths are arguments, no dataset root in the code):
  python scripts/subvolume/step0_metadata_placement.py --fly-dir subvolume_work/fly_047 \
      --master-csv subvolume_work/master_2P.csv [--fly fly_047] [--out subvolume_work/fly_047/step0]
  python scripts/subvolume/step0_metadata_placement.py --layout brainsss --fly-dir subvolume_work/fly_009_new

--layout brainsss (bruker_meta.LAYOUTS): a brainsss-built fly (anat_0 / anat_1 [/ func_0], anatomy.xml, *_moc_mean.nii);
geometry from each scan's XML instead of master_2P.csv / scan.json; checks.json gets 'notes' on what that changes.
Without func0 (either layout) the func0 results are "n/a": listed in summary.not_applicable, never counted as failed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bruker_meta as BM                                 # noqa: E402

PLANE_FRACTIONS = (0.25, 0.5, 0.75)
CROP_MARGIN_UM = 15.0


def log(msg):
    print("[{}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)


# ----------------------------------------------------------------------------------------------- 1 + 2
def write_geometry_jsons(fly_dir):
    out = {}
    for s in BM.scans(fly_dir):
        t0 = time.time()
        g = BM.bruker_geometry(BM.xml_path(fly_dir, s))
        BM.dump_json(g, BM.geometry_json_path(fly_dir, s))
        out[s] = g
        log("{}: bruker_geometry.json written ({:.1f} s)".format(s, time.time() - t0))
    return out


def geometry_checks(fly_dir, fly, master_csv, bg):
    """Shape / voxel size: master_2P.csv vs XML (bruker_geometry) vs scan.json vs .nii.gz header."""
    if BM.LAYOUT["geometry"] == "xml":
        return geometry_checks_xml(fly_dir, bg)
    import nibabel as nib
    rows = {}
    for s in bg:
        geo = BM.master_geometry(master_csv, fly, s)
        sj = json.load(open(str(Path(fly_dir) / s / "imaging" / "scan.json")))
        p = BM.mean_path(fly_dir, s)
        img = nib.load(str(p))
        g = bg[s]
        mpp = g["microns_per_pixel"]
        xml_shape_xy = (int(g["pixels_per_line"]), int(g["lines_per_frame"]))
        xml_sp = (mpp["XAxis"], mpp["YAxis"], mpp["ZAxis"])
        sj_shape = (sj["x_dim"], sj["y_dim"], sj["z_dim"])
        sj_sp = (sj["x_voxel_size"], sj["y_voxel_size"], sj["z_voxel_size"])
        hdr_shape = tuple(int(v) for v in img.shape[:3])
        hdr_zooms = tuple(float(v) for v in img.header.get_zooms()[:3])
        c = dict(
            xml_xy_shape_eq_master=xml_shape_xy == tuple(geo["shape"][:2]),
            xml_spacing_eq_master=bool(np.allclose(xml_sp, geo["spacing"], atol=1e-9)),
            scanjson_shape_eq_master=tuple(int(v) for v in sj_shape) == tuple(geo["shape"]),
            scanjson_spacing_eq_master=bool(np.allclose(sj_sp, geo["spacing"], atol=1e-9)),
            nii_shape_eq_master=hdr_shape == tuple(geo["shape"]),
        )
        rows[s] = dict(master_shape=geo["shape"], master_spacing=geo["spacing"], xml_xy_shape=xml_shape_xy,
                       xml_spacing=xml_sp, scanjson_shape=sj_shape, scanjson_spacing=sj_sp, nii_path=str(p),
                       nii_shape=hdr_shape, nii_dtype=str(img.get_data_dtype()), nii_zooms=hdr_zooms,
                       nii_affine_is_identity=bool(np.allclose(img.affine, np.eye(4))),
                       nii_zooms_eq_master=bool(np.allclose(hdr_zooms, geo["spacing"], atol=1e-6)),
                       laser=dict(spectra_physics_mW=geo["spectra_physics"], fidelity_mW=geo["fidelity"],
                                  spectra_physics_nm=geo["wavelength_sp"]),
                       checks=c)
    return rows


def geometry_checks_xml(fly_dir, bg):
    """brainsss layout (no master_2P.csv, no scan.json): the XML geometry (bruker_meta.geometry_from_xml) against the
    moco mean's shape, and the XML's micronsPerPixel ZAxis against its piezo step. Header zooms recorded, not checked."""
    import nibabel as nib
    rows = {}
    for s in bg:
        geo = BM.geometry_from_xml(fly_dir, s)
        p = BM.mean_path(fly_dir, s)
        if p is None:
            raise FileNotFoundError("{}: no {}.nii(.gz)".format(fly_dir, BM.LAYOUT["means"][s]))
        img = nib.load(str(p))
        mpp = bg[s]["microns_per_pixel"]
        hdr_shape = tuple(int(v) for v in img.shape[:3])
        hdr_zooms = tuple(float(v) for v in img.header.get_zooms()[:3])
        c = dict(nii_shape_eq_xml=hdr_shape == tuple(geo["shape"]),
                 xml_z_um_eq_piezo_step=bool(abs(mpp["ZAxis"] - geo["spacing"][2]) < 1e-6))
        rows[s] = dict(xml_shape=geo["shape"], xml_spacing=geo["spacing"],
                       xml_microns_per_pixel=(mpp["XAxis"], mpp["YAxis"], mpp["ZAxis"]), nii_path=str(p),
                       nii_shape=hdr_shape, nii_dtype=str(img.get_data_dtype()), nii_zooms=hdr_zooms,
                       nii_affine_is_identity=bool(np.allclose(img.affine, np.eye(4))),
                       nii_zooms_eq_xml=bool(np.allclose(hdr_zooms, geo["spacing"], atol=1e-6)),
                       checks=c)
    return rows


# ----------------------------------------------------------------------------------------------- 4
def place_into(sub, sp_sub, ref_shape, sp_ref, start_um):
    """Metadata-only placement: sub voxel q (index-um) lands at u = q + start in the reference grid. Resample sub into
    the reference grid (trilinear, 0 outside). Returns (volume in ref grid, footprint bool mask)."""
    from scipy.ndimage import map_coordinates
    sp_sub, sp_ref, start = (np.asarray(v, float) for v in (sp_sub, sp_ref, start_um))
    ext = (np.asarray(sub.shape) - 1) * sp_sub                       # last voxel centre, index-um of sub
    lo = np.maximum(np.ceil((start - 1e-6) / sp_ref).astype(int), 0)
    hi = np.minimum(np.floor((start + ext + 1e-6) / sp_ref).astype(int) + 1, ref_shape)
    out = np.zeros(ref_shape, np.float32)
    foot = np.zeros(ref_shape, bool)
    if np.any(hi <= lo):
        return out, foot
    axes = [np.arange(a, b) * s for a, b, s in zip(lo, hi, sp_ref)]   # index-um in the ref grid
    idx = [(ax - st) / s for ax, st, s in zip(axes, start, sp_sub)]   # fractional sub index
    for k, zk in enumerate(idx[2]):                                  # plane by plane (memory)
        X, Y = np.meshgrid(idx[0], idx[1], indexing="ij")
        Z = np.full_like(X, zk)
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2] + k] = map_coordinates(sub, [X, Y, Z], order=1, mode="constant", cval=0.0)
    foot[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return out, foot


# ----------------------------------------------------------------------------------------------- 5
def _norm(img, lo_pct=0.5, hi_pct=99.5):
    v = img[img > 0]
    if v.size < 10:
        return np.zeros_like(img)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def figure(a1, placed, foot, sp1, start, sub_shape, sp_sub, fly, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    zs = [int(round((start[2] + f * (sub_shape[2] - 1) * sp_sub[2]) / sp1[2])) for f in PLANE_FRACTIONS]
    xs, ys = np.where(foot.any(axis=(1, 2)))[0], np.where(foot.any(axis=(0, 2)))[0]
    m = [int(round(CROP_MARGIN_UM / s)) for s in sp1[:2]]
    cx = slice(max(xs[0] - m[0], 0), min(xs[-1] + 1 + m[0], a1.shape[0]))
    cy = slice(max(ys[0] - m[1], 0), min(ys[-1] + 1 + m[1], a1.shape[1]))
    fig, axs = plt.subplots(3, 2, figsize=(15, 13), gridspec_kw=dict(width_ratios=[a1.shape[0], cx.stop - cx.start]))
    for r, (f, z) in enumerate(zip(PLANE_FRACTIONS, zs)):
        A = _norm(a1[:, :, z])
        k0 = (z * sp1[2] - start[2]) / sp_sub[2]
        ax = axs[r, 0]
        ax.imshow(A.T, cmap="gray", origin="upper", extent=(0, a1.shape[0] * sp1[0], a1.shape[1] * sp1[1], 0))
        ax.add_patch(Rectangle((xs[0] * sp1[0], ys[0] * sp1[1]), (xs[-1] - xs[0]) * sp1[0], (ys[-1] - ys[0]) * sp1[1],
                               fill=False, ec="yellow", lw=1.2))
        ax.set_title("anat1 plane {} (z {:.0f} um) + anat0 footprint (yellow); anat0 plane {:.1f} ({:.0f} % depth)".format(
            z, z * sp1[2], k0, 100 * f), fontsize=9)
        ax.set_xlabel("x um (axis 0, L -> R by the LSP convention)", fontsize=8)
        ax.set_ylabel("y um (axis 1, superior at top)", fontsize=8)
        ax.tick_params(labelsize=7)
        B = _norm(a1[cx, cy, z])
        P = placed[cx, cy, z]
        F = foot[cx, cy, z]
        Pn = np.where(F, _norm(np.where(F, P, 0)), 0)
        rgb = np.stack([B, Pn, B], -1)                              # anat1 magenta, anat0 green, overlap white
        ax = axs[r, 1]
        ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="upper",
                  extent=(cx.start * sp1[0], cx.stop * sp1[0], cy.stop * sp1[1], cy.start * sp1[1]))
        ax.set_title("anat1 (magenta) + anat0 placed by metadata (green), crop", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle("{} step 0: anat0 placed in anat1 by Bruker metadata only (x0 {:.2f}, y0 {:.2f}, z0 {:.2f} um; no fit)".format(
        fly, start[0], start[1], start[2]), fontsize=11)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
    plt.close(fig)
    return zs


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly-dir", required=True, type=Path)
    ap.add_argument("--master-csv", default=None, type=Path, help="required for --layout david; unused for brainsss")
    ap.add_argument("--fly", default=None, help="Fly ID in master_2P.csv (default: name of --fly-dir)")
    ap.add_argument("--out", default=None, type=Path, help="default: <fly-dir>/step0")
    ap.add_argument("--layout", choices=sorted(BM.LAYOUTS), default="david", help="fly directory layout (default david)")
    ap.add_argument("--geometry-dir", default=None, type=Path,
                    help="write bruker_geometry_<scan>.json here instead of <scan>/imaging/bruker_geometry.json")
    a = ap.parse_args()
    if a.layout == "david" and a.master_csv is None:
        ap.error("--master-csv is required for --layout david")
    BM.set_layout(a.layout)
    BM.GEOMETRY_JSON_DIR = a.geometry_dir
    fly = a.fly or a.fly_dir.name
    out = a.out or (a.fly_dir / "step0")
    out.mkdir(parents=True, exist_ok=True)

    bg = write_geometry_jsons(a.fly_dir)
    geo_rows = geometry_checks(a.fly_dir, fly, a.master_csv, bg)
    meta = BM.fly_meta(a.fly_dir, fly, a.master_csv)               # raises on any failed assertion (David's behaviour)
    BM.dump(meta, out / "meta.json")
    log("meta.json written; protocol {}, start {}".format(meta["protocol"], np.round(meta["start"], 3).tolist()))

    # extra checks beyond fly_meta (all three offsets, incl. func0-in-anat0 which David does not assert)
    S = meta["scans"]
    has_f = "func0" in S
    volt = {}
    for key in ("anat0_in_anat1", "func0_in_anat1", "func0_in_anat0"):
        o = meta[key]
        if o == BM.NA:
            volt[key] = BM.NA
            continue
        dx, dy = o["x0"] - o["volt_x0"], o["y0"] - o["volt_y0"]
        volt[key] = dict(dx_um=dx, dy_um=dy, passed=bool(abs(dx) <= BM.VOLT_TOL_UM and abs(dy) <= BM.VOLT_TOL_UM))
    geo = lambda s: BM.geometry(a.fly_dir, fly, s, a.master_csv)
    sp0 = np.asarray(geo("anat0")["spacing"])
    sp1 = np.asarray(geo("anat1")["spacing"])
    a0, p0, _ = BM.load_mean(a.fly_dir, "anat0", geo("anat0"))
    a1, p1, img1 = BM.load_mean(a.fly_dir, "anat1", geo("anat1"))
    start = np.asarray(meta["start"], float)
    ext0 = (np.asarray(a0.shape) - 1) * sp0
    ext1 = (np.asarray(a1.shape) - 1) * sp1
    extra = dict(
        anat0_anat1_same_spacing=bool(np.allclose(sp0, sp1)),                     # David asserts this, s42_15:730
        piezo_step_same_sign_anat0_anat1=bool(np.sign(S["anat0"]["step_um"]) == np.sign(S["anat1"]["step_um"])),
        func0_plane0_eq_anat0_plane0=bool(S["func0"]["plane0"] == S["anat0"]["plane0"]) if has_f else BM.NA,
        func0_zfocus_eq_anat0_zfocus=bool(S["func0"]["zfocus"] == S["anat0"]["zfocus"]) if has_f else BM.NA,
        protocol_B=meta["protocol"] == "B",
        anat0_footprint_inside_anat1=bool(np.all(start >= 0) and np.all(start + ext0 <= ext1)),
    )
    if has_f:
        func_ext = (np.asarray(geo("func0")["shape"]) - 1) * np.asarray(geo("func0")["spacing"])
        fs = np.array([meta["func0_in_anat0"][k] for k in ("x0", "y0", "z0")])
        extra["func0_inside_anat0"] = bool(np.all(fs >= -1e-6) and np.all(fs + func_ext <= ext0 + 1e-6))
    else:
        extra["func0_inside_anat0"] = BM.NA

    # 4. resample
    placed, foot = place_into(a0, sp0, a1.shape, sp1, start)
    import nibabel as nib
    out_nii = out / "anat0_in_anat1_meta.nii.gz"
    nib.save(nib.Nifti1Image(placed, img1.affine, img1.header.copy()), str(out_nii))
    log("wrote {} (header copied from {})".format(out_nii, p1.name))

    # 5. figure
    zs = figure(a1, placed, foot, sp1, start, a0.shape, sp0, fly, out / "overlay.png")
    log("wrote overlay.png (anat1 planes {})".format(zs))

    checks = dict(
        geometry=geo_rows,
        per_scan_assertions={s: S[s]["checks"] for s in S},
        voltage_match=volt,
        extra=extra,
        footprint_anat1_index=dict(lo=np.argwhere(foot).min(0).tolist(), hi=np.argwhere(foot).max(0).tolist()),
        overlay_anat1_planes=zs,
        inputs=dict(anat0=str(p0), anat1=str(p1), master_csv=str(a.master_csv)),
    )
    if BM.LAYOUT_NAME != "david":
        checks["inputs"].update(master_csv=None, layout=BM.LAYOUT_NAME)
        no_stage = [s for s in bg if all(v is None for v in bg[s]["stage_xy"].values())]
        checks["notes"] = dict(
            layout="{}: scan dirs {}, XMLs {}, means {}".format(BM.LAYOUT_NAME, BM.LAYOUT["dirs"], BM.LAYOUT["xml"],
                                                                BM.LAYOUT["means"]),
            geometry="shape = (pixelsPerLine, linesPerFrame, planes per volume) and spacing = (micronsPerPixel X, Y, "
                     "|piezo step|) from each scan's XML; no master_2P.csv, no scan.json. scan_meta's "
                     "step_equals_master / n_planes_equals_master therefore compare the XML with itself.",
            stage_xy=("no stage X/Y positionCurrent in the XML of {}: assert.*.stage_xy_zero passes vacuously; that "
                      "anat0 and anat1 share the stage frame rests on the acquisition protocol (Z Focus: {})".format(
                          no_stage, {s: S[s]["zfocus"] for s in S})) if no_stage else "stage X/Y present in every XML",
            nii_header="ignored (shape only); anat0_in_anat1_meta.nii.gz carries the anat1 mean's header",
            func0="present" if has_f else "no func0 scan: func0 results are 'n/a'")
    flat = []
    for s, r in geo_rows.items():
        flat += [("geometry.{}.{}".format(s, k), v) for k, v in r["checks"].items()]
    for s in S:
        flat += [("assert.{}.{}".format(s, k), v) for k, v in S[s]["checks"].items()]
    flat += [("voltage_match.{}".format(k), v if v == BM.NA else v["passed"]) for k, v in volt.items()]
    flat += [("extra.{}".format(k), v) for k, v in extra.items()]
    is_na = lambda v: isinstance(v, str) and v == BM.NA
    na = [k for k, v in flat if is_na(v)]
    flat = [(k, v) for k, v in flat if not is_na(v)]
    checks["summary"] = dict(n=len(flat), n_failed=sum(1 for _, v in flat if not v),
                             failed=[k for k, v in flat if not v])
    if na:
        checks["summary"]["not_applicable"] = na
    BM.dump(checks, out / "checks.json")
    log("checks: {} / {} passed; failed: {}{}".format(len(flat) - checks["summary"]["n_failed"], len(flat),
                                                     checks["summary"]["failed"] or "none",
                                                     "; n/a: {}".format(len(na)) if na else ""))
    for k in ("anat0_in_anat1", "func0_in_anat1", "func0_in_anat0"):
        o = meta[k]
        if o == BM.NA:
            log("{}: n/a".format(k))
            continue
        log("{}: x0 {:.3f} y0 {:.3f} z0 {:.3f} um (voltage match {:.3f} / {:.3f}; old sv4_03 y0 {:.3f}; json z0 {:.3f}; "
            "y pan {:.3f})".format(k, o["x0"], o["y0"], o["z0"], o["volt_x0"], o["volt_y0"], o["old_y0_sv4_03"],
                                   o["old_z0_json"], o["pan_y_um"]))


if __name__ == "__main__":
    main()
