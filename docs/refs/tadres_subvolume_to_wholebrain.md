# David Tadres: placing a subvolume into its own whole-brain scan (survey)

Read-only survey, 2026-11-14, of `github.com/DavidTadres/whole_brain_imaging_2` @ `c2f79eb` (2026-11-02; same commit as the local clone in `~/Projects/refs`). Nothing was run. File paths are relative to that repo. David's own data paths (`K:\YS300_x_YS500\...`, `C:\Users\David\...`) are Windows local copies of oak.

## TL;DR
- **The current method is `subvolume_4.2/s42_15_a0a1_metadata_rigid.py`** (run 2026-10-13, David's go). It places the subvolume anatomy (anat0) into the whole-brain anatomy (anat1) from the **Bruker XML metadata**, then does a **bounded rigid refinement** (no scaling) with **anat0 as the fixed image**, validated with edge-free checks.
- **The reasoning and evidence are in `subvolume_4.2/a0a1_investigation_synthesis.md`** (3 investigations + 6 skeptic reviews). Read its "Synthesis" section first.
- **Accuracy of the metadata alone:** x ±3 µm, z ±5 µm, y ±6 µm — **but only if the Z Focus motor did not move between the two scans** ("protocol B"). If it moved ("protocol A"), y is off by an unrecorded 37–74 µm and must come from an image search.
- **Two bugs in the older code** (`subvolume_4/sv4_03_bridge.py`, used by `subvolume_4.1`): the **y sign is wrong**, and the **plane-0 piezo** was taken from a json that is off by one frame. s42_15 fixes both locally (sv4_03 itself was not changed).
- **No depth scale between anat0 and anat1.** An earlier "8–19 % depth scale" was a test artefact (cube matching at the zero-padded slab edge) and is refuted. The hop is **rigid**.

## 1. David's naming (careful: differs from Yandan's)
| David | meaning | grid |
|---|---|---|
| **anat1** | whole-brain anatomy scan | 1024 × 480–512 × 241, 0.6528 × 0.6528 × 1 µm |
| **anat0** | **subvolume** anatomy (zoom 2) | 0.6528 µm pixels, 1 µm z, ~80–112 planes |
| **func0** | subvolume functional recording | 2.611 × 2.611 × 5 µm, ~20 planes |
Frame for everything: anat1 native index-µm (index × spacing, origin 0, orientation declared "LSP": axis 0 left→right, axis 1 superior→inferior, axis 2 = depth).

**For Yandan's data:** her `anat_0` is the whole-brain anatomy used by link A (= David's anat1 role). Which of her scans is the subvolume anatomy and which is the subvolume functional must be mapped explicitly before reusing his code.

## 2. The full chain in David's pipeline (subvolume_4.1, `PLAN.md` §chain)
`func0 —(f2a0: Affine, MI, native res)→ anat0 —(a0a1: rigid)→ anat1 —(syn2: Affine+SyN to template)→ template_syn2 —(half-mirror affine)→ centred template`
- Functional data are resampled **once**, composing all transforms (`s41_05_warp_func.py`).
- f2a0 and a0a1 are fitted in `s41_02_within_fly_affines.py`; **a0a1 is replaced by s42_15** in subvolume_4.2 (drops into the same `chain.json` slot).
- f2a0 (func0 → anat0) is an Affine (MI) starting from an NCC placement; func0 plane 0 = anat0 plane 0 in the metadata.

## 3. The metadata placement (exact formulas)
Position of anat0 voxel (0,0,0) in anat1 index-µm (mpp = 0.652820 µm in both stacks):
```
x0 = (P1 − P0)/2 · mpp + (cx0 − cx1) / vpu_x
y0 = (L1 − L0)/2 · mpp − (cy0 − cy1) / vpu_y      ← MINUS (old code had +)
z0 = (ZFocus0 + piezo0[plane 0]) − (ZFocus1 + piezo1[plane 0])
```
- P = pixelsPerLine, L = linesPerFrame, cx/cy = `currentScanCenter` (V), vpu = volts per µm = volt_per_voxel / mpp (≈0.022742 x, 0.022768 y V/µm).
- **y sign:** the y galvo runs from minVoltage (positive) to maxVoltage (negative); dV/line = −0.014863 V in every XML, so voltage falls as the line index rises → minus sign. With the old + the error was 35–147 µm.
- s42_15 also computes a sign-free "voltage match" (pixel i of the substack and pixel I of anat1 see the same voltage) and asserts it equals the formula (< 0.05 µm).
- **Plane-0 piezo:** read from the XML plane table, not from `bruker_geometry.json` (whose `piezo_um` is usually frame 2: +1 µm for anat, +5 µm for func0). Rule R: a frame without `positionCurrent` sits at the document-header position. Stacks are bidirectional in z; reverse every second volume (as `tiff_to_nii` does) before reading the table.
- **Assertions per stack:** identical plane tables in every volume, constant 1.000 µm (anat) / 5 µm (func0) steps, constant Z Focus, stage X/Y = 0, minVoltage[Y] > maxVoltage[Y], json = XML header.
- XML fields used: `linesPerFrame`, `pixelsPerLine`, `minVoltage`/`maxVoltage` (XAxis, YAxis), `currentScanCenter`, `micronsPerPixel`, `positionCurrent` (ZAxis: "Z Focus" and "Bruker 400 μm Piezo"; XAxis/YAxis stage). Parser: `subvolume_4/sv4_common.py::bruker_geometry` (+ `s42_14a.parse_xml`, `z_table`); minimal unit test `subvolume_4/tests/test_bruker_geometry.py`.
- No rotation in the metadata; images find ≤ 1° (in-plane ≤ 0.23°).

## 4. Protocol A vs B (important for any rig use)
- **Protocol B** (Z Focus not moved between anat0 and anat1; David's flies 025, 026, 027, 042, 044, 047): metadata gives x, y, z to ~±5 µm (fly_026 y off 12.5 µm, unexplained — maybe brain drift).
- **Protocol A** (Z Focus moved +83 to +115 µm; flies 014–023, acquired 2025-10-07 to 10-15): x, z OK; **y has an extra unrecorded 37–74 µm inferior offset** (mean ~45 ± 10 µm). Nothing in the XML records it (stage X/Y = 0, rotation 0, zoom/amplitude identical). Most likely a manual stage re-centring. Fix: 1-D NCC search over y0 + [−10, +100] µm.
- **Lesson for acquisition:** do not move the Z Focus motor between the whole-brain and subvolume scans; use the piezo for depth.

## 5. The refinement and validation (s42_15)
- Images: per-plane median normalisation, 1 µm Gaussian, local-contrast normalisation (LCN, 8 µm). anat0 = FIXED (its whole domain is real data → no footprint edge in the metric); anat1 = moving (crop around the start).
- Mask: anat0 eroded 3 px laterally, minus 4 planes at each end, minus dark gaps.
- Transform: 3 translations + 3 rotations (± optional z-from-y shear, kept only if held-out checks improve). No z-scale.
- Search: translation grid (x ±5, y ±15, z ±8 µm, 1 µm) → bounded Powell, multi-start in z (start −4/0/+4 µm; depth correlation is broad, FWHM 17–22 µm). Rotations ±2°. Flags any parameter within 2 % of its bound.
- Validation (edge-free only): fit − metadata (flag |x| > 3, |y| > 7, |z| > 6 µm); native depth map (P_lcn plane profiles, pass |offset| ≤ 1.5 µm, |depth slope| ≤ 3 %, calibrated with synthetic 0 % and +10 %); checkerboard hold-out (fold centres agree within 1 µm); repeat on raw pre-moco means; func0 consistency (chain vs direct func0-in-anat1 placement, flag > 3 µm).
- **Never** validate with cube searches inside a zero-padded image (s42_05 / s42_06f style) — that produced the false depth scale.
- Outputs per fly: `a0a1_meta/<fly>/{meta.json, fit.json, validation.json, planes.csv, a0a1_start.mat, a0a1_rigid.mat, a0a1_shear.mat, a0a1_affine.mat (kept)}`, `summary.csv`, figures `subvolume_4.2/figures/15_a0a1_meta/`.

## 6. Results (David's 8 working flies, 2026-10-13)
- All metadata assertions held in all 24 stacks.
- Fit − metadata: x −1.5…+2.1; y (protocol B) −0.1…+6.5 µm (026 +14.0); z protocol A −4.3/−4.1, protocol B +0.3…+5.5 µm. Rotations ≤ 1.2°.
- Depth-map offset after the new hop: |a| ≤ 2 µm in all flies (old 4.1 rigid: up to +13.3 µm, fly_047). Slope within ±3 % except 026 (~+4 %), 044 (non-linear: flat mid-slab, −8 to −9 µm in the shallowest ~10 planes).
- func0 z residual (new / old): mostly within ±2–3 µm vs up to +15 µm before.
- Conclusion: the new hop removes the large old depth errors and equals the old hop where it was right.

## 7. How to reuse it for Yandan's subvolumes
1. Map her scans to David's roles (whole-brain anat = anat1; subvolume anat = anat0; subvolume functional = func0). Confirm all were acquired in one session without remounting, and whether a subvolume **anatomy** scan exists (if not, func0 → whole brain directly; David validates this as "func0 consistency").
2. Check Z Focus vs piezo use between scans (protocol A vs B) — decides whether y needs an image search.
3. Have the XMLs (`recording_metadata.xml`) for every stack; do not rely on json summaries.
4. Port `sv4_common.bruker_geometry`, `s42_14a.parse_xml`/`z_table` and the s42_15 fit/validation (Python, antspyx; David uses Python 3.13 on Windows — Sherlock's python/3.6 may need adjustments).
5. Then compose: func0 → (f2a0) → subvolume anat → (a0a1) → whole-brain anat → (link A) → meanbrain → combined labels / Bella's superclusters.

## 8. Questions for David
1. Confirm the y-sign fix and plane-0 rule apply to the current rig settings.
2. Protocol A offset: was the stage re-centred by hand when the Z Focus moved?
3. Is s42_15 the version he uses now (any later changes not yet pushed)?
4. Does he have a func0-only path (no subvolume anatomy), and how accurate was it?
5. Any scan settings that differ between his acquisitions and Yandan's (zoom, 1040 vs 920 nm, bidirectional z)?
