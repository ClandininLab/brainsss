# Clicking meanbrain ↔ FDA landmarks in 3D Slicer

The goal is the same anatomical points clicked in two images:

| image | file | notes |
|---|---|---|
| meanbrain (YS300YS500, in vivo, tdTom) | `meanbrain_2um_display.nii.gz` | depth-normalised for display. `meanbrain_2um_raw_display.nii.gz` is the same grid with raw intensities; clicking on either one is fine. |
| published FDA (BIFROST `thresholded_FDA`, 2 µm) | `fda_2um_display.nii.gz` | |

Both files have anatomical orientation headers, so Slicer's **L/R/A/P/S/I labels are the fly's**. The coronal view is the standard frontal view, with the fly's left on the screen's right (radiological convention) unless you changed Slicer's view settings.

Contrast differs between the two lines. Some structures are **bright in one image and dark in the other**: for example, the MB peduncle dots lateral to the FB are bright in the FDA and appear as dark spots in the meanbrain. Click the **structure**, not the intensity.

## Setup (once per image)

1. Use Slicer 5.x. Open **File → Add Data**, then load one display image. Load only one image per scene: the two images are in different frames and do not overlap. **File → Close Scene** between images.
2. Choose the **Four-Up** or **Conventional** layout. In **Volumes → Display**, set Window/Level to taste. Turn interpolation off if you want to see voxels.
3. Open the **Markups** module and create a **Point List**. Name it `meanbrain_points` or `fda_points`.
4. Under **Control Points**, turn off "auto-name" or rename each point after placing it. **The label must exactly match a `name` in `landmarks_template_fda.csv`** (case-sensitive, e.g. `MB_heel_L`). The converter reports unknown labels and duplicates.

## Clicking

- Go through `landmarks_template_fda.csv` in order. The `description` column says what to click. Skip a landmark you can't place confidently in *either* image; leave it unclicked in both, rather than guessing.
- **Find the plane first, then click.** Use the coronal view to find the plane, then refine the position in the axial and sagittal views. Ctrl/Cmd + mouse-wheel zooms, and Shift + mouse-move links the cursor across views.
- `_L` / `_R` mean the **fly's** left and right. The converter checks this, and fails loudly if a `_L` point lies on the fly's right in either image.
- Tube-like structures run front to back, so their position along that axis is not defined by the structure itself. For `FB_dot_*` and `EB_ring_*`, click in the plane where the FB (respectively EB) cross-section is largest, using the same rule in both images. These start with weight 0.5 in the csv.
- Midline points (`EB`, `FB_dorsal_mid`) belong on the midline. The converter prints their distance from the median L/R midpoint.
- Aim for ≥ 20 landmarks clicked in both images. The pipeline needs at least 8 to fit an affine and evaluate it leave-one-out. The BSpline warp needs ≥ 15 to be meaningful.

## Saving

- In the Markups module, select the point list, then **File → Save Data**. Keep the format **`.mrk.json`**. Either coordinate system Slicer writes (LPS by default in Slicer 5, or RAS) is fine: it is recorded in the file and honoured by the converter.
- Save the two point lists as, e.g., `meanbrain_points.mrk.json` and `fda_points.mrk.json`, next to the display images.

## Converting and checking

```
/Users/yandan/.venvs/jrc_bridge/bin/python scripts/fda_route/slicer_to_landmarks_fda.py \
    --config scripts/fda_route/config_local.json \
    --mb  jrc_bridge_work/meanbrain_to_FDA_landmarks/meanbrain_points.mrk.json \
    --fda jrc_bridge_work/meanbrain_to_FDA_landmarks/fda_points.mrk.json
```

This writes `landmarks_fda_filled.csv` (all rows), `landmarks_fda.csv` (landmarks clicked in both images; used by the pipeline) and `landmarks_fda_checks.txt`. Read the checks before running the pipeline. The `weight` column (default 1, or 0.5 for tube landmarks) can be edited in `landmarks_template_fda.csv`. Edit it before converting, because the converter copies it through.

## Then

```
/Users/yandan/.venvs/jrc_bridge/bin/python scripts/fda_route/landmark_route.py --config scripts/fda_route/config_local.json
```

This runs the landmark affine, then a BSpline warp chosen by leave-one-out error, then composes with BIFROST to JRC2018F. Add `--syn` to also run the optional gentle masked SyN.
