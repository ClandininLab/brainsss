# Landmark correction (meanbrain <-> FDA) in 3D Slicer

The FDA landmarks are computed automatically (JRC labels in FDA space). The meanbrain landmarks are pre-placed where
the current best route (r18 + inverse) puts them. Your job: check each meanbrain point, drag it onto the true
structure if it is wrong, and save. How far you move a point is the route's error there.

All files are in this folder (`jrc_bridge_work/meanbrain_to_FDA_landmarks/`).

## 1. Open

In Slicer's Python console (View > Python Console):

    exec(open(r"<this folder>/slicer_check_meanbrain.py").read())

This loads:
- `meanbrain_2um_display` (depth-normalised; `meanbrain_2um_raw_display` is also loaded and can be picked as the
  background to rule out depth artefacts);
- the predicted points, renamed `meanbrain_landmarks_corrected`;
- the JRC labels as the route predicts them, outlines only at 30 % opacity (a helper only: these labels carry the
  same error you are measuring, so do not snap points to them).

Reference, optional: open a second Slicer window and run `slicer_fda_reference.py` there. It shows the FDA with the
automatic FDA points and the JRC label outlines, so you can see what each landmark is in the FDA. Keep it in a
separate window, because both images use overlapping physical coordinates.

## 2. Check and correct each point

Go to the Markups module (the script opens it). In the control-point table, click a row to jump the slice views to
that point.

- Look at the point in all three views (axial, sagittal, coronal), then scroll a few planes either side.
- If it is on the right structure, leave it alone. Don't nudge points that are already right: an unmoved point
  records "the route is right here".
- If it is wrong, drag it in a slice view onto the true structure. Dragging moves the point only within that view's
  plane, so fix the third coordinate in another view.
- If the structure isn't recognisable in the meanbrain, delete the point (right-click > Delete point). Don't guess.
  A deleted landmark is left out of the fit.
- Contrast can be inverted between the lines (FDA bright dot = meanbrain dark spot). Place the point on the
  structure's centre whatever its polarity.

The definitions are in `landmarks_template_fda.csv`. These points need attention:

| landmark | FDA point | note |
|---|---|---|
| MB_beta_tip_L/R | provisional | the medial extreme of the MB medial-lobe label, which merges beta, beta' and gamma. Check in the FDA reference what it really sits on, and place the meanbrain point on the same structure. |
| EB_ring_L/R, FB_dot_L/R | provisional | detected in the FDA image (blob centre in the largest EB / FB plane), not from labels |
| optic lobe (16 points: LP_end_dorsal/ventral, LO_end_dorsal/ventral, MED_edge_dorsal, LOLP_band_dorsal/mid/ventral, per side) | auto | the route rotates the optic lobes, so expect large drags here. Ends are the ends of each neuropil's long axis. The LOLP_band points belong ON the dark curved LO-LP gap: its dorsal end, middle and ventral end. Place them in the coronal view, then check the anterior-posterior position in the horizontal view. |
| MB_gamma_tip_L/R | manual | no automatic FDA position, so no predicted point. Optional: add a point with exactly this name in BOTH images (meanbrain list, and the FDA list in the reference window), otherwise skip it. |

## 3. Save

File > Save Data. Tick only the markups node `meanbrain_landmarks_corrected` and save it as
`meanbrain_landmarks_corrected.mrk.json` in this folder. Leave the images unticked.

If you changed or added any FDA point in the reference window, save that list too, as
`fda_landmarks_checked.mrk.json`. A clicked FDA point overrides the automatic one.

## 4. Convert, table of corrections, and run

From `scripts/fda_route/` (see the command block printed by `prepare_correction_fda.py`, or the report):

    python slicer_to_landmarks_fda.py --config config_local.json \
        --mb ../../jrc_bridge_work/meanbrain_to_FDA_landmarks/meanbrain_landmarks_corrected.mrk.json \
        --fda-auto --predicted
        # add  --fda ../../jrc_bridge_work/meanbrain_to_FDA_landmarks/fda_landmarks_checked.mrk.json  if saved

    python landmark_route.py --config config_local.json

The converter writes:
- `meanbrain_corrections.md`/`.csv`: per landmark, how far you moved it (µm in the meanbrain, and the same shift
  mapped into FDA space). This is the current route's error at each landmark.
- `landmarks_fda.csv`: input to `landmark_route.py`.
- `landmarks_fda_checks.txt`: side/background checks. Read it before running the route.

`landmark_route.py` then fits:
1. landmark affine (similarity vs affine);
2. LOO-selected BSpline;
3. optional `--syn`.

It reports leave-one-out landmark error per stage in `route/loo_affine.csv`, `route/loo_bspline_grid.csv` and
`route/landmark_errors.csv`, and composes with BIFROST.
