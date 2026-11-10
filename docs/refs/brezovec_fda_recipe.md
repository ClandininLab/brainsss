# Brezovec FDA / meanbrain recipe (read from ../refs, read-only)

Sources:
- `refs/brezovec-dataflow/sherlock_scripts/20220421_meanbrain_creation.py` (non-myr meanbrain, 2022)
- `refs/brezovec-dataflow/sherlock_scripts/20240912_FDA_replication.py` (FDA replication, 2024)
- `refs/brezovec-bigbadbrain/jupyter_notebooks/20220422 - align nonmyr meanbrain to fda atlas.ipynb`

All three use ANTsPy `ants.registration(fixed, moving, type_of_transform=...)` with **library defaults**
(no masks, no seed, no explicit metric / iterations), header-free arrays (`ants.from_numpy`, origin 0,
identity direction, `set_spacing`) and save outputs with an identity NIfTI affine.

## 1. Template building (both scripts share the code)

Per-anatomy preprocessing:

| step | function | parameters |
|---|---|---|
| clean | `clean_anat` | Gaussian blur **sigma 10 voxels** (on a copy) -> threshold = **triangle(blurred) / 2**; blurred voxels below -> 0 -> `scipy.ndimage.label` (default 6-connectivity) -> keep **largest component only**; voxels outside it = NaN in the *unblurred* image -> **quantile normalisation** (`sklearn quantile_transform`, **500 quantiles**, uniform output 0..1, random_state 0) -> NaN -> 0. Note: the triangle threshold is computed on the whole blurred volume including background. |
| sharpen | `sharpen_anat` | input (0..1) rescaled to **0.3..0.7** -> `skimage unsharp_mask(radius=3, amount=7)` -> background (rescaled input **< 0.31**, i.e. original < 0.025) = NaN -> quantile normalisation again (500 quantiles) -> NaN -> 0. |

Iterative template (`alignment_iteration`): every anatomy is registered **twice, as is and x-mirrored**
(`moving[::-1,:,:]`), so the template is L/R-symmetric by construction; the warped images are averaged
(plain mean) to give the next fixed image.

| | 2022 non-myr meanbrain | 2024 FDA replication |
|---|---|---|
| resolution (spacing set on arrays) | (2, 2, 2) um | (0.6, 0.6, 1) um |
| seed (first fixed) | `anat_143` (one fly) | `seed_fly91_clean_20200803` |
| affine rounds (`Affine`, clean anats) | affine_0 (to seed), affine_1 (to affine_0) | same |
| SyN rounds (`SyN`) | syn_0..syn_4 with **clean** anats, syn_5..syn_6 with **sharp** anats (7 SyN rounds; final = syn_6) | syn_0..syn_2 with **sharp** anats (3 SyN rounds) |
| `sharpen_output` | True for syn_2..syn_4: writes `<round>_sharp.nii`, but the next round's fixed is `<round>.nii`, so the sharpened average is never used as a target | False |
| output size | hardcoded 333 x 166 x 121 | from the fixed image |

In the 2024 script the cleaning and sharpening blocks are commented out (they reuse earlier clean/sharp
anats).

## 2. Meanbrain -> FDA atlas (notebook 20220422)

- **Fixed ("fda atlas")**: `anat_templates/20220301_luke_2_jfrc_affine_zflip_2umiso.nii`, shape
  314 x 146 x 91, spacing set to 2 um. This is the **lab's old FDA (luke) after z-flip + affine on the JRC2018F
  2 um grid**, not the published BIFROST FDA. (Local copy: `jrc_bridge_work/inputs/20220301_luke_2_jfrc_affine_zflip_2umiso.nii`.)
- **Moving**: non-myr `syn_6.nii`, 333 x 166 x 121, spacing 2 um. No flips applied in the notebook (orientation
  was apparently already matched; no header used).
- **Deep-plane dimming** (registration copy only): `edit[:, :, -40:] /= 8` — the **last 40 of 121 planes of axis2**
  (80 um, the deepest imaging planes) divided by 8. Comments record trials: last 30/40/50/60 planes, divisor 5 or
  8 ("#5 is good"); saved result named `non_myr_2_fdaatlas_40_8.nii`, so the final choice was **40 planes, /8**.
  A commented-out line also tried multiplying a central block `[50:-50, 100:-100, 25:75]` by 5 (not used).
- **Registration**: `ants.registration(fixed=atlas, moving=dimmed, type_of_transform='SyN')`, then the
  transforms are applied to the **undimmed** meanbrain (`apply_transforms(..., transformlist=fwdtransforms)`).
  Commented-out alternative: `Affine` on the dimmed image, apply it, then `SyNOnly`.
- QC: visual only (coronal planes z = 40, 50, 53, 60 side by side with the atlas).

## 3. ANTsPy defaults these calls rely on

Read from the local ANTsPy 0.6.3 (`ants/registration/registration.py`). Sherlock used an older ANTsPy
(0.3.x, py36); the presets were the same in substance but this was not checked line by line.

- no `initial_transform` -> antsRegistration `-r [fixed,moving,1]` (**centre-of-mass** initialisation)
- `Affine`: Mattes MI, 32 bins, regular sampling 20 %; `Affine[0.25]`; 2100x1200x1200x10 iterations;
  shrink 6x4x2x1; smoothing 3x2x1x0 (voxels)
- `SyN`: affine stage as above but 2100x1200x1200x**0**, shrink 4x2x2x1; then `SyN[0.2, 3, 0]` (gradient step
  0.2, flow sigma 3, total sigma 0), Mattes MI 32 bins (dense), iterations 40x20x0, shrink 4x2x1, smoothing 2x1x0
- no masks, unseeded, multithreaded (not reproducible run to run)

## 4. What carries over to our meanbrain -> published FDA route

- Clean/sharpen are per-anatomy template-building steps; the only *registration-time* preprocessing in the
  meanbrain -> atlas step is the deep-plane dimming (/8 on the deepest 40 of 121 planes, i.e. 1/3 of the depth).
- Our template: axis2 increases P -> A, i.e. with imaging depth (imaged from the posterior), so "deepest planes"
  = the high-axis2 end before the z-flip.
- The published FDA (`thresholded_FDA.nii`, 0.38 um, JRC2018F raster) replaces the 2022 target
  (old FDA in JRC at 2 um).
