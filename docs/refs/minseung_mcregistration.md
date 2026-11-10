# Reference: `mcregistration` (Minseung Choi) — in vivo → JRC2018 registration

Read-only survey of `../refs/mcregistration`. Nothing there was modified, installed or run.
Surveyed 2026-11-02. Companion to [minseung_mc_glom_pipeline.md](minseung_mc_glom_pipeline.md).
Tags: **[from code]** = read in the file (path:line); **[inferred]** = my interpretation.

## TL;DR for my plan

He neither registers flies to JRC2018 directly nor goes through the FDA (any more). The route
is **fly anatomical → his own population meanbrain (SyNAggro) → JRC2018F/M (hand affine +
masked SyN on a cropped JRC)**. Functional data is never warped into JRC. Instead, JRC-space
masks are pulled *back* through the inverse chain into each raw frame [from code:
`cli/extract_responses.py:190–259`, `cli/warp_mask.py:108–116`]. That has the same shape as my
plan (fly → David's meanbrain → JRC2018F), and the bridge step is reusable almost verbatim.
What I'd have to make myself is **a hand-made initial ITK affine** and **a JRC-space mask for
my region**.

---

## 1. Overview

- **Purpose:** raw Bruker frames → per-glomerulus (LC/LPLC/LT/MC) time series. Steps: moco →
  anatomical → population meanbrain → JRC → connectome glom masks → extraction [from code:
  `.agents/rules/AGENTS.md:5–16`].
- **Origin:** `github.com/minseungchoi/mcregistration`, HEAD `5f0f308` (2026-04-30), 26 commits
  since 2026-02-23 [from code: `git log`].
- **Python:** `>=3.8` (`setup.py:9`). Dependencies: antspyx, nibabel, h5py, scikit-image,
  scipy, navis, flybrains, neuprint-python, caveclient, pandas, pyyaml (`:10–24`). It also
  imports `visanalysis` and `ballrig_analysis` without declaring them
  (`cli/extract_responses.py:1015,1041`).
- **Entry points:** 19 `mcr-*` scripts (`setup.py:25–47`). The relevant ones are `mcr-make-anat`,
  `mcr-meanbrain`, `mcr-reg-mean2jrc(-apply)`, `mcr-anat-reg`, `mcr-warp-mask-to-meanbrain`
  and `mcr-extract`.
- **Layout:** library in `mcregistration/`, CLIs in `cli/`, FDA/Bifrost leftovers in
  `scripts/`. Docs are in `README.md`, `.agents/docs/` and five `*.md.resolved` walkthroughs,
  several of them stale (§9).
- **History:** the FDA + Bifrost modules (`template.py`, `atlas.py`) and the split/SynthMorph
  variants were **deleted in `feef013` (2026-04-14)**. `direct_atlas.py` became
  `reg_mean2jrc.py` in `74e9c53` [from code].

## 2. Registration pipeline

| # | Step | Fixed ← moving | Method / parameters | Saved as |
|---|---|---|---|---|
| 1 | Moco | series mean ← frame | `Rigid`, `mattes`. ch1 drives it, ch2 follows (`motion_correction.py:481–499`) | `frame_{i:04d}_rigid.mat` (`:507`) |
| 2 | Fxn mean → anat | anat ← fxn mean | `Affine`, `mattes` (`structural.py:97–102`) | `meanbrain_to_structural_{i}.mat` |
| 3 | Anatomical brain | — | time-mean of a moco'd **anatomical T-series**, with spacing from the XML `micronsPerPixel` (`cli/make_anatomical.py:81–113`, `bruker_utils.py:8`) | `{series}_anatomical.nii.gz`, 2-ch |
| 4 | Anat → meanbrain | meanbrain ← anat ch0 | `SyNAggro`. Affine metric MI, SyN metric CC, sampling 4, flow σ 3, total σ 0, iterations (60,30,5). **Best of 5 seeds** (42–46) by Pearson r. CLAHE (clip 0.02, 10 µm) on the **moving image only** (`cli/register_anat.py:84–207`, `config.yaml:198–204`) | `forward/`, `inverse/` `{warp.nii.gz, affine.mat}` |
| 5 | Meanbrain → JRC | cropped JRC ← meanbrain ch1 | below (`reg_mean2jrc.py:33–448`) | `Composite.h5`, `InverseComposite.h5` |

**Images.** ch1 (index 0) is structural throughout. Responses are sampled from BTS ch2
(`cli/extract_responses.py:794`) [from code]. ch1 is presumably tdTomato/red [inferred].
Imaging is **partial-brain**: left optic lobe / PVLP, with masks on JRC image-left
(`README.md:149`). The anatomical resolution comes from each XML; the repo has no constant
for it.

**Step 5 as configured** (`config.yaml:166–195`):

1. The meanbrain is rebuilt via `ants.from_numpy(spacing=|diag(affine)|)`, so origin and
   direction are dropped (`reg_mean2jrc.py:134–148`).
2. **Metric mask** in JRC space. Start from the connectome WTA glom mask, drop gloms under
   1000 voxels, close r=40, dilate 10 µm (≈26 vox), fill holes, and subtract the optic-lobe
   mask `JRC2018_*_OLL_mask` (`glomeruli.py:587–698`, `cli/reg_mean2jrc.py:228–235`).
3. **Crop** the JRC to the mask's bounding box ± 50 vox, with the origin shifted to match.
   The full JRC OOMs under SyN (`reg_mean2jrc.py:226–276`).
4. **Hand affine** seed (`skip_similarity: true`): an ITK `.txt`, `hand_20260226_*.txt`. This
   stage only produces a QC PNG (`:279–301`). Nothing in the repo creates the file; it was
   presumably made by hand in ITK-SNAP or Slicer [inferred].
5. **Masked Affine**: sampling 32, grad step 0.05, iterations (250,100,50) (`:346–357`).
6. **Masked `SyN`** (the config's choice; the code default is `SyNOnly`): CC, sampling 4,
   flow σ 6, total σ 2, iterations (60,30,5), `write_composite_transform=True` (`:375–390`).
7. `meanbrain_in_jrc.nii.gz` is resampled onto the full JRC using `[Composite.h5]` alone
   (`:426–434`). That relies on ANTs folding the initial transforms into the composite
   [inferred].

**Orientation.** No code flips or reorients anything; every `flip`/`transpose` hit is
plotting [from code: grep]. Fly images have origin 0 and an identity direction, so axis and
handedness differences live entirely in the **hand affine** [inferred]. The deleted FDA code
did explicit RAS↔LPS conversion (`git show feef013^:mcregistration/template.py:99–110`).

**Composition.** Each step is applied separately with `ants.apply_transforms`, using
`genericLabel` for masks; nothing is collapsed. `TransformChain` (`transforms.py`) is barely
used. It defines `apply` twice (`:68`, `:121`), and its FDA branch imports the deleted
`template` module (`:199`) [from code].

## 3. Template building (`mean_brain.py`)

- **Inputs:** every `*_anatomical.nii.gz` in a directory, CLAHE'd per channel at load
  (clip 0.02, 10 µm). N4 is off (`:73–135`, `config.yaml:40–43`).
- **Reference:** one pool brain or an external file. The **male template was seeded from the
  female meanbrain** (`config.yaml:37`).
- **Stages:** the code default is Rigid → Affine(MI) → ElasticSyN coarse → ElasticSyN fine →
  SyN (`:618–692`). The **live config drops Rigid** (`config.yaml:47–102`). Each stage
  re-registers every brain from scratch to the previous mean (`:835–858`).
- **Per stage:** in-plane smoothing σ=[1,1,0] vox (`:434–444`). Registration uses ch1 and is
  applied to both channels with B-spline interpolation; zeros become NaN before averaging
  (`:453–489`).
- **Weighting:** NCC to the reference. The lowest 20% are rejected and the rest get
  robust-z softmax weights, T=0.75 (`:138–215`).
- **Shape update:** on the SyN stages, the weighted mean warp is negated, scaled by 0.25 and
  applied (`:565–605`).
- **Not done:** mirroring, sharpening or thresholding [from code].

## 4. Bridge to JRC2018

- **Current:** direct meanbrain → JRC2018F (female) or JRC2018M (male), 0.38 µm iso 16-bit
  (`config.yaml:106–107`). No FDA, no stained intermediates.
- **Coping with in-vivo vs stained contrast:** a hand-affine seed, a **connectome-derived
  neuropil metric mask** with the OL excluded, and a crop. A `clahe_jrc` option exists but is
  off (`reg_mean2jrc.py:155–173`). No intensity thresholding.
- **Deleted route:** meanbrain → (hand affine + `mattes` SyN on an FDA cropped around the
  meanbrain's footprint) → **`thresholded_FDA.nii`** → JRC2018F via a **Bifrost**
  `transform.h5`, run as a subprocess. The thresholding and the Bifrost registration were done
  outside the repo (`git show feef013^:…/{template,atlas}.py`, old `config.yaml:37–49`).
  `scripts/*thresholded_fda*` only apply or debug that transform. It notes that Bifrost's
  `/synthmorph` stage isn't reproduced by plain ANTs (`debug_bifrost…:13–15`).
- **Cross-sex:** navis/flybrains F↔M bridging plus an empirical `jrc_male_voxel_offset:
  [0,0,28]` (`config.yaml:108`, `cli/warp_mask_to_male.py:148–160`).

## 5. Validation

All visual or correlation-based. There are no landmarks, no Dice and no Jacobians [from code].

- Red/green overlay PNGs for each meanbrain→JRC stage (`reg_mean2jrc.py:524–565`).
- Per-seed Pearson r, plus `qc_anat_reg.png` with meanbrain / warped / checkerboard / glom
  overlay (`cli/register_anat.py:327–408`).
- Per-brain NCC CSVs during template building.
- `mcr-qc-masks` and `mcr-compare-masks`.
- Per-frame mask `coverage` during extraction (`cli/extract_responses.py:532`).
- The atlas-direct walkthrough's "Validation" is just import and `--help` checks.

## 6. Config and paths

`MCRConfig.load()` reads **`config.yaml` at the repo root**; there is no env or user
override (`config.py:28–30,68`). `DataPaths(cfg, series)` fills the `paths:` templates
(`raw_channel`, `bts_channel`, `anatomical`, `datafile`, `functional_xml`). Its `structural()`
method reads the HDF5 `anatomical_brain` attr (`config.py:159–350`). `get_sex_cfg` merges the
per-sex subsections (`:443`).

| Hardcoded | Where |
|---|---|
| Roots `/run/media/minseung/{data,data2,analysis}/…`, `/home/minseung/data/BrukerCamera` | `config.yaml:6–18` |
| BTS percentile `p15` inside the path template | `config.yaml:27` |
| Meanbrains `…/20260226_{female,male}_clahe_2/chat_meanbrain_…_ch1.nii` | `config.yaml:184,191,209,213` |
| JRC templates `…/template/JRC2018_{FEMALE,MALE}_38um_iso_16bit.nii.gz` | `config.yaml:106–107` |
| Hand affines `…/transforms/meanbrain_{to_,}JRC2018_*/hand_20260226_*.txt` | `config.yaml:188,195` |
| OL exclusion masks `…/masks/JRC2018_{FEMALE,MALE}_OLL_mask.nii.gz` | `config.yaml:113–114` |
| SyN crops per source, e.g. hemibrain `[[405,724],[138,454],[111,403]]` | `config.yaml:133–146` |
| Crop padding 50; Affine grad step 0.05, iterations (250,100,50) | `reg_mean2jrc.py:230,354–356` |
| `thresholded_FDA` / Bifrost defaults | `scripts/apply_*fda*.py:16–21`, `debug_bifrost…:28–32` |
| **Plaintext neuPrint and CAVE API tokens** (not copied here) | `config.yaml:122,124` |

**No Oak paths**; every root is a workstation mount [from code: grep].

## 7. Timebase: the 7 open questions

Timing appears only in the response QC plot (`cli/extract_responses.py:1010–1099`).

1. **Imaging time base:** `visanalysis` `getResponseTiming()['time_vector']`, in seconds
   (`:1019,1069`). It is used **only for plotting**. Saved responses are frame-indexed
   (`attrs['n_frames']`, `:557`).
2. **Join:** none. FicTrac `timestamp` and `time_vector` are drawn on a shared axis with no
   offset or resampling (`:1066–1091`). A common t=0 is assumed, not established [inferred].
3. **Stimulus epochs:** `timing_channel_ind = 1`, `threshold = 0.3`, then
   `getStimulusTiming()` → `stimulus_start/end_times` (`:1020–1026`).
4. **Camera sync:** only the directory convention `{behavior}/{date}/{int(series)}/`
   (`:1035–1037`).
5. **FicTrac columns:** delegated to `ballrig_analysis` `FictracData.get_velocities()`, which
   returns `timestamp`, `f_vel` (mm/s) and `theta_vel` (deg/s) according to the axis labels
   (`:1041–1089`). That package is not in `../refs`.
6. **MCRConfig/DataPaths:** see §6.
7. **Kinematics / movement threshold:** not here. Any smoothing lives in `ballrig_analysis`
   [inferred].

## 8. Reusable functions

| Function | File | In → out | Reuse for me |
|---|---|---|---|
| `register_meanbrain_to_jrc` | `reg_mean2jrc.py:33` | template, JRC, label mask, hand affine → `Composite.h5` + QC | **The David → JRC2018F bridge**, with my own mask |
| `build_registration_mask` | `glomeruli.py:587` | label volume → closed, dilated, filled binary | Building a JRC metric mask |
| `apply_meanbrain_to_jrc` | `reg_mean2jrc.py:455` | image + transforms dir → JRC image | Other channels or maps → JRC |
| `warp_mask_to_meanbrain` | `cli/warp_mask.py:30` | JRC labels → template labels via `InverseComposite.h5` | Atlas ROIs → David's space |
| `register_anat_to_meanbrain` | `cli/register_anat.py:84` | anat → fwd/inv transforms, best of N seeds | Fly → David's template |
| `build_meanbrain` / `compute_meanbrain` | `mean_brain.py:712/343` | brain directory → template | Only if the template is rebuilt |
| `compute_quality_weights`, `compute_registration_cc` | `mean_brain.py:164/138` | scores → weights | Outlier-robust averaging, QC |
| `_apply_clahe_to_channel` | `mean_brain.py:31` | image → CLAHE (µm kernel) | Contrast matching to a template |
| `_save_registration_qc`, `_make_registration_qc` | `reg_mean2jrc.py:524`, `cli/register_anat.py:327` | fixed, warped → PNG | QC figures |

## 9. Relevance, discrepancies, questions

**Transfers:** the bridge recipe. A hand ITK affine seed, then masked Affine, then masked SyN
on a cropped JRC, once on a CLAHE'd template, then `InverseComposite.h5` to pull labels back.
Multi-seed SyNAggro with CLAHE on the moving image only, for fly → template.

**Doesn't transfer:**
- His masks are image-left VPN glomeruli and his template is partial-brain. I'm whole-brain,
  so I need a different mask and crop.
- The hand affines are template-specific and aren't in the repo.
- There is no Oak/Slurm support, and it needs Python ≥3.8, while my cluster module is py3.6.

**Walkthrough vs code:**
- "walkthrough w mean": the 5-stage meanbrain matches the code default, but the live config
  runs 4 stages.
- Glom-and-atlas walkthrough: it says `[60,30,1]`, `skip_affine: true`, erode 1 and SyNOnly.
  The config says `[60,30,5]`, `false`, 0 and `SyN`, and the "affine degrades alignment"
  claim was reversed.
- mcr-atlas-direct walkthrough: its `build_registration_mask` uses `binary_dilation(ball)`.
  The code uses EDT with close, dilate, fill and exclusion, and the default sequence is now
  hand → Affine → SyN.
- The three walkthroughs give three different glom-cleanup orders. The code excludes
  **first** (`glomeruli.py:528`), which only "walkthrough w mean" gets right.
- `direct_atlas.py`, `split_atlas.py`, `synthmorph_atlas.py` and `register_to_atlas*.py` no
  longer exist.
- `.agents/docs/atlas-registration.md` shows `--channel 1` with female as the default. The CLI
  actually requires `--sex` and the flag is `--meanbrain-channel`.

**Possible extraction bug** [inferred]. Per-frame moco `.mat`s are inverted and applied to
**voxel indices** (`cli/extract_responses.py:118–119,520`). Three things look wrong:
- The rotation center (the ITK fixed parameters) is ignored.
- With `legacy_moco: false`, `t` is in µm.
- ITK forward transforms already map fixed → moving, so the inverse looks like the wrong
  direction.

This doesn't affect the bridge.

**Fragility** [inferred]:
- `register_anat` stamps the meanbrain's spacing, origin and direction onto every anatomical
  (`cli/register_anat.py:140–142`). That assumes all flies share the template's voxel size.
- `reg_mean2jrc` drops the meanbrain's header while `warp_mask` reads it. They agree only
  because everything upstream has origin 0 and an identity direction.

**Questions for Minseung:**
1. How were `hand_20260226_*.txt` made (tool, landmarks?), and how long does one take?
2. Why drop FDA + Bifrost? Was direct measurably better, and by what metric?
3. How was `thresholded_FDA.nii` thresholded, and why did Bifrost need it?
4. Did you try `clahe_jrc` or an unmasked whole-brain SyN for the bridge? What failed?
5. What is the anatomical T-series voxel size and z-extent? Is it identical across flies?
6. Is the voxel-index rigid inversion in extraction intentional?
7. Do the FicTrac `timestamp` and `time_vector` share t=0? Where is the real join done?
8. Where do `JRC2018_*_OLL_mask` come from, and can I reuse them?
