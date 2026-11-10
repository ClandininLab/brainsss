# David Tadres: registration and orientation (survey)

Read-only survey, 2026-11-02. Repos: `../refs/anatomical_orientation` @ `84de147` (2026-04-02) and
`../refs/whole_brain_imaging_2` @ `c2f79eb` (2026-11-02). Both have origin `github.com/DavidTadres/<name>` and push
disabled. Paths below are relative to the repo they belong to: AO = anatomical_orientation, WBI = whole_brain_imaging_2.
Nothing was run. The cluster code (snake_brainsss `workflow/bifrost_style_alignment`, `seed_align_utils.py`,
`warp_to_JRC.smk`) is **not** in either repo, so claims about it rest on David's write-ups.

## TL;DR on handedness

| frame | David's code (axis 0 = …) | evidence |
|---|---|---|
| in vivo 2P anat, YS300 meanbrain, luke | `LSP`: **i starts at the fly's LEFT**, so low x = left | a convention plus one functional check (below) |
| JRC2018F 2 µm, NC82 stains, Bella's FDA / supercluster grid | `RSA`: **i starts at the fly's RIGHT**, so low x = right | header plus hemibrain landmark |
| NIfTI header `aff2axcodes == ('R','I','A')` | this is the same as `LSP`: nibabel letters name the direction an axis points *toward*, David's letters name where it *starts* [inferred, from AO `orientation_utils.py:144-185`] | — |

Under David's conventions, meanbrain to JRC2018F means flipping **both x and z** at array level [inferred: LSP→RSA
reverses i and k]. That conflicts with the working prior in `scripts/jrc_bridge` (z-flip only) and with the Brezovec
luke→JRC recipe that step 2 reproduces (z-flip only, identity directions). Someone's convention is mirrored. The
image metrics cannot tell which, because every template involved is built from flies plus their mirrors (§4, §7).

## 1. Overview

| | anatomical_orientation | whole_brain_imaging_2 |
|---|---|---|
| purpose | Turns 3-letter image orientation codes into ANTs direction matrices (LPS) and NIfTI affines (RAS), and back [from code] AO `README.md:1-4` | David's analysis repo: turn predictions, reproducing Bella's results, subvolume superclusters, bridges to JRC2018F and EM [from code] WBI `README.md:1-4` |
| structure | `src/anatomical_orientation/orientation_utils.py` (250 lines), `tests/`, `docs/images/` | dated scripts and folders; registration lives in `subvolume_2/`, `subvolume_3/`, `subvolume_4/`, `subvolume_4.1/`, `wb_to_em_correlation/`, `EM_for_screen/`, `FS186_screening/YS089/sparc_gfp/`, `K99-figures/` |
| entry points | `make_direction_{2d,3d,4d}_for_ants`, `make_direction_for_nifty`, `extract_orientation_from_{ants,nifty}` [from code] AO `__init__.py:1-8` | numbered scripts (`sv4_*`, `s41_*`, `nc82_*`); plans and logs in each folder's `PLAN.md` |
| deps | numpy; Python ≥3.9 [from code] AO `pyproject.toml:9-12` | Python 3.13 on Windows, antspyx 0.6.3, nibabel, navis/flybrains/fafbseg for EM [from code] WBI `README.md:62-68` |
| origin | developed in snake_brainsss `workflow/dev/20260312-orientation.ipynb` "with the help of Claude" [from code] AO `README.md:6-7` | mostly Claude-written analyses with David's dated decisions; `CLAUDE.md` forbids touching oak [from code] WBI `CLAUDE.md:18-20` |

Spacing is stored in **µm while the headers claim mm**. This is deliberate [from code] AO `README.md:182-200`.

## 2. anatomical_orientation: what it establishes

- **Letter convention:** each letter names the *origin* of an axis. `L` = starts at the left and increases toward
  the right [from code] AO `orientation_utils.py:44-60`.
- **Insect mapping:** dorsal = superior, anterior = anterior [from code] AO `README.md:45-51`.
- **2P recording:** the back of the head is opened, giving `LSP` (i L→R, j S→I, k P→A) [from code] AO `README.md:86-88`.
- **IHC / JRC2018:** antennal lobes closest to the objective, giving `RSA` [from code] AO `README.md:89-91`.
- **The only evidence for `LSP` is `docs/images/LSP_example.jpg`.** It is a camera photo of the opened head capsule
  seen from the objective, with L, R, S and P→A drawn on by hand.
  - There is no Bruker scan image, no asymmetric marker, and no galvo or scan-direction argument [inferred, from the
    image and the README].
  - Whether Bruker pixel x = 0 is the photo's left is **assumed, not shown**.
- **Pitch is ignored:** "not perfectly LSP but a bit more from the top. This *should* be ok" [from code] AO `README.md:98-101`.
- **Tests:** only round trips of the code ↔ matrix algebra (48 codes) [from code] AO `tests/test_orientation_utils.py:61-169`.
  They test no anatomy.

## 3. How the YS300_x_YS500 meanbrain was built

**What "subvolume" means**
- anat1 is a whole-brain scan: 1024×480–512×241 at 0.6528×0.6528×1 µm.
- anat0 and func0 image only an **inferior subvolume** of the brain: func0 is 128×60–64×20–21 at 2.611×2.611×5 µm
  [from code] WBI `subvolume_4/PLAN.md:18-21`; `subvolume_4/20261002_meanbrain_masks_sharpened_syn.md:10-11`.
- "subvolume_4.1" is only an analysis folder name: the superclusters redone on the **centred** template [from code]
  WBI `subvolume_4.1/PLAN.md:1-11`.

| item | value | source |
|---|---|---|
| input flies | 15 flies, each with its anat1 ch1 tdTomato moco mean `channel_1_moco_mean_struct`: 014 016 019 021 022 023 024 025 026 027 042 044 045 046 047. fly_020 dropped (2.6 µm anat1) | [from code] `sv4_common.py:39-41,58`; `SHARE_meanbrain_bridge.md:37-38` |
| geometry | from `master_2P.csv`, never from the header; `ORIENT = "LSP"`; origin 0 | [from code] `sv4_common.py:27,79-113`; `subvolume_4/PLAN.md:29-33` |
| preprocessing | per-fly brain mask (luke warped to the fly, dilated 10 µm), then rank/quantile transform; Bella's `sharpen_anat` (unsharp amount 7, radius 3) on moving images and on each round's mean | [from code] `sv4_01c_brain_masks_syn.py:97-117`; [doc] `20261002_…md:71-78` |
| mirroring | `vol[::-1, :, :]` (array axis 0) **before** any registration; each mirror enters as its own volume `fly_NNN_m`, giving 30 volumes | [from code] `sv4_common.py:121-123`; `sv4_02_meanbrain.py:45-46` |
| recipe | seed fly_022. lin0: Affine → seed. lin1: Affine → lin0 mean. syn0–syn2: Affine+SyN (Mattes MI) of the originals onto the previous sharpened mean (`chain=0`). Full-res SyN levels (100,100,100,70,50,20). Shape update −0.1 × mean warp. Cluster tag `ys300_fly_022_MI_full_mask_orig_itres_synsharp` | [doc] `20261002_…md:85-93`; `subvolume_4.1/PLAN.md:51`; [from code] `sv4_02_meanbrain.py:82-129` (2 µm twin) |
| outputs | `template_syn2_channel_1.nii` (raw) and `_reg` (rank copy); per-fly `syn2/<fly>/{affine.mat,warp.nii.gz}`; `mean_warp_update.nii.gz`; **no inverse warps** | [doc] `SHARE_meanbrain_bridge.md:40-41` |
| "centred" | ANTs Affine of `T[::-1]` (axis 0) onto T; take the matrix square root as half the correction; up to 3 rounds; apply inverted. Symmetry 0.841 → 0.999; midline offset +6.2 µm → ≤0.15 µm | [from code] `subvolume_4.1/s41_01_centre_template.py:94-158`, `subvolume_4/sv4_08c_affine_chain_to_jrc.py:69-89`; [doc] `subvolume_4.1/PLAN.md:121-133` |

Before centring, the template is symmetric about the seed fly's tilted midline, not about the grid [doc]
`subvolume_4/PLAN.md:634-653`. The centred file in `jrc_bridge_work/inputs/template_syn2_channel_1_centred.nii` is
the s41_01 output [inferred, from the name].

## 4. Orientation handling

- **Raw 2P anat and meanbrain:** no transposes and no flips on data, except the mirror `vol[::-1]` and the symmetry
  fit `T[::-1]` [from code] `sv4_common.py:121-123`. Orientation is *declared*:
  - files are saved with `make_direction_for_nifty("LSP", spacing)` [from code] `sv4_common.py:142`;
  - ANTs images get `make_direction_3d_for_ants("LSP")` [from code] `sv4_common.py:154-157`.
- **So David sets the (R,I,A) header, deliberately,** and it encodes "axis 0 starts at the fly's left" [from code;
  the equivalence is inferred, §TL;DR]. His brain masks are the exception: they are saved with `np.eye(4)` [from code]
  `sv4_01c:53,58,66`.
- **Original Bruker headers are distrusted.** Most are identity; fly_042 decodes to `LIP` [from doc]
  `subvolume_4/PLAN.md:29-33`. Rule: "orientation is declared with the `anatomical_orientation` package, never by
  hand-flipping arrays" [from doc] `SHARE_meanbrain_bridge.md:13-15`.
- **luke:** "luke.nii header already LSP". The K99 chain is func → anat0 (Affine) → luke (SyN) → `OG2JRC2018_fwd_transforms.mat`
  → JRC2018F (`RSA`), all applied in physical space with headers honoured [from code]
  `K99-figures/20261029_K99_dopamine_atlas_alignment.py:9-20,175-191`.
- **JRC2018F:** read as `RSA`; its 2 µm header decodes in nibabel as `LIP`, which is consistent. Displays reverse x so
  the fly's left appears on the left [from code] K99 `:197,427,456`; `subvolume_4/sv4_15_chirality_check.py:81-93`.
- **Bella's supercluster grid:** "JRC2018F µm = (index+0.5)·2 … no permutation, no flip; header … ignored" [from doc]
  `EM_for_screen/README.md:51-53`. The z-flip history in her chain (luke mean `[:,:,::-1]`, map `[...,::-1]`)
  resolved to "NO flip" between the snake atlas and her array (corr 0.984) [from doc]
  `reproduce_Bellas_results/subvolume/SUBVOLUME_PLAN.md:92-116`.

**Where is the fly's left in the meanbrain array?** David's answer is low x (axis 0 starts at the left). Evidence
for and against:

| for | against / caveat |
|---|---|
| The `LSP` convention, based on the prep photo (§2). | "L/R chirality is not resolvable from the image (mirror scores identical); it comes from the convention" [doc] `subvolume_2/PLAN.md:75,84-85`. |
| DNa02 volumetric data "(same rig/pipeline/anatomical_orientation settings) reproduces published laterality … no hemisphere swap" [doc] `SUBVOLUME_PLAN.md:15-19`. This is a **functional** check, and the best evidence found. It is not shown in code here, and it is unclear whether it ran through the `LSP` declaration or raw indices [inferred]. | The meanbrain is symmetric by construction (§3), so a meanbrain→JRC registration cannot detect an x-flip [inferred]. |
| Under his chain, Bella's ids 1–250 (low x in JRC) land at high x in ours = "fly's RIGHT", which is self-consistent with LSP/RSA [from code] `sv4_15_chirality_check.py:88-96`; `sv4_08_to_nc82.py:176-180`. | David himself leaves it "Unresolved: needs … an absolute landmark (asymmetric body) in both grids" [doc] `subvolume_4/PLAN.md:408-416`. |
| In Bella's JRC-grid labels, the hemibrain (fly's right) lands at low x (DNa03 synapses x 241–301 µm < 314) [from code] `wb_to_em_correlation/wbem_core.py:12-15`. This supports JRC low x = right. | "FlyWire neurons annotated `side = left` also land on `L_jrc`, so one side convention is mirrored" [doc] `wb_to_em_correlation/README.md:93-95`. |

## 5. Attempts to register the meanbrain to atlases

| route | method | result | source |
|---|---|---|---|
| per-fly in vivo → tdTom template from 8 NC82 stains → JRC2018F (subvolume_2) | 2 µm Affine+SyN (100,70,50,20), quantile preprocessing | fly_010 corr 0.60 vs the tdTom template. An orientation scan preferred LAS (wrong by 90°): "never let a similarity score choose the orientation". Mirror scores 0.235 vs 0.244 | [doc] `subvolume_2/PLAN.md:66-85,104-110` |
| hybrid: anat → luke SyN + luke → tdTom template SyN | — | luke→template corr 0.625; atlas fit barely better than the old chain; "luke is a depth-attenuated 2P mean" | [doc] `subvolume_2/PLAN.md:115-121` |
| **hop A** meanbrain → NC82 tdTom template | masked Affine; SyN variants; centring; mirror-equivariant affine; medianbrain target | Affine has two optima (depth scale 1.27 vs 1.39), ranked oppositely by MI and corr. SyN corr 0.83 but needs 22 µm mean displacement and \|logJ\|>0.5 over 47 % of the brain. **Stuck: no independent accuracy measure** | [doc] `subvolume_4/20261006_…affine_chain.md:28-48`, `20261007_hopA_…md:30-43,86-120` |
| **hop B** NC82 template → JRC2018F | 2 µm affine, then SyN (CLAHE, MI) | affine 0.51 (anatomy not matched); **SyN 0.86, "solved"** | [doc] `20261007_hopA_…md:57-72` |
| affine-only chain A+B+C into JRC2018F | three affines + a half-sqrt symmetry fix | symmetric frame for superclusters; anatomy poor (optic lobes off) | [doc] `20261006_…affine_chain.md:15-80` |
| per fly → luke → `OG2JRC2018` affine → JRC2018F (Bella/snake chain, K99 figures) | Affine (func→anat), SyN on Bella's 256×128×49 low-res grid, then the OG affine | used for figure outlines; "depthnorm" preprocessing added 2026-10-29 | [from code] K99 `:9-23,140-170` |
| JRC2018F ↔ FDA | David estimated a field from Luke's hemibrain correspondences; the other half is mirrored | FDA ≠ JRC2018F, median 12 µm | [doc] `wb_to_em_correlation/README.md:8-12`; `SHARE_meanbrain_bridge.md:33` |

There is **no direct meanbrain → luke registration** anywhere in the repo [inferred, grep]. Luke is used only per fly,
and as the mask source in `sv4_01c`.

## 6. Stained-brain registration

- **NC82 stains:** 8 flies, 0.388×0.388×0.4 µm, PFA-fixed, about 20 % larger than JRC2018. Declared `RSA` after a
  flip probe: "no axis flip and no mirror needed" [doc] `subvolume_2/PLAN.md:8-17`.
- **Templates:** per fly → JRC2018F direct (route A), or a groupwise template of the 8 flies + LR mirrors (route B,
  chosen). Its mean tdTomato channel is the bridge target [doc] `subvolume_2/PLAN.md:27-50`.
- **Full-res BIFROST run:** `fly_3_MI_full_none_orig_itres_synsharp` [doc] `SHARE_meanbrain_bridge.md:30,42-44`.
- **SPARC-GFP confocal → JRC2018F:** 16 proper-rotation candidates (as imaged, or posterior = `vol[::-1,:,::-1]`) ×
  45° in-plane steps. Each is affine-fitted with a central-brain mask; the top 3 get SyN [from code]
  `FS186_screening/YS089/sparc_gfp/sparc_common.py:91-112`. "A mirrored … acquisition is not detectable from a
  symmetric brain and must be known from the microscope" [doc] `RECIPE_lif_to_nblast.md:190-191`.

## 7. Reusable pieces and conflicts with `scripts/jrc_bridge`

**Reusable**
- `centre` / `sym_half_affine`: midline centring via the square root of the mirror fit [from code]
  `sv4_08d_centre_then_hopA.py:92-109`, `sv4_08c:69-89`.
- Mirror-equivariant affine projection [from code] `sv4_08d`.
- Landmark tool, Fiji CSV [from code] `subvolume_4/sv4_02f_landmarks.py`.
- `chirality_check` [from code] K99 `:558`; `orientation_candidates` [from code] `sparc_common.py:91`.
- JRC↔FDA field `fit_warp_field` / `jrc_to_fda` [from code] `wbem_core.py:206-312`.
- EM point bridges `bridge_points` [from code] `EM_for_screen/em_core.py:221`.

**Conflicts**
1. **x-flip.** Under LSP/RSA, meanbrain → JRC needs an x reversal; your prior is no x-flip. Both cannot be right
   unless the meanbrain's axis 0 really starts at the fly's right, which would mean David's `LSP` is mirrored for
   this rig [inferred].
2. **The Brezovec B2 recipe** (identity directions, luke z-flipped, then ANTs Affine onto JRC) cannot introduce a
   reflection, so it maps luke low x to JRC low x (fly's right).
   - David's K99 applies an `OG2JRC2018` affine with luke as `LSP` and JRC as `RSA`.
   - If that `.mat` is the reflection-free B2-type fit, his chain and the header conventions disagree on the side
     [inferred; the .mat was not inspected].
   - Route B in `step2_init_affine.py` inherits whatever chirality Brezovec assumed.
3. **Label names.** Your names come from `20220425_explosion_plot_rois.pickle`, which David notes is L/R-swapped
   relative to Bella's `ROI_NAMES` table. That table itself was "manually swapped" [from code]
   `reproduce_Bellas_results/20260831_reproduce_fig2.py:1240,1477`.
   - Your step 1 finds that the pickle names agree with the JRC header (L at high x); David's `ROI_NAMES` puts `_L`
     at low x [from code] `sv4_15` figure text (mean x = 101 of 314).
   - Do not mix the two tables.
4. **Symmetric templates.** The meanbrain (and luke) are symmetric by construction, so fx = 0 vs fx = 1 scores in
   step 2 should be near-identical; a "winner" there is noise [inferred, consistent with `subvolume_2/PLAN.md:75`].
5. **The z-flip** agrees with both conventions (P→A vs A→P on axis 2) [inferred].

## 8. Questions for David

1. Is the `LSP` claim for Bruker 2P anat (axis 0 starts at the fly's left) based on anything beyond the prep photo?
   Scan direction, an asymmetric marker, a unilateral expression line?
2. The DNa02 volumetric "reproduces published laterality" check: which frame did it use (raw indices or `LSP`
   physical), and where is the code?
3. `OG2JRC2018_fwd_transforms.mat`: which frame was it fitted in (identity directions with luke z-flipped, or LSP/RSA
   headers)? Does it have det < 0? Put differently, does your K99 chain agree with Brezovec's on which side is left?
4. The hemibrain lands on `L_jrc` but so does FlyWire `side=left`. Which convention did you settle on?
5. For the centred meanbrain: is the header in `template_syn2_channel_1_centred.nii` the s41_01 `LSP` write (with
   the centring origin), and does the cluster `save_nii` match?
6. Hop A landmarks (`subvolume_4/landmarks/`): did you click them? Could they include an asymmetric structure to
   settle chirality?
7. Would a unilateral or asymmetric line (or a known lateralised behaviour response) on the same rig be the cheapest
   absolute test?
