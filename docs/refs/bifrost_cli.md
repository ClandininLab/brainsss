# BIFROST CLI reference (local install notes)

Source: https://github.com/ClandininLab/bifrost, cloned to `~/src/bifrost` at commit `01d3879`
("adds link to salvaged 0.3.2 binary"). Package version string `0.1`. All file:line refs below are to that commit.

## Install recipe that worked (Apple Silicon M1 Pro, macOS, 16 GB RAM)

Venv: `~/.venvs/bifrost`, **Python 3.9.6** (the Xcode CLT `/usr/bin/python3`, arm64).

```shell
/usr/bin/python3 -m venv ~/.venvs/bifrost
~/.venvs/bifrost/bin/python -m pip install --upgrade pip wheel "setuptools<70"
~/.venvs/bifrost/bin/python -m pip install --only-binary=antspyx,tensorflow,numpy,scipy,h5py \
    "tensorflow==2.15.1" "numpy<2" "scipy<1.14" h5py nibabel scikit-image scikit-learn matplotlib \
    pandas tqdm pynrrd "antspyx==0.4.2" "snakemake==7.30.2"
~/.venvs/bifrost/bin/python -m pip install --no-deps --no-build-isolation \
  "voxelmorph @ git+https://github.com/ClandininLab/voxelmorph.git@ed92ff23455c8b8942a0c38ee8988223b71410c5" \
  "neurite @ git+https://github.com/ClandininLab/neurite.git@40f054e3dd45a5bcc47999b549e2e60e05eaf4ce" \
  "pystrum @ git+https://github.com/ClandininLab/pystrum.git@f8f5c3598eb3af029e0e718279f955085bab3f25" \
  -e ~/src/bifrost
```

Resulting versions: tensorflow 2.15.1 (plain `tensorflow` macOS arm64 wheel, CPU; no tensorflow-macos/metal
needed; bifrost hides GPUs anyway), keras 2.15.0, numpy 1.26.4, scipy 1.13.1, h5py 3.14.0, nibabel 5.3.3,
scikit-image 0.24.0, scikit-learn 1.6.1, antspyx 0.4.2, snakemake 7.30.2, voxelmorph 0.1 / neurite 0.2 /
pystrum 0.2 (ClandininLab forks at the commits pinned in bifrost's `requirements.txt`/`setup.py`).

What failed on the way, and why the recipe looks like this:

| Attempt | Failure | Fix |
|---|---|---|
| Python 3.11 (miniconda) | pinned `neurite` fork calls `inspect.getargspec` (removed in 3.11) -> `AttributeError` on `import voxelmorph` | use Python 3.9 (upstream tested 3.9.0) |
| setuptools >= 81 | voxelmorph/neurite `setup.py` import `pkg_resources` -> build fails | `setuptools<70` + `--no-build-isolation` |
| unpinned `antspyx` on py3.9 | only 0.6.3 sdist -> source build of ITK/ANTs (aborted) | `antspyx==0.4.2` is the only cp39 macOS arm64 wheel. 0.3.2 (upstream-tested) has no macOS arm64 wheel |
| neurite import | `tqdm` missing (not pulled because of `--no-deps`) | install `tqdm` |

Python 3.11 + antspyx 0.6.3 + TF 2.15.1 would also install, but neurite blocks it. TF >= 2.16 (Keras 3) would
break voxelmorph/neurite, so stay on 2.15.

Smoke test: `import voxelmorph` and a `vxm.networks.Transform` on a 16^3 volume work. `bifrost transform` runs
end-to-end (affine -> SyN -> SynthMorph) on a 4x-subsampled copy of the published FDA->JRC2018F transform.

**Memory:** `bifrost transform` with the published full-res h5 (fixed grid 1652x768x479 at 0.38 um) needs
about **130 GB RAM**. That is extrapolated from a 2.5 GB peak footprint at 1/64 of the voxels (`/usr/bin/time -l`),
and it matches the README's "~128G". So it can't run on a 16 GB Mac. Run it on Sherlock (bigmem). Docker
would not help, because the limit is RAM, not platform. The Dockerfile (`tensorflow/tensorflow:2.9.1-jupyter`
base, x86) is the route if an exact upstream environment is needed.

Usage with the Dryad h5 (the tool requires a directory containing a file literally named `transform.h5`;
apply_transform.py:84). A symlink is enough:

```shell
mkdir fda_to_jrc && ln -s /path/thresholded_FDA_to_JRC2018_female.h5 fda_to_jrc/transform.h5
bifrost transform -v --result_name /abs/out.nii fda_to_jrc /abs/image_in_FDA_space.nii
bifrost transform -v --label_image --result_name /abs/labels_out.nii fda_to_jrc /abs/labels_in_FDA_space.nii
```

## Help output (verbatim)

### `bifrost --help`

```
usage: bifrost [-h]  ...

BIFROST: template building and cross-modal registration

optional arguments:
  -h, --help      show this help message and exit

available commands:
    register      cross-modal image registration
    transform     apply bifrost transform
    build_template
                  average several images into a representative template

If you find this tool useful, please cite the BIFROST paper
```

### `bifrost register --help`

```
usage: bifrost register [-h] [--clahe_kernel_size CLAHE_KERNEL_SIZE]
                        [--fixed_clip_limit FIXED_CLIP_LIMIT]
                        [--moving_clip_limit MOVING_CLIP_LIMIT] [--skip_syn]
                        [--skip_affine] [--skip_synthmorph]
                        [--downsample_to DOWNSAMPLE_TO]
                        [--synthmorph_mask SYNTHMORPH_MASK] [--mirror_warp]
                        [--keep_intermediates] [-f] [-l LOG] [-v]
                        moving fixed results_dir

register two images and save the transform

positional arguments:
  moving                Absolute path to moving image
  fixed                 Absolute path to fixed image
  results_dir           Absolute path to write results

optional arguments:
  -h, --help            show this help message and exit
  --clahe_kernel_size CLAHE_KERNEL_SIZE
                        Kernel size for contrast-limited adaptive histogram
                        equalization. See https://scikit-image.org/docs/stable
                        /api/skimage.exposure.html#skimage.exposure.equalize_h
                        ist for details
  --fixed_clip_limit FIXED_CLIP_LIMIT
                        Clip limit for fixed image CLAHE. Higher values giver
                        more contrast. By default, CLAHE is not run on the
                        fixed image. See https://scikit-image.org/docs/stable/
                        api/skimage.exposure.html#skimage.exposure.equalize_hi
                        st for details
  --moving_clip_limit MOVING_CLIP_LIMIT
                        Clip limit for moving image CLAHE. Higher values giver
                        more contrast. Set to -1 to disable See
                        https://scikit-image.org/docs/stable/api/skimage.expos
                        ure.html#skimage.exposure.equalize_hist for details
  --skip_syn            Skip symmetric normalization pre-registration
  --skip_affine         Skip affine, images must be pre-aligned. Ignored if
                        affine initialization is enabled
  --skip_synthmorph     Skip synthmorph inference
  --downsample_to DOWNSAMPLE_TO
                        Isotropic resolution to downsample full-res to, before
                        doing anything. Microns.
  --synthmorph_mask SYNTHMORPH_MASK
                        Path to SynthMorph warp mask, of same shape as moving
  --mirror_warp         Mirror warp. Axis selected automatically based on
                        similarity
  --keep_intermediates  Keep intermediate results. By default only the final
                        template is retained. Useful for diagnosing
                        registration problems.
  -f, --force           Force override of results directory, if it already
                        exists
  -l LOG, --log LOG     Desired log file. By default logs are written to
                        output directory
  -v, --verbose         Print info to stdout. By default, only errors are
                        emitted.

If you find this tool useful, please cite [INSERT FINAL CITATION]
```

### `bifrost build_template --help`

```
usage: bifrost build_template [-h] --input INPUT [INPUT ...] --output OUTPUT
                              [--reference_image REFERENCE_IMAGE]
                              [--affine_steps AFFINE_STEPS]
                              [--syn_steps SYN_STEPS]
                              [--gradient_step GRADIENT_STEP]
                              [--preprocessing {CLAHE,legacy} [{CLAHE,legacy} ...]]
                              [-f | --preemptible] [--mirror]
                              [--keep_intermediates] [-l LOG] [-v]

computes a statistically representative template from a series of structural
images

optional arguments:
  -h, --help            show this help message and exit
  --input INPUT [INPUT ...]
                        Absolute path(s) to structural images or directorie(s)
                        containing them. NIfTIs only
  --output OUTPUT       Absolute path to output directory, created
  --reference_image REFERENCE_IMAGE
                        Absolute path to reference image used as fixed for the
                        first alignment step. Should be symmetrical across the
                        x axis. Thereafter the mean from the previous step is
                        used as fixed. If not specified an image is chosen
                        arbitarily.
  --affine_steps AFFINE_STEPS
                        Number of affine alignment steps
  --syn_steps SYN_STEPS
                        Number of SyN alignment steps
  --gradient_step GRADIENT_STEP
                        Shape update gradient step size.
  --preprocessing {CLAHE,legacy} [{CLAHE,legacy} ...]
                        Preprocessing steps to perform. Insensitive to
                        argument order
  -f, --force           Force override of output directory, if it already
                        exists
  --preemptible         Don't clean results directory and resume existing
                        work. Useful when running on a preemptible node.
  --mirror              Mirror input images across the x axis.
  --keep_intermediates  Keep intermediate results. By default only the final
                        template is retained.
  -l LOG, --log LOG     Desired log file. By default logs are written to
                        output directory
  -v, --verbose         Print info to stdout. By default, only errors are
                        emitted.

If you find this tool useful, please cite [INSERT FINAL CITATION]
```

### `bifrost transform --help`

```
usage: bifrost transform [-h] [--label_image] [--apply_preprocessing]
                         [--result_name RESULT_NAME] [-l LOG] [-v]
                         alignment_path image_path

applies a transform computed by the 'bifrost register' command

positional arguments:
  alignment_path        Absolute path to BIFROST registration RESULTS_DIR.
                        Must contain a "transform.h5" file
  image_path            Absolute path to image to transform

optional arguments:
  -h, --help            show this help message and exit
  --label_image         Set if image is a label image (ROIs). Uses
                        interpolation methods that preserve labels
  --apply_preprocessing
                        Set this to exactly reproduce the net result of the
                        original registration. By default only the spatial
                        transformation is applied, setting this option
                        includes the preprocessing steps.
  --result_name RESULT_NAME
                        Overrides default result name if specified.
                        Interpreted as path if prefixed with `/` or `./`,
                        otherwise interpreted as name and written to
                        ALIGNMENT_PATH
  -l LOG, --log LOG     Desired log file. By default logs are written to
                        output directory.
  -v, --verbose         Print info to stdout. By default, only errors are
                        emitted.

If you find this tool useful, please cite [INSERT FINAL CITATION]
```

## Where defaults live

CLI defaults are all set in `bifrost/cli/bifrost.py` (argparse). There is no config file. The Snakemake pipeline
overrides some of them in `pipeline/example_config.yaml`. Several important knobs are **hard-coded** and can't
be reached from the CLI (marked "hard-coded" below).

### `bifrost register`

| Parameter | Default | Defined at | Meaning (from code) | Sweep? |
|---|---|---|---|---|
| `moving`, `fixed`, `results_dir` | required | bifrost.py:50-57 | Input paths and output directory. `fixed.shape/origin/spacing/direction` are stored in the h5 (register.py:147-151) and later define the output grid of `transform` | – |
| `--clahe_kernel_size` | `None` (skimage default = 1/8 of each image dim) | bifrost.py:63-65 | CLAHE kernel for both moving and fixed (register.py:243-258). Also read back by `transform --apply_preprocessing` | yes, if CLAHE is on (e.g. 16/32/64 vox) |
| `--fixed_clip_limit` | `-1` (off) | bifrost.py:72-74 | CLAHE clip limit on fixed after min-max rescale (register.py:251-260) | maybe (0.01-0.05) |
| `--moving_clip_limit` | `0.03` | bifrost.py:81-83 | CLAHE on moving (register.py:240-249). Pipeline config sets `-1`. The published FDA->JRC h5 used `-1` | **yes** (-1, 0.01, 0.03) |
| `--skip_syn` | off | bifrost.py:86 | Skip the ANTs `SyN` stage (register.py:338) | ablation |
| `--skip_affine` | off | bifrost.py:89-91 | Skip the first ANTs `Affine` stage (register.py:268-299). Help text mentions "affine initialization", which does not exist in this version | ablation |
| `--skip_synthmorph` | off | bifrost.py:94-96 | Skip SynthMorph (register.py:372). Pipeline sets it on for structural->template | **yes** (on/off is the main ablation) |
| `--downsample_to` | `-1` (off) | bifrost.py:99-101 | Resample moving and fixed (windowed-sinc, `interp_type=3`) to isotropic µm before everything (register.py:198-219). Recorded in h5 and repeated by `transform` (apply_transform.py:112-138). Pipeline says to avoid it | yes for speed/memory (e.g. 1-2 µm) |
| `--synthmorph_mask` | none | bifrost.py:103-104 | Moving-space mask. Warped by affine+SyN (linear, then `>0`), and inside it the SynthMorph result is replaced by the pre-SynthMorph image (register.py:153-196, 280-284, 345-349, 487-491). Stored in h5 as **`/synthmorph_mask`** | yes (with/without, extent) |
| `--mirror_warp` | off | bifrost.py:106-107 | Symmetrize the coarse SynthMorph warp across the axis with minimal flip-RMS (register.py:316-332, 424-431). Published FDA->JRC used it | yes |
| `--keep_intermediates` | off | bifrost.py:109-115 | Keep `affine.nii`, `syn.nii` | – |
| `-f/--force`, `-l/--log`, `-v` | off / `<results_dir>/<name>.log` / off | bifrost.py:117-126 | housekeeping | – |
| SynthMorph working shape | `(160,160,192)` **hard-coded** | register.py:29 (also util.py:13) | Moving/fixed are transposed to ascending-size axis order and resampled (windowed sinc) to this shape for inference. The warp is linearly upsampled and scaled per axis (register.py:452-462). At 1652x768x479 this is ~3-8.6x coarser per axis | **yes** (needs code edit, and the model's input size) |
| SynthMorph weights | `shapes-dice-vel-3-res-8-16-32-256f.h5` **hard-coded** | io.py:172-183, register.py:31, 83-85 | Downloaded on first `register` to `<pkg>/weights/`. The `brains-dice-vel-0.5-res-16-256f` alternative exists in code but can't be selected | yes (code edit) |
| Device | `/CPU:0`, `CUDA_VISIBLE_DEVICES=""` **hard-coded** | register.py:23-30 | CPU only | – |
| ANTs `Affine` | ANTsPy defaults **hard-coded** | register.py:273-275 | `ants.registration(type_of_transform="Affine")`: mattes metric, `aff_iterations=(2100,1200,1200,10)`, shrink `(6,4,2,1)`, smoothing `(3,2,1,0)`, `aff_random_sampling_rate=0.2` (ants/registration/interface.py:21-43). Random sampling + threads -> non-deterministic, and ANTsPy ignores `random_seed` here | yes (code edit: metric, sampling) |
| ANTs `SyN` | ANTsPy defaults **hard-coded** | register.py:340 | `type_of_transform="SyN"` = its own affine + SyN: `grad_step=0.2`, `flow_sigma=3`, `total_sigma=0`, mattes, `reg_iterations=(40,20,0)` (**0 iterations at full res**) | **yes** (reg_iterations, flow_sigma, metric CC) |
| Min-max rescale of both images | always **hard-coded** | register.py:225-234 | before CLAHE | – |

### `bifrost transform`

| Parameter | Default | Defined at | Meaning |
|---|---|---|---|
| `alignment_path` | required | bifrost.py:132-133 | Directory with `transform.h5` (asserted, apply_transform.py:84). Default log and result go here |
| `image_path` | required | bifrost.py:135-136 | Image in the moving space |
| `--label_image` | off | bifrost.py:138-141 | ANTs `nearestNeighbor` for affine/SyN (apply_transform.py:176-179), VoxelMorph `interp_method="nearest"` for SynthMorph (:251-254), NN for `downsample_to` resampling (:101-104). Labels stay integers and the label set is preserved |
| `--apply_preprocessing` | off | bifrost.py:143-149 | Repeat rescale + moving CLAHE stored in h5 attrs (apply_transform.py:144-170) |
| `--result_name` | `<alignment_path>/<image>_transformed.nii` | bifrost.py:151-156 | `/` or `./` prefix = path |
| `-l`, `-v` | `<alignment_path>/<image>_apply_transform.log` | bifrost.py:158-164 | |
| lobe mask lookup | key **`/lobe_mask`** **hard-coded** | apply_transform.py:106-110, 271-275 | **Mismatch:** `register` writes `/synthmorph_mask` (register.py:196), so the mask is never applied to h5 files written by this `register`. That includes the Dryad FDA->JRC2018F h5. See the verification notes |

The log line "Using nearest-neighbor interpolation" (apply_transform.py:250) is printed for every image, even
when interpolation is linear.

### `bifrost build_template`

| Parameter | Default | Defined at | Meaning | Sweep? |
|---|---|---|---|---|
| `--input` | required | bifrost.py:170-173 | Files and/or directories (every file in a dir is used) | – |
| `--output` | required | bifrost.py:175-176 | Creates `preprocessed/`, `templates/`, `scratch/` | – |
| `--reference_image` | first input | bifrost.py:178-183 | Fixed image for `affine_0` (build_template.py:139-153) | yes (symmetric ref vs. data) |
| `--affine_steps` | `1` | bifrost.py:185-188 | Affine iterations (fixed = previous mean) | yes (1-3) |
| `--syn_steps` | `3` | bifrost.py:190-193 | SyN iterations with shape update | **yes** (3-6) |
| `--gradient_step` | `0.1` | bifrost.py:195-198 | Shape update: template = mean image warped by `-gradient_step * mean(warp)` (build_template.py:296-317) | **yes** (0.1-0.25) |
| `--preprocessing` | none (copy) | bifrost.py:200-207 | `CLAHE`: rescale + `equalize_adapthist(kernel_size=64, clip_limit=0.03)` **hard-coded** (build_template.py:236-242). `legacy`: Gaussian sigma=10, triangle/2 threshold, largest component, quantile normalisation with 500 quantiles (build_template.py:247-270). Pipeline default `CLAHE` | yes (none/CLAHE) |
| `-f/--force` vs `--preemptible` | off | bifrost.py:210-216 | Mutually exclusive. Known cache-invalidation bug when resuming with changed params (README) | – |
| `--mirror` | off | bifrost.py:218-221 | Also register x-flipped copies in `affine_0` (`moving[::-1]`, build_template.py:387-411). Pipeline default `true` | yes |
| `--keep_intermediates`, `-l`, `-v` | off | bifrost.py:223-236 | | – |
| ANTs registration per step | ANTsPy defaults **hard-coded** | build_template.py:375-377 | `Affine` / `SyN` with defaults as above | yes (code edit) |

### Pipeline defaults (`pipeline/example_config.yaml`)

`build_template`: `preprocessing: CLAHE`, `mirror: true`. `register_template_to_fda`: clip limits `-1`,
`mirror_warp: true`. `register_structural_images_to_template`: clip limits `-1`, `mirror_warp: false`,
`skip_synthmorph: true`. `transform_*`: `apply_preprocessing: false`. `downsample_to` is deliberately left out.

## Transform h5 layout and point-map conventions (verified)

Published `thresholded_FDA_to_JRC2018_female.h5` attrs: `args.downsample_to=-1`, `args.moving_clip_limit=-1`,
`args.fixed_clip_limit=-1`, `args.mirror_warp=True`, `args.synthmorph_mask=.../FDA_lobe_mask.nii`,
`fixed.shape=(1652,768,479)`, `fixed.spacing=0.38`, origin 0, identity direction. Datasets: `affine/{parameters,fixed_parameters}`,
`syn/affine/...`, `syn/forward_warp` and `syn/inverse_warp` (1652,768,479,3) float32 (µm, ITK displacement field),
`synthmorph` (479,768,1652,3) **float64, transposed axis order, voxel units**, `synthmorph_mask` (1652,768,479) float32.

The `transform` point map (fixed/JRC point `p` -> moving/FDA point), with physical = 0.38·index:

```
T(p) = A1( A2( W( S(p) ) ) )
S(p) = p + s(p)      s from /synthmorph, components (2,1,0) of the transposed grid = original axes (0,1,2)
W(q) = q + u(q)      u from /syn/forward_warp
A2 = /syn/affine,  A1 = /affine,  ITK affine y = M(x - c) + c + t   (params = 9 matrix + 3 translation, fixed = c)
```

This matches the official `bifrost transform` (read out by transforming x/y/z coordinate images on a
4x-subsampled copy of the h5) to a median of 1e-4 µm. No inverse is shipped for SynthMorph. `syn/inverse_warp`
covers the SyN part. The Dryad `JRC2018_female_to_thresholded_FDA_recapitulated.tar.gz` (`inv/`) is an ANTs-format
inverse "derived from the bifrost transform".

## Verification summary (2026-11-03)

Outputs and scripts: `jrc_bridge_work/bifrost_verify/` (scripts in `bifrost_verify/scripts/`).

* **Official tool**: `bifrost transform` runs on intensity and `--label_image` inputs with a 4x-subsampled copy
  of the h5 (`bifrost_verify/mini/`). A full-res run needs ~130 GB, so it was not run locally.
* **Lands on JRC2018F** (Pearson r inside the JRC 2 µm brain mask, FDA Gaussian-prefiltered then sampled at
  2 µm through the validated point map):

  | variant | r brain mask | r central brain labels | r LO/LP/MED |
  |---|---|---|---|
  | identity (raw FDA raster) | 0.324 | 0.166 | 0.351 |
  | `/affine` only | 0.328 | 0.151 | 0.348 |
  | affine + SyN | 0.374 | 0.196 | 0.372 |
  | full, as `bifrost transform` does it (no lobe mask) | 0.405 | 0.374 | 0.296 |
  | full + lobe mask (as `register` intended) | **0.434** | 0.375 | 0.369 |

  Official mini runs gave 0.407 (no mask) and 0.438 (with mask), which agrees.
* **lobe_mask bug confirmed**: `transform` looks up `/lobe_mask`, but the h5 has `/synthmorph_mask`, so the mask
  is silently skipped. The warped mask covers 99.9% of JRC LO/LP/MED voxels and 0.3% of central-brain voxels.
  Exposing it as `/lobe_mask` (an external-link h5, `bifrost_verify/fda_to_jrc_lobemask/transform.h5`, or the
  mini copy) changes 100% of optic-lobe voxels and about 2% of central-brain voxels. SynthMorph moves optic-lobe
  points by a median of 15 µm (p95 32 µm). Workaround: add a `lobe_mask` link like this one, or patch
  apply_transform.py:108 to also accept `synthmorph_mask`.
* **Labels**: `--label_image` gives NN at every stage. The output has integer values only and the same label set.
* **Inverse** (no official inverse for SynthMorph): T⁻¹ = S⁻¹ ∘ W⁻¹ ∘ A2⁻¹ ∘ A1⁻¹. It uses `syn/inverse_warp`
  for W⁻¹ (SyN alone round-trips to a median of 0.003 µm, max 0.21 µm) and damped Newton with backtracking for S⁻¹.
  Plain fixed-point iteration fails on 11% of points, because ‖∇s‖ > 1 for 19% of brain voxels. There are no
  folds (min det 0.06). |p − T⁻¹(T(p))| over the JRC brain mask: median 0.008, p95 0.039, max 0.69 µm.
  |x − T(T⁻¹(x))| over FDA brain points: median 0.003, max 0.25 µm. JRC labels → FDA (1 µm grid) → JRC
  round-trip Dice: mean 0.998, min 0.986 (PRW).
