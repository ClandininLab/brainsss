#!/bin/bash
#SBATCH --job-name=subvolume
#SBATCH --partition=trc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#
# Subvolume chain for ONE brainsss-built fly (native-space anat_0 / anat_1 + warp/ from align_anat):
#   Step 0 (metadata placement) -> Step 1 (anat0 -> anat1 rigid fit) -> Step 4 (anat0 -> FDA via brainsss's
#   anat_1 warp) -> bella_coverage (Bella's superclusters inside the footprint).
# Submit from scripts/subvolume/ (logs/ is relative to the submit dir and must exist):
#   cd ~/projects/brainsss_atlas/scripts/subvolume && sbatch -J sv_fly_010 run_subvolume_fly.sbatch fly_010
# Paths: dataset_path and later_path from users/<$USER>.json (no dataset root in this file). Overrides (env):
#   USER_JSON, TEMPLATE, BELLA_IDS, and the optional JRC inputs of bella_coverage: FDA_REF, JRC_LABELS, JRC_NAMES.
# Outputs: <dataset_path>/<fly>/subvolume/{step0,step1,step4_fda,step5_bella}/; nothing else in the fly folder is
# written (Step 0's bruker_geometry jsons go to subvolume/step0/geometry/, not anat_*/imaging/).
# Stops at the first step that exits non-zero. Soft flags (step0 checks.json failed checks, step1 validation flags)
# do not stop the chain; they are printed at the end.
set -euo pipefail

FLY="${1:?usage: sbatch run_subvolume_fly.sbatch fly_0XX}"
HERE="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$HERE/step0_metadata_placement.py" ]]; then
    echo "ERROR: submit from scripts/subvolume/ (no step0_metadata_placement.py in $HERE)" >&2
    exit 1
fi
REPO="$(cd "$HERE/../.." && pwd)"
USER_JSON="${USER_JSON:-$REPO/users/$USER.json}"

set +u                                   # Lmod and venv activate read unset variables
ml python/3.12.1
source "$HOME/venvs/subvolume/bin/activate"
set -u
PY=python3

setting() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$USER_JSON" "$1"; }
DATASET="$(setting dataset_path)"
LATER="$(setting later_path)"
TEMPLATE="${TEMPLATE:-/oak/stanford/groups/trc/data/WBI_shared/anat_templates/20220301_luke_2_jfrc_affine_zflip_2umiso.nii}"
BELLA_IDS="${BELLA_IDS:-$LATER/20261008_bella_superclusters/bella_SC_ids_FDA.npy}"

FLY_DIR="$DATASET/$FLY"
OUT="$FLY_DIR/subvolume"
FWD_DIR="$FLY_DIR/warp/anat_1-to-meanbrain_fwdtransforms_2umiso"
WARPED="$FLY_DIR/warp/anat_1-to-meanbrain.nii"

# ---- header: what ran, where, with which code
echo "=== run_subvolume_fly $FLY  job ${SLURM_JOB_ID:-local} on $(hostname)  $(date '+%F %T')"
echo "cpus ${SLURM_CPUS_PER_TASK:-?}  mem ${SLURM_MEM_PER_NODE:-?} MB  python $("$PY" -V 2>&1)"
echo "git: $(git -C "$REPO" rev-parse HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
git -C "$REPO" status --short -- scripts/subvolume | sed 's/^/git dirty: /' || true
echo "pip freeze | grep -i ants:"
pip freeze 2>/dev/null | grep -i ants || echo "  (no ants package found)"
echo "settings $USER_JSON: dataset_path $DATASET"
echo "fly dir $FLY_DIR"
echo "out     $OUT"
echo "template $TEMPLATE"
echo "bella ids $BELLA_IDS"

# ---- inputs present? (fail before any step writes)
missing=0
for f in "$FLY_DIR/anat_0/imaging/anatomy.xml" "$FLY_DIR/anat_1/imaging/anatomy.xml" "$FWD_DIR" "$WARPED" \
         "$TEMPLATE" "$BELLA_IDS"; do
    [[ -e "$f" ]] || { echo "MISSING: $f" >&2; missing=1; }
done
for s in anat_0 anat_1; do
    ls "$FLY_DIR/$s/moco/anatomy_channel_1_moc_mean.nii"* >/dev/null 2>&1 \
        || { echo "MISSING: $FLY_DIR/$s/moco/anatomy_channel_1_moc_mean.nii(.gz)" >&2; missing=1; }
done
if [[ -e "$FLY_DIR/func_0/imaging/functional.xml" ]]; then
    echo "func_0/imaging/functional.xml present: Steps 0/1 include func0 (needs func_0/moco/functional_channel_1_moc_mean.nii)"
else
    echo "no func_0/imaging/functional.xml: func0 results will be n/a"
fi
[[ $missing -eq 0 ]] || { echo "ERROR: inputs missing, nothing run" >&2; exit 1; }
mkdir -p "$OUT"

# ---- one step: timed (peak memory from GNU time when available), stop on non-zero exit
TIMER=()
if /usr/bin/time -f "%M" true >/dev/null 2>&1; then     # GNU time only (BSD time has no -f)
    TIMER=(/usr/bin/time -f "  wall %E, peak RSS %M kB")
fi
run() {
    local name="$1"; shift
    echo
    echo "=== $name  $(date '+%T')"
    local t0=$SECONDS rc=0
    ${TIMER[@]+"${TIMER[@]}"} "$PY" "$@" || rc=$?
    if [[ $rc -ne 0 ]]; then
        echo "=== $name FAILED (exit $rc) after $((SECONDS - t0)) s; stopping" >&2
        exit "$rc"
    fi
    echo "=== $name done in $((SECONDS - t0)) s"
}

run "step0" "$HERE/step0_metadata_placement.py" --layout brainsss --fly-dir "$FLY_DIR" --fly "$FLY" \
    --out "$OUT/step0" --geometry-dir "$OUT/step0/geometry"

run "step1" "$HERE/step1_rigid_fit.py" --layout brainsss --fly-dir "$FLY_DIR" --fly "$FLY" \
    --meta "$OUT/step0/meta.json" --out "$OUT/step1"

run "step4" "$HERE/step4_fda.py" --layout brainsss --fly-dir "$FLY_DIR" --fly "$FLY" \
    --template "$TEMPLATE" --fwd-dir "$FWD_DIR" --brainsss-warped "$WARPED" \
    --a0a1-mat "$OUT/step1/a0a1_rigid.mat" --out "$OUT/step4_fda"

JRC=()
[[ -n "${FDA_REF:-}" ]] && JRC+=(--fda-ref "$FDA_REF")
[[ -n "${JRC_LABELS:-}" ]] && JRC+=(--jrc-labels "$JRC_LABELS")
[[ -n "${JRC_NAMES:-}" ]] && JRC+=(--jrc-names "$JRC_NAMES")
run "bella_coverage" "$HERE/bella_coverage.py" --ids "$BELLA_IDS" \
    --footprint "$OUT/step4_fda/anat0_footprint_in_FDA.nii" --template "$TEMPLATE" \
    --out "$OUT/step5_bella" --fly "$FLY" ${JRC[@]+"${JRC[@]}"}

# ---- soft flags (recorded by the steps, not failures of the chain)
echo
"$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
s0 = json.load(open(str(out / "step0" / "checks.json")))["summary"]
print("step0 checks: {} / {} passed; failed: {}; n/a: {}".format(
    s0["n"] - s0["n_failed"], s0["n"], s0["failed"] or "none", s0.get("not_applicable", "none")))
v1 = json.load(open(str(out / "step1" / "validation.json")))
print("step1 flags: {} ({})".format(v1.get("n_flags"), [k for k, v in v1.get("flags", {}).items() if v is True] or "none"))
EOF
echo "=== run_subvolume_fly $FLY finished $(date '+%F %T')"
