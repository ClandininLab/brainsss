#!/bin/bash
#SBATCH --job-name=labels2fly
#SBATCH --partition=trc
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=./logs/labels_to_fly_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --array=0-7

# Meanbrain combined labels -> each fly's anat and functional grid (one array task per fly), then the cross-fly summary
# (written to <later_path from users/<you>.json>/meanbrain_labels_v1_summary/).
# Run from scripts/ (logs/ must exist there):
#   sbatch labels_to_fly.sbatch                       # 8 flies, one task each
#   sbatch --dependency=afterok:<jobid> --array=0 labels_to_fly.sbatch summary
# RUN_LINKA=1: link A is re-run for every fly (as check_david_a2a.py) and its transforms are kept; a re-run of SyN does not reproduce the
# earlier check bit-for-bit, so compare qc_linkA_old_vs_new.png. RUN_F2A=1: func2anat is computed fresh into the output folder (existing
# warp/func-to-anat_* files are not touched). FLIP_Z lists the flies whose link A used --flip-z (none: checked in the 8 check_david_a2a logs).

FLIES=(fly_001 fly_002 fly_003 fly_004 fly_005 fly_006 fly_007 fly_008)
FLIP_Z=""
LABELS_DIR=/oak/stanford/groups/trc/data/Yandan/2P_Imaging/anat_templates/david_atlases/YS300YS500_subvolume41_meanbrain/combined_labels_v1
TEMPLATE=/oak/stanford/groups/trc/data/Yandan/2P_Imaging/anat_templates/david_atlases/YS300YS500_subvolume41_meanbrain/template_syn2_channel_1_centred.nii
RUN_LINKA=1
RUN_F2A=1
declare -A NOTES=(
    [fly_005]="old link A (overlay_syn.png, fly_to_template_syn.nii) was made from the anat_0/moco before it was re-made on Nov 2; old vs new may differ for that reason"
)

date
ml python/3.6
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$SLURM_CPUS_PER_TASK

if [ "$1" == "summary" ]; then
    python3 -u ./labels_to_fly.py summary --labels-dir "$LABELS_DIR" --flies "$(IFS=,; echo "${FLIES[*]}")"
    rc=$?
else
    FLY=${FLIES[$SLURM_ARRAY_TASK_ID]}
    EXTRA=""
    [[ " $FLIP_Z " == *" $FLY "* ]] && EXTRA="$EXTRA --flip-z"
    [ "$RUN_LINKA" == "1" ] && EXTRA="$EXTRA --run-linka"
    [ "$RUN_F2A" == "1" ] && EXTRA="$EXTRA --run-f2a"
    if [ -n "${NOTES[$FLY]}" ]; then
        python3 -u ./labels_to_fly.py fly --labels-dir "$LABELS_DIR" --template "$TEMPLATE" --fly "$FLY" $EXTRA --note "${NOTES[$FLY]}"
    else
        python3 -u ./labels_to_fly.py fly --labels-dir "$LABELS_DIR" --template "$TEMPLATE" --fly "$FLY" $EXTRA
    fi
    rc=$?
fi
date
exit $rc        # the python exit status, so a failed fly shows as FAILED in sacct (the final date used to make every task COMPLETED)
