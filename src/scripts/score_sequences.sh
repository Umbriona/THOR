#!/bin/bash
#SBATCH -t 0-04:00:00
#SBATCH --job-name=THOR_score
#SBATCH --gpus-per-node=A40:1
#SBATCH --account=CHANGE_ME     # site-specific; or delete this line
##SBATCH -p <partition>        # site-specific; uncomment and set
#SBATCH -o %x_%j.out

# ---------------------------------------------------------------------------
# Score a FASTA of variants that already exist: ESM, ProteinMPNN and the
# temperature predictor, then the ranking, the tables and the figures. No
# generator, no weights, no run directory.
#
# The input holds several wildtypes and their variants; each wildtype and its
# own variants become one family, written as a self-contained THOR bundle.
# A variant belongs to the wildtype whose label is the longest prefix of its
# own, and each wildtype's structure is <STRUCTURE_DIR>/<wildtype>.cif.
#
#     >IsPETase                 | wt  | 25    | Active
#     >IsPETase_119_ThermalGAN  | var | 35.35 | Inactive
#
# This job is the expensive half. Everything about the scoring settings -
# the trade-off, the thresholds, the figures, the sweep - re-runs in seconds
# from the zip it leaves behind:
#
#     python src/scripts/score_sequences.py <OUTPUT_DIR> --stage rank \
#         --tradeoff 1.0 --sweep_tradeoff 0,0.25,0.5,1,1.5,2
#
# Paths. Nothing here needs editing for a normal clone: THOR_ROOT is resolved
# from the directory you submitted from (sbatch) or the script's own location.
# Override any of these by exporting them, e.g.
#     FASTA=/scratch/$USER/seqs.fasta sbatch score_sequences.sh
# ---------------------------------------------------------------------------
if [ -z "${THOR_ROOT:-}" ]; then
    _here=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
    THOR_ROOT=$(cd "$_here" 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null) || THOR_ROOT=""
    [ -n "$THOR_ROOT" ] || THOR_ROOT=$(cd "$_here/../.." && pwd)
fi
THOR_IMAGE=${THOR_IMAGE:-$THOR_ROOT/thor.sif}
THOR_DATA=${THOR_DATA:-$THOR_ROOT/data}
THOR_RESULTS=${THOR_RESULTS:-$THOR_DATA/results}
THOR_LOG=${THOR_LOG:-$THOR_ROOT/log}
mkdir -p "$THOR_LOG"

set -euo pipefail

module purge

########################
# Paths to edit
########################
SRC_DIR=${THOR_ROOT}
IMAGE=${THOR_IMAGE}

# The annotated FASTA: wildtypes and variants together.
FASTA=${FASTA:-${THOR_DATA}/Test_sequences_score/test_sequences.fasta}
# Structures named <wildtype>.cif or <wildtype>.pdb. Leave empty for ESM only,
# which leaves n_bad_both at 0 - nothing can disagree with both models when
# there is only one.
STRUCTURE_DIR=${STRUCTURE_DIR:-${THOR_DATA}/Test_sequences_score/Structures}
# Where everything lands. The zip is written beside it.
OUTPUT_DIR=${OUTPUT_DIR:-${THOR_RESULTS}/test_sequences_scored}

# ProteinMPNN is a separate tool, not part of this repo or the image - it is a
# git checkout, bind-mounted below. Clone it wherever you like, keeping it
# outside the repo if you would rather not see it as untracked:
#     git clone https://github.com/dauparas/ProteinMPNN ~/ProteinMPNN
# Left unset, the first of these that holds a checkout is used.
MPNN_WHERE=""
if [ -z "${MPNN_DIR:-}" ]; then
    for _cand in "${THOR_ROOT}/ProteinMPNN" "${THOR_ROOT}/../ProteinMPNN" "${HOME}/ProteinMPNN"; do
        if [ -f "${_cand}/protein_mpnn_run.py" ]; then
            MPNN_DIR=$(cd "${_cand}" && pwd)   # resolved, so the bind path is clean
            break
        fi
    done
    if [ -z "${MPNN_DIR:-}" ]; then
        MPNN_DIR=${THOR_ROOT}/ProteinMPNN
        MPNN_WHERE=", nor beside the repo, nor in ${HOME}"
    fi
fi

########################
# Scoring knobs
########################
TRADEOFF=${TRADEOFF:-0.5}                # 0 ranks on temperature alone
BAD_LLR=${BAD_LLR:--2}                   # nats below the wildtype residue
IMPLAUSIBLE_PCT=${IMPLAUSIBLE_PCT:-5}    # percentile of the wildtype's own residues
LAMBDA_SCOPE=${LAMBDA_SCOPE:-run}        # run = one scale across families
FIGURES=${FIGURES:-overview}             # none | overview | all
TOP=${TOP:-0}                            # per-family selected FASTA, 0 = none
# A grid to check straight away; the rank stage re-runs it any time.
SWEEP_TRADEOFF=${SWEEP_TRADEOFF:-0,0.25,0.5,1,1.5,2}

GPU_ID=${GPU_ID:-0}                      # passed to --gpu inside the container
ESM_DEVICE=${ESM_DEVICE:-cuda}           # cpu to keep ESM off the GPU
BATCH_TOKENS=${BATCH_TOKENS:-20000}      # reduce if you hit OOM
ESM_BF16=${ESM_BF16:---esm_bf16}         # "" to disable bfloat16 autocast

########################
# Bind mounts
########################
DATA_DIR=${THOR_DATA}
RESULTS_DIR=${THOR_RESULTS}
LOG_DIR=${THOR_LOG}

mkdir -p "${OUTPUT_DIR}"

STRUCTURE_ARGS=()
if [ -n "${STRUCTURE_DIR}" ] && [ -d "${STRUCTURE_DIR}" ]; then
    # Check before singularity does: a missing bind source fails as a mount
    # error deep in container setup, which says nothing about what to do.
    if [ ! -f "${MPNN_DIR}/protein_mpnn_run.py" ]; then
        cat >&2 <<MSG
No ProteinMPNN checkout at ${MPNN_DIR}${MPNN_WHERE}.

It is neither part of this repo nor in the image - it is bind-mounted from a
clone. Make one, from a login node (compute nodes usually have no network):

    git clone https://github.com/dauparas/ProteinMPNN ${MPNN_DIR}

The model weights come with the clone, so nothing else is needed. Or point
MPNN_DIR at an existing checkout, or set STRUCTURE_DIR= to score on ESM alone -
which leaves n_bad_both at 0, since nothing can disagree with both models when
there is only one.
MSG
        exit 1
    fi
    STRUCTURE_ARGS+=(--structures "${STRUCTURE_DIR}" --mpnn_dir "${MPNN_DIR}")
    MPNN_BIND=",${MPNN_DIR}:${MPNN_DIR}"
    echo "Structures from ${STRUCTURE_DIR}"
else
    STRUCTURE_ARGS+=(--skip_mpnn)
    MPNN_BIND=""
    echo "No structure directory; scoring on ESM alone"
fi

echo "Running score_sequences.py on ${FASTA}"
singularity exec \
  -H "$(pwd)" \
  --bind ${DATA_DIR}:/data,${RESULTS_DIR}:/results,${LOG_DIR}:/log,${SRC_DIR}:/ThermalGAN${MPNN_BIND} \
  --nv ${IMAGE} \
  python3 /ThermalGAN/src/scripts/score_sequences.py \
    "${FASTA}" \
    --out_dir "${OUTPUT_DIR}" \
    ${STRUCTURE_ARGS[@]+"${STRUCTURE_ARGS[@]}"} \
    --tradeoff ${TRADEOFF} \
    --bad_llr ${BAD_LLR} \
    --implausible_percentile ${IMPLAUSIBLE_PCT} \
    --lambda_scope ${LAMBDA_SCOPE} \
    --sweep_tradeoff ${SWEEP_TRADEOFF} \
    --figures ${FIGURES} \
    --top ${TOP} \
    --gpu ${GPU_ID} \
    --device ${ESM_DEVICE} \
    --batch_tokens ${BATCH_TOKENS} \
    ${ESM_BF16}

echo "Results under ${OUTPUT_DIR}; download ${OUTPUT_DIR}.zip"
