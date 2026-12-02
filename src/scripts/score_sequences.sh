#!/bin/bash
#SBATCH -t 0-04:00:00
#SBATCH --job-name=THOR_score
#SBATCH --gpus-per-node=1
#SBATCH --account=naiss2026-4-1230-gpu     # site-specific; or delete this line
#SBATCH -p gpu        # site-specific; uncomment and set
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
#     FASTA_SUBPATH=other_set/seqs.fasta sbatch score_sequences.sh
# ---------------------------------------------------------------------------
if [ -z "${THOR_ROOT:-}" ]; then
    _here=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
    THOR_ROOT=$(cd "$_here" 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null) || THOR_ROOT=""
    [ -n "$THOR_ROOT" ] || THOR_ROOT=$(cd "$_here/../.." && pwd)
fi
THOR_IMAGE=${THOR_IMAGE:-$THOR_ROOT/env/singularity/thor_gpu.sif}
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

# ---------------------------------------------------------------------------
# Inside the container only the bound directories exist, under the names the
# binds give them: ${THOR_DATA} is /data, ${THOR_RESULTS} is /results,
# ${THOR_ROOT} is /ThermalGAN. A host path handed to the python script is not
# found there - that is what "No such FASTA" meant. So each location below is
# written once, relative to data/ or results/, and both forms are derived from
# it: the host form for the checks in this script, the container form for the
# python call. Anything outside those three trees needs a bind of its own.
# ---------------------------------------------------------------------------
# The annotated FASTA: wildtypes and variants together, relative to data/.
FASTA_SUBPATH=${FASTA_SUBPATH:-Test_sequences_score/test_sequences.fasta}
# Structures named <wildtype>.cif or <wildtype>.pdb, relative to data/. Set it
# empty for ESM only, which leaves n_bad_both at 0 - nothing can disagree with
# both models when there is only one.
STRUCTURE_SUBPATH=${STRUCTURE_SUBPATH-Test_sequences_score/Structures}  # no colon: an empty value means ESM only
# Where everything lands, under results/. The zip is written *beside* this
# directory, so it has to sit inside a bound tree with a real parent - at the
# container root the zip would land on the read-only root filesystem.
OUTPUT_NAME=${OUTPUT_NAME:-test_sequences_scored}

FASTA_HOST=${THOR_DATA}/${FASTA_SUBPATH}
FASTA=/data/${FASTA_SUBPATH}
OUTPUT_HOST=${THOR_RESULTS}/${OUTPUT_NAME}
OUTPUT_DIR=/results/${OUTPUT_NAME}
if [ -n "${STRUCTURE_SUBPATH}" ]; then
    STRUCTURE_HOST=${THOR_DATA}/${STRUCTURE_SUBPATH}
    STRUCTURE_DIR=/data/${STRUCTURE_SUBPATH}
else
    STRUCTURE_HOST=""
    STRUCTURE_DIR=""
fi

# The temperature predictor, as the container sees it. weights/ is gitignored,
# so it exists only where someone put it, and this step runs after ESM - hence
# the host-side check further down, which fails in a second rather than after
# the whole pass.
SKIP_OGT=${SKIP_OGT:-}                   # 1 to score without a predicted temperature
OGT_CONFIG=${OGT_CONFIG:-/ThermalGAN/config/Classifier/config_classifier1.yaml}
OGT_WEIGHTS=${OGT_WEIGHTS:-"/ThermalGAN/weights/OGT/Model1/variables/variables /ThermalGAN/weights/OGT/Model2/variables/variables /ThermalGAN/weights/OGT/Model3/variables/variables"}

# ProteinMPNN is the one path that stays exactly as it is on the host: it is
# bound at its own location (${MPNN_DIR}:${MPNN_DIR}) rather than remapped, so
# the same string is valid on both sides. It is a separate tool, not part of
# this repo or the image - clone it wherever you like:
#     git clone https://github.com/dauparas/ProteinMPNN ~/ProteinMPNN
# Left unset, the first of these that holds a checkout is used, which picks up
# the clone sitting beside the repo.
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

mkdir -p "${OUTPUT_HOST}"

# Everything below is checked on the host, where these paths are real. The
# container sees the same files under the names derived above.
if [ ! -f "${FASTA_HOST}" ]; then
    echo "No such FASTA: ${FASTA_HOST}" >&2
    echo "FASTA_SUBPATH is read relative to ${THOR_DATA}, which the container sees as /data." >&2
    exit 1
fi

# OGT_WEIGHTS are container paths under /ThermalGAN, which is this repo, so the
# host form is the same path with ${THOR_ROOT} in front. They are TensorFlow
# checkpoint prefixes, so what exists on disk is variables.index, not a file
# named `variables`.
if [ -n "${SKIP_OGT}" ]; then
    OGT_ARGS=(--skip_ogt)
    echo "Temperature predictor off; delta_T will be empty and ranking is on the models alone"
else
    OGT_ARGS=(--ogt_config "${OGT_CONFIG}" --ogt_weights ${OGT_WEIGHTS})
    for _w in ${OGT_WEIGHTS}; do
        _host=${THOR_ROOT}${_w#/ThermalGAN}
        if [ ! -f "${_host}.index" ] && [ ! -f "${_host}" ]; then
            echo "No temperature-predictor weights at ${_host}" >&2
            echo "This is loaded after the whole ESM pass, so the job is stopped now" >&2
            echo "rather than an hour in. Set OGT_WEIGHTS to the three checkpoints," >&2
            echo "or SKIP_OGT=1 to score without a predicted temperature." >&2
            exit 1
        fi
    done
fi

STRUCTURE_ARGS=()
if [ -n "${STRUCTURE_DIR}" ] && [ -d "${STRUCTURE_HOST}" ]; then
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
    echo "Structures from ${STRUCTURE_HOST} (seen as ${STRUCTURE_DIR})"
else
    STRUCTURE_ARGS+=(--skip_mpnn)
    MPNN_BIND=""
    echo "No structure directory; scoring on ESM alone"
fi

echo "Running score_sequences.py on ${FASTA_HOST} (seen as ${FASTA})"
singularity exec \
  -H "$(pwd)" \
  --bind ${DATA_DIR}:/data,${RESULTS_DIR}:/results,${LOG_DIR}:/log,${SRC_DIR}:/ThermalGAN${MPNN_BIND} \
  --nv ${IMAGE} \
  python3 /ThermalGAN/src/scripts/score_sequences.py \
    "${FASTA}" \
    --out_dir "${OUTPUT_DIR}" \
    "${OGT_ARGS[@]}" \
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

echo "Results under ${OUTPUT_HOST}; download ${OUTPUT_HOST}.zip"
