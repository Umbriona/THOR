#!/bin/bash
#SBATCH -t 0-08:00:00
#SBATCH --job-name=THOR_structures
#SBATCH --gpus-per-node=1
#SBATCH --account=naiss2026-4-1230-gpu     # site-specific; or delete this line
#SBATCH -p gpu        # site-specific
#SBATCH -o %x_%j.out

# ---------------------------------------------------------------------------
# What the Colab notebook does, as a batch job: for every record in a FASTA,
# pair it with the structure of the same name, blend ESM and ProteinMPNN
# features, generate variants, score them, repair the substitutions both models
# reject, then write the tables and figures.
#
# Give it the same two things the scoring job takes - an annotated FASTA and a
# directory of structures - and it needs nothing else:
#
#     FASTA_SUBPATH=my_set/wildtypes.fasta \
#     STRUCTURE_SUBPATH=my_set/Structures sbatch generate_thor_structures.sh
#
# The generator comes from Hugging Face and is fetched the first time, so a
# fresh clone needs no weights of its own. Compute nodes usually have no
# network, so on a cluster fetch it once from a login node first:
#
#     src/scripts/fetch_thor_weights.sh weights_80
#
# Each record is a separate generate_thor.py call, so ESM is loaded once per
# sequence. That costs about a minute each - fine for tens of proteins, worth
# rethinking for hundreds. Repair adds roughly one scoring pass per repaired
# sequence, which is why REPAIR defaults to the top few rather than all.
#
# To score variants that already exist instead of generating new ones, use
# score_sequences.sh - this one is the generating half.
#
# Paths. Nothing here needs editing for a normal clone: THOR_ROOT is resolved
# from the directory you submitted from (sbatch) or the script's own location.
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
# found there - that is what "No such file" means when the file plainly exists.
# So each location below is written once, relative to data/ or results/, and
# both forms are derived from it: the host form for the checks in this script,
# the container form for the python call.
# ---------------------------------------------------------------------------
# The wildtype sequences, relative to data/. A record id must match its
# structure's filename stem.
FASTA_SUBPATH=${FASTA_SUBPATH:-fasta/CHANGE_ME.fasta}
# Structures named <record_id>.cif or .pdb (AlphaFold/Boltz .cif is fine),
# relative to data/. No colon in the default below: an empty value means
# ESM-only, exactly as before the ProteinMPNN work.
STRUCTURE_SUBPATH=${STRUCTURE_SUBPATH-structures/CHANGE_ME}
# Which generator. By default a pretrained model from Hugging Face, named by
# the target sequence identity it holds variants near - 70, 75, 80, 85, 90, 95.
# Lower changes more of the sequence, higher stays closer to it. 80 is what the
# Colab notebook uses. It is fetched below if it is not here yet.
MODEL=${MODEL:-weights_80}
PRETRAINED_SUBPATH=${PRETRAINED_SUBPATH:-weights/pretrained}
# To use a model you trained instead, set RUN_SUBPATH to its directory under
# results/ (config.yaml + weights/epoch_<n>/) and EPOCH to the epoch to load.
# Then nothing is downloaded.
RUN_SUBPATH=${RUN_SUBPATH:-}
# Where everything lands, under results/; each record gets a subdirectory, and
# the zip is written beside it.
OUTPUT_NAME=${OUTPUT_NAME:-thor_structures}

FASTA_HOST=${THOR_DATA}/${FASTA_SUBPATH}
FASTA=/data/${FASTA_SUBPATH}
OUTPUT_HOST=${THOR_RESULTS}/${OUTPUT_NAME}
OUTPUT_DIR=/results/${OUTPUT_NAME}

# A pretrained model is a complete run directory on its own: config.yaml and
# generator_G.h5 sit at its top, so WEIGHTS_SUBDIR is empty. A directory you
# trained keeps its weights under weights/epoch_<n>/ instead. The repo is bound
# at /ThermalGAN, so a pretrained model needs no bind of its own.
if [ -n "${RUN_SUBPATH}" ]; then
    RUN_HOST=${THOR_RESULTS}/${RUN_SUBPATH}
    RUN_DIR=/results/${RUN_SUBPATH}
    WEIGHTS_SUBDIR=weights/epoch_${EPOCH:-39}
    PRETRAINED=no
else
    RUN_HOST=${THOR_ROOT}/${PRETRAINED_SUBPATH}/${MODEL}
    RUN_DIR=/ThermalGAN/${PRETRAINED_SUBPATH}/${MODEL}
    WEIGHTS_SUBDIR=""
    PRETRAINED=yes
fi

if [ -n "${STRUCTURE_SUBPATH}" ]; then
    STRUCTURE_HOST=${THOR_DATA}/${STRUCTURE_SUBPATH}
    STRUCTURE_DIR=/data/${STRUCTURE_SUBPATH}
else
    STRUCTURE_HOST=""
    STRUCTURE_DIR=""
fi

# The temperature predictor, as the container sees it. weights/ is gitignored,
# so it exists only where someone put it - worth an ls before queueing.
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
# Generation knobs
########################
EPOCH=${EPOCH:-39}                       # only with RUN_SUBPATH: weights/epoch_${EPOCH}/
SKIP_OGT=${SKIP_OGT:-}                   # 1 to rank without a predicted temperature
REPLICATES=${REPLICATES:-10}             # variants per input sequence
TEMPERATURE=${TEMPERATURE:-1.0}          # sampling temperature
MPNN_WEIGHT=${MPNN_WEIGHT:-0.3}          # 0 = pure ESM features, 1 = pure structure
MPNN_CHAIN=${MPNN_CHAIN:-}               # empty = first chain with CA atoms
NLL_THRESHOLD=${NLL_THRESHOLD:-3}
OPTIMISATION_CYCLES=${OPTIMISATION_CYCLES:-1}
SAMPLING_CYCLES=${SAMPLING_CYCLES:-0}
SEQ_SOURCE=${SEQ_SOURCE:-fasta}          # "structure" to generate from the resolved chain instead

########################
# Repair knobs
########################
# none | top | all. Each repaired sequence goes back through ESM and the
# temperature predictor, so "all" costs roughly a scoring pass per variant.
REPAIR=${REPAIR:-top}
REPAIR_TOP=${REPAIR_TOP:-5}              # per record, for REPAIR=top
REPAIR_MODE=${REPAIR_MODE:-model_best}   # model_best | wildtype
# Which variants are worth repairing is a ranking question, so these are the
# same three settings score_sequences.sh uses.
TRADEOFF=${TRADEOFF:-0.5}
BAD_LLR=${BAD_LLR:--2}
IMPLAUSIBLE_PCT=${IMPLAUSIBLE_PCT:-5}

GPU_ID=${GPU_ID:-0}                      # passed to --gpu inside the container
ESM_DEVICE=${ESM_DEVICE:-cuda}           # cpu to keep ESM off the GPU
BATCH_TOKENS=${BATCH_TOKENS:-20000}      # reduce if you hit OOM
ESM_BF16=${ESM_BF16:---esm_bf16}         # set to "" to disable bfloat16 autocast
STORE_SOFTMAX=${STORE_SOFTMAX:---store_softmax}        # "" to skip the JSONL
# On by default, as in the Colab notebook: the ProteinMPNN line is the only
# record of what the structure said, and repair needs these to rank against.
STORE_SCORING_PROBS=${STORE_SCORING_PROBS- --store_scoring_probs}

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
# The generator. A pretrained model is fetched if it is missing; a model you
# trained is yours, so a missing one is an error rather than a download.
if [ ! -f "${RUN_HOST}/${WEIGHTS_SUBDIR:+${WEIGHTS_SUBDIR}/}generator_G.h5" ] \
   || [ ! -f "${RUN_HOST}/config.yaml" ]; then
    if [ "${PRETRAINED}" = "yes" ]; then
        echo "No ${MODEL} under ${THOR_ROOT}/${PRETRAINED_SUBPATH}; fetching it"
        THOR_ROOT=${THOR_ROOT} THOR_WEIGHTS=${THOR_ROOT}/${PRETRAINED_SUBPATH} \
            bash "${THOR_ROOT}/src/scripts/fetch_thor_weights.sh" "${MODEL}"
    else
        echo "No generator at ${RUN_HOST}/${WEIGHTS_SUBDIR}/generator_G.h5" >&2
        echo "RUN_SUBPATH is read relative to ${THOR_RESULTS}, which the container" >&2
        echo "sees as /results. Leave RUN_SUBPATH unset to use a pretrained model" >&2
        echo "from Hugging Face instead." >&2
        exit 1
    fi
fi

# The temperature predictor. OGT_WEIGHTS are container paths under /ThermalGAN,
# which is this repo, so the host form is the same path with ${THOR_ROOT} in
# front. These are TensorFlow checkpoint prefixes, so it is variables.index that
# exists on disk, not a file named `variables`.
if [ -n "${SKIP_OGT}" ]; then
    OGT_ARGS=(--skip_ogt)
    echo "Temperature predictor off; variants are ranked on the two models alone"
else
    OGT_ARGS=(--ogt_config "${OGT_CONFIG}" --ogt_weights ${OGT_WEIGHTS})
    for _w in ${OGT_WEIGHTS}; do
        _host=${THOR_ROOT}${_w#/ThermalGAN}
        if [ ! -f "${_host}.index" ] && [ ! -f "${_host}" ]; then
            echo "No temperature-predictor weights at ${_host}" >&2
            echo "Set OGT_WEIGHTS to the three checkpoints, or SKIP_OGT=1 to rank" >&2
            echo "without a predicted temperature. They are in ${THOR_HF_REPO:-Umbriona/THOR}" >&2
            echo "as OGT.tar.gz if this clone has never had them." >&2
            exit 1
        fi
    done
fi
if [ "${REPAIR}" != "none" ] && [ -z "${STORE_SCORING_PROBS}" ]; then
    echo "REPAIR=${REPAIR} needs STORE_SCORING_PROBS: a repair ranks the variants" >&2
    echo "first, and that reads the probabilities the scoring wrote." >&2
    exit 1
fi

# Only pass the structure flags when a directory was actually given.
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
MPNN_DIR at an existing checkout, or set STRUCTURE_SUBPATH= to run ESM-only.
MSG
        exit 1
    fi
    STRUCTURE_ARGS+=(--structure_dir "${STRUCTURE_DIR}" --mpnn_dir "${MPNN_DIR}" --mpnn_weight "${MPNN_WEIGHT}")
    [ -n "${MPNN_CHAIN}" ] && STRUCTURE_ARGS+=(--mpnn_chain "${MPNN_CHAIN}")
    MPNN_BIND=",${MPNN_DIR}:${MPNN_DIR}"
    echo "Structures from ${STRUCTURE_HOST} (seen as ${STRUCTURE_DIR}), ProteinMPNN weight ${MPNN_WEIGHT}"
else
    MPNN_BIND=""
    echo "No structure directory; running ESM-only"
fi

echo "Running generate_thor_structures.py on ${FASTA_HOST} (seen as ${FASTA})"
singularity exec \
  -H "$(pwd)" \
  --bind ${DATA_DIR}:/data,${RESULTS_DIR}:/results,${LOG_DIR}:/log,${SRC_DIR}:/ThermalGAN${MPNN_BIND} \
  --nv ${IMAGE} \
  python3 /ThermalGAN/src/scripts/generate_thor_structures.py \
    --run_dir "${RUN_DIR}" \
    --fasta "${FASTA}" \
    --output_dir "${OUTPUT_DIR}" \
    --seq_source "${SEQ_SOURCE}" \
    ${STRUCTURE_ARGS[@]+"${STRUCTURE_ARGS[@]}"} \
    --repair "${REPAIR}" \
    --repair_top "${REPAIR_TOP}" \
    --repair_mode "${REPAIR_MODE}" \
    --tradeoff "${TRADEOFF}" \
    --bad_llr "${BAD_LLR}" \
    --implausible_percentile "${IMPLAUSIBLE_PCT}" \
    --zip \
    -- \
    --weights "${WEIGHTS_SUBDIR}" \
    --replicates ${REPLICATES} \
    --temperature ${TEMPERATURE} \
    --gpu ${GPU_ID} \
    --device ${ESM_DEVICE} \
    --batch_tokens ${BATCH_TOKENS} \
    "${OGT_ARGS[@]}" \
    --esm_filter_threshold ${NLL_THRESHOLD} \
    --filter_opt_cycles ${OPTIMISATION_CYCLES} \
    --sampling_cycles ${SAMPLING_CYCLES} \
    --esm_init_mode random \
    --esm_random_mask_prob 0.15 \
    ${ESM_BF16} \
    ${STORE_SOFTMAX} \
    ${STORE_SCORING_PROBS}

echo "Results under ${OUTPUT_HOST} (combined table: ${OUTPUT_HOST}/all_variants.csv)"
echo "Download ${OUTPUT_HOST}.zip"
