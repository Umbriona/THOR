#!/bin/bash
# ---------------------------------------------------------------------------
# Fetch the pretrained THOR generator from Hugging Face, if it is not here yet.
#
#     ./fetch_thor_weights.sh                  # the default model, weights_80
#     ./fetch_thor_weights.sh weights_85       # a specific one
#     ./fetch_thor_weights.sh weights_70 weights_95
#
# Each weights_NN/ on the Hub is a complete run directory, named by the target
# sequence identity the model holds variants near: 70, 75, 80, 85, 90, 95. Lower
# changes more of the sequence, higher stays closer to it.
#
# Generating needs two of the eleven files in such a directory - config.yaml and
# generator_G.h5 - so only those are fetched. The rest are the discriminators
# and the optimiser state, which matter for resuming training and come to about
# 3.4 GB per model that nobody generating variants will ever open.
#
# curl is all this needs: the repo is public, so there is no token, no
# huggingface_hub and no python involved. Compute nodes usually have no network,
# so run this on a login node first if a job reports the weights missing -
# generate_thor_structures.sh calls it for you when it can.
# ---------------------------------------------------------------------------
set -euo pipefail

if [ -z "${THOR_ROOT:-}" ]; then
    _here=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
    THOR_ROOT=$(cd "$_here" 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null) || THOR_ROOT=""
    [ -n "$THOR_ROOT" ] || THOR_ROOT=$(cd "$_here/../.." && pwd)
fi

REPO=${THOR_HF_REPO:-Umbriona/THOR}
REVISION=${THOR_HF_REVISION:-main}
# Beside the OGT weights, and inside the repo, so the container sees it at
# /ThermalGAN/weights/pretrained without needing a bind of its own.
DEST=${THOR_WEIGHTS:-${THOR_ROOT}/weights/pretrained}
# What generating actually reads: config.yaml for the architecture, the
# generator for the parameters.
FILES=${THOR_WEIGHT_FILES:-"config.yaml generator_G.h5"}

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=("${MODEL:-weights_80}")
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is not on PATH, so this script cannot fetch anything." >&2
    echo "Download ${REPO} by hand into ${DEST}/ instead:" >&2
    echo "    huggingface-cli download ${REPO} --include '${MODELS[0]}/*' --local-dir ${DEST}" >&2
    exit 1
fi

remote_info() {
    # "<final status> <content-length>", after following the redirect to the
    # CDN - so the last of each header wins. The status matters on its own: a
    # 404 page has a content-length too, and without checking the code a
    # mistyped model name would look like a 15-byte download.
    curl -sIL "$1" 2>/dev/null | awk '
        BEGIN             { IGNORECASE = 1; code = 0; len = 0 }
        /^HTTP\//         { code = $2; sub(/\r$/, "", code) }
        /^content-length:/{ len = $2 + 0 }
        END               { print code, len }'
}

fetched=0
for model in "${MODELS[@]}"; do
    target=${DEST}/${model}
    mkdir -p "${target}"
    for file in ${FILES}; do
        url=https://huggingface.co/${REPO}/resolve/${REVISION}/${model}/${file}
        read -r code want <<<"$(remote_info "${url}")"
        if [ "${code}" = "0" ] || [ "${code}" = "000" ]; then
            echo "Cannot reach ${url}" >&2
            echo "" >&2
            echo "Compute nodes usually have no network. Run this on a login node:" >&2
            echo "    ${THOR_ROOT}/src/scripts/fetch_thor_weights.sh ${model}" >&2
            exit 1
        fi
        if [ "${code}" != "200" ] || [ "${want}" -le 0 ]; then
            echo "${REPO} answered HTTP ${code} for ${model}/${file}" >&2
            echo "The published models are weights_70, _75, _80, _85, _90 and _95;" >&2
            echo "see https://huggingface.co/${REPO}/tree/${REVISION}" >&2
            exit 1
        fi
        have=0
        [ -f "${target}/${file}" ] && have=$(wc -c < "${target}/${file}" | tr -d ' ')
        if [ "${have}" = "${want}" ]; then
            echo "have  ${model}/${file}  (${want} bytes)"
            continue
        fi
        [ "${have}" != "0" ] && echo "size mismatch on ${model}/${file} (${have} vs ${want}); refetching"
        echo "fetch ${model}/${file}  (${want} bytes)"
        # Into a partial file that resumes, then moved into place, so an
        # interrupted download never looks like a finished one.
        curl -fL --retry 3 --retry-delay 5 -C - -o "${target}/${file}.partial" "${url}"
        got=$(wc -c < "${target}/${file}.partial" | tr -d ' ')
        if [ "${got}" != "${want}" ]; then
            # Discard it rather than leave something a resume would build on:
            # a partial from a different revision never reaches the right size,
            # so keeping it would make every retry fail the same way.
            rm -f "${target}/${file}.partial"
            echo "${model}/${file}: got ${got} bytes, expected ${want}; discarded" >&2
            exit 1
        fi
        mv "${target}/${file}.partial" "${target}/${file}"
        fetched=$((fetched + 1))
    done
    echo "ready ${target}"
done

if [ "${fetched}" -eq 0 ]; then
    echo "Nothing to do - every file was already here."
fi
