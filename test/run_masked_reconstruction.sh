#!/usr/bin/env bash
set -euo pipefail

# Masked reconstruction:
# signal.npy -> stage1 tokenizer -> random mask -> stage2 BERT MLM
# -> replace masked tokens only -> stage1 decoder -> signal + comparison figure
#
# Usage:
#   bash test/run_masked_reconstruction.sh STAGE1_CKPT STAGE2_BERT INPUT_NPY
#
# Or set paths with environment variables:
#   STAGE1_CKPT=/path/to/stage1_ckpt \
#   STAGE2_BERT=/path/to/stage2_bert \
#   INPUT_NPY=/path/to/signal.npy \
#   bash test/run_masked_reconstruction.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

STAGE1_CKPT="${1:-${STAGE1_CKPT:-}}"
STAGE2_BERT="${2:-${STAGE2_BERT:-}}"
INPUT_NPY="${3:-${INPUT_NPY:-}}"

OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs}"
OUTPUT_NPZ="${OUTPUT_NPZ:-${OUTPUT_DIR}/masked_reconstruction_result.npz}"
OUTPUT_PLOT="${OUTPUT_PLOT:-${OUTPUT_DIR}/masked_reconstruction_compare.png}"

DEVICE="${DEVICE:-}"
MASK_PROBABILITY="${MASK_PROBABILITY:-0.15}"
MASK_TOKEN_ID="${MASK_TOKEN_ID:-4}"
MAX_LENGTH="${MAX_LENGTH:-}"
TOKEN_BATCH_SIZE="${TOKEN_BATCH_SIZE:-8000}"
PLOT_START="${PLOT_START:-0}"
PLOT_NUM_SAMPLES="${PLOT_NUM_SAMPLES:-5000}"
SEED="${SEED:-42}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage:
  bash test/run_masked_reconstruction.sh STAGE1_CKPT STAGE2_BERT INPUT_NPY

Required:
  STAGE1_CKPT   Stage1 tokenizer checkpoint directory.
  STAGE2_BERT   Stage2 BertForMaskedLM checkpoint directory.
  INPUT_NPY     Input .npy file containing one 1D signal.

Optional env vars:
  OUTPUT_DIR, OUTPUT_NPZ, OUTPUT_PLOT
  DEVICE, MASK_PROBABILITY, MASK_TOKEN_ID, MAX_LENGTH
  TOKEN_BATCH_SIZE, PLOT_START, PLOT_NUM_SAMPLES, SEED, PYTHON_BIN
EOF
}

if [[ -z "${STAGE1_CKPT}" || -z "${STAGE2_BERT}" || -z "${INPUT_NPY}" ]]; then
  usage
  exit 2
fi

if [[ ! -d "${STAGE1_CKPT}" ]]; then
  echo "Stage1 checkpoint directory not found: ${STAGE1_CKPT}" >&2
  exit 1
fi

if [[ ! -d "${STAGE2_BERT}" ]]; then
  echo "Stage2 BERT checkpoint directory not found: ${STAGE2_BERT}" >&2
  exit 1
fi

if [[ ! -f "${INPUT_NPY}" ]]; then
  echo "Input npy file not found: ${INPUT_NPY}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

ARGS=(
  test/masked_reconstruction_stage1_stage2.py
  --stage1-ckpt "${STAGE1_CKPT}"
  --stage2-bert "${STAGE2_BERT}"
  --input-npy "${INPUT_NPY}"
  --output-npz "${OUTPUT_NPZ}"
  --output-plot "${OUTPUT_PLOT}"
  --mask-probability "${MASK_PROBABILITY}"
  --mask-token-id "${MASK_TOKEN_ID}"
  --token-batch-size "${TOKEN_BATCH_SIZE}"
  --plot-start "${PLOT_START}"
  --plot-num-samples "${PLOT_NUM_SAMPLES}"
  --seed "${SEED}"
)

if [[ -n "${DEVICE}" ]]; then
  ARGS+=(--device "${DEVICE}")
fi

if [[ -n "${MAX_LENGTH}" ]]; then
  ARGS+=(--max-length "${MAX_LENGTH}")
fi

echo "Running masked reconstruction..."
"${PYTHON_BIN}" "${ARGS[@]}"

