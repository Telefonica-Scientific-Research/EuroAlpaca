#!/usr/bin/env bash
# © 2026 Telefónica Innovación Digital S.L.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "${PIPELINE_DIR}/.." && pwd)"
source "${PIPELINE_DIR}/scripts/languages.sh"
export PYTHONPATH="${PIPELINE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

ALPACA_ROOT="${ALPACA_ROOT:-${REPO_DIR}/data/alpaca_multilingual}"
LOG_ROOT="${LOG_ROOT:-${REPO_DIR}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_ROOT}/merge_validated_outputs.log}"
LOG_EVERY="${LOG_EVERY:-10000}"

LANGS=("${EUROALPACA_LANGS[@]}")
LANGS_CSV="${LANGS_CSV:-}"
if [[ -n "${LANGS_CSV}" ]]; then
  IFS=',' read -r -a LANGS <<< "${LANGS_CSV}"
fi
if [[ $# -gt 0 ]]; then
  LANGS=("$@")
fi

mkdir -p "${LOG_ROOT}"
: > "${LOG_FILE}"
FAILED=0

for LANG in "${LANGS[@]}"; do
  ORIGINAL_JSONL="${ALPACA_ROOT}/${LANG}/alpaca_cleaned_labeled_annotated_gemma4.jsonl"
  VALIDATED_JSONL="${ALPACA_ROOT}/${LANG}/alpaca_cleaned_labeled_annotated_post_validated_gemma4.jsonl"
  OUTPUT_JSONL="${ALPACA_ROOT}/${LANG}/alpaca_cleaned_labeled_annotated_post_validated_gemma4_final.jsonl"

  if [[ ! -f "${ORIGINAL_JSONL}" ]]; then
    echo "[error] Missing original dataset: ${ORIGINAL_JSONL}" | tee -a "${LOG_FILE}" >&2
    FAILED=1
    continue
  fi
  if [[ ! -f "${VALIDATED_JSONL}" ]]; then
    echo "[error] Missing validated dataset: ${VALIDATED_JSONL}" | tee -a "${LOG_FILE}" >&2
    FAILED=1
    continue
  fi

  python -m alpaca_localization.merge_validated_outputs \
    --original "${ORIGINAL_JSONL}" \
    --validated "${VALIDATED_JSONL}" \
    --output "${OUTPUT_JSONL}" \
    --language "${LANG}" \
    --log-every "${LOG_EVERY}" \
    2>&1 | tee -a "${LOG_FILE}"
done

exit "${FAILED}"
