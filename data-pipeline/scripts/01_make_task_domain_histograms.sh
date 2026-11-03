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
export PYTHONPATH="${PIPELINE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
ALPACA_ROOT="${ALPACA_ROOT:-${REPO_DIR}/data/alpaca_multilingual}"

INPUT="${INPUT:-${ALPACA_ROOT}/en/alpaca_cleaned_labeled_gemma4.jsonl}"
ANALYSIS_ROOT="${ANALYSIS_ROOT:-${ALPACA_ROOT}/en/analysis}"

mkdir -p "${ANALYSIS_ROOT}"

python -m alpaca_localization.make_task_domain_histograms \
  --input "${INPUT}" \
  --task-primary-out "${ANALYSIS_ROOT}/task_primary_hist.png" \
  --task-secondary-out "${ANALYSIS_ROOT}/task_secondary_hist.png" \
  --domain-primary-out "${ANALYSIS_ROOT}/domain_primary_hist.png" \
  --domain-secondary-out "${ANALYSIS_ROOT}/domain_secondary_hist.png"
