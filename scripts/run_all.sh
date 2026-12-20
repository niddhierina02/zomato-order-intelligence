#!/usr/bin/env bash
# Full reproduction, in order. Run from the repository root:  bash scripts/run_all.sh
set -euo pipefail
export PYTHONPATH=.
export PYTHONWARNINGS=ignore
run() { echo; echo "=== $* ==="; "$@"; }
run python data/generate_data.py
run python scripts/partA_clean_and_audit.py
run python scripts/partB_eta.py
run python scripts/partB_cancel.py
run python scripts/partB_neural.py
run python scripts/partC_intelligence.py
run python scripts/partD_build_index.py
run python scripts/partD_triage.py
run python scripts/partD_retrieval.py
run python scripts/partD_guardrails.py
run python scripts/partD_evaluate.py
run python mlops/pipeline_gates.py
run python tests/api_checks.py
run python scripts/partE_verify.py
run python scripts/partE_responsible_ai.py
echo; echo "ALL STEPS FINISHED"
