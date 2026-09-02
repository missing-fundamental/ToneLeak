#!/bin/zsh
# Deep-training sweep for Pilot 009: interruptible and re-entrant.
#
# Safe to kill at any time (Ctrl-C, shutdown, pkill): every training run
# snapshots per-epoch resume state next to its checkpoint, completed runs are
# skipped by their training-report file, and re-running this script continues
# exactly where it stopped. Audits are skipped once their report exists; an
# audit interrupted mid-run is simply redone on the next invocation.
#
# Usage: scripts/deep-sweep.sh [n_channels]
set -e
cd "$(dirname "$0")/.."

CHANNELS="${1:-16}"
EPOCHS=100
PATIENCE=15
ROOT='/Users/jesse/Documents/Research/05-datasets/tools/PyNeuralFx'
DATA=(outputs/manifests/guitar-techs-p1-p2-matched-di.csv
      outputs/manifests/guitar-techs-p1-p2-openamp.csv
      outputs/features/guitar-techs-p1-p2-openamp-fx.npz)

# Priority order: headline comparison first (seed 20260819 raw vs projected),
# then the invariance control, then the seed replicates.
PLAN=(
  "raw 20260819"
  "source_projected 20260819"
  "tone_centroid 20260819"
  "raw 11"
  "source_projected 11"
  "raw 22"
  "source_projected 22"
  "tone_centroid 11"
  "tone_centroid 22"
)

for entry in "${PLAN[@]}"; do
  mode="${entry%% *}"
  seed="${entry##* }"
  name="reference-gcn-p010-${mode}-c${CHANNELS}-seed${seed}"
  training_report="outputs/reports/${name}-training.json"
  audit_report="outputs/reports/${name}-audit.json"

  if [[ -f "$training_report" ]]; then
    echo "=== skip training ${name} (report exists) ==="
  else
    echo "=== training ${name} ==="
    PYTHONPATH=src .venv/bin/python -m toneleak.reference_gcn "${DATA[@]}" \
      "outputs/models/${name}.pt" "$training_report" \
      --pyneuralfx-root "$ROOT" --compute-device mps \
      --epochs "$EPOCHS" --batch-size 16 --chunk-samples 16384 \
      --patience "$PATIENCE" --n-channels "$CHANNELS" \
      --condition-mode "$mode" --seed "$seed" \
      | grep -E "^epoch|resuming|early stop" || true
    echo "=== trained ${name} ==="
  fi

  if [[ -f "$audit_report" ]]; then
    echo "=== skip audit ${name} (report exists) ==="
  else
    echo "=== auditing ${name} ==="
    PYTHONPATH=src .venv/bin/python -m toneleak.reference_gcn "${DATA[@]}" \
      "outputs/models/${name}.pt" "$audit_report" \
      --pyneuralfx-root "$ROOT" --compute-device mps --evaluate \
      | grep -E "evaluated|gate_c" || true
    echo "=== audited ${name} ==="
  fi
done
echo "=== deep sweep complete ==="
