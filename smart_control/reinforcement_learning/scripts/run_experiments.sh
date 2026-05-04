#!/usr/bin/env bash
# run_experiments.sh
# Launches all 6 DRL HVAC controller experiments:
#   {sac, ppo} × {3c, adaptive, shaped}
#
# Usage:
#   cd /Users/sathwikmarupaka/Desktop/NNDL_PRO/sbsim
#   bash smart_control/reinforcement_learning/scripts/run_experiments.sh \
#       --starter-buffer-path <path_to_buffer> \
#       [--train-iterations 500] \
#       [--eval-interval 50] \
#       [--sequential]
#
# By default all 6 runs are launched in background (parallel).
# Pass --sequential to run them one after another.

set -euo pipefail

# -----------------------------------------------------------------------
# Defaults (override via CLI flags)
# -----------------------------------------------------------------------
STARTER_BUFFER_PATH=""
TRAIN_ITERATIONS=500
EVAL_INTERVAL=50
NUM_EVAL_EPISODES=5
LOG_INTERVAL=10
BATCH_SIZE=256
LEARNER_ITERATIONS=200
SEQUENTIAL=false

# -----------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --starter-buffer-path) STARTER_BUFFER_PATH="$2"; shift 2 ;;
    --train-iterations)    TRAIN_ITERATIONS="$2";    shift 2 ;;
    --eval-interval)       EVAL_INTERVAL="$2";       shift 2 ;;
    --num-eval-episodes)   NUM_EVAL_EPISODES="$2";   shift 2 ;;
    --log-interval)        LOG_INTERVAL="$2";        shift 2 ;;
    --batch-size)          BATCH_SIZE="$2";           shift 2 ;;
    --learner-iterations)  LEARNER_ITERATIONS="$2";  shift 2 ;;
    --sequential)          SEQUENTIAL=true;           shift   ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

if [[ -z "$STARTER_BUFFER_PATH" ]]; then
  echo "ERROR: --starter-buffer-path is required for SAC experiments."
  echo "       PPO experiments do not need it."
  read -p "Enter path to starter buffer (or press Enter to skip SAC): " STARTER_BUFFER_PATH
fi

# -----------------------------------------------------------------------
# Helper: run one experiment
# -----------------------------------------------------------------------
PIDS=()

run_experiment() {
  local AGENT="$1"
  local REWARD="$2"
  local EXP_NAME="hvac_${AGENT}_${REWARD}"

  echo ""
  echo "============================================================"
  echo "  Launching: agent=${AGENT}  reward=${REWARD}"
  echo "  Experiment name: ${EXP_NAME}"
  echo "============================================================"

  local CMD=(
    python -m smart_control.reinforcement_learning.scripts.train
    --experiment-name "${EXP_NAME}"
    --agent-type "${AGENT}"
    --reward-formulation "${REWARD}"
    --train-iterations "${TRAIN_ITERATIONS}"
    --eval-interval "${EVAL_INTERVAL}"
    --num-eval-episodes "${NUM_EVAL_EPISODES}"
    --log-interval "${LOG_INTERVAL}"
    --batch-size "${BATCH_SIZE}"
  )

  if [[ "${AGENT}" == "sac" && -n "${STARTER_BUFFER_PATH}" ]]; then
    CMD+=(
      --starter-buffer-path "${STARTER_BUFFER_PATH}"
      --learner-iterations "${LEARNER_ITERATIONS}"
    )
  fi

  if [[ "${SEQUENTIAL}" == "true" ]]; then
    "${CMD[@]}"
  else
    "${CMD[@]}" &
    PIDS+=($!)
    echo "  PID: ${PIDS[-1]}"
  fi
}

# -----------------------------------------------------------------------
# Launch all 6 combinations
# -----------------------------------------------------------------------
AGENTS=("sac" "ppo")
REWARDS=("3c" "adaptive" "shaped")

for AGENT in "${AGENTS[@]}"; do
  for REWARD in "${REWARDS[@]}"; do
    # Skip SAC if no starter buffer was provided
    if [[ "${AGENT}" == "sac" && -z "${STARTER_BUFFER_PATH}" ]]; then
      echo "Skipping sac_${REWARD} (no starter buffer path)."
      continue
    fi
    run_experiment "${AGENT}" "${REWARD}"
  done
done

# -----------------------------------------------------------------------
# Wait for background jobs and report
# -----------------------------------------------------------------------
if [[ "${SEQUENTIAL}" == "false" && ${#PIDS[@]} -gt 0 ]]; then
  echo ""
  echo "Waiting for ${#PIDS[@]} background experiment(s) to finish..."
  FAILED=0
  for PID in "${PIDS[@]}"; do
    if wait "$PID"; then
      echo "  PID ${PID}: DONE ✓"
    else
      echo "  PID ${PID}: FAILED ✗"
      FAILED=$((FAILED + 1))
    fi
  done

  echo ""
  if [[ $FAILED -gt 0 ]]; then
    echo "${FAILED} experiment(s) FAILED.  Check logs above."
    exit 1
  else
    echo "All experiments completed successfully."
  fi
fi
