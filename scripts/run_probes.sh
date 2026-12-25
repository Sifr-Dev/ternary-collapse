#!/usr/bin/env bash
# Probe pipeline, one stage per invocation so each GPU stage takes a
# bounded turn under the shared GPU lock.
#
#   bash scripts/run_probes.sh telemetry      CPU, five-seed receipts
#   bash scripts/run_probes.sh permutation    CPU, spatial permutation null
#   bash scripts/run_probes.sh spectral       GPU, weight and activation spectra
#   bash scripts/run_probes.sh hessian        GPU, dominant curvature and trace
#   bash scripts/run_probes.sh plasticity     GPU, warm-start adaptation
#   bash scripts/run_probes.sh falsification  GPU, LR and pre-norm arms
#   bash scripts/run_probes.sh aggregate      CPU, scoreboard
#
# Every stage writes its own log under artifacts/receipts/logs/ and its receipt
# under artifacts/receipts/. Stages are resumable by rerunning them; none of them
# touch results/, so a rerun cannot corrupt a training receipt.
set -u
cd "$(dirname "$0")/.." || exit 1

PY=.venv/bin/python
LOCK=${TERNARY_GPU_LOCK:-${TMPDIR:-/tmp}/gpu-queue.lock}
LOGS=artifacts/receipts/logs
mkdir -p "$LOGS"
STAGE="${1:-}"

gpu() {  # gpu <logfile> <cmd...>
  local log="$1"; shift
  flock -w 3600 "$LOCK" "$@" >"$log" 2>&1
  echo "exit=$? log=$log"
  tail -3 "$log"
}

case "$STAGE" in
  telemetry)
    "$PY" scripts/analyze_telemetry.py \
      --roots results results/multiseed \
      --seeds 42,137,256,512,1024 \
      --bootstrap 1000 --param 1000 \
      --out-json artifacts/receipts/multiseed_telemetry.json \
      --out-csv artifacts/receipts/multiseed_telemetry.csv \
      >"$LOGS/telemetry.log" 2>&1
    echo "exit=$? log=$LOGS/telemetry.log"
    tail -3 "$LOGS/telemetry.log"
    ;;
  permutation)
    "$PY" scripts/probe_permutation_null.py \
      --roots results results/multiseed \
      --seeds "${PERM_SEEDS:-42,137,256}" \
      --permutations "${PERM_N:-500}" --bootstrap 200 \
      --out artifacts/receipts/permutation_null.json \
      >"$LOGS/permutation.log" 2>&1
    echo "exit=$? log=$LOGS/permutation.log"
    tail -3 "$LOGS/permutation.log"
    ;;
  spectral)
    gpu "$LOGS/spectral.log" "$PY" scripts/probe_spectral.py --mode spectral \
      --roots results results/multiseed --snapshot-seed 256 \
      --n-images 512 \
      --out-spectral artifacts/receipts/spectral.json
    ;;
  hessian)
    gpu "$LOGS/hessian.log" "$PY" scripts/probe_spectral.py --mode hessian \
      --roots results results/multiseed \
      --hessian-seeds "${HESS_SEEDS:-42,137,256,512,1024}" \
      --hessian-datasets cifar10,fmnist \
      --power-iters 20 --hutchinson 16 \
      --out-hessian artifacts/receipts/hessian.json
    ;;
  plasticity)
    gpu "$LOGS/plasticity.log" "$PY" scripts/probe_plasticity.py \
      --roots results results/multiseed --seeds "${PLAST_SEEDS:-42}" \
      --tasks label_perm,subset5,noise --epochs 5 \
      --out artifacts/receipts/plasticity.json
    ;;
  falsification)
    # run_multiseed already wraps every training run in this same lock file, so
    # the driver is passed --no-gpu-lock and the outer flock here is the only
    # holder. Nesting the two deadlocks the child against its own parent.
    gpu "$LOGS/falsification.log" "$PY" scripts/run_multiseed.py \
      --suite falsification --seeds "${FALS_SEEDS:-42,137,256}" \
      --runs "${FALS_RUNS:-f_m6_lr2x,f_m6_lr05x,f_m6_prenorm}" --no-gpu-lock
    ;;
  aggregate)
    "$PY" scripts/aggregate_receipts.py --allow-missing \
      >"$LOGS/aggregate.log" 2>&1
    echo "exit=$? log=$LOGS/aggregate.log"
    tail -20 "$LOGS/aggregate.log"
    ;;
  *)
    echo "usage: bash scripts/run_probes.sh {telemetry|permutation|spectral|hessian|plasticity|falsification|aggregate}" >&2
    exit 2
    ;;
esac
