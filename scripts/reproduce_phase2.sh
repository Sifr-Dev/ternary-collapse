#!/usr/bin/env bash
# reproduce_phase2.sh: one entry point for the ternary-collapse Phase 2 paper.
#
#   ./scripts/reproduce_phase2.sh                 full pipeline
#   ./scripts/reproduce_phase2.sh --from-receipts regenerate figures, tables and
#                                                 macros from saved receipts, then
#                                                 compile, then audit (no training,
#                                                 no checkpoint reload)
#   ./scripts/reproduce_phase2.sh --audit-only    re-run the PDF audit on the
#                                                 current paper/main.pdf
#
# Nothing here trains or benchmarks. Training lives in
# scripts/run_multiseed.py and the kernel benchmark in
# scripts/bench_kernels.py, both of which need the GPU; this script consumes
# the receipts they leave under artifacts/phase2/.
#
# Local only: no push, no upload, no network access.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Interpreter: an explicit $PYTHON wins, then this checkout's venv, then the
# main checkout's venv (a git worktree has no .venv of its own), then python3,
# keeping the first one that can import the plotting stack.
PY=""
for cand in "${PYTHON:-}" "$REPO/.venv/bin/python" \
            "/home/sifr/ternary-collapse/.venv/bin/python" \
            "$(command -v python3 2>/dev/null || true)"; do
  [ -n "$cand" ] && [ -x "$cand" ] || continue
  if "$cand" -c "import matplotlib, numpy" >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "no python with matplotlib and numpy found; set PYTHON=/path/to/python" >&2
  exit 1
fi
echo "python: $PY"

MODE="full"
for arg in "$@"; do
  case "$arg" in
    --from-receipts) MODE="receipts" ;;
    --audit-only)    MODE="audit" ;;
    -h|--help)
      sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2 ;;
  esac
done

step() { printf '\n== %s ==\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. receipts: analyse whatever training produced
# ---------------------------------------------------------------------------
if [ "$MODE" = "full" ]; then
  step "Phase 2 telemetry from checkpoints (CPU, no training)"
  if [ -f scripts/phase2_telemetry.py ]; then
    "$PY" scripts/phase2_telemetry.py || {
      echo "telemetry step failed; run with --from-receipts to use saved receipts" >&2
      exit 1
    }
  fi
fi

# ---------------------------------------------------------------------------
# 2. figures, tables, macros
# ---------------------------------------------------------------------------
if [ "$MODE" != "audit" ]; then
  step "figures, tables and prose macros from receipts"
  "$PY" scripts/make_paper_figures.py --from-receipts --strict
fi

# ---------------------------------------------------------------------------
# 3. compile
# ---------------------------------------------------------------------------
if [ "$MODE" != "audit" ]; then
  step "compile paper/main.pdf"
  (
    cd paper
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
  )
fi

# ---------------------------------------------------------------------------
# 4. audit: the acceptance gate for a shippable PDF
# ---------------------------------------------------------------------------
step "audit paper/main.pdf"
fail=0

check() {   # check <description> <command...>
  local desc="$1"; shift
  if "$@" >/dev/null 2>&1; then
    printf '  ok    %s\n' "$desc"
  else
    printf '  FAIL  %s\n' "$desc"
    fail=1
  fi
}

if [ ! -f paper/main.pdf ]; then
  echo "  FAIL  paper/main.pdf missing"
  exit 1
fi

check "no LaTeX errors" bash -c '! grep -q "^!" paper/main.log'
check "no undefined references" bash -c '! grep -q "Reference .* undefined" paper/main.log'
check "no undefined citations" bash -c '! grep -q "Citation .* undefined" paper/main.log'
check "no missing macro values" bash -c '! grep -rq "MISSING" paper/generated/macros.tex'
check "no signed negative zero in generated tables, macros or main.tex" bash -c \
  '! grep -rq -- "-0\.0000" paper/generated paper/main.tex'
check "no pending receipt markers in the PDF text" bash -c \
  '! pdftotext paper/main.pdf - | grep -qi "MISSING\|pending-receipt"'
check "no U+2014 em-dash in the PDF text" bash -c \
  '! pdftotext paper/main.pdf - | grep -q "$(printf "\u2014")"'
check "no U+2014 em-dash in the sources" bash -c \
  '! grep -rq "$(printf "\u2014")" paper/*.tex paper/generated scripts/make_paper_figures.py'

overfull=$(grep -c "Overfull \\\\hbox" paper/main.log || true)
if [ "${overfull:-0}" -le 2 ]; then
  printf '  ok    overfull hbox count within tolerance (%s)\n' "${overfull:-0}"
else
  printf '  FAIL  %s overfull hboxes\n' "$overfull"
  fail=1
fi

python3 - "$REPO" <<'PYCHECK' || fail=1
import json, os, re, subprocess, sys
repo = sys.argv[1]
# every figure the paper includes must exist as all three formats
import glob
missing = []
for stem in ("fig1_collapse_over_training", "fig2_d4_orbits",
             "fig3_spectral_curvature", "fig4_plasticity_frontier",
             "fig5_kernel_performance"):
    for ext in ("pdf", "svg", "png"):
        p = os.path.join(repo, "paper", "figures", f"{stem}.{ext}")
        if not os.path.exists(p):
            missing.append(os.path.relpath(p, repo))
if missing:
    print("  FAIL  missing figure outputs: " + ", ".join(missing))
    sys.exit(1)
print("  ok    five figures present in pdf, svg and png")
tex = open(os.path.join(repo, "paper", "main.tex")).read()
optional = set(re.findall(r"\\IfFileExists\{(generated/[^}]+)\}", tex))
unresolved = []
for m in re.finditer(r"\\input\{(generated/[^}]+)\}", tex):
    if m.group(1) in optional:
        continue
    p = os.path.join(repo, "paper", m.group(1))
    if not os.path.exists(p):
        unresolved.append(m.group(1))
if unresolved:
    print("  FAIL  \\input targets missing: " + ", ".join(unresolved))
    sys.exit(1)
print("  ok    every \\input target exists")
PYCHECK

if [ "$fail" -ne 0 ]; then
  printf '\nAUDIT FAILED\n' >&2
  exit 1
fi
printf '\nAUDIT PASSED: paper/main.pdf\n'
