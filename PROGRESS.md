# PROGRESS: paper thread (feat/phase2-paper)

Worktree: /home/sifr/.capy/work/tc-paper, branch feat/phase2-paper off d07c8aa.
Interpreter: /home/sifr/ternary-collapse/.venv/bin/python (no venv in the worktree).

## Done (committed)

- c6fbf22 pipeline: scripts/make_paper_figures.py rewritten around a receipt
  index (classify by kind, read through key aliases, generic record lists).
  Emits paper/figures/fig{1..5}_*.{pdf,svg,png}, paper/generated/tables/*.tex,
  paper/generated/macros.tex, paper/generated/provenance.tex.
  paper/RECEIPT_CONTRACT.md states what each figure reads.
  scripts/reproduce_phase2.sh with --from-receipts and --audit-only.
- def7cdf manuscript: full restructure, macro-only numbers, natbib plainnat,
  bibliography re-verified live against the arXiv API, CITATIONS_AUDIT.md rewritten.
- 8749270: init/depth/erank macros; effective rank is a FEATURE rank
  (penultimate activations, SVD entropy) and it RISES with ternary quantization,
  so pattern collapse != feature-rank collapse. Do not reintroduce the claim that
  effective rank falls.

## Current receipt state

Figures rendering today from committed seed 42 only:
- Fig 1 occupancy + entropy deficit over training (single seed, no band)
- Fig 3c flip rate by family/dataset (naive rung)
- Fig 2 gallery falls back to decoding top_motifs into D4 orbits (honest but weak)

Still missing (audit fails on these by design):
- Fig 2a/2b orbit histogram + spatial-permutation null
- Fig 3a erank trajectory, Fig 3b top Hessian eigenvalue
- Fig 4 plasticity frontier
- Fig 5 kernels (a latency, b memory, c crossover) + kernel table
- falsification table

## Numbers verified by hand against receipts

- 3^9 = 19683; D4 orbits 2862; D4xZ2 orbits 1444 (brute force over all patterns,
  matches receipts' max unique_d4/unique_d4z2).
- rho at init = 1.000 for all four headline naive runs (null calibration check).
- mlp/cifar naive: hidden_blocks.0.0 rho 0.629, rest ~0.997.
- vgg/cifar naive: min features.4 0.708, max features.18 0.996.
- erank cifar vgg: fp32 53.2, naive 63.6.
- Flip rate decays to ~1e-4 by the end of training.

## Next

Poll feat/phase2-core and feat/phase2-kernels for commits. Do not merge until
Tenary confirms. On merge: re-run the pipeline, check every MISSING clears,
verify the directional claims now written sign-neutral (systems + plasticity
sentences), then final audit and completion report.
