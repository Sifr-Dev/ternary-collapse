# Phase 2 core sweep progress

Updated: 2026-12-23T18:23:29+00:00  
Code sha: 60e167165f1470a1afcb5b62eb3816dfe86fdf1b  
Results root: `results/phase2_core`

- done: 60 / 60
- failed: 0
- pending/running: 0
- mean wall per finished run: 9.4 min
- GPU-hours so far: 9.42

## Table

| run | status | best | wall min | peak MB |
|---|---|---|---:|---:|
| cifar10/mlp/m5_aug_smooth_fp32_peak/seed_1024 | done | 0.6157 | 8.3 | 164 |
| cifar10/mlp/m5_aug_smooth_fp32_peak/seed_137 | done | 0.6151 | 7.0 | 164 |
| cifar10/mlp/m5_aug_smooth_fp32_peak/seed_256 | done | 0.6162 | 7.2 | 164 |
| cifar10/mlp/m5_aug_smooth_fp32_peak/seed_42 | done | 0.6145 | 7.0 | 164 |
| cifar10/mlp/m5_aug_smooth_fp32_peak/seed_512 | done | 0.6139 | 8.6 | 164 |
| cifar10/mlp/m6_b158_naive/seed_1024 | done | 0.5935 | 13.1 | 203 |
| cifar10/mlp/m6_b158_naive/seed_137 | done | 0.5900 | 7.6 | 203 |
| cifar10/mlp/m6_b158_naive/seed_256 | done | 0.5936 | 7.8 | 203 |
| cifar10/mlp/m6_b158_naive/seed_42 | done | 0.5923 | 8.0 | 203 |
| cifar10/mlp/m6_b158_naive/seed_512 | done | 0.5967 | 13.9 | 203 |
| cifar10/mlp/m7_b158_stabilized/seed_1024 | done | 0.6272 | 8.2 | 170 |
| cifar10/mlp/m7_b158_stabilized/seed_137 | done | 0.6334 | 8.0 | 170 |
| cifar10/mlp/m7_b158_stabilized/seed_256 | done | 0.6304 | 11.7 | 170 |
| cifar10/mlp/m7_b158_stabilized/seed_42 | done | 0.6363 | 14.3 | 170 |
| cifar10/mlp/m7_b158_stabilized/seed_512 | done | 0.6371 | 8.7 | 170 |
| cifar10/vgg11/v5_aug_smooth_fp32_peak/seed_1024 | done | 0.9224 | 11.4 | 406 |
| cifar10/vgg11/v5_aug_smooth_fp32_peak/seed_137 | done | 0.9240 | 12.5 | 406 |
| cifar10/vgg11/v5_aug_smooth_fp32_peak/seed_256 | done | 0.9212 | 11.6 | 406 |
| cifar10/vgg11/v5_aug_smooth_fp32_peak/seed_42 | done | 0.9229 | 12.4 | 406 |
| cifar10/vgg11/v5_aug_smooth_fp32_peak/seed_512 | done | 0.9260 | 11.6 | 406 |
| cifar10/vgg11/v6_b158_naive/seed_1024 | done | 0.9085 | 15.7 | 486 |
| cifar10/vgg11/v6_b158_naive/seed_137 | done | 0.9052 | 14.7 | 486 |
| cifar10/vgg11/v6_b158_naive/seed_256 | done | 0.9021 | 14.6 | 486 |
| cifar10/vgg11/v6_b158_naive/seed_42 | done | 0.9070 | 14.8 | 486 |
| cifar10/vgg11/v6_b158_naive/seed_512 | done | 0.9059 | 14.9 | 486 |
| cifar10/vgg11/v7_b158_stabilized/seed_1024 | done | 0.9112 | 19.3 | 596 |
| cifar10/vgg11/v7_b158_stabilized/seed_137 | done | 0.9106 | 19.8 | 596 |
| cifar10/vgg11/v7_b158_stabilized/seed_256 | done | 0.9122 | 19.3 | 596 |
| cifar10/vgg11/v7_b158_stabilized/seed_42 | done | 0.9099 | 19.5 | 596 |
| cifar10/vgg11/v7_b158_stabilized/seed_512 | done | 0.9064 | 19.4 | 596 |
| fmnist/mlp/m5_aug_smooth_fp32_peak/seed_1024 | done | 0.8954 | 5.1 | 115 |
| fmnist/mlp/m5_aug_smooth_fp32_peak/seed_137 | done | 0.8955 | 5.2 | 115 |
| fmnist/mlp/m5_aug_smooth_fp32_peak/seed_256 | done | 0.8937 | 5.2 | 115 |
| fmnist/mlp/m5_aug_smooth_fp32_peak/seed_42 | done | 0.8954 | 5.2 | 115 |
| fmnist/mlp/m5_aug_smooth_fp32_peak/seed_512 | done | 0.8947 | 5.0 | 115 |
| fmnist/mlp/m6_b158_naive/seed_1024 | done | 0.8903 | 5.4 | 131 |
| fmnist/mlp/m6_b158_naive/seed_137 | done | 0.8898 | 5.2 | 131 |
| fmnist/mlp/m6_b158_naive/seed_256 | done | 0.8908 | 5.3 | 131 |
| fmnist/mlp/m6_b158_naive/seed_42 | done | 0.8871 | 5.2 | 131 |
| fmnist/mlp/m6_b158_naive/seed_512 | done | 0.8902 | 5.3 | 131 |
| fmnist/mlp/m7_b158_stabilized/seed_1024 | done | 0.9002 | 5.2 | 133 |
| fmnist/mlp/m7_b158_stabilized/seed_137 | done | 0.9009 | 5.2 | 133 |
| fmnist/mlp/m7_b158_stabilized/seed_256 | done | 0.8996 | 5.2 | 133 |
| fmnist/mlp/m7_b158_stabilized/seed_42 | done | 0.9012 | 5.3 | 133 |
| fmnist/mlp/m7_b158_stabilized/seed_512 | done | 0.9005 | 5.1 | 133 |
| fmnist/vgg11/v5_aug_smooth_fp32_peak/seed_1024 | done | 0.9439 | 6.1 | 346 |
| fmnist/vgg11/v5_aug_smooth_fp32_peak/seed_137 | done | 0.9457 | 6.1 | 346 |
| fmnist/vgg11/v5_aug_smooth_fp32_peak/seed_256 | done | 0.9443 | 6.1 | 346 |
| fmnist/vgg11/v5_aug_smooth_fp32_peak/seed_42 | done | 0.9469 | 6.0 | 346 |
| fmnist/vgg11/v5_aug_smooth_fp32_peak/seed_512 | done | 0.9417 | 6.0 | 346 |
| fmnist/vgg11/v6_b158_naive/seed_1024 | done | 0.9407 | 7.4 | 426 |
| fmnist/vgg11/v6_b158_naive/seed_137 | done | 0.9404 | 7.7 | 426 |
| fmnist/vgg11/v6_b158_naive/seed_256 | done | 0.9378 | 7.7 | 426 |
| fmnist/vgg11/v6_b158_naive/seed_42 | done | 0.9399 | 7.6 | 426 |
| fmnist/vgg11/v6_b158_naive/seed_512 | done | 0.9388 | 7.5 | 426 |
| fmnist/vgg11/v7_b158_stabilized/seed_1024 | done | 0.9465 | 9.4 | 520 |
| fmnist/vgg11/v7_b158_stabilized/seed_137 | done | 0.9457 | 9.7 | 520 |
| fmnist/vgg11/v7_b158_stabilized/seed_256 | done | 0.9452 | 9.7 | 520 |
| fmnist/vgg11/v7_b158_stabilized/seed_42 | done | 0.9429 | 9.7 | 520 |
| fmnist/vgg11/v7_b158_stabilized/seed_512 | done | 0.9443 | 9.6 | 520 |

## Pipeline stage 1 (2026-12-23 18:30Z onward)

- Sweep finished 60/60, 0 failed, 9.42 GPU-hours, 60 summary.json receipts.
- Fixed a runner bug: the falsification stage wrapped run_multiseed in flock while
  the driver also flocks per run on the same file, so the child blocked against
  its own parent. The driver now gets --no-gpu-lock inside one outer flock.
- artifacts/phase2/multiseed_telemetry.json written (40 b1.58 runs, 230 layer
  rows, bootstrap 400 / parametric 400).
- First scoreboard: C1 survives (excess collapse cifar10 mlp 0.2509
  [0.2488, 0.2529], cifar10 vgg11 0.0774, fmnist mlp 0.0563, fmnist vgg11 0.0535);
  C2b inconclusive (matched-layer gap 0.0006 [-0.0007, 0.0019]), so the
  naive-vs-stabilized collapse difference is explained by quantized coverage;
  C5 falsified (collapse is 0.195 stronger on cifar10 than fmnist for the MLP,
  0.024 for VGG-11), so dataset-complexity invariance fails.
- In flight: permutation null (CPU, 24 runs, 500 permutations) and the
  falsification suite (GPU, 18 jobs, --no-gpu-lock).
- NEXT: spectral, hessian, plasticity on the GPU, then aggregate and the report.

## Core-3 adoption (2026-12-23 22:15Z)

- Adopted live processes: falsification (6/7 done, f_m6_prenorm seed 137/256 pending) and
  permutation null (CPU, ~57 min in).
- Next: wait for both, then spectral, hessian, plasticity via scripts/phase2_probes.sh,
  then aggregate and PHASE2_REPORT.md.
- Queued after falsification driver exits: spectral -> hessian -> plasticity, wrapper log
  artifacts/phase2/logs/queue_spectral_hessian_plasticity.log (op 01MAJ95SQ8SZ021MGF0885VSJF).
- 22:42Z permutation null receipt landed (24 runs, seeds 42/137/256, 500 permutations): artifacts/phase2/permutation_null.json. Falsification at 9/18.
- 22:56Z aggregate fixes: C6/C6b verdict now compared against 1.0 (was 0), per-row verdicts
  and extra columns rendered, C8 nonzero, C9 descriptive, C10 paired falsification vs FP32.
  Partial scoreboard shows prenorm arm ~0.05 below FP32 (cost not erased).
- 23:26Z queued wrapper died on its 1800s operation timeout while waiting (no stage ran);
  relaunched with a 5h timeout. Falsification 9/18 done (cifar10 complete), now fmnist.
- 21:35Z falsification 18/18 done (0 failed): artifacts/phase2/run_manifest_falsification.json.
  Hessian stage done: artifacts/phase2/hessian.json (12 checkpoints, seed 42).
  Spectral failed on a cuda->numpy bug in activation_spectra; fixed with .cpu() and will rerun
  once plasticity finishes. Plasticity running.
- 21:58Z plasticity receipt written (36 probes, seed 42, 3 tasks, 12 checkpoints):
  artifacts/phase2/plasticity.json. Spectral running (init/0/8... snapshots for seed 256).
- 22:45Z plasticity rerun finished with task name recorded (bug: 'task' string was overwritten by
  the task_meta dict; renamed task_meta). 22:47Z hessian 5-seed extension running; spectral
  extra-seed merge queued next.
- 22:54Z hessian 5-seed receipt written (60 runs, seeds 42/137/256/512/1024).
  22:55Z spectral extra-seed run underway (seeds 42/137/512/1024, final checkpoints,
  merged into spectral.json alongside the seed-256 snapshot trajectory).
- 23:05Z all probes complete: spectral 60 runs (5 seeds; seed 256 carries 8-snapshot
  trajectories), hessian 60 runs (5 seeds), plasticity 36 probes (seed 42), permutation 24 runs
  (seeds 42/137/256). Running final aggregate and writing PHASE2_REPORT.md.
- 23:10Z PHASE2_REPORT.md final, tests 42/42, committed e36b97f and f3a0bdd on feat/phase2-core.
  All stages complete; no detached jobs running.
