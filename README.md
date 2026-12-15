# ternary-collapse

1.58-bit (`{-1, 0, +1}`) ternary quantization-aware training telemetry harness plus a
controlled two-in-one ablation study: Task 1 (MLP) and Task 2 (VGG-11) on CIFAR-10 and
Fashion-MNIST, with exact `3^9` combinatorial filter-collapse telemetry against a
matched-sparsity analytical null model.

## Reproduction

```bash
uv sync
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.cuda.get_device_name(0), torch.__version__)"
uv run pytest -v
uv run python scripts/run_sweep.py --suite week1_all --seed 42 --smoke
uv run python scripts/run_sweep.py --suite week1_all --seed 42 --resume
uv run python scripts/export_ta_submission.py
```

Week 1 results tables are appended after the verified full sweep (Gate 5).

Layout: `src/tcollapse/{quant,telemetry,models,engine,utils}`,
`configs/{datasets,week1_mlp,week1_vgg}`, `scripts/{run_sweep,export_ta_submission}.py`,
`results/<dataset>/<family>/<run_id>/seed_<seed>/`, `deliverables/ta_submission/`.
