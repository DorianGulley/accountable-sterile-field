# Accountable Sterile Field

A configurable Jupyter notebook for running the Qwen3-VL sterile-field benchmark on Google Cloud. It defaults to a small sample and supports configurable window counts or the full dataset, with cost estimates and VM lifecycle controls.

Before making edits, copy the template to an ignored working notebook:

```bash
mkdir -p notebooks
cp templates/qwen_benchmark_template.ipynb notebooks/qwen_benchmark.ipynb
```

Open `notebooks/qwen_benchmark.ipynb` in Jupyter, populate the required configuration fields, and follow its instructions. Working notebooks in `notebooks/` are ignored by Git; keep researcher-specific settings and outputs in your copy.

The full v2 working copy is `notebooks/qwen_full_baseline_v2.ipynb`. It uses
`scripts/qwen_full_supervisor.py` for five-minute snapshots and Spot recovery, and
`scripts/qwen_full_upload.py` for full-output validation, checksum-verified
submission and an upload receipt required before normal VM deletion. The notebook
starts in preview mode; review its current price and remaining-credit fields before
live execution. Keep the local supervisor running on an awake laptop or in tmux/screen.
