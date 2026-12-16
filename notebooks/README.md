# notebooks/

Your training and experiments go here, as notebooks or plain `.py` scripts: exploratory data analysis, train/validation/test splits, classifier training, Optuna searches, W&B logging, style-transfer development, and evaluation.

The app does not import anything from this folder. The connection is through files:

1. Train and tune here, reading data from `../data/`.
2. Save the trained weights and chosen settings to `../student/checkpoints/`.
3. In `../student/engine.py`, load them from `self.checkpoint_dir` and run inference in the `ArtEngine` methods.
4. Run the app from the repository root: `python -m streamlit run student/app.py`.

Keep your W&B API key out of the code. Use `wandb login` or the `WANDB_API_KEY` environment variable.

Your notebooks and scripts are part of the submitted code, so keep them runnable and in a sensible order, for example `01_data_split.ipynb`, `02_analyzer_baseline.ipynb`, `03_analyzer_finetune.ipynb`, and so on.

## Part 1 — Smart Subject Analyzer

Oxford-IIIT Pet (37 breeds), ResNet-18. Run in order from the repository root on a GPU, or open `00_part1_runner.ipynb` in Colab / TAU Compute:

```text
python notebooks/01_data_split.py            # download, pHash duplicate groups, 70/15/15 split
python notebooks/02_baseline_frozen.py       # frozen backbone, head only (lr sweep on val)
python notebooks/03_finetune_optuna.py       # unfreeze last 1-2 blocks, Optuna (20 trials, resumable)
python notebooks/04_test_compare.py          # one look at the test set; promotes analyzer_final.pt
python notebooks/05_hierarchical.py          # extension: species -> breed + hard breed pairs
```

Shared code is in `part1_common.py`; the network itself is `student/analyzer_model.py`, which `engine.py` also imports, so the app runs the trained architecture. Every script takes `--wandb online|offline|disabled`. Figures and JSON/Markdown tables for the report land in `outputs/part1/`.

## Part 2 — Generative Engine

Gatys style transfer on frozen VGG-19 (`student/style_transfer.py`, forward hooks) and a classifier-ranked enhancement (`student/style_enhance.py`). Put 6-8 development photos in `materials/content/dev/` and the 20 final photos in `materials/content/final/` (never used before the final run). Then, from the repository root:

```text
python notebooks/06_style_dev_grid.py --stage weights          # 5 style weights on the dev set -> look at the sheet
python notebooks/06_style_dev_grid.py --stage variants --sw X  # layers, init, steps around your choice
python notebooks/06_style_dev_grid.py --freeze --sw X          # writes student/checkpoints/style_policy.json
python notebooks/07_artist_data.py                             # paintings from AIC + Met APIs, + photo class
python notebooks/08_artist_classifier.py                       # 10-class ResNet-18 (9 artists + Photograph)
python notebooks/09_enhancement_dev.py                         # candidates x0.1..x10 scored on the dev set
python notebooks/09_enhancement_dev.py --freeze --multipliers 0.3 1 3 --delta 0.05
python notebooks/10_final_eval.py                              # ONCE: 20 photos, baseline vs enhanced
```

Figures, logs and the visual appendix land in `outputs/part2/`.
