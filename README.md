# LTE indoor/outdoor detection

Predicts whether a phone is **indoors or outdoors** from a snapshot of LTE signal measurements (RSRP, RSRQ, SINR and others).
Built for the *Machine Learning from Data* (Autumn 2026) Kaggle competition, which is scored by F1.

## Setup

Requires Python 3.12.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Select `venv` as the notebook kernel, then run the notebooks in order:

| Notebook | Purpose |
|---|---|
| `01_eda.ipynb` | Data exploration and plots |
| `02_compare_models.ipynb` | Cross-validated comparison of 7 models, including baselines |
| `03_tune.ipynb` | Hyperparameter search, ensembles and decision threshold |

The first run of `03_tune.ipynb` takes up to about 8 minutes on 8 cores. Later runs reuse the saved results; set `RERUN = True` to recompute them.

## Structure

```
data/       train.csv (labelled) and test_nolabels.csv
util/       shared code: loading, preprocessing, evaluation, plots
outputs/    generated figures, tables and cache (not in git)
report/     IEEE report in LaTeX
```

## Results

Macro F1 (the average of indoor and outdoor F1), averaged over two repeats of 5-fold cross-validation:

| Model | Macro F1 |
|---|---|
| **Average of Random forest and neural network (tuned, final model)** | **0.934** |
| Random forest (default) | 0.930 |
| Random forest (tuned) | 0.930 |
| Neural network (tuned) | 0.929 |

Scores use a 0.5 threshold. The final model uses 0.46, which raises its macro F1 to 0.935.
Models are scored only on rows without missing values, because the test set has none.

## Report

Run `01_eda.ipynb` first, since the report uses its figures. Building requires `make` and a LaTeX installation with `IEEEtran`.

```bash
cd report
make          # compile main.pdf
make check    # check the 4-page limit and references
make clean    # remove temporary files
```
