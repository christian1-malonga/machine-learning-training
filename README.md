<div align="center">

# Ore Grade Prediction

**Supervised regression that estimates the ore grade of rock samples from field measurements, to decide which samples justify a laboratory assay.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Test R2](https://img.shields.io/badge/test%20R%C2%B2-0.77-2EA44F?style=flat-square)](#results)
[![Test MAE](https://img.shields.io/badge/test%20MAE-0.80-2EA44F?style=flat-square)](#results)
[![Tests](https://img.shields.io/badge/tests-3%20passing-2EA44F?style=flat-square)](#testing)
[![License](https://img.shields.io/badge/license-MIT-0A66C2?style=flat-square)](LICENSE)

[Problem](#problem-statement) · [Data](#dataset) · [Methodology](#methodology) · [Results](#results) · [Usage](#usage) · [Next steps](#limitations-and-next-steps)

</div>

---

## Problem statement

Laboratory assays are the reference method for measuring ore grade, but they are slow and costly. Field measurements
(density, oxide chemistry from a portable XRF, sampling depth, lithology) are cheap and immediate. The question this
project answers is:

> Can field measurements predict ore grade accurately enough to prioritise which samples are sent for a full assay?

The answer on this dataset is yes: the selected model halves the error of a naive baseline and explains 77 % of the
variance on samples it never saw.

## Dataset

200 rock samples, one row per sample ([`data/ore_samples.csv`](data/ore_samples.csv)).

| Feature | Type | Unit | Description |
|---|---|---|---|
| `rock_type` | categorical | — | Basalt, granite, limestone or schist |
| `density` | numeric | g/cm³ | Bulk density |
| `sio2_pct` | numeric | % | Silica content |
| `fe2o3_pct` | numeric | % | Iron oxide content |
| `al2o3_pct` | numeric | % | Alumina content |
| `depth_m` | numeric | m | Sampling depth |
| **`ore_grade_pct`** | **target** | % | Ore grade measured by assay |

The loader validates the schema and value ranges before any training, and fails with an explicit message when a column
is missing.

## Methodology

```mermaid
flowchart TB
    A[ore_samples.csv] --> B[Schema and range validation]
    B --> C[Random 80/20 split<br/>seed 42]
    C --> D[Training set, 160 samples]
    C --> E[Held-out test set, 40 samples]
    D --> F[Shared preprocessing pipeline<br/>standardisation and one-hot encoding]
    F --> G[5-fold cross-validation<br/>four candidate models]
    G --> H[Model selection on CV MAE]
    H --> I[Refit on the full training set]
    I --> J[Single evaluation on the test set]
    E --> J
    J --> K[Permutation importance and figures]
```

| Principle | Implementation |
|---|---|
| No data leakage | Preprocessing lives inside a scikit-learn `Pipeline`, so scalers and encoders are fitted on each training fold only |
| Honest model selection | Candidates are compared by 5-fold cross-validation on the training set; the test set is used exactly once, after selection |
| Meaningful reference | Every result is compared with a baseline that always predicts the training mean |
| Interpretability | Permutation importance is computed on the test set, measuring the error increase when each feature is shuffled |
| Reproducibility | Fixed seeds for the split, the folds and the ensemble models; metrics are written to `reports/metrics.json` |

### Candidate models

| Model | Configuration |
|---|---|
| Linear regression | Ordinary least squares |
| Ridge regression | `RidgeCV`, alpha selected among 0.01, 0.1, 1, 10 and 100 |
| Random forest | 300 trees, minimum 2 samples per leaf |
| Gradient boosting | 300 trees, learning rate 0.05, depth 3 |

## Results

### Cross-validation (training set, 5 folds)

| Model | CV MAE | CV R² |
|---|---:|---:|
| **Ridge regression (selected)** | **0.811** | **0.740** |
| Linear regression | 0.811 | 0.739 |
| Random forest | 0.870 | 0.706 |
| Gradient boosting | 0.886 | 0.681 |

### Held-out test set (40 unseen samples)

| Metric | Ridge regression | Mean baseline | Improvement |
|---|---:|---:|---:|
| MAE (grade points) | **0.80** | 1.61 | 50 % lower |
| RMSE | **0.95** | 1.96 | 52 % lower |
| R² | **0.77** | 0.00 | — |

<p align="center">
  <img src="reports/figures/predicted_vs_actual.png" alt="Predicted versus actual ore grade on the test set" width="46%">
  &nbsp;
  <img src="reports/figures/feature_importance.png" alt="Permutation feature importance on the test set" width="50%">
</p>

### Feature importance (increase in test MAE when shuffled)

| Feature | Importance |
|---|---:|
| `depth_m` | 0.99 |
| `sio2_pct` | 0.45 |
| `fe2o3_pct` | 0.22 |
| `al2o3_pct` | 0.01 |
| `density` | 0.00 |
| `rock_type` | -0.02 |

### Interpretation

- **The signal is essentially linear.** Ridge regression matches or beats the tree ensembles, which overfit a training set of 160 rows. The simpler model is also the more interpretable one.
- **Depth dominates**, followed by silica and iron oxide. Density and lithology add no measurable information once chemistry and depth are known.
- **Operational value:** with an average error of 0.8 grade points, the model can rank samples reliably and send only borderline ones for assay.

## Usage

### Installation

```bash
git clone https://github.com/christian1-malonga/machine-learning-training.git
cd machine-learning-training
pip install -e ".[dev]"
```

### Train and evaluate

```bash
python -m ore_grade.train
```

Runs cross-validation, selects and refits the best model, evaluates it on the test set, and writes
`models/ore_grade.joblib`, `reports/metrics.json` and the figures.

### Predict a new sample

```bash
python -m ore_grade.predict --rock granite --density 2.7 --sio2 61 --fe2o3 8 --al2o3 12 --depth 190
# Predicted ore grade: 10.94 %
```

## Testing

```bash
pytest
```

| Test | Purpose |
|---|---|
| Dataset integrity | Schema, types and value ranges of the shipped dataset |
| Missing column | The loader fails early with an explicit error |
| Training run | The selected model beats the baseline and the saved model reloads and predicts |

## Project structure

```
machine-learning-training/
├── data/ore_samples.csv       Dataset
├── src/ore_grade/
│   ├── data.py                Loading and validation
│   ├── models.py              Preprocessing and candidate models
│   ├── train.py               Cross-validation, test evaluation, importance, figures
│   └── predict.py             Command-line prediction
├── reports/                   metrics.json and figures (regenerated by training)
├── tests/                     Test suite
└── pyproject.toml             Package and dependencies
```

## Limitations and next steps

- **Sample size.** 200 samples limit model complexity; ensembles should be revisited as data grows.
- **Uncertainty.** Point predictions are produced today; quantile regression or conformal prediction intervals would flag the samples whose prediction is least certain, which is exactly where an assay pays off.
- **Feature engineering.** Depth-by-chemistry interaction terms are the most promising next feature set given the importance ranking.
- **Spatial validation.** If coordinates become available, spatially blocked cross-validation would give a more realistic estimate for new drill sites.

## License

Released under the [MIT License](LICENSE).

## Author

**Christian Malonga** — AI Engineer · [GitHub](https://github.com/christian1-malonga)
