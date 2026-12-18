<div align="center">

# Maternal Health Risk Prediction

**Predicting low, moderate and high maternal health risk from antenatal-care data with a genetic-algorithm-optimized hybrid ensemble**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Mohaimenur007/Maternal_health_risk_paper/blob/main/maternal_health_risk_pipeline.ipynb)
![Status](https://img.shields.io/badge/paper-in%20preparation-6f906f)

| Hold-out accuracy | Macro F1 | ROC-AUC | 5-fold CV accuracy |
|:---:|:---:|:---:|:---:|
| **96.29%** | **0.956** | **0.991** | **96.44% ± 0.13** |

</div>

> [!IMPORTANT]
> This is research code for academic and educational use. It is not a medical device and must not be used to diagnose or treat patients.

---

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Interpretability](#interpretability)
- [Reproducing the results](#reproducing-the-results)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Citation](#citation)

## Overview

Maternal complications are often preventable when high-risk pregnancies are identified early. This project builds a three-class risk classifier (**Low / Moderate / High**) that uses only information available **during antenatal care**, so the model could in principle be applied before delivery.

**Key points**

- 30,000 records from three burden settings (high, moderate and low), merged and cleaned
- 37 model features: 12 clinical measurements, 13 guideline-based clinical flags and 12 one-hot categories
- Six models compared, including two stacking ensembles and a GA-optimized hybrid
- Stratified 70 / 15 / 15 split; the test set is used once. Results are confirmed with stratified 5-fold CV
- Leakage control: delivery-time and outcome columns are removed before modelling, and explicit leakage tests are run
- Explained with permutation-based SHAP values for the high-risk class

## Dataset

[`data/maternal_burden_datasets.zip`](data/maternal_burden_datasets.zip) contains three CSV files, one per burden setting, each with 10,000 records and 18 columns.

| Burden setting | Records | High | Moderate | Low |
|---|---:|---:|---:|---:|
| High | 10,000 | 3,837 | 3,539 | 2,624 |
| Moderate | 10,000 | 2,235 | 3,815 | 3,950 |
| Low | 10,000 | 1,267 | 3,207 | 5,526 |
| **Merged** | **30,000** | **7,339 (24.5%)** | **10,561 (35.2%)** | **12,100 (40.3%)** |

**Cleaning.** The merged data had no missing values, no duplicate records and no physiologically implausible rows. The plausibility checks cover value ranges, parity ≤ gravidity and diastolic < systolic pressure.

**Leakage control.** These columns describe what happened at or after delivery, so they are **dropped**:

- `pregnancy_outcome`
- `delivery_mode`
- `primary_complication`

Only antenatal complications are kept, as a derived `antenatal_complication` field: gestational diabetes, preeclampsia, eclampsia, severe anaemia, or none/unknown. Haemorrhage is mapped to none/unknown because it occurs at delivery.

<details>
<summary><b>Input fields used by the model</b></summary>

| Group | Fields |
|---|---|
| Demographics and obstetric history | `age_years`, `gravidity`, `parity`, `gestational_age_weeks` |
| Clinical measurements | `bmi_pre_pregnancy`, `systolic_bp_mmhg`, `diastolic_bp_mmhg`, `hemoglobin_gdl`, `fasting_glucose_mgdl`, `proteinuria`, `hiv_status` |
| Care access | `anc_visits` |
| Categorical (one-hot) | `anemia_status` (4), `burden` (3), `antenatal_complication` (5) |

</details>

## Method

```mermaid
flowchart LR
    A[3 burden-setting CSVs] --> B[Merge and clean<br/>plausibility checks]
    B --> C[Leakage control<br/>drop outcome columns]
    C --> D[Feature engineering<br/>37 features]
    D --> E[Stratified split<br/>70 / 15 / 15]
    E --> F[Train-only tuning]
    F --> G[Genetic algorithm<br/>feature selection + blend weights]
    G --> H[Hold-out test<br/>+ 5-fold CV]
    H --> I[Figures and SHAP]
```

**Feature engineering.** The 13 clinical flags follow common clinical thresholds:

| Flag | Rule |
|---|---|
| Mean arterial pressure, pulse pressure | from systolic and diastolic BP |
| Hypertension / severe hypertension | ≥ 140/90 and ≥ 160/110 mmHg |
| Hypertension with proteinuria | hypertension and proteinuria ≥ 1+ |
| Severe / moderate anaemia | Hb < 7 and < 10 g/dL (WHO) |
| Adolescent / advanced / very advanced age | < 18, ≥ 35, ≥ 40 years |
| Grand multipara | parity ≥ 5 |
| High fasting glucose | ≥ 92 mg/dL (IADPSG) |
| Low antenatal care | < 4 ANC visits |

**Models compared**

| # | Model |
|---|---|
| 1 | Random Forest |
| 2 | Gradient boosting (XGBoost slot) |
| 3 | MLP (256-128-64) |
| 4 | Stacking: RF + gradient boosting + CatBoost slot |
| 5 | Stacking with LDA-projected features |
| 6 | **GA-optimized hybrid**: gradient boosting + RF + AdaBoost |

**GA-optimized hybrid.** A genetic algorithm searches for a feature subset and for the weights that blend the three base learners. Each candidate is scored on the validation set, and the test set is never used. In the reference run the GA kept **22 of 37 features**. The best blend weights were gradient boosting 1.0, RF 0.0 and AdaBoost 0.0, so the final hybrid behaves like a gradient-boosting model trained on the GA-selected features.

<details>
<summary><b>The 22 GA-selected features</b></summary>

`age_years`, `gravidity`, `parity`, `bmi_pre_pregnancy`, `systolic_bp_mmhg`, `hemoglobin_gdl`, `proteinuria`, `hiv_status`, `anc_visits`, `hypertension`, `severe_hypertension`, `hb_severe_lt7`, `hb_moderate_lt10`, `advanced_age_ge35`, `very_advanced_age_ge40`, `grand_multipara_ge5`, `low_anc_lt4`, `anemia_severe`, `complication_eclampsia`, `complication_gestational_diabetes`, `complication_none_or_unknown`, `complication_severe_anemia`

</details>

> [!NOTE]
> **About the XGBoost and CatBoost slots.** The reference run uses `REPRODUCE = True`. In that mode scikit-learn's `HistGradientBoostingClassifier` fills both the XGBoost and CatBoost slots, so every number below comes from that stand-in. With `REPRODUCE = False` the notebook uses real XGBoost and CatBoost if they are installed, and the numbers may change slightly.

## Results

### Hold-out test set (4,500 records, used once)

| Model | Accuracy | Precision | Recall | Macro F1 | High-risk recall | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA-optimized hybrid** | **0.9629** | **0.9681** | **0.9494** | **0.9560** | 0.8483 | 0.9908 | **0.0615** |
| Random Forest | 0.9627 | 0.9680 | 0.9491 | 0.9557 | 0.8474 | **0.9910** | 0.0630 |
| Gradient boosting (XGBoost slot) | 0.9624 | 0.9676 | 0.9489 | 0.9555 | 0.8474 | 0.9909 | 0.0626 |
| Stacking + LDA features | 0.9613 | 0.9653 | 0.9481 | 0.9542 | 0.8492 | 0.9904 | 0.0646 |
| Stacking (RF + boosting + CatBoost slot) | 0.9591 | 0.9615 | 0.9460 | 0.9517 | **0.8501** | 0.9907 | 0.0658 |
| MLP (256-128-64) | 0.9424 | 0.9429 | 0.9290 | 0.9342 | 0.8338 | 0.9875 | 0.0896 |

<sub>Precision, recall and F1 are macro-averaged. ROC-AUC is one-vs-rest. A lower Brier score means better-calibrated probabilities.</sub>

### Stratified 5-fold cross-validation (mean ± SD)

| Model | Accuracy | Macro F1 | High-risk recall | ROC-AUC |
|---|---:|---:|---:|---:|
| **GA-optimized hybrid** | **0.9644 ± 0.0013** | **0.9578 ± 0.0016** | 0.8546 ± 0.0053 | 0.9908 ± 0.0004 |
| Gradient boosting (XGBoost slot) | **0.9644 ± 0.0013** | **0.9578 ± 0.0016** | 0.8546 ± 0.0053 | **0.9912 ± 0.0003** |
| Random Forest | 0.9643 ± 0.0012 | 0.9577 ± 0.0015 | 0.8546 ± 0.0053 | 0.9910 ± 0.0002 |
| Stacking (RF + boosting + CatBoost slot) | 0.9629 ± 0.0010 | 0.9562 ± 0.0012 | 0.8564 ± 0.0053 | 0.9911 ± 0.0002 |
| Stacking + LDA features | 0.9627 ± 0.0008 | 0.9559 ± 0.0009 | **0.8567 ± 0.0052** | 0.9907 ± 0.0003 |
| MLP (256-128-64) | 0.9472 ± 0.0029 | 0.9394 ± 0.0029 | 0.8372 ± 0.0059 | 0.9881 ± 0.0005 |

The hybrid and the gradient-boosting model tie on mean CV accuracy. That is expected, because the GA gave the boosting learner all of the blend weight. The top four models are all within 0.2 percentage points of each other, so the performance is stable across models and folds.

### Confusion matrix (GA-optimized hybrid, hold-out)

<p align="center"><img src="figures/fig2a_confusion_matrix.png" width="460" alt="Confusion matrix of the GA-optimized hybrid"></p>

| True \ Predicted | Low | Moderate | High | Recall |
|---|---:|---:|---:|---:|
| **Low** | 1,815 | 0 | 0 | 100.0% |
| **Moderate** | 0 | 1,584 | 0 | 100.0% |
| **High** | 7 | 160 | 934 | 84.8% |
| **Precision** | 99.6% | 90.8% | 100.0% | |

Every error is a high-risk case that the model under-predicts, mostly as moderate (160 of 167). This is the main weakness to address in future work, because a missed high-risk pregnancy is the costliest kind of error. Class weighting or threshold tuning for the high-risk class are natural next steps.

### ROC and precision-recall curves

<p align="center">
  <img src="figures/fig2b_roc_pr_high.png" width="100%" alt="ROC and PR curves for the high-risk class, all six models">
  <br><sub>High-risk class, all six models</sub>
</p>

<p align="center">
  <img src="figures/moderate_class_comparison_6_models.png" width="100%" alt="ROC and PR curves for the moderate-risk class, all six models">
  <br><sub>Moderate-risk class, all six models</sub>
</p>

<details>
<summary><b>Separate ROC and PR plots per class</b></summary>

| | High risk | Moderate risk |
|---|---|---|
| ROC | <img src="figures/ROC_Curves_for_High_Risk_Class.png" width="380"> | <img src="figures/ROC_Curves_for_Moderate_Risk_Class.png" width="380"> |
| Precision-recall | <img src="figures/Precision-Recall_Curves_for_High_Risk_Class.png" width="380"> | <img src="figures/Precision-Recall_Curves_for_Moderate_Risk_Class.png" width="380"> |

</details>

### Training behaviour

| Accuracy | Log loss |
|---|---|
| <img src="figures/training_vs_val_accuracy.png" alt="Training vs validation accuracy"> | <img src="figures/training_vs_val_loss.png" alt="Training vs validation loss"> |

The training and validation curves for the GA hybrid stay close together across the boosting stages, so there is no sign of strong overfitting.

## Interpretability

SHAP values for the **high-risk probability** were computed with a model-agnostic permutation estimator. It uses 300 test records, 100 background records and 30 permutations per record. It was written in NumPy, so the `shap` package is not required.

| Mean \|SHAP\| | Beeswarm |
|---|---|
| <img src="figures/shap_bar.png" alt="SHAP feature importance"> | <img src="figures/shap_beeswarm.png" alt="SHAP beeswarm"> |

**HIV status** and **haemoglobin** dominate the high-risk prediction. Age, severe hypertension and the antenatal complication flags (severe anaemia, gestational diabetes, eclampsia) come next. These are recognised clinical risk factors in maternal care.

## Reproducing the results

**Option A: Google Colab (recommended).** Open the notebook with the Colab badge above and choose *Runtime → Run all*. When the second cell asks, upload the three CSV files from the zip.

**Option B: Run locally.**

```bash
git clone https://github.com/Mohaimenur007/Maternal_health_risk_paper.git
cd Maternal_health_risk_paper
pip install -r requirements.txt
unzip data/maternal_burden_datasets.zip -x "__MACOSX/*" -d .
jupyter notebook maternal_health_risk_pipeline.ipynb
```

The notebook finds the CSV files in its own folder. Outputs go to the same folder, and figures go to `figures/`. The folder can be changed with the `OUT_DIR` environment variable. One cell downloads the confusion-matrix image with `google.colab.files` and only works in Colab, so skip it when running locally.

| Setting | Value |
|---|---|
| Random seed | `42` |
| Split | stratified 70 / 15 / 15 → 21,000 / 4,500 / 4,500 |
| Cross-validation | stratified 5-fold |
| `REPRODUCE = True` | reuses the reference run's tuned hyperparameters and GA-selected features and reproduces the hold-out accuracy of 0.9629 exactly |
| `REPRODUCE = False` | runs the full hyperparameter and GA search with whatever libraries are installed |

**Leakage checks** (last notebook cell):

- 0 identical feature rows shared between train and test
- no target-like columns among the features
- no feature with near-perfect target correlation; the highest is haemoglobin at 0.52

## Repository structure

```text
Maternal_health_risk_paper/
├── maternal_health_risk_pipeline.ipynb   # full pipeline: cleaning → models → figures → SHAP → leakage tests
├── data/
│   └── maternal_burden_datasets.zip      # high-, moderate- and low-burden CSVs
├── figures/                              # confusion matrix, ROC/PR, SHAP, training curves
├── requirements.txt
└── README.md
```

## Limitations

- **Missed high-risk cases.** High-risk recall is about 85%, and every error under-predicts risk. A deployment would need the high-risk sensitivity raised, even if that costs some precision.
- **Boosting stand-in.** The reported XGBoost and CatBoost numbers come from scikit-learn's HistGradientBoosting (see the note above).
- **Validation scope.** All results are internal, from one hold-out set and 5-fold CV on the same data. External validation on data from another population is still needed.
- **Hybrid behaviour.** The GA put all of the blend weight on gradient boosting, so in this run the "hybrid" is not a true mixture of three learners.

## Citation

A paper based on this work is in preparation. Until it is published, please cite the repository:

```bibtex
@misc{mahin2026maternalrisk,
  author       = {Mohaimenur Rahman Mahin},
  title        = {Maternal Health Risk Prediction with a Genetic-Algorithm-Optimized Hybrid Ensemble},
  year         = {2026},
  howpublished = {\url{https://github.com/Mohaimenur007/Maternal_health_risk_paper}}
}
```

## Contact

**Mohaimenur Rahman Mahin** · Department of Computer Science, American International University-Bangladesh (AIUB)
[Portfolio](https://mohaimenur007.github.io/mahinuss.com/) · [LinkedIn](https://www.linkedin.com/in/mohaimenur-rahman-317b82251/) · [GitHub](https://github.com/Mohaimenur007)

## License

**All rights reserved.** © 2026 Mohaimenur Rahman Mahin. You are welcome to view this repository, but you need my written permission to copy, download for reuse, modify or share any part of it. To ask, email [mohaimenurrahmanmahin6883@gmail.com](mailto:mohaimenurrahmanmahin6883@gmail.com). See [LICENSE](LICENSE) for the full terms.
