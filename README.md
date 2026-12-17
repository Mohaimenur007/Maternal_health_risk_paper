# Maternal Health Risk Prediction

A machine-learning study for predicting maternal health risk from prenatal clinical and demographic factors. The repository compares six classification approaches, including a genetic-algorithm-selected hybrid ensemble, and reports hold-out test and five-fold cross-validation results.

> **Clinical note:** This project is for research and educational use only. It is not a medical device and must not replace diagnosis or advice from qualified healthcare professionals.

## Highlights

- 30,000 maternal health records across high-, moderate-, and low-burden datasets
- 70/15/15 stratified train, validation, and hold-out test split
- Feature engineering with 37 model inputs
- Six-model comparison: Random Forest, MLP, XGBoost-style model, CatBoost/RF/XGBoost stacking, LDA stacking, and a GA-selected hybrid
- Hold-out testing, stratified five-fold cross-validation, ROC/PR curves, confusion matrix, and SHAP analysis
- Leakage checks confirming that no exact patient profile is shared across train/test splits and that target variables are excluded from model features

## Dataset

The archive [3_dataset.zip](3_dataset.zip) contains three CSV files representing different maternal-health burden settings:

| Burden setting | Records | Risk distribution |
|---|---:|---|
| High | 10,000 | 3,837 high, 3,539 moderate, 2,624 low |
| Moderate | 10,000 | 2,235 high, 4,815 moderate, 3,950 low |
| Low | 10,000 | 1,267 high, 3,207 moderate, 5,526 low |

After merging, the clean dataset contains 30,000 records and 17 columns. The combined risk distribution is 12,100 low (40.33%), 10,561 moderate (35.20%), and 7,339 high (24.46%).

Key input fields include maternal age, gravidity, parity, gestational age, BMI, blood pressure, hemoglobin, anemia status, fasting glucose, proteinuria, HIV status, antenatal visits, burden setting, complications, and pregnancy outcomes.

## Experimental setup

1. Merge and clean the three burden-level datasets.
2. Engineer 37 model features and isolate `risk_level` as the target.
3. Split the data into 21,000 training, 4,500 validation, and 4,500 test records using a stratified 70/15/15 partition.
4. Tune train-only hyperparameters and use the validation set for hybrid model selection.
5. Evaluate six models on the held-out test set and with stratified five-fold cross-validation.
6. Generate confusion matrices, ROC/precision-recall curves, learning curves, and SHAP explanations.

The reference run uses a genetic algorithm to select 22 of 37 features for the hybrid model. In that run, the final learned ensemble weights were XGBoost 1.0, Random Forest 0.0, and AdaBoost 0.0.

## Results

### Hold-out test

| Model | Accuracy | Macro F1 | High-risk recall | ROC-AUC |
|---|---:|---:|---:|---:|
| GA-optimized hybrid (XGB + RF + AdaBoost) | 0.9629 | 0.9560 | 0.8483 | 0.9908 |
| Random Forest | 0.9627 | 0.9557 | 0.8474 | 0.9910 |
| XGBoost stand-in (HistGradientBoosting) | 0.9624 | 0.9555 | 0.8474 | 0.9909 |
| Stacking + LDA features | 0.9613 | 0.9542 | 0.8492 | 0.9904 |
| RF + XGBoost + CatBoost stacking | 0.9591 | 0.9517 | 0.8501 | 0.9907 |
| MLP (256-128-64) | 0.9424 | 0.9342 | 0.8338 | 0.9875 |

The GA-optimized hybrid achieved the highest hold-out accuracy. XGBoost HistGradientBoosting achieved the highest mean five-fold CV accuracy (`0.9644 ± 0.0013`), while the hybrid and Random Forest also reached `0.9644` and `0.9643` mean accuracy, respectively.

### Confusion matrix

![Confusion matrix](fig2a_confusion_matrix.png)

The hold-out confusion matrix is:

```text
[[1815    0    0]
 [   0 1584    0]
 [   7  160  934]]
```

Rows and columns correspond to the model's ordered risk classes.

### ROC and precision-recall analysis

![ROC and precision-recall curves](fig2b_roc_pr_high.png)

![Moderate-risk class comparison](moderate_class_comparison_6_models.png)

## Model interpretability

SHAP-style permutation analysis was used to estimate feature impact on high-risk probability.

![SHAP feature importance](shap_bar.png)

![SHAP beeswarm summary](shap_beeswarm.png)

## Training behavior

![Training and validation accuracy](trainning_vs_val_accuracy.png)

![Training and validation loss](trainning_vs_val_loss.png)

## Repository contents

| File | Description |
|---|---|
| `ds (1).ipynb` | End-to-end data cleaning and model pipeline |
| `3_dataset.zip` | High-, moderate-, and low-burden source datasets |
| `*.png` | Confusion matrices, ROC/PR curves, SHAP plots, and training curves |

## Run the notebook

The notebook was designed for Google Colab, but it can also be run in Jupyter after adjusting the file-upload cells.

Install the main dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn shap xgboost catboost
```

Then:

1. Open `ds (1).ipynb`.
2. Run the cells in order.
3. Upload the three CSV files or extract `3_dataset.zip` and update the file paths.
4. Run the modeling and visualization sections.

The pipeline may download or calculate optional CatBoost, XGBoost, and SHAP components. It includes fallbacks for unavailable packages, including a HistGradientBoosting stand-in for XGBoost.

## Reproducibility notes

- Random seed: `42`
- Split: 70% train, 15% validation, 15% test
- Cross-validation: stratified five-fold
- Reference-run tuned parameters are restored in reproducible mode
- Data leakage diagnostics check exact duplicate profiles, target columns in feature lists, and extreme target correlations

## Citation

If you use this repository in academic work, cite it as:

```text
Maternal Health Risk Prediction. GitHub repository:
https://github.com/Mohaimenur007/Maternal_health_risk_paper
```