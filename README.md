# Credora Finance — Credit Risk & Loan Approval Analytics Platform

An end-to-end retail-lending analytics and machine-learning project for estimating probability of default (PD), translating PD into a 0–100 risk score, and monitoring portfolio risk. Built as a **decision-support prototype**; it does not autonomously approve or reject loans.

## What is included
- Data foundation for customers, bureau history, loan applications and transactions.
- Point-in-time transaction feature engineering.
- Advanced model benchmark: Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting and optional XGBoost.
- Customer-aware chronological holdout where data coverage permits; group-split fallback is explicitly recorded.
- Validation-only threshold selection and an untouched final test partition.
- ROC-AUC, PR-AUC, precision, recall, F1, balanced accuracy, Brier score and confusion matrix.
- Persisted champion pipeline, leaderboard, holdout predictions and model card.
- Colab-ready notebook: `notebooks/03_advanced_modeling_colab.ipynb`.

## Data setup
Place the four source files in `datasets/` (not committed because they may contain personal or sensitive financial data):

```text
datasets/
  customers.csv
  credit_history.csv
  loan_applications.csv
  transactions.csv
```

Expected target: `loan_default` (0 = no default, 1 = default); only disbursed applications with an observed target are eligible for supervised training. The PRD describes approximately 5,000 customers, 5,000 bureau records, 7,500 applications and 40,079 transactions. These are specification figures, not independently revalidated counts for the current CSV files.

## Run locally or in Google Colab

```bash
pip install -r requirements.txt
python -m src.credora.train --data-dir datasets --out-dir artifacts
```

The pipeline writes `champion_model.joblib`, `model_leaderboard.csv`, `holdout_predictions.csv`, `metrics.json` and `model_card.md` under `artifacts/`.

## Modelling safeguards
1. Train only on disbursed applications with an observed target.
2. Exclude post-decision fields: `approval_status`, `approved_amount`, `decision_date`, `disbursed_flag`.
3. Exclude customer/application IDs and direct personal identifiers from predictors.
4. The PRD describes one bureau snapshot dated 2024-06-30. Since it post-dates many applications, it is excluded from this baseline rather than silently leaking future information.
5. Aggregate transactions only through each application's date.
6. Prefer a chronological holdout of unseen customers; record a grouped fallback if sample coverage is insufficient.
7. Select the operating threshold on validation data, never on the final test set.

## Risk score
`risk_score = round(100 × probability_of_default)`. This is a model-derived ranking aid, not a bureau score. Risk bands should be set using validation evidence and business loss assumptions, not arbitrary universal cutoffs.

## Validation status
The reproducible source-code workflow has been committed. **No fresh model results are claimed in this repository update.** The four raw CSVs must be supplied and the pipeline executed before reporting performance. Do not present placeholder metrics as measured results.

## Responsible use
Educational/prototype decision support only. Before real lending use, require independent validation, calibration monitoring, bias/fairness review, privacy and security controls, adverse-action reason governance, human review and applicable regulatory/legal review. Model explanations are not proof of causality.

## Structure
```text
src/credora/       feature engineering and training pipeline
notebooks/         Colab-ready advanced modelling notebook
datasets/          local-only CSVs (gitignored)
artifacts/         generated outputs (gitignored)
sql/               database schema and analytics queries
documentation/     methodology and data caveats
```
