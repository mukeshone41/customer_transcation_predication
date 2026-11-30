# Customer Transaction Prediction (Banking)

Predicting which bank customers will make a transaction in the future, irrespective of the amount.
The dataset has **200,000 customers** and **200 anonymized numeric features** (`var_0` to `var_199`).
The target is `0` (no transaction) or `1` (transaction).

## Project Overview
| Part | Description |
|---|---|
| Task 1 | Data analysis report: structure, missing values, duplicates, target balance |
| Data preparation | Stratified train / validation / test split, median imputation |
| Model building | Logistic Regression, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting |
| Model comparison | Ranked by PR AUC, with a production recommendation |
| Threshold tuning | Decision threshold chosen on the validation set (about 0.22) |
| Deployment | Final pipeline (imputer + model) saved with joblib, predictions generated |
| Challenges report | Problems faced, techniques used and reasons |

## Key Findings
- The data is clean (no missing values, duplicates or constant columns) but **imbalanced**: only 10.05% positive customers.
- A model that always predicts "no transaction" gets about 90% accuracy, so **ROC AUC, PR AUC and F1** were used instead of accuracy.
- Random Forest and Extra Trees predicted no positives at the default 0.5 threshold, yet still ranked customers well (ROC AUC about 0.81).
- **Recommended model: HistGradientBoosting** with a tuned threshold (about 0.22).
  Validation F1 improved from 0.277 to about 0.524 after tuning.
- Final unseen test results: **ROC AUC 0.874, PR AUC 0.533, F1 0.511**.
- Alternative: Logistic Regression (ROC AUC 0.856) if simplicity and explainability matter more.

## Tech Stack
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, joblib

## Dataset
The dataset zip (`PRCP-1003-CustTransPred.zip`, containing `Data/train(1).csv`, about 288 MB) is **not included**
in this repository because of GitHub's file size limits. Download it from the project source and place it
next to the notebook.

## How to Run
```bash
git clone https://github.com/mukeshone41/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
jupyter notebook PRCP_1003_Customer_Transaction_Prediction_final.ipynb
```
The notebook was written for Google Colab, so it reads the zip from `/content/`. If you run it locally,
change `zip_path` and `extract_path` in the data loading cell to your own folder paths.

## Files
- `PRCP_1003_Customer_Transaction_Prediction_final.ipynb`: full analysis and modelling notebook
- `requirements.txt`: Python dependencies

## Author
[mukeshone41](https://github.com/mukeshone41)
