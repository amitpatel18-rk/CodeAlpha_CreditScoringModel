# CodeAlpha_CreditScoringModel

**Machine Learning Internship — Task 1: Credit Scoring Model**
CodeAlpha | Data Science & AI Intern: Amit Patel

## Objective
Predict an individual's creditworthiness (good vs. bad credit risk) using past financial history, and evaluate models using classification metrics relevant to credit risk (Precision, Recall, F1-Score, ROC-AUC).

## Dataset
**German Credit Data** (Statlog dataset, UCI Machine Learning Repository)
- 1,000 loan applicants, 20 original features + target label
- Target: `credit_risk` → `1` = Good credit risk, `0` = Bad credit risk
- Features include checking/savings account status, credit history, loan purpose, credit amount, duration, employment history, housing, job type, age, and more
- Source: [selva86/datasets — GermanCredit.csv](https://github.com/selva86/datasets)

## Approach
1. **Data Loading & Exploration** — checked shape, missing values, and class balance (700 good / 300 bad).
2. **Feature Engineering**
   - `credit_per_month` — credit amount normalized by loan duration (debt-burden proxy)
   - `age_group` — binned age into life-stage brackets
   - `is_long_term_loan` — flag for loans longer than 24 months
   - `high_installment_burden` — flag for high installment-rate loans
3. **Preprocessing** — `StandardScaler` for numeric features, `OneHotEncoder` for categorical features, combined via `ColumnTransformer` inside a scikit-learn `Pipeline`.
4. **Models Trained**
   - Logistic Regression
   - Decision Tree
   - Random Forest
5. **Evaluation Metrics** — Accuracy, Precision, Recall, F1-Score, ROC-AUC (ROC-AUC is the primary metric since classes are imbalanced 70/30).

## Results

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| **Random Forest**   | 0.755    | 0.766     | 0.936  | 0.842    | **0.796** |
| Logistic Regression | 0.720    | 0.784     | 0.829  | 0.806    | 0.761   |
| Decision Tree       | 0.675    | 0.755     | 0.793  | 0.774    | 0.634   |

**Best model: Random Forest** (highest ROC-AUC, best at identifying good-credit applicants).

The dashboard (`credit_scoring_dashboard.png`) includes:
- Model performance comparison bar chart
- Confusion matrix for the best model
- ROC curves for all three models
- Top 12 feature importances from Random Forest

## Tech Stack
- Python 3
- pandas, numpy
- scikit-learn (Logistic Regression, Decision Tree, Random Forest, preprocessing pipelines, metrics)
- matplotlib, seaborn (visualizations)

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python credit_scoring_model.py
```

## Project Structure
```
CodeAlpha_CreditScoringModel/
├── data/
│   └── german_credit.csv
├── credit_scoring_model.py
├── credit_scoring_dashboard.png
├── model_comparison_results.csv
└── README.md
```

## Key Insight
Checking account status, credit history, and loan duration are among the strongest predictors of credit risk — consistent with real-world underwriting practice, where repayment track record and existing liabilities matter more than demographic attributes.

---
*Submitted as part of the CodeAlpha Machine Learning Internship.*
