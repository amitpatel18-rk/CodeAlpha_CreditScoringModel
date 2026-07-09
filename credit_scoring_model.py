"""
CodeAlpha - Machine Learning Internship
Task 1: Credit Scoring Model
----------------------------------------
Objective : Predict an individual's creditworthiness (good/bad credit risk)
            using past financial data.
Dataset   : German Credit Data (Statlog - UCI Machine Learning Repository)
            1000 records, 20 features + target (credit_risk: 1=Good, 0=Bad)
Approach  : Logistic Regression, Decision Tree, Random Forest
Metrics   : Precision, Recall, F1-Score, ROC-AUC
Author    : Amit Patel (CodeAlpha ML Internship)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
print("=" * 70)
print("TASK 1: CREDIT SCORING MODEL")
print("=" * 70)

df = pd.read_csv("data/german_credit.csv")
print(f"\nDataset shape: {df.shape}")
print(f"\nColumns:\n{df.columns.tolist()}")
print(f"\nMissing values:\n{df.isnull().sum().sum()} total missing cells")
print(f"\nTarget distribution (credit_risk -> 1=Good, 0=Bad):")
print(df["credit_risk"].value_counts())

# ---------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
# Engineer a few extra financial-history features on top of the raw columns,
# similar to real credit-scoring pipelines (debt burden, credit utilisation
# proxies, and stability signals).
df["credit_per_month"] = df["amount"] / df["duration"].replace(0, 1)
df["age_group"] = pd.cut(
    df["age"], bins=[17, 25, 35, 45, 60, 100],
    labels=["18-25", "26-35", "36-45", "46-60", "60+"]
)
df["is_long_term_loan"] = (df["duration"] > 24).astype(int)
df["high_installment_burden"] = (df["installment_rate"] >= 3).astype(int)

target_col = "credit_risk"
X = df.drop(columns=[target_col])
y = df[target_col]

categorical_cols = X.select_dtypes(include=["object", "category", "str"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print(f"\nCategorical features ({len(categorical_cols)}): {categorical_cols}")
print(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")

# ---------------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ---------------------------------------------------------------------------
# 4. PREPROCESSING PIPELINE
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numerical_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=RANDOM_STATE
    ),
}

results = {}
fitted_pipelines = {}

# ---------------------------------------------------------------------------
# 5. TRAIN & EVALUATE EACH MODEL
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("MODEL TRAINING & EVALUATION")
print("=" * 70)

for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    results[name] = metrics
    fitted_pipelines[name] = pipe

    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"  {k:<10}: {v:.4f}")

# ---------------------------------------------------------------------------
# 6. COMPARISON TABLE
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
print("\n" + "=" * 70)
print("MODEL COMPARISON (sorted by ROC-AUC)")
print("=" * 70)
print(results_df.round(4))

best_model_name = results_df.index[0]
best_pipeline = fitted_pipelines[best_model_name]
print(f"\nBest model: {best_model_name}")

# ---------------------------------------------------------------------------
# 7. VISUALIZATIONS
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# 7a. Metrics comparison bar chart
results_df[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(
    kind="bar", ax=axes[0, 0], colormap="viridis"
)
axes[0, 0].set_title("Model Performance Comparison")
axes[0, 0].set_ylabel("Score")
axes[0, 0].legend(loc="lower right", fontsize=8)
axes[0, 0].tick_params(axis="x", rotation=20)

# 7b. Confusion matrix for best model
y_pred_best = best_pipeline.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 1],
            xticklabels=["Bad", "Good"], yticklabels=["Bad", "Good"])
axes[0, 1].set_title(f"Confusion Matrix - {best_model_name}")
axes[0, 1].set_xlabel("Predicted")
axes[0, 1].set_ylabel("Actual")

# 7c. ROC curves for all models
for name, pipe in fitted_pipelines.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    axes[1, 0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1, 0].set_title("ROC Curves")
axes[1, 0].set_xlabel("False Positive Rate")
axes[1, 0].set_ylabel("True Positive Rate")
axes[1, 0].legend(fontsize=8)

# 7d. Feature importance (Random Forest)
rf_pipe = fitted_pipelines["Random Forest"]
feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_
top_idx = np.argsort(importances)[-12:]
axes[1, 1].barh(
    [feature_names[i].split("__")[-1] for i in top_idx],
    importances[top_idx], color="teal"
)
axes[1, 1].set_title("Top 12 Feature Importances (Random Forest)")

plt.tight_layout()
plt.savefig("credit_scoring_dashboard.png", bbox_inches="tight")
print("\nDashboard saved as 'credit_scoring_dashboard.png'")

# ---------------------------------------------------------------------------
# 8. DETAILED CLASSIFICATION REPORT FOR BEST MODEL
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"DETAILED CLASSIFICATION REPORT - {best_model_name}")
print("=" * 70)
print(classification_report(y_test, y_pred_best, target_names=["Bad", "Good"]))

results_df.round(4).to_csv("model_comparison_results.csv")
print("Results table saved as 'model_comparison_results.csv'")
print("\nDone.")
