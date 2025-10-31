import sys
from typing import Optional, List

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


def detect_target_column(df: pd.DataFrame, explicit_target: Optional[str] = None) -> str:
    if explicit_target:
        if explicit_target not in df.columns:
            raise ValueError(f"TARGET_COL='{explicit_target}' not found in CSV columns.")
        return explicit_target

    candidates: List[str] = [
        "loan_status",
        "default",
        "loan_default",
        "is_default",
        "target",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not auto-detect target column. Set TARGET_COL in this script to your binary target (0/1)."
    )


def coerce_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    # Try direct 0/1 ints
    try:
        uniq = set(series.dropna().unique().tolist())
        if uniq.issubset({0, 1, 0.0, 1.0}):
            return series.astype(int)
    except Exception:
        pass

    # Common string mappings
    mapping = {
        "N": 0,
        "NO": 0,
        "NON_DEFAULT": 0,
        "PAID": 0,
        "FULLY PAID": 0,
        "CURRENT": 0,
        "Y": 1,
        "YES": 1,
        "DEFAULT": 1,
        "CHARGED OFF": 1,
        "DELINQUENT": 1,
        "LATE": 1,
    }
    # Normalize strings
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        normalized = series.astype(str).str.strip().str.upper()
        mapped = normalized.map(mapping)
        if mapped.isna().mean() < 0.05:  # accept if we mapped almost all
            return mapped.fillna(0).astype(int)

    raise ValueError(
        "Target column is not binary 0/1. Map your labels to 0/1 and retry."
    )


def main():
    # Adjust if your CSV lives elsewhere
    csv_path = "credit_risk_dataset.csv"

    # If you know your target column, set it here; else leave None for auto-detect
    TARGET_COL: Optional[str] = None

    df = pd.read_csv(csv_path)

    # Columns expected by the Streamlit app
    numerical_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]

    categorical_cols = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]

    final_model_columns = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
        "person_home_ownership_OTHER",
        "person_home_ownership_OWN",
        "person_home_ownership_RENT",
        "loan_intent_EDUCATION",
        "loan_intent_HOMEIMPROVEMENT",
        "loan_intent_MEDICAL",
        "loan_intent_PERSONAL",
        "loan_intent_VENTURE",
        "loan_grade_B",
        "loan_grade_C",
        "loan_grade_D",
        "loan_grade_E",
        "loan_grade_F",
        "loan_grade_G",
        "cb_person_default_on_file_Y",
    ]

    # Derived feature to match app
    df["loan_percent_income"] = df["loan_amnt"] / df["person_income"].replace({0: pd.NA})
    df["loan_percent_income"] = df["loan_percent_income"].fillna(0.0)

    raw_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "cb_person_cred_hist_length",
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
        "loan_percent_income",
    ]

    # Drop rows missing minimally required fields
    df_model = df.dropna(subset=["person_age", "person_income", "loan_amnt"]).copy()

    # Fill missing categoricals with baseline (the dropped category in app)
    df_model["person_home_ownership"] = df_model["person_home_ownership"].fillna("MORTGAGE")
    df_model["loan_intent"] = df_model["loan_intent"].fillna("DEBTCONSOLIDATION")
    df_model["loan_grade"] = df_model["loan_grade"].fillna("A")
    df_model["cb_person_default_on_file"] = df_model["cb_person_default_on_file"].fillna("N")

    # One-hot with drop_first=True (to match app)
    X_raw = df_model[raw_cols]
    X_ohe = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=True)

    # Align to exact model columns expected by the app
    X = X_ohe.reindex(columns=final_model_columns, fill_value=0)

    # Ensure numeric dtype and impute before scaling to avoid NaNs
    X.loc[:, numerical_cols] = X[numerical_cols].astype(float)
    imputer = SimpleImputer(strategy="median")
    X.loc[:, numerical_cols] = imputer.fit_transform(X[numerical_cols])

    # Scale only numerical columns
    scaler = StandardScaler()
    X.loc[:, numerical_cols] = scaler.fit_transform(X[numerical_cols])

    # Target handling
    target_col = detect_target_column(df_model, explicit_target=TARGET_COL)
    print(f"Detected target column: {target_col}")
    y = coerce_binary_target(df_model[target_col])
    print("Target distribution (value counts):")
    print(y.value_counts(dropna=False))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Use LogisticRegression - try without class_weight first for better probability calibration
    # If still too biased, we'll find optimal threshold
    import numpy as np
    
    print("\nTraining LogisticRegression (default weights for better probability calibration)...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    model.fit(X_train, y_train)
    
    # Find optimal threshold using F1 score (better than 0.5 for imbalanced data)
    from sklearn.metrics import precision_recall_curve
    
    y_prob = model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    print(f"\nOptimal threshold (F1-based): {optimal_threshold:.3f}")
    
    # Report holdout metrics with optimal threshold
    y_pred_opt = (y_prob >= optimal_threshold).astype(int)
    y_pred_05 = (y_prob >= 0.5).astype(int)
    
    auc = roc_auc_score(y_test, y_prob)
    acc_opt = accuracy_score(y_test, y_pred_opt)
    f1_opt = f1_score(y_test, y_pred_opt)
    acc_05 = accuracy_score(y_test, y_pred_05)
    f1_05 = f1_score(y_test, y_pred_05)
    
    print(f"\nHoldout metrics (threshold={optimal_threshold:.3f}):")
    print(f"  Accuracy: {acc_opt:.4f}")
    print(f"  F1 Score: {f1_opt:.4f}")
    print(f"  ROC AUC: {auc:.4f}")
    print(f"\nHoldout metrics (threshold=0.5):")
    print(f"  Accuracy: {acc_05:.4f}")
    print(f"  F1 Score: {f1_05:.4f}")
    print(f"\nPrediction distribution on test set (threshold={optimal_threshold:.3f}):")
    print(f"  LOW RISK (0): {(y_pred_opt == 0).sum()} ({(y_pred_opt == 0).mean()*100:.1f}%)")
    print(f"  HIGH RISK (1): {(y_pred_opt == 1).sum()} ({(y_pred_opt == 1).mean()*100:.1f}%)")

    # Save artifacts next to app.py
    joblib.dump(model, "knn_model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    
    # Save optimal threshold to a text file for the app to use
    import json
    threshold_info = {"optimal_threshold": float(optimal_threshold)}
    with open("threshold.json", "w") as f:
        json.dump(threshold_info, f)
    print(f"\nSaved: knn_model.joblib, scaler.joblib, threshold.json (optimal={optimal_threshold:.3f})")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Training failed: {exc}")
        sys.exit(1)


