from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

EXPECTED_COLUMNS = [
    "Emp_ID",
    "Age",
    "Department",
    "Rank",
    "Tenure_Years",
    "Years_Since_Promotion",
    "Monthly_Salary_MMK",
    "Allowance_MMK",
    "Other_Income_MMK",
    "Overtime_Hours_Monthly",
    "Job_Satisfaction_1to10",
    "WorkLife_Balance_1to10",
    "Manager_Support_1to10",
    "Marital_Status",
    "Education_Status",
    "Skill_1to5",
    "Promotion_Opportunity_1to10",
    "External_Job_Availability",
    "Attrition",
]

RANK_ALIASES = {
    "ဦးစီးအရာူး/ ရုံးအုပ်": "ဦးစီးမှူး/ ရုံးအုပ်",
    "ဦးစီးမှူး/ရုံးအုပ်": "ဦးစီးမှူး/ ရုံးအုပ်",
}


def normalize_rank(rank: str) -> str:
    cleaned = str(rank).strip()
    return RANK_ALIASES.get(cleaned, cleaned)


def load_hr_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    if "Rank" not in df.columns and len(df.columns) == len(EXPECTED_COLUMNS):
        df = pd.read_csv(csv_path, header=None, names=EXPECTED_COLUMNS)

    if "Rank" not in df.columns:
        raise KeyError(
            f"'Rank' column not found in {csv_path}. Found columns: {list(df.columns)}"
        )
    return df


def compute_salary_mmk(salary_scale: dict, rank: str, years_since_promotion: float) -> int:
    norm_rank = normalize_rank(rank)
    if norm_rank not in salary_scale:
        raise ValueError(f"Unknown rank in salary_scale: '{rank}' (normalized: '{norm_rank}')")
    base, step, max_sal, max_inc, _ = salary_scale[norm_rank]
    increments = min(max_inc, max(0, int(years_since_promotion) // 2))
    return int(min(max_sal, base + increments * step))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "hr_attrition_150.csv"
    model_path = base_dir / "attrition_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "အရင်ဆုံး 'python train.py' ကို run ပြီး model ကို ထုတ်သိမ်းပေးပါ။"
        )

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    salary_scale = artifact["salary_scale"]

    df = load_hr_csv(csv_path)
    df["Rank"] = df["Rank"].map(normalize_rank)
    df["Allowance_MMK"] = 90000
    df["Monthly_Salary_MMK"] = [
        compute_salary_mmk(salary_scale, r, y)
        for r, y in zip(df["Rank"], df["Years_Since_Promotion"])
    ]
    df["Total_Income_MMK"] = (
        df["Monthly_Salary_MMK"] + df["Allowance_MMK"] + df["Other_Income_MMK"]
    )

    y = (df["Attrition"] == "Yes").astype(int)
    X = df[feature_columns]

    # ၁။ Test Set Evaluation (train.py နဲ့ တူညီသော split)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    print("==========================================")
    print("၁။ Test Set Model Performance")
    print("==========================================")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.3f}")
    print("\nConfusion Matrix [Rows=Actual (No/Yes), Cols=Predicted (No/Yes)]:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Stay (No)", "Leave (Yes)"]))

    # ၂။ 5-Fold Cross-Validation Accuracy
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    cv_auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
    print("==========================================")
    print("၂။ 5-Fold Cross-Validation Summary")
    print("==========================================")
    print(f"CV Accuracy : {cv_acc.mean() * 100:.2f}% (+/- {cv_acc.std() * 100:.2f}%)")
    print(f"CV ROC-AUC  : {cv_auc.mean():.3f} (+/- {cv_auc.std():.3f})")

    # ၃။ Top Feature Importance
    preprocessor = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feature_names = preprocessor.get_feature_names_out()
    importances = clf.feature_importances_

    imp_df = (
        pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances,
            "Importance_Pct": np.round(importances * 100, 2),
        })
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    print("==========================================")
    print("၃။ Top 15 Most Important Features")
    print("==========================================")
    print(imp_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()