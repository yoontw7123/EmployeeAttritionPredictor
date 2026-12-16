from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DEFAULT_ALLOWANCE_MMK = 90000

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

# ရာထူးအလိုက် လစာနှုန်း (base_salary, step, max_salary, max_increments, is_officer)
# စည်းမျဉ်း: Years_Since_Promotion ၂ နှစ်ပြည့်တိုင်း ၁ ကြိမ်၊ အများဆုံး ၅ ကြိမ် (၁၀ နှစ်ပြည့်အထိ) သာ တိုးမည်
SALARY_SCALE: dict[str, tuple[int, int, int, int, bool]] = {
    "ညွှန်ကြားရေးမှူးချုပ်": (550000, 0, 550000, 0, True),
    "ဒုတိယညွှန်ကြားရေးမှူးချုပ်": (418000, 4000, 438000, 5, True),
    "ညွှန်ကြားရေးမှူး": (374000, 4000, 394000, 5, True),
    "ကျောင်းအုပ်ကြီး": (374000, 4000, 394000, 5, True),
    "ဒုတိယညွှန်ကြားရေးမှူး": (341000, 4000, 361000, 5, True),
    "ဒု-ကျောင်းအုပ်ကြီး": (341000, 4000, 361000, 5, True),
    "လ/ထ ညွှန်ကြားရေးမှူး": (308000, 4000, 328000, 5, True),
    "ဦးစီးအရာရှိ": (275000, 4000, 295000, 5, True),
    "ဦးစီးမှူး/ ရုံးအုပ်": (246000, 2000, 256000, 5, False),
    "စာရင်းကိုင် (၁)": (246000, 2000, 256000, 5, False),
    "စာရင်းစစ် (၁)": (246000, 2000, 256000, 5, False),
    "ငွေကိုင် (၁)": (246000, 2000, 256000, 5, False),
    "နည်းပြ": (216000, 2000, 226000, 5, False),
    "ဒု-ဦးစီးမှူး": (216000, 2000, 226000, 5, False),
}

RANK_ALIASES: dict[str, str] = {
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


def compute_salary_mmk(
    rank: str,
    years_since_promotion: float,
    salary_scale: dict[str, tuple[int, int, int, int, bool]] | None = None,
) -> int:
    scale = salary_scale if salary_scale is not None else SALARY_SCALE
    norm_rank = normalize_rank(rank)
    if norm_rank not in scale:
        raise ValueError(f"Unknown rank in salary_scale: '{rank}' (normalized: '{norm_rank}')")
    base, step, max_sal, max_inc, _ = scale[norm_rank]
    increments = min(max_inc, max(0, int(float(years_since_promotion)) // 2))
    return int(min(max_sal, base + increments * step))


def enrich_compensation_features(
    df: pd.DataFrame,
    salary_scale: dict[str, tuple[int, int, int, int, bool]] | None = None,
    allowance_mmk: int = DEFAULT_ALLOWANCE_MMK,
) -> pd.DataFrame:
    scale = salary_scale if salary_scale is not None else SALARY_SCALE
    enriched = df.copy()
    enriched["Rank"] = enriched["Rank"].map(normalize_rank)
    enriched["Allowance_MMK"] = allowance_mmk
    enriched["Monthly_Salary_MMK"] = [
        compute_salary_mmk(r, y, salary_scale=scale)
        for r, y in zip(enriched["Rank"], enriched["Years_Since_Promotion"])
    ]
    enriched["Total_Income_MMK"] = (
        enriched["Monthly_Salary_MMK"] + enriched["Allowance_MMK"] + enriched["Other_Income_MMK"]
    )
    return enriched


def _build_classifier(model_type: str, y_train: pd.Series):
    normalized_type = (model_type or "rf").strip().lower()
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0

    rf_clf = RandomForestClassifier(
        n_estimators=250,
        class_weight="balanced",
        random_state=42,
    )
    xgb_clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )

    if normalized_type in ("rf", "random_forest", "random forest"):
        return "rf", rf_clf
    if normalized_type in ("xgb", "xgboost"):
        return "xgb", xgb_clf
    if normalized_type in ("ensemble", "rf+xgb", "rf_xgb"):
        ensemble_clf = VotingClassifier(
            estimators=[("rf", rf_clf), ("xgb", xgb_clf)],
            voting="soft",
        )
        return "ensemble", ensemble_clf

    raise ValueError(
        f"Unsupported model_type: '{model_type}'. Use 'rf', 'xgb', or 'ensemble'."
    )


def train_attrition_model(
    df: pd.DataFrame,
    output_model_path: Path,
    department: str = "All",
    model_type: str = "rf",
    salary_scale: dict[str, tuple[int, int, int, int, bool]] | None = None,
) -> dict[str, Any]:
    scale = dict(salary_scale) if salary_scale is not None else dict(SALARY_SCALE)
    work_df = df.copy()

    if department and department != "All":
        work_df = work_df[work_df["Department"].astype(str).str.strip() == department].copy()

    if len(work_df) < 10:
        raise ValueError(
            f"Training data နည်းလွန်းပါသည် ({len(work_df)} rows)။ အနည်းဆုံး 10 rows လိုအပ်ပါသည်။"
        )

    target = (work_df["Attrition"].astype(str).str.strip() == "Yes").astype(int)
    if target.nunique() < 2:
        raise ValueError("Selected data တွင် Attrition ('Yes' နှင့် 'No') နှစ်မျိုးလုံး ပါဝင်ရပါမည်။")

    work_df = enrich_compensation_features(work_df, salary_scale=scale)

    drop_cols = [c for c in ["Emp_ID", "Attrition"] if c in work_df.columns]
    X = work_df.drop(columns=drop_cols)

    cat_cols = [
        c
        for c in [
            "Department",
            "Rank",
            "Marital_Status",
            "Education_Status",
            "External_Job_Availability",
        ]
        if c in X.columns
    ]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    class_counts = target.value_counts()
    can_stratify = len(work_df) >= 12 and int(class_counts.min()) >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        target,
        test_size=0.25,
        stratify=target if can_stratify else None,
        random_state=42,
    )

    resolved_type, clf = _build_classifier(model_type, y_train)
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("clf", clf),
    ])
    pipeline.fit(X_train, y_train)

    test_probs = pipeline.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, test_probs)) if y_test.nunique() > 1 else None
    report = classification_report(y_test, (test_probs >= 0.5).astype(int), zero_division=0)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "model_type": resolved_type,
        "feature_columns": list(X.columns),
        "salary_scale": scale,
    }
    joblib.dump(artifact, output_model_path)

    return {
        "model_path": output_model_path,
        "model_type": resolved_type,
        "rows_used": len(work_df),
        "auc": auc,
        "report": report,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "hr_attrition_150.csv"
    model_path = base_dir / "attrition_model.joblib"

    df = load_hr_csv(csv_path)
    summary = train_attrition_model(
        df=df,
        output_model_path=model_path,
        department="All",
        model_type="rf",
    )

    print(f"Model Type: {summary['model_type']}")
    if summary["auc"] is not None:
        print(f"Test ROC-AUC: {summary['auc']:.3f}")
    else:
        print("Test ROC-AUC: N/A (single class in test split)")
    print(summary["report"])
    print(f"Model saved successfully -> {summary['model_path']}")


if __name__ == "__main__":
    main()
