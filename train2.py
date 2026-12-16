from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
SALARY_SCALE = {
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


def compute_salary_mmk(rank: str, years_since_promotion: float) -> int:
    norm_rank = normalize_rank(rank)
    if norm_rank not in SALARY_SCALE:
        raise ValueError(f"Unknown rank in SALARY_SCALE: '{rank}' (normalized: '{norm_rank}')")
    base, step, max_sal, max_inc, _ = SALARY_SCALE[norm_rank]
    increments = min(max_inc, max(0, int(years_since_promotion) // 2))
    return int(min(max_sal, base + increments * step))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "hr_attrition_150.csv"
    model_path = base_dir / "attrition_model.joblib"

    df = load_hr_csv(csv_path)
    df["Rank"] = df["Rank"].map(normalize_rank)
    df["Allowance_MMK"] = 90000
    df["Monthly_Salary_MMK"] = [
        compute_salary_mmk(r, y) for r, y in zip(df["Rank"], df["Years_Since_Promotion"])
    ]
    df["Total_Income_MMK"] = (
        df["Monthly_Salary_MMK"] + df["Allowance_MMK"] + df["Other_Income_MMK"]
    )

    target = (df["Attrition"] == "Yes").astype(int)
    X = df.drop(columns=["Emp_ID", "Attrition"])

    cat_cols = [
        "Department",
        "Rank",
        "Marital_Status",
        "Education_Status",
        "External_Job_Availability",
    ]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, target, test_size=0.25, stratify=target, random_state=42
    )
    pipeline.fit(X_train, y_train)

    test_probs = pipeline.predict_proba(X_test)[:, 1]
    print(f"Test ROC-AUC: {roc_auc_score(y_test, test_probs):.3f}")
    print(classification_report(y_test, (test_probs >= 0.5).astype(int)))

    artifact = {
        "pipeline": pipeline,
        "feature_columns": list(X.columns),
        "salary_scale": SALARY_SCALE,
    }
    joblib.dump(artifact, model_path)
    print(f"Model saved successfully -> {model_path}")


if __name__ == "__main__":
    main()