from pathlib import Path
from typing import Any
import joblib
import numpy as np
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
# CSV ထဲတွင် Monthly_Salary_MMK ပါရှိပါက CSV တန်ဖိုးကို ဦးစားပေးယူပြီး မပါမှသာ ဤ scale ကို အသုံးပြုမည်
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

ID_COLUMNS = {"Emp_ID", "emp_id", "Employee_ID", "employee_id", "ID", "id"}


def normalize_rank(rank: str) -> str:
    cleaned = str(rank).strip()
    return RANK_ALIASES.get(cleaned, cleaned)


def load_hr_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    if "Attrition" not in df.columns and len(df.columns) == len(EXPECTED_COLUMNS):
        df = pd.read_csv(csv_path, header=None, names=EXPECTED_COLUMNS)

    if "Attrition" not in df.columns:
        raise KeyError("ဒီ CSV မှာ Attrition target column မပါတဲ့အတွက် Train လို့ မရပါ")
    return df


def compute_salary_mmk(
    rank: str,
    years_since_promotion: float,
    salary_scale: dict[str, tuple[int, int, int, int, bool]] | None = None,
    fallback_salary: float | None = None,
) -> int:
    scale = salary_scale if salary_scale is not None else SALARY_SCALE
    norm_rank = normalize_rank(rank)
    if norm_rank not in scale:
        if fallback_salary is not None and pd.notna(fallback_salary):
            return int(float(fallback_salary))
        return 0
    base, step, max_sal, max_inc, _ = scale[norm_rank]
    increments = min(max_inc, max(0, int(float(years_since_promotion)) // 2))
    return int(min(max_sal, base + increments * step))


def _resolve_row_salary(
    row: pd.Series,
    scale: dict[str, tuple[int, int, int, int, bool]],
    has_csv_salary: bool,
    salary_col_name: str | None,
) -> int:
    if has_csv_salary and salary_col_name is not None:
        raw_val = row.get(salary_col_name)
        num_val = pd.to_numeric(raw_val, errors="coerce")
        if pd.notna(num_val) and float(num_val) > 0:
            return int(float(num_val))

    rank_val = str(row.get("Rank", "")).strip()
    if not rank_val:
        return 0

    yrs_promo_raw = pd.to_numeric(row.get("Years_Since_Promotion", 0.0), errors="coerce")
    yrs_promo = float(yrs_promo_raw) if pd.notna(yrs_promo_raw) else 0.0

    return compute_salary_mmk(
        rank=rank_val,
        years_since_promotion=yrs_promo,
        salary_scale=scale,
        fallback_salary=0,
    )


def enrich_compensation_features(
    df: pd.DataFrame,
    salary_scale: dict[str, tuple[int, int, int, int, bool]] | None = None,
    allowance_mmk: int = DEFAULT_ALLOWANCE_MMK,
) -> pd.DataFrame:
    scale = salary_scale if salary_scale is not None else SALARY_SCALE
    enriched = df.copy()
    enriched.columns = [str(c).strip() for c in enriched.columns]

    if "Rank" in enriched.columns:
        enriched["Rank"] = enriched["Rank"].map(normalize_rank)

    salary_col_name: str | None = None
    if "Monthly_Salary_MMK" in enriched.columns:
        salary_col_name = "Monthly_Salary_MMK"
    elif "Salary_MMK" in enriched.columns:
        salary_col_name = "Salary_MMK"

    has_csv_salary = False
    if salary_col_name is not None:
        parsed_sal = pd.to_numeric(enriched[salary_col_name], errors="coerce")
        has_csv_salary = bool(parsed_sal.notna().any() and (parsed_sal.dropna() > 0).any())

    if "Rank" in enriched.columns or has_csv_salary:
        if "Allowance_MMK" in enriched.columns:
            parsed_allow = pd.to_numeric(enriched["Allowance_MMK"], errors="coerce")
            enriched["Allowance_MMK"] = parsed_allow.fillna(allowance_mmk)
        else:
            enriched["Allowance_MMK"] = allowance_mmk

        other_inc = pd.to_numeric(enriched.get("Other_Income_MMK", 0), errors="coerce").fillna(0)
        enriched["Other_Income_MMK"] = other_inc

        enriched["Monthly_Salary_MMK"] = [
            _resolve_row_salary(row, scale, has_csv_salary, salary_col_name)
            for _, row in enriched.iterrows()
        ]
        enriched["Total_Income_MMK"] = (
            enriched["Monthly_Salary_MMK"] + enriched["Allowance_MMK"] + enriched["Other_Income_MMK"]
        )

    return enriched


def _infer_feature_schema(X: pd.DataFrame, cat_cols: list[str], num_cols: list[str]) -> dict[str, dict[str, Any]]:
    schema: dict[str, dict[str, Any]] = {}

    for col in X.columns:
        if col in cat_cols:
            vals = (
                X[col]
                .dropna()
                .astype(str)
                .map(str.strip)
            )
            vals = [v for v in vals if v != ""]
            unique_vals = sorted(set(vals))
            default_val = unique_vals[0] if unique_vals else ""
            schema[col] = {
                "type": "categorical",
                "choices": unique_vals,
                "default": default_val,
            }
        else:
            num_series = pd.to_numeric(X[col], errors="coerce")
            clean_num = num_series.dropna()
            is_int = bool(
                len(clean_num) > 0 and np.all(np.isclose(clean_num, np.round(clean_num)))
            )
            if len(clean_num) > 0:
                min_v = float(clean_num.min())
                max_v = float(clean_num.max())
                med_v = float(clean_num.median())
                default_v = int(round(med_v)) if is_int else round(med_v, 2)
            else:
                min_v = 0.0
                max_v = 100.0
                default_v = 0

            schema[col] = {
                "type": "numeric",
                "is_int": is_int,
                "min": min_v,
                "max": max_v,
                "default": default_v,
            }

    return schema


def prepare_features_for_inference(
    df: pd.DataFrame,
    feature_columns: list[str],
    feature_schema: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    schema = feature_schema or {}
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    prepared: dict[str, Any] = {}
    for col in feature_columns:
        meta = schema.get(col, {})
        col_type = meta.get("type")

        if col_type == "categorical":
            default_val = str(meta.get("default", ""))
            if col in work.columns:
                s = work[col].fillna(default_val).astype(str).map(str.strip)
                s = s.where(s != "", default_val)
            else:
                s = pd.Series([default_val] * len(work), index=work.index, dtype=str)
            prepared[col] = s
        else:
            default_num = pd.to_numeric(meta.get("default", 0), errors="coerce")
            fallback_num = float(default_num) if pd.notna(default_num) else 0.0
            if col in work.columns:
                s_num = pd.to_numeric(work[col], errors="coerce").fillna(fallback_num)
            else:
                s_num = pd.Series([fallback_num] * len(work), index=work.index, dtype=float)
            prepared[col] = s_num

    return pd.DataFrame(prepared, index=work.index)[feature_columns]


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
    work_df.columns = [str(c).strip() for c in work_df.columns]

    if "Attrition" not in work_df.columns:
        raise ValueError("ဒီ CSV မှာ Attrition target column မပါတဲ့အတွက် Train လို့ မရပါ")

    all_departments = (
        sorted({str(d).strip() for d in work_df["Department"].dropna() if str(d).strip()})
        if "Department" in work_df.columns
        else []
    )

    if department and department != "All" and "Department" in work_df.columns:
        work_df = work_df[work_df["Department"].astype(str).str.strip() == department].copy()

    if len(work_df) < 10:
        raise ValueError(
            f"Training data နည်းလွန်းပါသည် ({len(work_df)} rows)။ အနည်းဆုံး 10 rows လိုအပ်ပါသည်။"
        )

    target = (work_df["Attrition"].astype(str).str.strip() == "Yes").astype(int)
    if target.nunique() < 2:
        raise ValueError("Selected data တွင် Attrition ('Yes' နှင့် 'No') နှစ်မျိုးလုံး ပါဝင်ရပါမည်။")

    work_df = enrich_compensation_features(work_df, salary_scale=scale)
    all_ranks = (
        sorted({str(r).strip() for r in work_df["Rank"].dropna() if str(r).strip()})
        if "Rank" in work_df.columns
        else []
    )

    id_col_name = next((c for c in work_df.columns if c in ID_COLUMNS), None)
    drop_cols = [c for c in ["Attrition", id_col_name] if c is not None and c in work_df.columns]
    X = work_df.drop(columns=drop_cols)

    cat_cols: list[str] = []
    num_cols: list[str] = []

    for col in X.columns:
        series = X[col]
        # Numeric အဖြစ် parse လုပ်ကြည့်ခြင်း (အများစု numeric ဖြစ်ပါက numeric ဟု ယူဆမည်)
        coerced_num = pd.to_numeric(series, errors="coerce")
        non_null_count = int(series.notna().sum())
        valid_num_count = int(coerced_num.notna().sum())

        if non_null_count > 0 and valid_num_count == non_null_count:
            X[col] = coerced_num
            num_cols.append(col)
        else:
            X[col] = series.fillna("Unknown").astype(str).map(str.strip)
            cat_cols.append(col)

    feature_schema = _infer_feature_schema(X, cat_cols=cat_cols, num_cols=num_cols)

    transformers = []
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))

    if not transformers:
        raise ValueError("Training အတွက် အသုံးပြုနိုင်သော feature column များ မတွေ့ပါ။")

    preprocessor = ColumnTransformer(transformers)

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
        "feature_schema": feature_schema,
        "id_column": id_col_name or "Emp_ID",
        "salary_scale": scale,
        "departments": all_departments,
        "ranks": all_ranks,
    }
    joblib.dump(artifact, output_model_path)

    return {
        "model_path": output_model_path,
        "model_type": resolved_type,
        "rows_used": len(work_df),
        "auc": auc,
        "report": report,
        "departments": all_departments,
        "ranks": all_ranks,
        "feature_columns": list(X.columns),
    }


def load_attrition_artifact(model_path: Path) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"Invalid model artifact format in: {model_path}")
    return artifact


def decision_tier(leave_pct: float) -> str:
    if leave_pct >= 65.0:
        return "High Risk - ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်"
    if leave_pct >= 40.0:
        return "Medium Risk - စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်"
    return "Low Risk - ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"


def predict_new_employees(
    new_df: pd.DataFrame,
    artifact: dict[str, Any],
) -> pd.DataFrame:
    model = artifact["pipeline"]
    feature_columns = list(artifact["feature_columns"])
    feature_schema = dict(artifact.get("feature_schema", {}))
    salary_scale = dict(artifact.get("salary_scale", SALARY_SCALE))
    id_col = str(artifact.get("id_column", "Emp_ID"))

    scored = enrich_compensation_features(
        new_df,
        salary_scale=salary_scale,
        allowance_mmk=DEFAULT_ALLOWANCE_MMK,
    )
    X_inf = prepare_features_for_inference(
        scored,
        feature_columns=feature_columns,
        feature_schema=feature_schema,
    )

    probs_leave = model.predict_proba(X_inf)[:, 1]
    probs_stay = 1.0 - probs_leave

    emp_ids = (
        scored[id_col].astype(str)
        if id_col in scored.columns
        else (
            scored["Emp_ID"].astype(str)
            if "Emp_ID" in scored.columns
            else pd.Series([f"ROW_{i + 1}" for i in range(len(scored))], index=scored.index)
        )
    )

    result = pd.DataFrame({
        "Emp_ID": emp_ids,
        "Leave_Prob_Pct": np.round(probs_leave * 100, 1),
        "Stay_Prob_Pct": np.round(probs_stay * 100, 1),
    })

    for optional_col in ["Department", "Rank", "Monthly_Salary_MMK"]:
        if optional_col in scored.columns:
            result[optional_col] = scored[optional_col]

    result["Decision_Action"] = [decision_tier(float(p)) for p in result["Leave_Prob_Pct"]]
    return result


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