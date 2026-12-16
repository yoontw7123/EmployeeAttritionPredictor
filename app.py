from pathlib import Path
import subprocess
import sys

from flask import Flask, jsonify, render_template, request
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

from evaluate import compute_salary_mmk, load_hr_csv, normalize_rank

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "hr_attrition_150.csv"
MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"

app = Flask(__name__, template_folder="templates")


def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run 'python train.py' first."
        )
    return joblib.load(MODEL_PATH)


def build_feature_dataframe(df: pd.DataFrame, salary_scale: dict, feature_columns: list[str]) -> pd.DataFrame:
    prepared = df.copy()
    prepared["Rank"] = prepared["Rank"].map(normalize_rank)
    prepared["Allowance_MMK"] = 90000
    prepared["Monthly_Salary_MMK"] = [
        compute_salary_mmk(salary_scale, r, y)
        for r, y in zip(prepared["Rank"], prepared["Years_Since_Promotion"])
    ]
    prepared["Total_Income_MMK"] = (
        prepared["Monthly_Salary_MMK"] + prepared["Allowance_MMK"] + prepared["Other_Income_MMK"]
    )
    return prepared[feature_columns]


def decision_tier(leave_pct: float) -> str:
    if leave_pct >= 65.0:
        return "High Risk - ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်"
    if leave_pct >= 40.0:
        return "Medium Risk - စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်"
    return "Low Risk - ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"


def compute_evaluation_payload() -> dict:
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    salary_scale = artifact["salary_scale"]

    df = load_hr_csv(CSV_PATH)
    X = build_feature_dataframe(df, salary_scale, feature_columns)
    y = (df["Attrition"] == "Yes").astype(int)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred).tolist()
    report_dict = classification_report(
        y_test, y_pred, target_names=["Stay (No)", "Leave (Yes)"], output_dict=True
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    cv_auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")

    preprocessor = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feature_names = preprocessor.get_feature_names_out()
    importances = clf.feature_importances_

    imp_df = (
        pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
            "importance_pct": np.round(importances * 100, 2),
        })
        .sort_values("importance", ascending=False)
        .head(12)
    )

    return {
        "test_accuracy_pct": round(float(accuracy_score(y_test, y_pred) * 100), 2),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 3),
        "cv_acc_pct": round(float(cv_acc.mean() * 100), 2),
        "cv_acc_std_pct": round(float(cv_acc.std() * 100), 2),
        "cv_auc": round(float(cv_auc.mean()), 3),
        "cv_auc_std": round(float(cv_auc.std()), 3),
        "confusion_matrix": cm,
        "report": report_dict,
        "top_features": imp_df.to_dict(orient="records"),
        "ranks": list(salary_scale.keys()),
    }


@app.route("/")
def overview_page():
    return render_template("code1.html")


@app.route("/simulator")
def simulator_page():
    return render_template("code2.html")


@app.route("/model")
def model_page():
    return render_template("code.html")


@app.route("/api/overview")
def api_overview():
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    salary_scale = artifact["salary_scale"]

    df = load_hr_csv(CSV_PATH)
    df["Rank"] = df["Rank"].map(normalize_rank)
    X = build_feature_dataframe(df, salary_scale, feature_columns)
    leave_probs = np.round(pipeline.predict_proba(X)[:, 1] * 100, 1)

    high_cnt = int((leave_probs >= 65.0).sum())
    med_cnt = int(((leave_probs >= 40.0) & (leave_probs < 65.0)).sum())
    total_cnt = len(df)

    ledger_rows = []
    if RESULTS_CSV_PATH.exists():
        res_df = pd.read_csv(RESULTS_CSV_PATH)
        for _, r in res_df.tail(10).iterrows():
            ledger_rows.append({
                "department_emp": f"{r.get('Emp_ID', '')}",
                "rank": str(r.get("Rank", "")),
                "leave_prob_pct": f"{float(r.get('Leave_Prob_Pct', 0.0)):.1f}%",
                "salary_mmk": f"{int(r.get('Salary_MMK', 0)):,} MMK",
                "decision_action": str(r.get("Decision_Action", "")),
            })

    return jsonify({
        "total_employees": total_cnt,
        "high_risk_pct": round(high_cnt / max(1, total_cnt) * 100, 1),
        "medium_risk_pct": round(med_cnt / max(1, total_cnt) * 100, 1),
        "avg_salary_mmk": f"{int(X['Monthly_Salary_MMK'].mean()):,} MMK",
        "ledger": ledger_rows,
    })


@app.route("/api/evaluate")
def api_evaluate():
    return jsonify(compute_evaluation_payload())


@app.route("/api/train", methods=["POST"])
def api_train():
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "train.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return jsonify({"ok": False, "error": proc.stderr or proc.stdout}), 500
    payload = compute_evaluation_payload()
    payload["ok"] = True
    payload["message"] = "Trained & saved attrition_model.joblib"
    return jsonify(payload)


@app.route("/api/salary", methods=["GET"])
def api_salary():
    artifact = load_artifact()
    salary_scale = artifact["salary_scale"]
    rank = normalize_rank(request.args.get("rank", "ဦးစီးအရာရှိ"))
    yrs = max(0.0, float(request.args.get("years_since_promotion", 0.0)))
    sal = compute_salary_mmk(salary_scale, rank, yrs)
    base, step, max_sal, max_inc, is_officer = salary_scale[rank]
    inc = min(max_inc, int(yrs) // 2)
    return jsonify({
        "rank": rank,
        "years_since_promotion": yrs,
        "monthly_salary_mmk": sal,
        "allowance_mmk": 90000,
        "increments": inc,
        "is_officer": is_officer,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    salary_scale = artifact["salary_scale"]

    payload = request.get_json(force=True)
    records = payload if isinstance(payload, list) else [payload]

    normalized_records = []
    for idx, item in enumerate(records):
        rank_val = normalize_rank(item.get("Rank", "ဦးစီးအရာရှိ"))
        normalized_records.append({
            "Emp_ID": str(item.get("Emp_ID") or f"EMP{151 + idx}").strip(),
            "Age": int(item.get("Age", 34)),
            "Department": str(item.get("Department", "IT_M&E")).strip(),
            "Rank": rank_val,
            "Tenure_Years": float(item.get("Tenure_Years", 5.0)),
            "Years_Since_Promotion": float(item.get("Years_Since_Promotion", 2.0)),
            "Other_Income_MMK": int(item.get("Other_Income_MMK", 0)),
            "Overtime_Hours_Monthly": int(item.get("Overtime_Hours_Monthly", 0)),
            "Job_Satisfaction_1to10": int(item.get("Job_Satisfaction_1to10", 5)),
            "WorkLife_Balance_1to10": int(item.get("WorkLife_Balance_1to10", 5)),
            "Manager_Support_1to10": int(item.get("Manager_Support_1to10", 5)),
            "Marital_Status": str(item.get("Marital_Status", "Single")).strip(),
            "Education_Status": str(item.get("Education_Status", "Bachelor")).strip(),
            "Skill_1to5": int(item.get("Skill_1to5", 3)),
            "Promotion_Opportunity_1to10": int(item.get("Promotion_Opportunity_1to10", 5)),
            "External_Job_Availability": str(item.get("External_Job_Availability", "Medium")).strip(),
        })

    new_df = pd.DataFrame(normalized_records)
    X_new = build_feature_dataframe(new_df, salary_scale, feature_columns)
    probs_leave = pipeline.predict_proba(X_new)[:, 1]
    probs_stay = 1.0 - probs_leave

    result_df = pd.DataFrame({
        "Emp_ID": new_df["Emp_ID"],
        "Age": new_df["Age"],
        "Rank": new_df["Rank"],
        "Marital": new_df["Marital_Status"],
        "Edu": new_df["Education_Status"],
        "Yrs_Promo": new_df["Years_Since_Promotion"],
        "Salary_MMK": X_new["Monthly_Salary_MMK"].astype(int),
        "Other_Inc_MMK": new_df["Other_Income_MMK"],
        "Leave_Prob_Pct": np.round(probs_leave * 100, 1),
        "Stay_Prob_Pct": np.round(probs_stay * 100, 1),
    })
    result_df["Decision_Action"] = [decision_tier(p) for p in result_df["Leave_Prob_Pct"]]

    if RESULTS_CSV_PATH.exists():
        existing_df = pd.read_csv(RESULTS_CSV_PATH)
        combined_df = pd.concat([existing_df, result_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["Emp_ID"], keep="last")
    else:
        combined_df = result_df.copy()

    combined_df.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8-sig")

    return jsonify({
        "ok": True,
        "predictions": result_df.to_dict(orient="records"),
        "saved_csv": str(RESULTS_CSV_PATH.name),
    })


@app.route("/api/results", methods=["GET"])
def api_results():
    if not RESULTS_CSV_PATH.exists():
        return jsonify({"rows": []})
    df = pd.read_csv(RESULTS_CSV_PATH)
    return jsonify({"rows": df.to_dict(orient="records")})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)