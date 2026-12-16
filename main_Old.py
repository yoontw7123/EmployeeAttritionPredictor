import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ရာထူးအလိုက် လစာနှုန်း (base_salary, step, max_salary, max_years, is_officer)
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


def compute_salary_mmk(rank: str, years_in_rank: float) -> int:
    base, step, max_sal, max_yrs, _ = SALARY_SCALE[rank]
    increments = min(max_yrs, max(0, int(years_in_rank)))
    return int(min(max_sal, base + increments * step))


# ၁။ CSV ဖတ်ပြီး Model Train လုပ်ခြင်း
df = pd.read_csv("hr_attrition_150.csv")
df["Total_Income_MMK"] = df["Monthly_Salary_MMK"] + df["Allowance_MMK"] + df["Other_Income_MMK"]

target = (df["Attrition"] == "Yes").astype(int)
drop_cols = ["Emp_ID", "Attrition"]
X = df.drop(columns=drop_cols)

cat_cols = ["Department", "Rank", "Marital_Status", "Education_Status", "Skill", "External_Job_Availability"]
num_cols = [c for c in X.columns if c not in cat_cols]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])

model = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, target, test_size=0.25, stratify=target, random_state=42
)
model.fit(X_train, y_train)

test_probs = model.predict_proba(X_test)[:, 1]
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_probs):.3f}")
print(classification_report(y_test, (test_probs >= 0.5).astype(int)))


# ၂။ ဒေတာအသစ်ထည့်ပြီး အလုပ်ထွက်နိုင်ခြေ % နှင့် ဆက်လုပ်နိုင်ခြေ % တွက်ထုတ်ခြင်း
def predict_new_employees(new_df: pd.DataFrame) -> pd.DataFrame:
    scored = new_df.copy()
    scored["Allowance_MMK"] = 90000
    scored["Monthly_Salary_MMK"] = [
        compute_salary_mmk(r, y) for r, y in zip(scored["Rank"], scored["Years_Since_Promotion"])
    ]
    scored["Total_Income_MMK"] = (
        scored["Monthly_Salary_MMK"] + scored["Allowance_MMK"] + scored["Other_Income_MMK"]
    )

    probs_leave = model.predict_proba(scored.drop(columns=["Emp_ID"], errors="ignore"))[:, 1]
    probs_stay = 1.0 - probs_leave

    result = pd.DataFrame({
        "Emp_ID": scored["Emp_ID"],
        "Rank": scored["Rank"],
        "Monthly_Salary_MMK": scored["Monthly_Salary_MMK"],
        "Other_Income_MMK": scored["Other_Income_MMK"],
        "Leave_Prob_Pct": np.round(probs_leave * 100, 1),
        "Stay_Prob_Pct": np.round(probs_stay * 100, 1),
    })

    def decision_tier(leave_pct: float) -> str:
        if leave_pct >= 65.0:
            return "High Risk - ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်"
        if leave_pct >= 40.0:
            return "Medium Risk - စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်"
        return "Low Risk - ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"

    result["Decision_Action"] = [decision_tier(p) for p in result["Leave_Prob_Pct"]]
    return result


# နမူနာ ဒေတာအသစ် (New Employees) စမ်းသပ်ချက်
new_employees = pd.DataFrame([
    {
        "Emp_ID": "EMP151",
        "Age": 32,
        "Department": "M&E",
        "Rank": "ဦးစီးအရာရှိ",
        "Tenure_Years": 5.0,
        "Years_Since_Promotion": 5.0,
        "Other_Income_MMK": 20000,
        "Overtime_Hours_Monthly": 22,
        "Job_Satisfaction_1to10": 3,
        "WorkLife_Balance_1to10": 4,
        "Manager_Support_1to10": 4,
        "Marital_Status": "Married",
        "Education_Status": "Master",
        "Skill": "Data_M&E",
        "National_Economic_Context_1to10": 3,
        "Promotion_Opportunity_1to10": 2,
        "External_Job_Availability": "High",
    },
    {
        "Emp_ID": "EMP152",
        "Age": 36,
        "Department": "M&E",
        "Rank": "လ/ထ ညွှန်ကြားရေးမှူး",
        "Tenure_Years": 8.0,
        "Years_Since_Promotion": 4.0,
        "Other_Income_MMK": 350000,
        "Overtime_Hours_Monthly": 12,
        "Job_Satisfaction_1to10": 6,
        "WorkLife_Balance_1to10": 7,
        "Manager_Support_1to10": 7,
        "Marital_Status": "Married",
        "Education_Status": "Master",
        "Skill": "Data_M&E",
        "National_Economic_Context_1to10": 4,
        "Promotion_Opportunity_1to10": 2,
        "External_Job_Availability": "High",
    },
])

print("\n--- New Employees Prediction (% & Decision) ---")
print(predict_new_employees(new_employees).to_string(index=False))