from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}\n"
        "အရင်ဆုံး 'python train.py' ကို run ပြီး model ကို ထုတ်သိမ်းပေးပါ။"
    )

artifact = joblib.load(MODEL_PATH)
model = artifact["pipeline"]
FEATURE_COLUMNS = artifact["feature_columns"]
SALARY_SCALE = artifact["salary_scale"]
RANK_LIST = list(SALARY_SCALE.keys())


def compute_salary_mmk(rank: str, years_since_promotion: float) -> int:
    base, step, max_sal, max_inc, _ = SALARY_SCALE[rank]
    increments = min(max_inc, max(0, int(years_since_promotion) // 2))
    return int(min(max_sal, base + increments * step))


def predict_new_employees(new_df: pd.DataFrame) -> pd.DataFrame:
    scored = new_df.copy()
    scored["Allowance_MMK"] = 90000
    scored["Monthly_Salary_MMK"] = [
        compute_salary_mmk(r, y) for r, y in zip(scored["Rank"], scored["Years_Since_Promotion"])
    ]
    scored["Total_Income_MMK"] = (
        scored["Monthly_Salary_MMK"] + scored["Allowance_MMK"] + scored["Other_Income_MMK"]
    )

    feature_df = scored[FEATURE_COLUMNS]
    probs_leave = model.predict_proba(feature_df)[:, 1]
    probs_stay = 1.0 - probs_leave

    result = pd.DataFrame({
        "Emp_ID": scored["Emp_ID"],
        "Age": scored["Age"],
        "Rank": scored["Rank"],
        "Marital": scored["Marital_Status"],
        "Edu": scored["Education_Status"],
        "Yrs_Promo": scored["Years_Since_Promotion"],
        "Salary_MMK": scored["Monthly_Salary_MMK"],
        "Other_Inc_MMK": scored["Other_Income_MMK"],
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


def save_results_to_csv(result_df: pd.DataFrame, csv_file: Path) -> None:
    # ရှိပြီးသား CSV ရှိနေရင် Append လုပ်ပြီး duplicate Emp_ID ရှိရင် နောက်ဆုံးရလဒ်နဲ့ အစားထိုးခြင်း
    if csv_file.exists():
        existing_df = pd.read_csv(csv_file)
        combined_df = pd.concat([existing_df, result_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["Emp_ID"], keep="last")
    else:
        combined_df = result_df.copy()

    combined_df.to_csv(csv_file, index=False, encoding="utf-8-sig")
    print(f"\nResult များကို CSV ဖိုင်ထဲ သိမ်းဆည်းပြီးပါပြီ -> {csv_file}")


def prompt_int_in_range(label: str, min_val: int, max_val: int) -> int:
    while True:
        raw = input(f"{label} ({min_val}-{max_val}): ").strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
        except ValueError:
            pass
        print(f"  -> ကျေးဇူးပြု၍ {min_val} မှ {max_val} အတွင်း ကိန်းပြည့်တစ်ခု ရိုက်ထည့်ပါ။")


def prompt_float_min(label: str, min_val: float = 0.0) -> float:
    while True:
        raw = input(f"{label} (>= {min_val}): ").strip()
        try:
            val = float(raw)
            if val >= min_val:
                return val
        except ValueError:
            pass
        print(f"  -> ကျေးဇူးပြု၍ {min_val} သို့မဟုတ် ထို့ထက်ကြီးသော ဂဏန်းတစ်ခု ရိုက်ထည့်ပါ။")


def prompt_choice(label: str, choices: list[str]) -> str:
    choices_str = " / ".join(choices)
    while True:
        raw = input(f"{label} [{choices_str}]: ").strip()
        for c in choices:
            if raw.lower() == c.lower():
                return c
        print(f"  -> ကျေးဇူးပြု၍ [{choices_str}] ထဲမှ တစ်ခုကို ရွေးရိုက်ပါ။")


def prompt_rank() -> str:
    print("\nရွေးချယ်နိုင်သော ရာထူးများ:")
    for idx, r in enumerate(RANK_LIST, start=1):
        print(f"  {idx}. {r}")
    while True:
        raw = input("ရာထူး (နံပါတ် 1-14 သို့မဟုတ် ရာထူးအမည် အတိအကျ): ").strip()
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(RANK_LIST):
                return RANK_LIST[idx]
        if raw in RANK_LIST:
            return raw
        print("  -> ရာထူးရွေးချယ်မှု မမှန်ကန်ပါ၊ ပြန်ရိုက်ထည့်ပါ။")


def collect_new_employees() -> list[dict]:
    new_records = []
    print("\n==========================================")
    print("ဝန်ထမ်းအသစ် အချက်အလက်များ ထည့်သွင်းခြင်း")
    print("==========================================")

    while True:
        default_id = f"EMP{151 + len(new_records)}"
        emp_id = input(f"\nEmp_ID (Enter နှိပ်ပါက {default_id}): ").strip() or default_id

        age = prompt_int_in_range("Age (အသက်)", 18, 65)
        department = prompt_choice(
            "Department", ["M&E", "Admin", "Accounts", "Planning", "Audit", "IT_M&E", "Training", "HQ"]
        )
        rank = prompt_rank()
        tenure_years = prompt_float_min("Tenure_Years (စုစုပေါင်း လုပ်သက် နှစ်)", 0.0)
        years_since_promo = prompt_float_min(
            "Years_Since_Promotion (လက်ရှိရာထူး သို့မဟုတ် နောက်ဆုံးရာထူးတိုးပြီး နှစ်)", 0.0
        )
        other_income = prompt_int_in_range("Other_Income_MMK (အခြားဝင်ငွေ ကျပ်)", 0, 50000000)
        overtime_hrs = prompt_int_in_range("Overtime_Hours_Monthly (လစဉ် OT နာရီ)", 0, 200)
        job_sat = prompt_int_in_range("Job_Satisfaction_1to10", 1, 10)
        wlb = prompt_int_in_range("WorkLife_Balance_1to10", 1, 10)
        mgr_sup = prompt_int_in_range("Manager_Support_1to10", 1, 10)
        marital = prompt_choice("Marital_Status", ["Single", "Married", "Divorced"])
        edu = prompt_choice("Education_Status", ["Diploma", "Bachelor", "Master", "Ph.D"])
        skill_score = prompt_int_in_range("Skill_1to5 (ကျွမ်းကျင်မှု/စွမ်းဆောင်ရည်)", 1, 5)
        promo_opp = prompt_int_in_range("Promotion_Opportunity_1to10", 1, 10)
        ext_job = prompt_choice("External_Job_Availability", ["Low", "Medium", "High"])

        new_records.append({
            "Emp_ID": emp_id,
            "Age": age,
            "Department": department,
            "Rank": rank,
            "Tenure_Years": tenure_years,
            "Years_Since_Promotion": years_since_promo,
            "Other_Income_MMK": other_income,
            "Overtime_Hours_Monthly": overtime_hrs,
            "Job_Satisfaction_1to10": job_sat,
            "WorkLife_Balance_1to10": wlb,
            "Manager_Support_1to10": mgr_sup,
            "Marital_Status": marital,
            "Education_Status": edu,
            "Skill_1to5": skill_score,
            "Promotion_Opportunity_1to10": promo_opp,
            "External_Job_Availability": ext_job,
        })

        print(f"-> {emp_id} ကို စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ (စုစုပေါင်း {len(new_records)} ဦး ထည့်ပြီး)။")

        while True:
            more = input("နောက်ထပ် ဝန်ထမ်း ထပ်ထည့်ဦးမလား? (y/n): ").strip().lower()
            if more in ["y", "yes", "ဟုတ်ကဲ့", "ထည့်မယ်"]:
                break
            if more in ["n", "no", "မထည့်တော့ပါ", "မထည့်တော့ဘူး", "stop", "exit"]:
                return new_records
            print("  -> 'y' (ဆက်ထည့်မယ်) သို့မဟုတ် 'n' (မထည့်တော့ဘူး) ရိုက်ထည့်ပါ။")


if __name__ == "__main__":
    collected = collect_new_employees()
    if collected:
        new_df = pd.DataFrame(collected)
        final_result = predict_new_employees(new_df)
        print("\n==========================================================================================")
        print("ထည့်သွင်းထားသော ဝန်ထမ်းအသစ်များ၏ ခန့်မှန်းချက် ရလဒ်များ (%)")
        print("==========================================================================================")
        print(final_result.to_string(index=False))
        save_results_to_csv(final_result, RESULTS_CSV_PATH)
    else:
        print("\nဝန်ထမ်းအသစ် မထည့်သွင်းထားပါ။")