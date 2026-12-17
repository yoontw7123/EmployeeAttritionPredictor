import hashlib
from pathlib import Path
import re
import secrets
import sqlite3
import threading
from typing import Any

import av
import cv2
from insightface.app import FaceAnalysis
import joblib
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from train2m import (
    DEFAULT_ALLOWANCE_MMK,
    EXPECTED_COLUMNS,
    ID_COLUMNS,
    SALARY_SCALE as DEFAULT_SALARY_SCALE,
    compute_salary_mmk,
    enrich_compensation_features,
    normalize_rank,
    prepare_features_for_inference,
    train_attrition_model,
)

matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "attrition_model.joblib"
RESULTS_CSV_PATH = BASE_DIR / "prediction_results.csv"
LOGO_PATH = BASE_DIR / "civil_service_attrition_hr_analysis_logo.jpeg"
DB_PATH = BASE_DIR / "auth_users.db"
FACE_DIR = BASE_DIR / "face_data"
FACE_DIR.mkdir(exist_ok=True)

PBKDF2_ITERATIONS = 310_000
FACE_MATCH_THRESHOLD = 0.45
VIDEO_SAMPLES_REQUIRED = 8
VIDEO_MATCH_FRAMES_REQUIRED = 3

DEFAULT_DEPARTMENTS = [
    "M&E",
    "Admin",
    "Accounts",
    "Planning",
    "Audit",
    "IT_M&E",
    "Training",
    "HQ",
]
MARITAL_CHOICES = ["Single", "Married", "Divorced"]
EDU_CHOICES = ["Diploma", "Bachelor", "Master", "Ph.D"]
EXT_JOB_CHOICES = ["Low", "Medium", "High"]

MODEL_TYPE_OPTIONS = {
    "Random Forest (RF)": "rf",
    "XGBoost (XGB)": "xgb",
    "Ensemble (RF + XGB)": "ensemble",
}

PAGE_ITEMS = [
    ("entry", "ဝန်ထမ်းအချက်အလက်ထည့်သွင်းခြင်း"),
    ("predict", "ခန့်မှန်းခြင်း"),
    ("dashboard", "Dashboard"),
    ("train", "Train model"),
]

_FACE_APP: FaceAnalysis | None = None


# ---------------------------------------------------------------------------
# Auth, Face Recognition & WebRTC Video Scan Helpers
# ---------------------------------------------------------------------------
def _connect_auth_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            face_file TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
    if "role" not in columns:
        conn.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'employee'"
        )
    conn.commit()
    return conn


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return digest.hex(), salt.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    actual, _ = _hash_password(password, salt_hex)
    return secrets.compare_digest(actual, expected_hash)


def _lookup_user_role(username: str) -> tuple[bool, str, str]:
    clean_user = username.strip()
    if not clean_user:
        return False, "Username အရင်ထည့်သွင်းပါ။", ""

    with _connect_auth_db() as conn:
        row = conn.execute(
            "SELECT username, role FROM users WHERE username=? COLLATE NOCASE",
            (clean_user,),
        ).fetchone()
    if not row:
        return False, "ဒီ Username ကို Register လုပ်ထားခြင်း မရှိပါ။", ""
    return True, str(row[0]), str(row[1]).lower()


def _get_face_app() -> FaceAnalysis:
    global _FACE_APP
    if _FACE_APP is None:
        _FACE_APP = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        _FACE_APP.prepare(ctx_id=-1, det_size=(640, 640))
    return _FACE_APP


def _normalize_vector(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if arr.ndim != 1 or norm <= 0:
        return None
    return arr / norm


def _face_template_path(username: str) -> Path:
    key = hashlib.sha256(username.casefold().encode("utf-8")).hexdigest()[:24]
    return FACE_DIR / f"{key}.npz"


def _save_face_template(username: str, embeddings: list[np.ndarray]) -> str:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 1:
        raise ValueError("Face embedding data မမှန်ကန်ပါ။")
    mean_vec = _normalize_vector(matrix.mean(axis=0))
    if mean_vec is None:
        raise ValueError("Face template ကို တွက်ချက်၍ မရပါ။")
    tpl_path = _face_template_path(username)
    np.savez_compressed(tpl_path, embedding=mean_vec)
    return tpl_path.name


def _load_face_template(username: str) -> np.ndarray:
    tpl_path = _face_template_path(username)
    if not tpl_path.exists():
        raise RuntimeError(
            "ဒီ User အတွက် Face Template (.npz) မရှိသေးပါ။ Admin မှ Face ကို Register လုပ်ပေးပါ။"
        )
    with np.load(tpl_path, allow_pickle=False) as data:
        vec = _normalize_vector(data["embedding"])
    if vec is None:
        raise RuntimeError("သိမ်းထားသော Face Template ပျက်စီးနေပါသည်။")
    return vec


def _extract_embedding_from_bytes(image_bytes: bytes) -> tuple[np.ndarray | None, str]:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None, "ပုံရိပ်ကို ဖတ်၍ မရပါ။"

    app = _get_face_app()
    faces = app.get(frame)
    if len(faces) == 0:
        return None, "မျက်နှာကို ရှင်းလင်းစွာ မတွေ့ရှိပါ။ Camera ရှေ့တွင် မျက်နှာကို မှန်ကန်စွာ ထားပါ။"
    if len(faces) > 1:
        return None, "လူတစ်ဦးတည်းသာ Camera ရှေ့တွင် ရှိပါစေ။"

    vec = _normalize_vector(getattr(faces[0], "embedding", None))
    if vec is None:
        return None, "Face embedding vector ကို ထုတ်ယူ၍ မရပါ။"
    return vec, "OK"


class FaceVideoProcessor:
    """Browser WebRTC video processor for enrolling or verifying faces."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.mode: str = "enroll"  # "enroll" or "login"
        self.target_vec: np.ndarray | None = None
        self.embeddings: list[np.ndarray] = []
        self.matched_hits: int = 0
        self.best_sim: float = -1.0
        self.verified: bool = False
        self.last_status: str = "Align face in front of camera"

    def configure(self, mode: str, target_vec: np.ndarray | None = None) -> None:
        with self.lock:
            self.mode = mode
            self.target_vec = target_vec

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        app = _get_face_app()
        faces = app.get(img)

        with self.lock:
            if len(faces) == 1:
                x1, y1, x2, y2 = faces[0].bbox.astype(int)
                vec = _normalize_vector(getattr(faces[0], "embedding", None))
                box_color = (30, 144, 255)

                if vec is not None:
                    if self.mode == "enroll":
                        if len(self.embeddings) < VIDEO_SAMPLES_REQUIRED:
                            self.embeddings.append(vec)
                        self.last_status = f"Samples: {len(self.embeddings)}/{VIDEO_SAMPLES_REQUIRED}"
                        if len(self.embeddings) >= VIDEO_SAMPLES_REQUIRED:
                            box_color = (0, 200, 0)
                    elif self.mode == "login" and self.target_vec is not None:
                        sim = float(np.dot(self.target_vec, vec))
                        if sim > self.best_sim:
                            self.best_sim = sim
                        if sim >= FACE_MATCH_THRESHOLD:
                            self.matched_hits += 1
                            box_color = (0, 200, 0)
                            self.last_status = (
                                f"Match {sim:.3f} ({self.matched_hits}/{VIDEO_MATCH_FRAMES_REQUIRED})"
                            )
                            if self.matched_hits >= VIDEO_MATCH_FRAMES_REQUIRED:
                                self.verified = True
                        else:
                            self.matched_hits = 0
                            box_color = (0, 0, 220)
                            self.last_status = f"Sim {sim:.3f} (< {FACE_MATCH_THRESHOLD})"

                cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)
            elif len(faces) > 1:
                self.matched_hits = 0
                self.last_status = "Multiple faces detected - only 1 person"
            else:
                self.matched_hits = 0
                self.last_status = "No face detected"

            cv2.putText(
                img,
                self.last_status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def _authenticate_face_bytes(username: str, image_bytes: bytes) -> tuple[bool, str, str, float]:
    ok_user, db_user_or_err, role = _lookup_user_role(username)
    if not ok_user:
        return False, "", db_user_or_err, -1.0

    target = _load_face_template(db_user_or_err)
    cand, msg = _extract_embedding_from_bytes(image_bytes)
    if cand is None:
        return False, "", msg, -1.0

    sim = float(np.dot(target, cand))
    if sim >= FACE_MATCH_THRESHOLD:
        return True, db_user_or_err, role, sim
    return False, "", f"မျက်နှာ မကိုက်ညီပါ (Similarity: {sim:.3f} < {FACE_MATCH_THRESHOLD})။", sim


def _has_any_user() -> bool:
    with _connect_auth_db() as conn:
        row = conn.execute("SELECT 1 FROM users LIMIT 1").fetchone()
    return row is not None


def _create_user_account(
    username: str,
    password: str,
    role: str = "employee",
    face_photo_bytes: bytes | None = None,
    face_embeddings: list[np.ndarray] | None = None,
) -> tuple[bool, str]:
    clean_user = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", clean_user):
        return (
            False,
            "Username သည် အင်္ဂလိပ်အက္ခရာ၊ ဂဏန်း၊ dot၊ dash၊ underscore သာပါဝင်ပြီး 3-32 လုံး ဖြစ်ရပါမည်။",
        )
    if len(password) < 8:
        return False, "Password အနည်းဆုံး 8 လုံး ထားပါ။"

    role_clean = role.strip().lower()
    if role_clean not in {"admin", "employee"}:
        role_clean = "employee"

    embeddings_to_save: list[np.ndarray] = list(face_embeddings or [])
    if face_photo_bytes:
        vec, status_msg = _extract_embedding_from_bytes(face_photo_bytes)
        if vec is None:
            return False, f"Face Register မအောင်မြင်ပါ: {status_msg}"
        embeddings_to_save.append(vec)

    with _connect_auth_db() as conn:
        exists = conn.execute(
            "SELECT 1 FROM users WHERE username=? COLLATE NOCASE",
            (clean_user,),
        ).fetchone()
        if exists:
            return False, "ဒီ Username ရှိပြီးသားဖြစ်သည်။"

        face_filename = ""
        if embeddings_to_save:
            face_filename = _save_face_template(clean_user, embeddings_to_save)

        pw_hash, salt_hex = _hash_password(password)
        conn.execute(
            """
            INSERT INTO users (username, password_hash, password_salt, face_file, role)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_user, pw_hash, salt_hex, face_filename, role_clean),
        )
        conn.commit()

    face_note = " (Face Template သိမ်းပြီး)" if face_filename else ""
    return True, f"{clean_user} ({role_clean}) account ကို ဖန်တီးပြီးပါပြီ{face_note}။"


def _authenticate_password(username: str, password: str) -> tuple[bool, str, str]:
    clean_user = username.strip()
    if not clean_user or not password:
        return False, "", "Username နှင့် Password ထည့်သွင်းပါ။"

    with _connect_auth_db() as conn:
        row = conn.execute(
            "SELECT username, password_hash, password_salt, role FROM users WHERE username=? COLLATE NOCASE",
            (clean_user,),
        ).fetchone()

    if not row:
        return False, "", "Username သို့မဟုတ် Password မှားနေပါသည်။"

    db_user, pw_hash, salt_hex, role = row
    if _verify_password(password, salt_hex, pw_hash):
        return True, str(db_user), str(role).lower()
    return False, "", "Username သို့မဟုတ် Password မှားနေပါသည်။"


# ---------------------------------------------------------------------------
# Prediction & Schema Helpers
# ---------------------------------------------------------------------------
def decision_tier_label(leave_pct: float) -> str:
    if leave_pct >= 65.0:
        return "High Risk - ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်"
    if leave_pct >= 40.0:
        return "Medium Risk - စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်"
    return "Low Risk - ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"


def build_decision_action(
    p1: float,
    p2: float | None,
    name1: str,
    name2: str | None,
) -> tuple[float, str]:
    if p2 is None or not name2:
        tier = decision_tier_label(p1)
        return p1, f"{tier} ({name1}: {p1:.1f}%)"

    if p1 >= p2:
        higher_pct = p1
        higher_label = f"{name1} ပိုမြင့် ({p1:.1f}% vs {p2:.1f}%)"
    else:
        higher_pct = p2
        higher_label = f"{name2} ပိုမြင့် ({p2:.1f}% vs {p1:.1f}%)"

    tier = decision_tier_label(higher_pct)
    return higher_pct, f"{tier} | {higher_label}"


def _extract_estimator_importances(clf: Any, n_features: int) -> np.ndarray | None:
    if hasattr(clf, "feature_importances_"):
        arr = np.asarray(clf.feature_importances_, dtype=float)
        if arr.size == n_features:
            return arr

    if hasattr(clf, "named_estimators_"):
        collected: list[np.ndarray] = []
        for est in clf.named_estimators_.values():
            if hasattr(est, "feature_importances_"):
                arr = np.asarray(est.feature_importances_, dtype=float)
                if arr.size == n_features:
                    collected.append(arr)
        if collected:
            return np.mean(collected, axis=0)

    return None


def _get_feature_importance_map(pipeline: Any, feature_columns: list[str]) -> dict[str, float]:
    importance_map: dict[str, float] = {}
    try:
        prep = pipeline.named_steps.get("prep")
        clf = pipeline.named_steps.get("clf")
        if prep is None or clf is None:
            return importance_map

        feature_names = prep.get_feature_names_out()
        importances = _extract_estimator_importances(clf, len(feature_names))
        if importances is None:
            return importance_map

        sorted_feats = sorted(feature_columns, key=len, reverse=True)
        for full_name, imp in zip(feature_names, importances):
            raw_name = full_name.split("__", 1)[1] if "__" in full_name else full_name
            base_col = raw_name
            for feat in sorted_feats:
                if raw_name == feat or raw_name.startswith(f"{feat}_"):
                    base_col = feat
                    break
            importance_map[base_col] = importance_map.get(base_col, 0.0) + float(imp)
    except Exception:
        pass
    return importance_map


def explain_attrition_reasons(
    row: pd.Series, leave_pct: float, importance_map: dict[str, float]
) -> str:
    if leave_pct < 25.0:
        return "ထွက်နိုင်ခြေ နည်းပါးသည် (အဓိက ဖိအား/အားနည်းချက် မတွေ့ရပါ)"

    candidates: list[tuple[float, str]] = []

    if "Job_Satisfaction_1to10" in row.index:
        job_sat = float(pd.to_numeric(row.get("Job_Satisfaction_1to10", 7), errors="coerce") or 7)
        if job_sat <= 4:
            candidates.append(
                (importance_map.get("Job_Satisfaction_1to10", 0.12) + (5 - job_sat) * 0.02, "လုပ်ငန်းကျေနပ်မှု နည်းခြင်း")
            )

    if "WorkLife_Balance_1to10" in row.index:
        wlb = float(pd.to_numeric(row.get("WorkLife_Balance_1to10", 7), errors="coerce") or 7)
        if wlb <= 4:
            candidates.append(
                (importance_map.get("WorkLife_Balance_1to10", 0.10) + (5 - wlb) * 0.02, "လုပ်ငန်း/ဘဝ မျှတမှု နည်းခြင်း")
            )

    if "Manager_Support_1to10" in row.index:
        mgr_sup = float(pd.to_numeric(row.get("Manager_Support_1to10", 7), errors="coerce") or 7)
        if mgr_sup <= 4:
            candidates.append(
                (importance_map.get("Manager_Support_1to10", 0.10) + (5 - mgr_sup) * 0.02, "ကြီးကြပ်သူ ပံ့ပိုးမှု နည်းခြင်း")
            )

    if "Promotion_Opportunity_1to10" in row.index:
        promo_opp = float(pd.to_numeric(row.get("Promotion_Opportunity_1to10", 6), errors="coerce") or 6)
        if promo_opp <= 4:
            candidates.append(
                (importance_map.get("Promotion_Opportunity_1to10", 0.10) + (5 - promo_opp) * 0.02, "ရာထူးတိုး အခွင့်အလမ်း နည်းခြင်း")
            )

    if "Years_Since_Promotion" in row.index:
        yrs_promo = float(pd.to_numeric(row.get("Years_Since_Promotion", 0), errors="coerce") or 0)
        if yrs_promo >= 4:
            candidates.append(
                (
                    importance_map.get("Years_Since_Promotion", 0.10) + min(yrs_promo, 10) * 0.01,
                    f"ရာထူးတိုးမရတာ {yrs_promo:g} နှစ် ကြာခြင်း",
                )
            )

    if "Overtime_Hours_Monthly" in row.index:
        overtime = float(pd.to_numeric(row.get("Overtime_Hours_Monthly", 0), errors="coerce") or 0)
        if overtime >= 35:
            candidates.append(
                (
                    importance_map.get("Overtime_Hours_Monthly", 0.10) + min(overtime, 120) * 0.0005,
                    f"လစဉ် OT {overtime:g} နာရီ များခြင်း",
                )
            )

    if "External_Job_Availability" in row.index:
        ext_job = str(row.get("External_Job_Availability", "Medium")).strip()
        if ext_job == "High":
            candidates.append(
                (importance_map.get("External_Job_Availability", 0.10) + 0.03, "ပြင်ပအလုပ်အကိုင် အခွင့်အလမ်း များနေခြင်း")
            )

    if "Total_Income_MMK" in row.index:
        total_inc = float(pd.to_numeric(row.get("Total_Income_MMK", 0), errors="coerce") or 0)
        if 0 < total_inc < 380000:
            candidates.append(
                (importance_map.get("Total_Income_MMK", 0.08) + 0.02, "စုစုပေါင်းဝင်ငွေ နည်းနေခြင်း")
            )

    if "Tenure_Years" in row.index:
        tenure = float(pd.to_numeric(row.get("Tenure_Years", 0), errors="coerce") or 0)
        if tenure <= 2 and leave_pct >= 40.0:
            candidates.append(
                (importance_map.get("Tenure_Years", 0.07) + 0.01, "လုပ်သက်နုနယ်သေးခြင်း")
            )

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_reasons = [reason for _, reason in candidates[:3]]
    if top_reasons:
        return "၊ ".join(top_reasons)

    ranked_cols = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)
    top_cols = [col for col, _ in ranked_cols[:2]]
    if top_cols:
        return f"Model ၏ အဓိက သက်ရောက်မှုရှိသော အချက်များ ({'၊ '.join(top_cols)})"
    return "ထွက်နိုင်ခြေ သင့်တင့်/ရှိနေသည် (စာရင်းအင်း ခန့်မှန်းချက်အရ)"


def validate_and_load_training_csv_from_df(raw_df: pd.DataFrame) -> tuple[bool, pd.DataFrame | None, list[str]]:
    issues: list[str] = []

    if raw_df.empty:
        return False, None, ["CSV ဖိုင်ထဲတွင် data row များ မရှိပါ။"]

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "Attrition" not in df.columns and len(df.columns) == len(EXPECTED_COLUMNS):
        issues.append(
            "CSV တွင် column header များ မပါဝင်ပါ။ ပထမဆုံး row တွင် column အမည်များ ထည့်သွင်းပါ။"
        )
        return False, None, issues

    if "Attrition" not in df.columns:
        return False, None, ["ဒီ CSV မှာ Attrition target column မပါတဲ့အတွက် Train လို့ မရပါ"]

    attr_vals = df["Attrition"].astype(str).str.strip()
    bad_attr = sorted({v for v in attr_vals if v not in {"Yes", "No"}})
    if bad_attr:
        issues.append(
            f"'Attrition' column တွင် 'Yes' နှင့် 'No' သာ ရှိရပါမည်။ တွေ့ရှိသော တန်ဖိုးများ: {bad_attr}"
        )
    else:
        df["Attrition"] = attr_vals

    if "Rank" in df.columns:
        df["Rank"] = df["Rank"].map(normalize_rank)
    if "Department" in df.columns:
        df["Department"] = df["Department"].astype(str).str.strip()

    feature_candidates = [c for c in df.columns if c != "Attrition" and c not in ID_COLUMNS]
    if not feature_candidates:
        issues.append("Train လုပ်ရန် feature column အနည်းဆုံး ၁ ခု ပါဝင်ရပါမည်။")

    if issues:
        return False, None, issues

    return True, df, []


def _default_schema() -> tuple[str, list[str], dict[str, dict[str, Any]]]:
    cols = [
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
    ]
    schema: dict[str, dict[str, Any]] = {
        "Age": {"type": "numeric", "is_int": True, "min": 18, "max": 65, "default": 35},
        "Department": {"type": "categorical", "choices": list(DEFAULT_DEPARTMENTS), "default": "Accounts"},
        "Rank": {"type": "categorical", "choices": list(DEFAULT_SALARY_SCALE.keys()), "default": list(DEFAULT_SALARY_SCALE.keys())[0]},
        "Tenure_Years": {"type": "numeric", "is_int": False, "min": 0.0, "max": 45.0, "default": 7.45},
        "Years_Since_Promotion": {"type": "numeric", "is_int": False, "min": 0.0, "max": 30.0, "default": 3.2},
        "Monthly_Salary_MMK": {"type": "numeric", "is_int": True, "min": 0, "max": 50000000, "default": 279000},
        "Allowance_MMK": {"type": "numeric", "is_int": True, "min": 0, "max": 50000000, "default": 90000},
        "Other_Income_MMK": {"type": "numeric", "is_int": True, "min": 0, "max": 50000000, "default": 27500},
        "Overtime_Hours_Monthly": {"type": "numeric", "is_int": True, "min": 0, "max": 200, "default": 14},
        "Job_Satisfaction_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 6},
        "WorkLife_Balance_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 6},
        "Manager_Support_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 6},
        "Marital_Status": {"type": "categorical", "choices": MARITAL_CHOICES, "default": "Married"},
        "Education_Status": {"type": "categorical", "choices": EDU_CHOICES, "default": "Bachelor"},
        "Skill_1to5": {"type": "numeric", "is_int": True, "min": 1, "max": 5, "default": 3},
        "Promotion_Opportunity_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 6},
        "External_Job_Availability": {"type": "categorical", "choices": EXT_JOB_CHOICES, "default": "Medium"},
    }
    return "Emp_ID", cols, schema


def _load_artifact_dict(artifact: dict[str, Any], name: str, path_str: str) -> dict[str, Any]:
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid model artifact format.")
    return {
        "path": path_str,
        "name": name,
        "pipeline": artifact["pipeline"],
        "model_type": str(artifact.get("model_type", "rf")).upper(),
        "feature_columns": list(artifact.get("feature_columns", [])),
        "feature_schema": dict(artifact.get("feature_schema", {})),
        "id_column": str(artifact.get("id_column", "Emp_ID")),
        "salary_scale": dict(artifact.get("salary_scale", DEFAULT_SALARY_SCALE)),
        "departments": list(artifact.get("departments", [])),
        "ranks": list(artifact.get("ranks", [])),
    }


def _apply_schema_from_record(rec: dict[str, Any]) -> None:
    feat_cols = list(rec.get("feature_columns", []))
    feat_schema = dict(rec.get("feature_schema", {}))
    id_col = str(rec.get("id_column", "Emp_ID"))

    depts = list(rec.get("departments") or st.session_state.departments_list or DEFAULT_DEPARTMENTS)
    ranks = list(rec.get("ranks") or st.session_state.ranks_list or DEFAULT_SALARY_SCALE.keys())

    if rec.get("salary_scale"):
        st.session_state.salary_scale = dict(rec["salary_scale"])
    st.session_state.departments_list = depts
    st.session_state.ranks_list = ranks

    if not feat_cols:
        id_col, feat_cols, norm_schema = _default_schema()
    else:
        norm_schema = {}
        for col in feat_cols:
            meta = dict(feat_schema.get(col, {}))
            if not meta.get("type"):
                meta = {"type": "numeric", "is_int": False, "default": 0}
            if meta.get("type") == "categorical":
                choices = list(meta.get("choices", []))
                if col == "Department" and not choices:
                    choices = list(depts)
                elif col == "Rank" and not choices:
                    choices = list(ranks)
                meta["choices"] = choices
                if not meta.get("default") and choices:
                    meta["default"] = choices[0]
            norm_schema[col] = meta

    st.session_state.active_id_column = id_col
    st.session_state.active_feature_columns = feat_cols
    st.session_state.active_feature_schema = norm_schema
    st.session_state.form_reset_nonce += 1


def _init_state() -> None:
    _connect_auth_db().close()

    if "initialized" in st.session_state:
        return

    st.session_state.initialized = True
    st.session_state.logged_in_user = None
    st.session_state.user_role = None
    st.session_state.active_page = "entry"
    st.session_state.form_reset_nonce = 0
    st.session_state.salary_scale = dict(DEFAULT_SALARY_SCALE)
    st.session_state.departments_list = list(DEFAULT_DEPARTMENTS)
    st.session_state.ranks_list = list(DEFAULT_SALARY_SCALE.keys())
    st.session_state.artifacts = {}
    st.session_state.queued_records = []
    st.session_state.last_scored_df = pd.DataFrame()
    st.session_state.train_log = ""
    st.session_state.train_metrics = None
    st.session_state.validated_train_df = None
    st.session_state.scanned_video_embeddings = []

    id_col, cols, schema = _default_schema()
    st.session_state.active_id_column = id_col
    st.session_state.active_feature_columns = cols
    st.session_state.active_feature_schema = schema

    joblib_files = sorted(BASE_DIR.glob("*.joblib"))
    for p in joblib_files:
        try:
            art = joblib.load(p)
            st.session_state.artifacts[p.name] = _load_artifact_dict(art, p.name, str(p))
        except Exception:
            pass

    default_m1 = DEFAULT_MODEL_PATH.name if DEFAULT_MODEL_PATH.exists() else (joblib_files[0].name if joblib_files else "")
    default_m2 = ""
    for f in joblib_files:
        if f.name != default_m1:
            default_m2 = f.name
            break

    st.session_state.model_1_name = default_m1
    st.session_state.model_2_name = default_m2

    if default_m1 and default_m1 in st.session_state.artifacts:
        _apply_schema_from_record(st.session_state.artifacts[default_m1])


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }
        button[kind="primary"],
        div.stButton > button[kind="primary"],
        div[data-testid="stBaseButton-primary"] > button,
        button[data-testid="stBaseButton-primary"] {
            background-color: #1e3a8a !important;
            border-color: #16235a !important;
            color: #ffffff !important;
        }
        button[kind="primary"]:hover,
        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stBaseButton-primary"] > button:hover,
        button[data-testid="stBaseButton-primary"]:hover {
            background-color: #16235a !important;
            border-color: #0f172a !important;
            color: #ffffff !important;
        }
        button[kind="secondary"],
        div.stButton > button[kind="secondary"],
        div[data-testid="stBaseButton-secondary"] > button,
        button[data-testid="stBaseButton-secondary"] {
            background-color: #f8fafc !important;
            border-color: #cbd5e1 !important;
            color: #16235a !important;
        }
        .eap-title-main {
            font-size: 1.35rem;
            font-weight: 700;
            color: #16235a;
            line-height: 1.3;
        }
        .eap-title-sub {
            font-size: 0.85rem;
            color: #64748b;
        }
        .eap-status-pill {
            background-color: #ecfdf5;
            color: #15803d;
            border: 1px solid #86efac;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .eap-status-pill-warn {
            background-color: #fef2f2;
            color: #b91c1c;
            border: 1px solid #fca5a5;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .eap-user-badge {
            background-color: #eff6ff;
            color: #1e3a8a;
            border: 1px solid #bfdbfe;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .eap-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .eap-card-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 4px;
        }
        .eap-card-sub {
            font-size: 0.84rem;
            color: #64748b;
            margin-bottom: 12px;
        }
        .eap-subcard {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px;
            height: 100%;
        }
        .eap-kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .eap-kpi-label {
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .eap-kpi-val-blue { font-size: 1.7rem; font-weight: 800; color: #1d4ed8; }
        .eap-kpi-val-red { font-size: 1.7rem; font-weight: 800; color: #dc2626; }
        .eap-kpi-val-amber { font-size: 1.7rem; font-weight: 800; color: #d97706; }
        .eap-kpi-val-green { font-size: 1.7rem; font-weight: 800; color: #16a34a; }
        .eap-kpi-val-slate { font-size: 1.7rem; font-weight: 800; color: #334155; }
        .eap-schema-note {
            background-color: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1e3a8a;
            border-radius: 8px;
            padding: 10px 12px;
            font-size: 0.83rem;
            margin-top: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


RTC_CONFIGURATION = {
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
}


def _resolve_valid_role(role: str | None) -> str | None:
    if not role:
        return None
    normalized = role.strip().lower()
    if normalized in {"admin", "employee"}:
        return normalized
    return None


@st.fragment
def _live_face_login_fragment(db_user: str, role: str, target_vec: np.ndarray) -> None:
    ctx = webrtc_streamer(
        key=f"face-login-webrtc-{db_user}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=FaceVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if ctx.video_processor:
        ctx.video_processor.configure(mode="login", target_vec=target_vec)
        with ctx.video_processor.lock:
            verified = ctx.video_processor.verified
            best_sim = ctx.video_processor.best_sim
            last_msg = ctx.video_processor.last_status

        st.caption(f"Live status: {last_msg} | Best similarity: {best_sim:.3f}")
        if verified or st.button(
            "✅ Verify Live Match & Sign In",
            type="primary",
            use_container_width=True,
            key="btn_webrtc_verify_login",
        ):
            if verified:
                st.session_state.logged_in_user = db_user
                st.session_state.user_role = role
                st.session_state.active_page = "admin" if role == "admin" else "entry"
                st.session_state.snapshot_face_login_enabled = False
                st.success(f"Live Face Login အောင်မြင်ပါသည် (Best Similarity: {best_sim:.3f})")
                st.rerun()
            else:
                st.error(f"မျက်နှာ မကိုက်ညီသေးပါ (Best Similarity: {best_sim:.3f} | {last_msg})")


def _render_login_page() -> None:
    st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
    _, center_col, _ = st.columns([2.0, 6.0, 2.0])

    with center_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=64)

        st.markdown(
            """
            <div class="eap-title-main">Secure Sign In | Employee Attrition Analytics</div>
            <div class="eap-title-sub">Password သို့မဟုတ် Face Recognition (WebRTC Live Video / Snapshot) ဖြင့် ဝင်ရောက်နိုင်ပါသည်</div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")

        if not _has_any_user():
            st.warning(
                "Database (`auth_users.db`) ထဲတွင် User account မရှိသေးပါ။ ပထမဆုံး Administrator account တစ်ခု ဖန်တီးပါ။"
            )
            init_user = st.text_input("Initial Admin Username", value="admin", key="init_admin_user")
            init_pw = st.text_input("Password (at least 8 chars)", type="password", key="init_admin_pw")
            init_pw2 = st.text_input("Confirm Password", type="password", key="init_admin_pw2")

            st.caption("Initial Admin Face Register (WebRTC Live Video):")
            init_ctx = webrtc_streamer(
                key="init-admin-webrtc",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=FaceVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            if init_ctx.video_processor:
                init_ctx.video_processor.configure(mode="enroll")
                if st.button("Save Scanned Video Samples", key="init_save_vid_btn"):
                    with init_ctx.video_processor.lock:
                        collected = list(init_ctx.video_processor.embeddings)
                    if collected:
                        st.session_state.scanned_video_embeddings = collected
                        st.success(f"Video Face Samples {len(collected)} ခု သိမ်းဆည်းပြီးပါပြီ။")
                    else:
                        st.warning("မျက်နှာ sample မရရှိသေးပါ။ Camera ရှေ့တွင် မျက်နှာကို ထားပါ။")

            if st.session_state.scanned_video_embeddings:
                st.info(
                    f"Video Face Samples: {len(st.session_state.scanned_video_embeddings)} ခု အသင့်ရှိပါသည်"
                )

            init_snap = st.camera_input("သို့မဟုတ် Snapshot ရိုက်ယူပါ", key="init_admin_cam")

            if st.button("Create Admin Account", type="primary", use_container_width=True, key="init_create_btn"):
                if init_pw != init_pw2:
                    st.error("Password နှစ်ခု တူညီရပါမည်။")
                else:
                    snap_bytes = init_snap.getvalue() if init_snap is not None else None
                    vid_embs = st.session_state.scanned_video_embeddings
                    ok, msg = _create_user_account(
                        init_user,
                        init_pw,
                        role="admin",
                        face_photo_bytes=snap_bytes,
                        face_embeddings=vid_embs,
                    )
                    if ok:
                        st.session_state.scanned_video_embeddings = []
                        st.success(msg + " အောက်ပါ Login form မှ ဝင်ရောက်နိုင်ပါပြီ။")
                        st.rerun()
                    else:
                        st.error(msg)
            st.divider()

        login_tab_pw, login_tab_face = st.tabs(["🔑 Password Login", "🎥 Face Recognition Login"])

        with login_tab_pw:
            with st.form("login_form"):
                username_val = st.text_input("Username")
                password_val = st.text_input("Password", type="password")
                login_submit = st.form_submit_button("SIGN IN WITH PASSWORD", type="primary", use_container_width=True)

            if login_submit:
                ok, auth_user, role = _authenticate_password(username_val, password_val)
                valid_role = _resolve_valid_role(role)
                if ok and valid_role:
                    st.session_state.logged_in_user = auth_user
                    st.session_state.user_role = valid_role
                    st.session_state.active_page = "admin" if valid_role == "admin" else "entry"
                    st.rerun()
                elif ok and not valid_role:
                    st.error("Access denied: this account has no valid role.")
                else:
                    st.error(role)

        with login_tab_face:
            if "face_login_mode" not in st.session_state:
                st.session_state.face_login_mode = "Snapshot"
            if "snapshot_face_login_enabled" not in st.session_state:
                st.session_state.snapshot_face_login_enabled = False

            face_user = st.text_input(
                "Username for Face Recognition",
                key="face_login_username",
            )

            st.caption("Face Recognition Mode ရွေးချယ်ပါ-")
            mode_cols = st.columns(2)
            is_snap_mode = st.session_state.face_login_mode == "Snapshot"
            is_vid_mode = st.session_state.face_login_mode == "Video Scan"

            if mode_cols[0].button(
                "📷 Snapshot",
                type="primary" if is_snap_mode else "secondary",
                use_container_width=True,
                key="btn_mode_snap",
            ):
                st.session_state.face_login_mode = "Snapshot"
                st.session_state.snapshot_face_login_enabled = False
                st.rerun()

            if mode_cols[1].button(
                "🎥 Video Scan (WebRTC)",
                type="primary" if is_vid_mode else "secondary",
                use_container_width=True,
                key="btn_mode_video",
            ):
                st.session_state.face_login_mode = "Video Scan"
                st.session_state.snapshot_face_login_enabled = False
                st.rerun()

            cam_on = st.session_state.snapshot_face_login_enabled
            status_text = "🟢 Camera: ON" if cam_on else "⚪ Camera: OFF"
            toggle_label = "Turn OFF Camera" if cam_on else "Turn ON Camera"

            t_cols = st.columns([2.0, 2.0])
            t_cols[0].markdown(f"**{status_text}**")
            if t_cols[1].button(toggle_label, key="btn_toggle_face_login_cam", use_container_width=True):
                st.session_state.snapshot_face_login_enabled = not cam_on
                st.rerun()

            if is_vid_mode:
                if cam_on:
                    ok_user, db_user_or_err, role = _lookup_user_role(face_user)
                    valid_role = _resolve_valid_role(role)
                    if not ok_user:
                        st.warning(db_user_or_err)
                    elif not valid_role:
                        st.error("Access denied: this face has no valid role.")
                    else:
                        try:
                            target_vec = _load_face_template(db_user_or_err)
                            _live_face_login_fragment(db_user_or_err, valid_role, target_vec)
                        except Exception as exc:
                            st.error(str(exc))
                else:
                    st.info(
                        "Video Scan ပိတ်ထားပါသည်။ Live verify စတင်ရန် Username ထည့်ပြီး 'Turn ON Camera' ကို နှိပ်ပါ။"
                    )
            else:
                if cam_on:
                    face_snap = st.camera_input(
                        "Snapshot for Face Login",
                        key="face_login_snap",
                    )
                    if st.button(
                        "📷 Verify Face & Sign In",
                        type="primary",
                        use_container_width=True,
                        key="btn_snap_login",
                    ):
                        if face_snap is None:
                            st.warning("အရင်ဆုံး 'Take Photo' နှိပ်၍ မျက်နှာပုံ ရိုက်ယူပါ။")
                        else:
                            try:
                                with st.spinner("Face embedding နှိုင်းယှဉ်စစ်ဆေးနေပါသည်..."):
                                    ok, auth_user, role, sim = _authenticate_face_bytes(
                                        face_user,
                                        face_snap.getvalue(),
                                    )
                                if ok:
                                    st.session_state.logged_in_user = auth_user
                                    st.session_state.user_role = role
                                    st.session_state.active_page = (
                                        "admin" if role == "admin" else "entry"
                                    )
                                    st.session_state.snapshot_face_login_enabled = False
                                    st.success(
                                        f"Face Login အောင်မြင်ပါသည် (Similarity: {sim:.3f})"
                                    )
                                    st.rerun()
                                else:
                                    st.error(role)
                            except Exception as exc:
                                st.error(str(exc))
                else:
                    st.info(
                        "Camera ပိတ်ထားပါသည်။ Snapshot ဖြင့် ဝင်ရောက်လိုပါက 'Turn ON Camera' ကို နှိပ်ပါ။"
                    )


def _render_header() -> None:
    m1 = st.session_state.model_1_name
    m2 = st.session_state.model_2_name
    active_names = [n for n in [m1, m2] if n and n != "(None)"]
    user_name = st.session_state.logged_in_user or "Guest"
    user_role = (st.session_state.user_role or "employee").upper()

    st.markdown("<div style='height: 36px;'></div>", unsafe_allow_html=True)

    col_logo, col_title, col_user, col_status = st.columns([0.8, 5.2, 2.2, 2.8], vertical_alignment="center")

    with col_logo:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=52)

    with col_title:
        st.markdown(
            """
            <div class="eap-title-main">ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းခြင်းနှင့် ထိန်းသိမ်းမှု အကြံပြုစနစ်</div>
            <div class="eap-title-sub">Employee Attrition Predictor (EAP)</div>
            """,
            unsafe_allow_html=True,
        )

    with col_user:
        u_cols = st.columns([1.6, 1.0])
        with u_cols[0]:
            st.markdown(
                f'<div class="eap-user-badge">👤 {user_name} ({user_role})</div>',
                unsafe_allow_html=True,
            )
        with u_cols[1]:
            if st.button("Logout", key="btn_logout", use_container_width=True):
                st.session_state.logged_in_user = None
                st.session_state.user_role = None
                st.session_state.scanned_video_embeddings = []
                st.rerun()

    with col_status:
        if not active_names:
            st.markdown(
                '<div style="text-align:right;"><span class="eap-status-pill-warn">No Model Loaded</span></div>',
                unsafe_allow_html=True,
            )
        elif len(active_names) == 1:
            st.markdown(
                f'<div style="text-align:right;"><span class="eap-status-pill">✓ Active Model: {active_names[0]}</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="text-align:right;"><span class="eap-status-pill">✓ Active Models (2): {active_names[0]} vs {active_names[1]}</span></div>',
                unsafe_allow_html=True,
            )

    nav_items = list(PAGE_ITEMS)
    if st.session_state.user_role == "admin":
        nav_items.append(("admin", "Admin & Accounts"))

    nav_cols = st.columns(len(nav_items))
    for idx, (page_key, label) in enumerate(nav_items):
        is_current = st.session_state.active_page == page_key
        btn_type = "primary" if is_current else "secondary"
        if nav_cols[idx].button(label, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
            st.session_state.active_page = page_key
            st.rerun()

    st.divider()


def _render_admin_page() -> None:
    if st.session_state.user_role != "admin":
        st.error("Administrator permission လိုအပ်ပါသည်။")
        return

    st.markdown(
        """
        <div class="eap-card">
            <div class="eap-card-title">Administrator Console — User & Employee Accounts</div>
            <div class="eap-card-sub">Account ဖွင့်ရာတွင် WebRTC Video Scan သို့မဟုတ် Snapshot ဖြင့် Face Embedding Template ကို သိမ်းဆည်းနိုင်ပါသည်။</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.2, 1.0])

    with left_col:
        st.markdown('<div class="eap-subcard"><div class="eap-card-title">+ Create New Account & Register Face</div>', unsafe_allow_html=True)

        new_user = st.text_input("Username (3-32 chars: A-Z, a-z, 0-9, _, -, .)", key="adm_new_user")
        new_role = st.selectbox("Role", options=["employee", "admin"], index=0, key="adm_new_role")
        new_pw = st.text_input("Password (at least 8 characters)", type="password", key="adm_new_pw")
        new_pw_conf = st.text_input("Confirm Password", type="password", key="adm_new_pw_conf")

        st.caption("WebRTC Live Video Scan (Optional if using Snapshot):")
        adm_ctx = webrtc_streamer(
            key="admin-enroll-webrtc",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=FaceVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if adm_ctx.video_processor:
            adm_ctx.video_processor.configure(mode="enroll")
            if st.button("Save Scanned Video Samples", key="adm_save_vid_btn"):
                with adm_ctx.video_processor.lock:
                    collected = list(adm_ctx.video_processor.embeddings)
                if collected:
                    st.session_state.scanned_video_embeddings = collected
                    st.success(f"Video Face Samples {len(collected)} ခု သိမ်းဆည်းပြီးပါပြီ။")
                else:
                    st.warning("မျက်နှာ sample မရရှိသေးပါ။ Camera ရှေ့တွင် မျက်နှာကို ထားပါ။")

        scanned_count = len(st.session_state.scanned_video_embeddings)
        if scanned_count > 0:
            st.info(f"Video Face Samples: {scanned_count} ခု အသင့်ရှိပါသည်")
        else:
            st.caption("Video Scan ဖွင့်၍ မျက်နှာကို ဖတ်နိုင်သလို အောက်ပါ Snapshot ကိုလည်း သုံးနိုင်ပါသည်")

        cam_snap = st.camera_input("Face Snapshot (Optional if Video Scanned)", key="adm_face_snap")

        if st.button("CREATE ACCOUNT & SAVE FACE TEMPLATE", type="primary", use_container_width=True, key="adm_create_btn"):
            if new_pw != new_pw_conf:
                st.error("Password နှစ်ခု တူညီရပါမည်။")
            else:
                snap_bytes = cam_snap.getvalue() if cam_snap is not None else None
                vid_embs = st.session_state.scanned_video_embeddings
                ok, msg = _create_user_account(
                    new_user,
                    new_pw,
                    role=new_role,
                    face_photo_bytes=snap_bytes,
                    face_embeddings=vid_embs,
                )
                if ok:
                    st.session_state.scanned_video_embeddings = []
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="eap-subcard"><div class="eap-card-title">Registered Users</div>', unsafe_allow_html=True)
        with _connect_auth_db() as conn:
            users_df = pd.read_sql_query(
                "SELECT username, role, face_file, created_at FROM users ORDER BY username",
                conn,
            )
        st.dataframe(users_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)


def _append_record(record: dict[str, Any]) -> None:
    st.session_state.queued_records.append(record)


def _render_entry_page() -> None:
    st.markdown(
        """
        <div class="eap-card">
            <div class="eap-card-title">📄 ရှိပြီးသား ဝန်ထမ်း CSV ဖိုင် Upload လုပ်၍ စာရင်းထဲ ထည့်သွင်းခြင်း</div>
            <div class="eap-card-sub">Batch Import (CSV Schema)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    csv_cols = st.columns([4.5, 1.5], vertical_alignment="center")
    with csv_cols[0]:
        uploaded_csv = st.file_uploader(
            "CSV ဖိုင် ရွေးချယ်ရန်",
            type=["csv"],
            key=f"entry_csv_uploader_{st.session_state.form_reset_nonce}",
            label_visibility="collapsed",
        )
    with csv_cols[1]:
        import_clicked = st.button("⇒ CSV မှ ဝန်ထမ်းများ ထည့်မည်", type="primary", use_container_width=True)

    if import_clicked:
        if uploaded_csv is None:
            st.error("အရင်ဆုံး CSV ဖိုင်ကို ရွေးချယ်ပါ။")
        else:
            try:
                df = pd.read_csv(uploaded_csv)
                df.columns = [str(c).strip() for c in df.columns]
                feat_cols = st.session_state.active_feature_columns
                schema = st.session_state.active_feature_schema
                id_col = st.session_state.active_id_column

                missing = [c for c in feat_cols if c not in df.columns]
                if missing:
                    st.error(f"လက်ရှိ Model ၏ feature column များထဲမှ အောက်ပါ column များ CSV တွင် မပါဝင်ပါ:\n{missing}")
                else:
                    added = 0
                    for _, row in df.iterrows():
                        emp_id = ""
                        if id_col in df.columns:
                            emp_id = str(row.get(id_col, "")).strip()
                        elif "Emp_ID" in df.columns:
                            emp_id = str(row.get("Emp_ID", "")).strip()
                        if not emp_id:
                            emp_id = f"EMP{151 + len(st.session_state.queued_records)}"

                        rec: dict[str, Any] = {id_col: emp_id, "Emp_ID": emp_id}
                        for col in feat_cols:
                            meta = schema.get(col, {"type": "numeric", "default": 0})
                            val = row.get(col)
                            if meta.get("type") == "categorical":
                                s_val = "" if pd.isna(val) else str(val).strip()
                                if col == "Rank":
                                    s_val = normalize_rank(s_val)
                                rec[col] = s_val
                            else:
                                n_val = pd.to_numeric(val, errors="coerce")
                                if pd.isna(n_val):
                                    n_val = float(meta.get("default", 0) or 0)
                                rec[col] = (
                                    int(round(float(n_val)))
                                    if bool(meta.get("is_int", False))
                                    else float(n_val)
                                )
                        _append_record(rec)
                        added += 1

                    st.success(f"ဝန်ထမ်း {added} ဦးကို Queue စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ။")
            except Exception as exc:
                st.error(f"CSV Import မအောင်မြင်ပါ: {exc}")

    st.markdown(
        """
        <div class="eap-card" style="margin-top: 14px;">
            <div class="eap-card-title">ဝန်ထမ်း အချက်အလက် Form (Model ၏ Feature Schema အတိုင်း အလိုအလျောက် ပြောင်းလဲသည်)</div>
            <div class="eap-card-sub">တစ်ဦးချင်းစီ၏ ဝန်ထမ်းအချက်အလက်များကို ဖြည့်သွင်း၍ ခန့်မှန်းစာရင်း (Queue) ထဲသို့ ထည့်သွင်းနိုင်ပါသည်။</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    act_cols = st.columns([1.4, 1.2, 1.8, 5.6])
    add_btn = act_cols[0].button("+ စာရင်းထဲ ထည့်မည်", type="primary", use_container_width=True)
    clear_btn = act_cols[1].button("✕ Clear Form", use_container_width=True)
    go_pred_btn = act_cols[2].button("ခန့်မှန်းခြင်း Tab သို့ သွားမည် →", use_container_width=True)

    if clear_btn:
        st.session_state.form_reset_nonce += 1
        st.rerun()

    if go_pred_btn:
        st.session_state.active_page = "predict"
        st.rerun()

    nonce = st.session_state.form_reset_nonce
    id_col = st.session_state.active_id_column
    feat_cols = st.session_state.active_feature_columns
    schema = st.session_state.active_feature_schema

    comp_keys = {
        "Tenure_Years",
        "Years_Since_Promotion",
        "Monthly_Salary_MMK",
        "Allowance_MMK",
        "Other_Income_MMK",
        "Overtime_Hours_Monthly",
    }
    eng_keys = {
        "Job_Satisfaction_1to10",
        "WorkLife_Balance_1to10",
        "Manager_Support_1to10",
        "Promotion_Opportunity_1to10",
        "Skill_1to5",
        "External_Job_Availability",
    }

    grp_identity: list[str] = []
    grp_comp: list[str] = []
    grp_eng: list[str] = []

    for col in feat_cols:
        if col in comp_keys:
            grp_comp.append(col)
        elif col in eng_keys:
            grp_eng.append(col)
        else:
            grp_identity.append(col)

    if not grp_comp and feat_cols:
        grp_comp = feat_cols[len(feat_cols) // 3 : (2 * len(feat_cols)) // 3]
    if not grp_eng and feat_cols:
        grp_eng = feat_cols[(2 * len(feat_cols)) // 3 :]

    c1, c2, c3 = st.columns(3)
    widget_values: dict[str, Any] = {}

    def render_field(col: str, container: Any) -> Any:
        meta = schema.get(col, {"type": "numeric", "default": 0})
        ftype = meta.get("type", "numeric")
        w_key = f"dyn_{nonce}_{col}"

        if ftype == "categorical":
            choices = list(meta.get("choices", []))
            if not choices:
                choices = ["N/A"]
            default_val = str(meta.get("default", choices[0]))
            idx = choices.index(default_val) if default_val in choices else 0
            return container.selectbox(col, options=choices, index=idx, key=w_key)

        is_int = bool(meta.get("is_int", False))
        default_raw = meta.get("default", 0)
        try:
            default_num = int(round(float(default_raw))) if is_int else float(default_raw)
        except Exception:
            default_num = 0

        if is_int:
            val = container.number_input(col, value=int(default_num), step=1, key=w_key)
        else:
            val = container.number_input(col, value=float(default_num), step=0.1, format="%.2f", key=w_key)

        if "1to10" in col:
            container.caption("Scale: 1 (Low) to 10 (High)")
        return val

    with c1:
        st.markdown('<div class="eap-subcard"><div class="eap-card-title">🪪 Identity & Role</div>', unsafe_allow_html=True)
        emp_id_input = st.text_input(
            f"{id_col} (ID)",
            value=f"EMP{151 + len(st.session_state.queued_records)}",
            key=f"dyn_{nonce}_emp_id",
        )
        for col in grp_identity:
            widget_values[col] = render_field(col, st)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="eap-subcard"><div class="eap-card-title">💰 Tenure & Compensation</div>', unsafe_allow_html=True)
        for col in grp_comp:
            widget_values[col] = render_field(col, st)
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="eap-subcard"><div class="eap-card-title">🙂 Engagement & Support</div>', unsafe_allow_html=True)
        for col in grp_eng:
            widget_values[col] = render_field(col, st)
        active_m1_label = st.session_state.model_1_name or "Default Schema"
        st.markdown(
            f'<div class="eap-schema-note">ⓘ Model 1 ({active_m1_label}) ၏ {len(feat_cols)} Feature Schema နှင့် ကိုက်ညီအောင် အလိုအလျောက် စစ်ဆေးပေးပါသည်။</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if add_btn:
        emp_id = (emp_id_input or "").strip() or f"EMP{151 + len(st.session_state.queued_records)}"
        record: dict[str, Any] = {id_col: emp_id, "Emp_ID": emp_id}
        for col in feat_cols:
            meta = schema.get(col, {"type": "numeric", "default": 0})
            val = widget_values.get(col, meta.get("default", 0))
            if meta.get("type") == "categorical":
                s_val = str(val).strip()
                if col == "Rank":
                    s_val = normalize_rank(s_val)
                record[col] = s_val
            else:
                record[col] = int(round(float(val))) if bool(meta.get("is_int", False)) else float(val)

        if "Rank" in record and "Monthly_Salary_MMK" not in record:
            yrs_p = float(record.get("Years_Since_Promotion", 0.0) or 0.0)
            record["Monthly_Salary_MMK"] = compute_salary_mmk(
                str(record["Rank"]),
                yrs_p,
                salary_scale=st.session_state.salary_scale,
                fallback_salary=0,
            )

        _append_record(record)
        st.success(f"{emp_id} ကို Queue စာရင်းထဲ ထည့်သွင်းပြီးပါပြီ။")


def _get_available_model_names() -> list[str]:
    names = [p.name for p in sorted(BASE_DIR.glob("*.joblib"))]
    for extra in st.session_state.artifacts:
        if extra not in names:
            names.append(extra)
    return names


def _render_predict_page() -> None:
    model_names = _get_available_model_names()

    st.markdown(
        """
        <div class="eap-card">
            <div class="eap-card-title">ခန့်မှန်းရန် Model ရွေးချယ်ခြင်း (အများဆုံး Model ၂ ခု နှိုင်းယှဉ်နိုင်သည်)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m_cols = st.columns([3.2, 1.3, 3.2, 1.3, 1.4], vertical_alignment="bottom")
    with m_cols[0]:
        m1_options = [""] + model_names
        m1_idx = m1_options.index(st.session_state.model_1_name) if st.session_state.model_1_name in m1_options else 0
        chosen_m1 = st.selectbox("Model 1", options=m1_options, index=m1_idx, key="sel_m1")
    with m_cols[1]:
        up1 = st.file_uploader("Upload 1", type=["joblib"], key="up_m1", label_visibility="collapsed")
    with m_cols[2]:
        m2_options = ["(None)"] + model_names
        m2_idx = m2_options.index(st.session_state.model_2_name) if st.session_state.model_2_name in m2_options else 0
        chosen_m2 = st.selectbox("Model 2 (Optional)", options=m2_options, index=m2_idx, key="sel_m2")
    with m_cols[3]:
        up2 = st.file_uploader("Upload 2", type=["joblib"], key="up_m2", label_visibility="collapsed")
    with m_cols[4]:
        if st.button("↻ Refresh List", use_container_width=True):
            st.rerun()

    if up1 is not None:
        try:
            art = joblib.load(up1)
            rec = _load_artifact_dict(art, up1.name, up1.name)
            st.session_state.artifacts[up1.name] = rec
            st.session_state.model_1_name = up1.name
            _apply_schema_from_record(rec)
            st.rerun()
        except Exception as exc:
            st.error(f"Model 1 ဖတ်မရပါ: {exc}")

    if up2 is not None:
        try:
            art = joblib.load(up2)
            rec = _load_artifact_dict(art, up2.name, up2.name)
            st.session_state.artifacts[up2.name] = rec
            st.session_state.model_2_name = up2.name
            st.rerun()
        except Exception as exc:
            st.error(f"Model 2 ဖတ်မရပါ: {exc}")

    if chosen_m1 != st.session_state.model_1_name:
        st.session_state.model_1_name = chosen_m1
        if chosen_m1 and chosen_m1 in st.session_state.artifacts:
            _apply_schema_from_record(st.session_state.artifacts[chosen_m1])
        st.rerun()

    if chosen_m2 != st.session_state.model_2_name:
        if chosen_m1 and chosen_m2 != "(None)" and chosen_m1 == chosen_m2:
            st.warning("နှိုင်းယှဉ်ရန် Model 1 နှင့် Model 2 ကို မတူညီသော Model နှစ်ခု ရွေးချယ်ပါ။")
            st.session_state.model_2_name = "(None)"
        else:
            st.session_state.model_2_name = chosen_m2
        st.rerun()

    st.markdown(
        f"""
        <div class="eap-card" style="margin-top: 12px;">
            <div class="eap-card-title">ခန့်မှန်းရန် စောင့်ဆိုင်းနေသော ဝန်ထမ်းစာရင်း (Queue) — <span style="color:#1d4ed8;">{len(st.session_state.queued_records)} queued</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    q_btn_cols = st.columns([2.2, 2.0, 3.8, 2.0])
    clear_q_btn = q_btn_cols[1].button("🗑 စာရင်းအားလုံး ရှင်းမည်", use_container_width=True)
    run_pred_btn = q_btn_cols[3].button("▶ ခန့်မှန်းချက် ထုတ်မည် (Predict)", type="primary", use_container_width=True)

    if clear_q_btn:
        st.session_state.queued_records = []
        st.rerun()

    if st.session_state.queued_records:
        q_df = pd.DataFrame(st.session_state.queued_records)
        st.dataframe(q_df, use_container_width=True, hide_index=True)
    else:
        st.info("Queue စာရင်း လွတ်နေပါသည်။ 'ဝန်ထမ်းအချက်အလက်ထည့်သွင်းခြင်း' Tab မှ ထည့်သွင်းပါ။")

    if run_pred_btn:
        m1_name = st.session_state.model_1_name
        m2_name = st.session_state.model_2_name

        if not m1_name or m1_name not in st.session_state.artifacts:
            st.error("အရင်ဆုံး Model 1 ကို ရွေးချယ်/Upload လုပ်ပါ သို့မဟုတ် 'Train model' Tab မှ train ပါ။")
        elif not st.session_state.queued_records:
            st.info("ခန့်မှန်းရန် ဝန်ထမ်းအချက်အလက် အရင်ထည့်သွင်းပါ။")
        else:
            try:
                m1_art = st.session_state.artifacts[m1_name]
                m2_art = (
                    st.session_state.artifacts[m2_name]
                    if m2_name and m2_name != "(None)" and m2_name in st.session_state.artifacts
                    else None
                )

                raw_queue_df = pd.DataFrame(st.session_state.queued_records)
                scored_1 = enrich_compensation_features(
                    raw_queue_df,
                    salary_scale=m1_art["salary_scale"],
                    allowance_mmk=DEFAULT_ALLOWANCE_MMK,
                )
                X1 = prepare_features_for_inference(
                    scored_1,
                    feature_columns=m1_art["feature_columns"],
                    feature_schema=m1_art.get("feature_schema", {}),
                )
                probs_1 = m1_art["pipeline"].predict_proba(X1)[:, 1]
                pcts_1 = np.round(probs_1 * 100, 1)

                if m2_art is not None:
                    scored_2 = enrich_compensation_features(
                        raw_queue_df,
                        salary_scale=m2_art["salary_scale"],
                        allowance_mmk=DEFAULT_ALLOWANCE_MMK,
                    )
                    X2 = prepare_features_for_inference(
                        scored_2,
                        feature_columns=m2_art["feature_columns"],
                        feature_schema=m2_art.get("feature_schema", {}),
                    )
                    probs_2 = m2_art["pipeline"].predict_proba(X2)[:, 1]
                    pcts_2 = np.round(probs_2 * 100, 1)
                else:
                    pcts_2 = None

                imp_1 = _get_feature_importance_map(m1_art["pipeline"], m1_art["feature_columns"])
                imp_2 = (
                    _get_feature_importance_map(m2_art["pipeline"], m2_art["feature_columns"])
                    if m2_art is not None
                    else {}
                )

                m1_disp: list[str] = []
                m2_disp: list[str] = []
                eff_pcts: list[float] = []
                actions: list[str] = []
                reasons_list: list[str] = []

                for idx, (_, row) in enumerate(scored_1.iterrows()):
                    p1 = float(pcts_1[idx])
                    m1_disp.append(f"{p1:.1f}%")

                    if pcts_2 is not None and m2_art is not None:
                        p2 = float(pcts_2[idx])
                        m2_disp.append(f"{p2:.1f}%")
                        eff_p, act_str = build_decision_action(p1, p2, m1_art["name"], m2_art["name"])
                        chosen_imp = imp_1 if p1 >= p2 else imp_2
                    else:
                        m2_disp.append("-")
                        eff_p, act_str = build_decision_action(p1, None, m1_art["name"], None)
                        chosen_imp = imp_1

                    eff_pcts.append(eff_p)
                    actions.append(act_str)
                    reasons_list.append(explain_attrition_reasons(row, eff_p, chosen_imp))

                id_col = m1_art.get("id_column", "Emp_ID")
                emp_ids = (
                    scored_1[id_col].astype(str)
                    if id_col in scored_1.columns
                    else (
                        scored_1["Emp_ID"].astype(str)
                        if "Emp_ID" in scored_1.columns
                        else pd.Series([f"ROW_{i + 1}" for i in range(len(scored_1))], index=scored_1.index)
                    )
                )

                result_df = pd.DataFrame(
                    {
                        "Emp_ID": emp_ids,
                        "Department": scored_1["Department"] if "Department" in scored_1.columns else "-",
                        "Rank": scored_1["Rank"] if "Rank" in scored_1.columns else "-",
                        "Salary_MMK": scored_1["Monthly_Salary_MMK"] if "Monthly_Salary_MMK" in scored_1.columns else 0,
                        f"M1: {m1_art['name']}": m1_disp,
                        f"M2: {m2_art['name']}" if m2_art is not None else "M2: -": m2_disp,
                        "Effective_Leave_Pct": eff_pcts,
                        "Decision_Action": actions,
                        "Risk_Reasons": reasons_list,
                    }
                )
                st.session_state.last_scored_df = result_df
                st.rerun()
            except Exception as exc:
                st.error(f"ခန့်မှန်းချက် ထုတ်မရပါ: {exc}")

    st.markdown(
        """
        <div class="eap-card" style="margin-top: 12px;">
            <div class="eap-card-title">ခန့်မှန်းချက် ရလဒ်များ (Prediction Results)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    res_cols = st.columns([2.8, 2.2, 3.0, 2.0])
    save_csv_btn = res_cols[0].button("⬇ CSV ဖိုင်ထဲ သိမ်းဆည်းမည် (prediction_results.csv)", type="primary", use_container_width=True)
    load_csv_btn = res_cols[1].button("📄 ရှိပြီးသား CSV ဖတ်ကြည့်မည်", use_container_width=True)
    go_dash_btn = res_cols[3].button("Dashboard ကြည့်မည် →", use_container_width=True)

    if save_csv_btn:
        if st.session_state.last_scored_df.empty:
            st.info("အရင်ဆုံး ခန့်မှန်းချက် ထုတ်ပေးပါ။")
        else:
            if RESULTS_CSV_PATH.exists():
                existing_df = pd.read_csv(RESULTS_CSV_PATH)
                combined_df = pd.concat([existing_df, st.session_state.last_scored_df], ignore_index=True)
                combined_df = combined_df.drop_duplicates(subset=["Emp_ID"], keep="last")
            else:
                combined_df = st.session_state.last_scored_df.copy()
            combined_df.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8-sig")
            st.success(f"သိမ်းဆည်းပြီးပါပြီ: {RESULTS_CSV_PATH}")

    if load_csv_btn:
        if RESULTS_CSV_PATH.exists():
            st.session_state.last_scored_df = pd.read_csv(RESULTS_CSV_PATH)
            st.rerun()
        else:
            st.warning("prediction_results.csv ဖိုင် မရှိသေးပါ။")

    if go_dash_btn:
        st.session_state.active_page = "dashboard"
        st.rerun()

    if not st.session_state.last_scored_df.empty:
        st.dataframe(st.session_state.last_scored_df, use_container_width=True, hide_index=True)
    else:
        st.info("ခန့်မှန်းချက် ရလဒ်များ မရှိသေးပါ။")


def _render_dashboard_page() -> None:
    top_cols = st.columns([8, 2], vertical_alignment="center")
    with top_cols[0]:
        st.markdown(
            """
            <div class="eap-title-main">ခန့်မှန်းထားသော ဝန်ထမ်းများ၏ ထွက်နိုင်ခြေ Dashboard</div>
            <div class="eap-title-sub">Risk Tier ခွဲခြားမှုနှင့် ဝန်ထမ်းတစ်ဦးချင်းစီ၏ ထွက်နိုင်ခြေ ရာခိုင်နှုန်း ခြုံငုံသုံးသပ်ချက်</div>
            """,
            unsafe_allow_html=True,
        )
    with top_cols[1]:
        if st.button("↻ Dashboard Refresh", use_container_width=True):
            st.rerun()

    df = st.session_state.last_scored_df
    if df is None or df.empty:
        total_cnt = high_cnt = med_cnt = low_cnt = 0
        avg_prob = 0.0
    else:
        prob_col = "Effective_Leave_Pct" if "Effective_Leave_Pct" in df.columns else "Leave_Prob_Pct"
        probs = pd.to_numeric(df[prob_col], errors="coerce").fillna(0.0)
        high_cnt = int((probs >= 65.0).sum())
        med_cnt = int(((probs >= 40.0) & (probs < 65.0)).sum())
        low_cnt = int((probs < 40.0).sum())
        total_cnt = len(df)
        avg_prob = float(probs.mean())

    k_cols = st.columns(5)
    kpi_specs = [
        ("စုစုပေါင်း ဝန်ထမ်း", f"{total_cnt} ဦး", "eap-kpi-val-blue"),
        ("High Risk (≥65%)", f"{high_cnt} ဦး", "eap-kpi-val-red"),
        ("Medium Risk (40-64%)", f"{med_cnt} ဦး", "eap-kpi-val-amber"),
        ("Low Risk (<40%)", f"{low_cnt} ဦး", "eap-kpi-val-green"),
        ("ပျမ်းမျှ Leave %", f"{avg_prob:.1f}%", "eap-kpi-val-slate"),
    ]
    for idx, (label, val_str, css_cls) in enumerate(kpi_specs):
        k_cols[idx].markdown(
            f"""
            <div class="eap-kpi-card">
                <div class="eap-kpi-label">{label}</div>
                <div class="{css_cls}">{val_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    ch_cols = st.columns(2)

    with ch_cols[0]:
        st.markdown('<div class="eap-card"><div class="eap-card-title">Risk Tier ခွဲခြားမှု (Count)</div>', unsafe_allow_html=True)
        fig_r, ax_r = plt.subplots(figsize=(5.5, 4.0), dpi=100)
        if total_cnt == 0:
            ax_r.text(0.5, 0.5, "No Prediction Data Yet", ha="center", va="center")
        else:
            tiers = ["High Risk", "Medium Risk", "Low Risk"]
            counts = [high_cnt, med_cnt, low_cnt]
            bar_colors = ["#c92a2a", "#d97706", "#1f7a38"]
            x_pos = np.arange(len(tiers), dtype=float)
            bar_w = 0.45
            max_y = max(counts + [1]) + 1.5

            for xi, cnt, col in zip(x_pos, counts, bar_colors):
                h_val = float(cnt)
                if h_val > 0:
                    r_x = min(0.13, bar_w * 0.28)
                    r_y = min(0.85, h_val * 0.35)
                    r_size = min(r_x, r_y)

                    box = FancyBboxPatch(
                        (xi - bar_w / 2.0 + r_size / 2.0, 0.0),
                        max(bar_w - r_size, 0.05),
                        max(h_val - r_size, 0.05),
                        boxstyle=f"round,pad=0,rounding_size={r_size}",
                        facecolor=col,
                        edgecolor="none",
                    )
                    ax_r.add_patch(box)

                ax_r.text(
                    xi,
                    h_val + 0.15,
                    str(cnt),
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )

            ax_r.set_xticks(x_pos)
            ax_r.set_xticklabels(tiers)
            ax_r.set_xlim(-0.6, len(tiers) - 0.4)
            ax_r.set_ylabel("Employees")
            ax_r.set_ylim(0, max_y)
        fig_r.tight_layout()
        st.pyplot(fig_r, use_container_width=True)
        plt.close(fig_r)
        st.markdown("</div>", unsafe_allow_html=True)

    with ch_cols[1]:
        st.markdown(
            '<div class="eap-card"><div class="eap-card-title">ဝန်ထမ်းအလိုက် ထွက်နိုင်ခြေ (Leave Prob %)</div>',
            unsafe_allow_html=True,
        )
        fig_e, ax_e = plt.subplots(figsize=(6.2, 4.0), dpi=100)
        if total_cnt == 0:
            ax_e.text(0.5, 0.5, "Run Predict First", ha="center", va="center")
        else:
            prob_col = "Effective_Leave_Pct" if "Effective_Leave_Pct" in df.columns else "Leave_Prob_Pct"
            sub_df = df.head(15).copy()
            emp_labels = sub_df["Emp_ID"].astype(str).tolist()
            emp_probs = pd.to_numeric(sub_df[prob_col], errors="coerce").fillna(0.0).tolist()
            h_cols = [
                "#c92a2a" if p >= 65.0 else ("#d97706" if p >= 40.0 else "#1f7a38")
                for p in emp_probs
            ]
            y_pos = np.arange(len(emp_labels), dtype=float)
            bar_h = 0.65
            x_lim_max = 112.0

            for yi, p, col in zip(y_pos, emp_probs, h_cols):
                w_val = float(p)
                if w_val > 0:
                    r_x = min(2.5, w_val * 0.15)
                    r_y = min(0.14, bar_h * 0.22)
                    y_to_x_ratio = x_lim_max / max(float(len(emp_labels)), 1.0)
                    r_size = min(r_x, r_y * y_to_x_ratio)

                    box = FancyBboxPatch(
                        (0.0, yi - bar_h / 2.0 + (r_size / y_to_x_ratio) / 2.0),
                        max(w_val - r_size, 0.5),
                        max(bar_h - (r_size / y_to_x_ratio), 0.08),
                        boxstyle=f"round,pad=0,rounding_size={r_size}",
                        facecolor=col,
                        edgecolor="none",
                    )
                    ax_e.add_patch(box)

                ax_e.text(
                    w_val + 1.5,
                    yi,
                    f"{w_val:.1f}%",
                    va="center",
                    fontsize=8,
                )

            ax_e.set_yticks(y_pos)
            ax_e.set_yticklabels(emp_labels, fontsize=8.5)
            ax_e.set_ylim(-0.6, len(emp_labels) - 0.4)
            ax_e.invert_yaxis()
            ax_e.set_xlim(0, x_lim_max)
            ax_e.set_xlabel("Leave Probability (%)")
        fig_e.tight_layout()
        st.pyplot(fig_e, use_container_width=True)
        plt.close(fig_e)
        st.markdown("</div>", unsafe_allow_html=True)


def _render_train_page() -> None:
    st.markdown(
        """
        <div class="eap-card">
            <div class="eap-card-title">CSV ဖိုင် စစ်ဆေးခြင်း၊ Model လေ့ကျင့်ခြင်းနှင့် သိမ်းဆည်းခြင်း (.joblib)</div>
            <div class="eap-card-sub">Training CSV dataset ကို စစ်ဆေးပြီး Random Forest သို့မဟုတ် XGBoost model အသစ်များကို လေ့ကျင့်သိမ်းဆည်းနိုင်ပါသည်။</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    train_csv_file = st.file_uploader("Training CSV ဖိုင် ရွေးချယ်ရန်", type=["csv"], key="train_csv_up")

    opt_cols = st.columns(3)
    dept_choices = ["All"] + list(st.session_state.departments_list)
    with opt_cols[0]:
        selected_dept = st.selectbox("Filter Department (ဌာနအလိုက်)", options=dept_choices, key="tr_dept")
    with opt_cols[1]:
        model_label = st.selectbox(
            "Model အမျိုးအစား (Algorithm)",
            options=list(MODEL_TYPE_OPTIONS.keys()),
            key="tr_algo",
        )
    with opt_cols[2]:
        m_type_preview = MODEL_TYPE_OPTIONS.get(model_label, "rf")
        safe_dept = "".join(ch if ch.isalnum() else "_" for ch in selected_dept).strip("_")
        dept_suffix = "" if selected_dept == "All" or not safe_dept else f"_{safe_dept}"
        default_out = "attrition_model.joblib" if (m_type_preview == "rf" and selected_dept == "All") else f"model_{m_type_preview}{dept_suffix}.joblib"
        out_model_name = st.text_input("ထုတ်မည့် Model ဖိုင်အမည် (.joblib)", value=default_out, key="tr_out_name")

    set_active_after = st.checkbox(
        "Train ပြီးပါက Model 1 အဖြစ် ရွေးချယ်ပြီး Form Schema ကိုပါ ပြောင်းလဲမည်",
        value=True,
        key="tr_set_active",
    )

    act_cols = st.columns([2.2, 2.5, 5.3])
    check_btn = act_cols[0].button("📋 1. CSV Format စစ်ဆေးမည်", use_container_width=True)
    start_train_btn = act_cols[1].button("▶ 2. Model စတင် Train မည် (.joblib)", type="primary", use_container_width=True)

    if check_btn:
        if train_csv_file is None:
            st.error("အရင်ဆုံး Training CSV ဖိုင်ကို ရွေးချယ်ပါ။")
        else:
            raw_df = pd.read_csv(train_csv_file)
            ok, valid_df, issues = validate_and_load_training_csv_from_df(raw_df)
            if not ok or valid_df is None:
                st.session_state.validated_train_df = None
                st.session_state.train_log = "[TRAIN မလုပ်နိုင်ပါ]\n" + "\n".join(f"  - {m}" for m in issues)
                st.warning("\n".join(issues))
            else:
                st.session_state.validated_train_df = valid_df
                feat_cols = [c for c in valid_df.columns if c != "Attrition" and c not in ID_COLUMNS]
                st.session_state.train_log = (
                    f"Checking CSV format: {train_csv_file.name}\n"
                    f"[VALID] 'Attrition' column တွေ့ရှိပါသည် ({len(valid_df)} rows)။\n"
                    f"  - Feature columns ({len(feat_cols)}): {', '.join(feat_cols)}"
                )
                st.success(f"CSV မှန်ကန်ပါသည် ({len(valid_df)} rows, {len(feat_cols)} features)။")

    if start_train_btn:
        if train_csv_file is None:
            st.error("အရင်ဆုံး Training CSV ဖိုင်ကို ရွေးချယ်ပါ။")
        else:
            raw_df = pd.read_csv(train_csv_file)
            ok, valid_df, issues = validate_and_load_training_csv_from_df(raw_df)
            if not ok or valid_df is None:
                st.session_state.train_log = "[TRAIN မလုပ်နိုင်ပါ]\n" + "\n".join(f"  - {m}" for m in issues)
                st.error("\n".join(issues))
            else:
                out_name = (out_model_name or "attrition_model.joblib").strip()
                if not out_name.endswith(".joblib"):
                    out_name += ".joblib"
                out_path = BASE_DIR / out_name
                m_type = MODEL_TYPE_OPTIONS.get(model_label, "rf")

                try:
                    with st.spinner("Model လေ့ကျင့်နေပါသည်..."):
                        summary = train_attrition_model(
                            df=valid_df,
                            output_model_path=out_path,
                            department=selected_dept,
                            model_type=m_type,
                            salary_scale=st.session_state.salary_scale,
                        )

                    auc = summary.get("auc")
                    report = summary.get("report", "")
                    saved_path: Path = Path(summary["model_path"])

                    log_lines = [f"Checking CSV format: {train_csv_file.name}"]
                    if selected_dept != "All":
                        log_lines.append(f"Filtering Department == '{selected_dept}'...")
                    log_lines.append(f"Training model_type == '{m_type}'...\n")
                    log_lines.append(f"Model Type: {summary.get('model_type', m_type)}")
                    if auc is not None:
                        log_lines.append(f"Test ROC-AUC: {auc:.3f}\n")
                    else:
                        log_lines.append("\nTest ROC-AUC: N/A (single class in test split)\n")
                    log_lines.append(report)
                    log_lines.append(f"Saved model successfully -> {saved_path}")

                    st.session_state.train_log = "\n".join(log_lines)
                    st.session_state.train_metrics = {
                        "auc": f"{auc:.3f}" if auc is not None else "N/A",
                        "rows": len(valid_df),
                        "features": len([c for c in valid_df.columns if c != "Attrition" and c not in ID_COLUMNS]),
                    }

                    loaded_art = joblib.load(saved_path)
                    rec = _load_artifact_dict(loaded_art, saved_path.name, str(saved_path))
                    st.session_state.artifacts[saved_path.name] = rec

                    if set_active_after:
                        st.session_state.model_1_name = saved_path.name
                        _apply_schema_from_record(rec)

                    st.success(f"Model ({saved_path.name}) ကို သိမ်းဆည်းပြီးပါပြီ။")
                except Exception as exc:
                    st.session_state.train_log = f"[ERROR] {exc}"
                    st.error(f"Train မအောင်မြင်ပါ: {exc}")

    st.markdown(
        '<div class="eap-card" style="margin-top: 12px;"><div class="eap-card-title">Schema Validation & Training Evaluation Log</div></div>',
        unsafe_allow_html=True,
    )
    if st.session_state.train_metrics:
        m = st.session_state.train_metrics
        b_cols = st.columns([1.8, 1.8, 2.4, 4.0])
        b_cols[0].success(f"Test ROC-AUC: {m['auc']}")
        b_cols[1].info(f"Rows: {m['rows']}")
        b_cols[2].info(f"Features: {m['features']}")

    st.code(st.session_state.train_log or "CSV ဖိုင် ရွေးချယ်ပြီး Format စစ်ဆေးခြင်း သို့မဟုတ် Train ခလုတ်ကို နှိပ်ပါ။", language="text")


def main() -> None:
    tab_icon: Any = str(LOGO_PATH) if LOGO_PATH.exists() else "📊"
    st.set_page_config(
        page_title="ဝန်ထမ်းထွက်နှုန်း ခန့်မှန်းရေးစနစ် (EAP)",
        page_icon=tab_icon,
        layout="wide",
    )
    _inject_styles()
    _init_state()

    if not st.session_state.logged_in_user:
        _render_login_page()
        return

    _render_header()

    page = st.session_state.active_page
    if page == "entry":
        _render_entry_page()
    elif page == "predict":
        _render_predict_page()
    elif page == "dashboard":
        _render_dashboard_page()
    elif page == "train":
        _render_train_page()
    elif page == "admin":
        _render_admin_page()


if __name__ == "__main__":
    main()
