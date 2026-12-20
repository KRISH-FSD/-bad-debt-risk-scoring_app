"""FastAPI backend for Bad Debt Risk Screening Web Application."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from preprocessing import (
    FEATURE_METADATA,
    build_category_decoders,
    decode_all_customer_features,
    decode_customer_signals,
    normalize_customer_id,
    prepare_dataset_for_scoring,
    read_uploaded_dataframe,
)

APP_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_ROOT / "models"
FRONTEND_DIST = APP_ROOT / "frontend" / "dist"

BUNDLE_PATH = MODELS_DIR / "bad_debt_model_bundle.joblib"
CUSTOMERS_PATH = MODELS_DIR / "customers.csv.gz"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
ACTIVE_CACHE_PATH = Path(__file__).resolve().parent / ".active_upload_cache.joblib"

bundle: dict[str, Any] = joblib.load(BUNDLE_PATH)
with open(MODEL_INFO_PATH, "r", encoding="utf-8") as f:
    model_info: dict[str, Any] = json.load(f)

SELECTED_FEATURES: list[str] = bundle["selected_features"]
THRESHOLD = float(os.getenv("THRESHOLD", bundle["operating_threshold"]))
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.10"))
DECLINE_THRESHOLD = float(os.getenv("DECLINE_THRESHOLD", "0.20"))
CATEGORY_DECODERS = build_category_decoders(bundle)

SYNTHETIC_DEMO_ROWS = [
    {
        "Customer": "DEMO_LOW_RISK_01",
        "RISK_SCORE": 980, "SCORE_CR22": 940, "NO_SCORE": 860, "RISK_RELATIVE_CR21": 22.0,
        "NO_MONTHS_OLDEST_ACCOUNT": 168, "NO_ADDRESS_AT_MONTHS": 120, "EMPLOYED_NO_MTHS": 84,
        "ENQUIRIES_6M": 1, "ENQUIRIES_12M": 2, "DEFAULT_AMT": 0, "DEFAULTS_12M": 0,
        "DOC_TYPE": "AU Driver Licence", "RESIDENTIAL": "Owned", "VISA_TYPE": "Resident",
        "LICENCE_AVAILABLE": "Driver Licence Check Yes", "CD_OCCUPATION": "E", "EMPLOYED_TYPE": "F",
        "NO_STATUS_VCR183": "0", "CD_STS_VCR184": "0",
    },
    {
        "Customer": "DEMO_LOW_RISK_02",
        "RISK_SCORE": 840, "SCORE_CR22": 810, "NO_SCORE": 780, "RISK_RELATIVE_CR21": 14.5,
        "NO_MONTHS_OLDEST_ACCOUNT": 96, "NO_ADDRESS_AT_MONTHS": 60, "EMPLOYED_NO_MTHS": 48,
        "ENQUIRIES_6M": 1, "ENQUIRIES_12M": 3, "DEFAULT_AMT": 0, "DEFAULTS_12M": 0,
        "DOC_TYPE": "AU Passport", "RESIDENTIAL": "Owned", "VISA_TYPE": "Resident",
        "LICENCE_AVAILABLE": "Driver Licence Check Yes", "CD_OCCUPATION": "P", "EMPLOYED_TYPE": "F",
        "NO_STATUS_VCR183": "0", "CD_STS_VCR184": "0",
    },
    {
        "Customer": "DEMO_MEDIUM_RISK_01",
        "RISK_SCORE": 610, "SCORE_CR22": 580, "NO_SCORE": 620, "RISK_RELATIVE_CR21": 5.2,
        "NO_MONTHS_OLDEST_ACCOUNT": 36, "NO_ADDRESS_AT_MONTHS": 18, "EMPLOYED_NO_MTHS": 14,
        "ENQUIRIES_6M": 3, "ENQUIRIES_12M": 5, "DEFAULT_AMT": 0, "DEFAULTS_12M": 0,
        "DOC_TYPE": "Intl Passport and Visa", "RESIDENTIAL": "Rented", "VISA_TYPE": "Work Visa",
        "LICENCE_AVAILABLE": "Driver Licence Check Missing", "CD_OCCUPATION": "E", "EMPLOYED_TYPE": "F",
        "NO_STATUS_VCR183": "-", "CD_STS_VCR184": "-",
    },
    {
        "Customer": "DEMO_HIGH_RISK_01",
        "RISK_SCORE": 410, "SCORE_CR22": 395, "NO_SCORE": 430, "RISK_RELATIVE_CR21": 1.2,
        "NO_MONTHS_OLDEST_ACCOUNT": 10, "NO_ADDRESS_AT_MONTHS": 4, "EMPLOYED_NO_MTHS": 2,
        "ENQUIRIES_6M": 6, "ENQUIRIES_12M": 9, "DEFAULT_AMT": 1850, "DEFAULTS_12M": 2,
        "DEFAULT_CNT_CR22": 2, "DEFAULT_OPEN_CNT_CR22": 2, "DEFAULT_UNPAID_AMT_CR22": 1850,
        "WORST_12M": 4, "WORST_24M": 4,
        "DOC_TYPE": "Intl Passport and Visa", "RESIDENTIAL": "Rented", "VISA_TYPE": "Work Visa",
        "LICENCE_AVAILABLE": "Driver Licence Check Missing", "CD_OCCUPATION": "U", "EMPLOYED_TYPE": "U",
        "NO_STATUS_VCR183": "3", "CD_STS_VCR184": "2",
    },
    {
        "Customer": "DEMO_HIGH_RISK_02",
        "RISK_SCORE": 350, "SCORE_CR22": 340, "NO_SCORE": -999, "RISK_RELATIVE_CR21": -999,
        "NO_MONTHS_OLDEST_ACCOUNT": 6, "NO_ADDRESS_AT_MONTHS": 2, "EMPLOYED_NO_MTHS": 0,
        "ENQUIRIES_6M": 7, "ENQUIRIES_12M": 11, "DEFAULT_AMT": 3200, "DEFAULTS_12M": 3,
        "DEFAULT_CNT_CR22": 3, "DEFAULT_OPEN_CNT_CR22": 2, "DEFAULT_UNPAID_AMT_CR22": 3200,
        "WORST_12M": 5, "WORST_24M": 5,
        "DOC_TYPE": "Intl Passport and Visa", "RESIDENTIAL": "Board or Living With Relative", "VISA_TYPE": "Student",
        "LICENCE_AVAILABLE": "Driver Licence Check Missing", "CD_OCCUPATION": "Missing", "EMPLOYED_TYPE": "U",
        "NO_STATUS_VCR183": "4", "CD_STS_VCR184": "3",
    },
]


def _score_store(df: pd.DataFrame) -> pd.DataFrame:
    probs = bundle["model"].predict_proba(df[SELECTED_FEATURES])[:, 1]
    scored = df.copy()
    scored["RAW_RISK"] = probs
    return scored


def _empty_store() -> tuple[pd.DataFrame, pd.DataFrame]:
    empty_model_df = pd.DataFrame(columns=[*SELECTED_FEATURES, "RAW_RISK"])
    empty_display_df = pd.DataFrame()
    return empty_model_df, empty_display_df


DEFAULT_STORE, DEFAULT_DISPLAY_STORE = _empty_store()
DEFAULT_SOURCE_NAME = "No dataset uploaded"
DEFAULT_MODE = "none"


class ActiveState:
    def __init__(
        self,
        store: pd.DataFrame,
        display_store: pd.DataFrame,
        source_name: str,
        mode: str,
        is_uploaded: bool,
        original_df: pd.DataFrame | None = None,
    ):
        self.store = store
        self.display_store = display_store
        self.source_name = source_name
        self.mode = mode
        self.is_uploaded = is_uploaded
        self.original_df = original_df


def _load_default_dataset_state() -> ActiveState | None:
    test_dataset_dir = APP_ROOT / "test_dataset"
    candidates = [
        test_dataset_dir / "unseen_test_full_13774.csv",
        test_dataset_dir / "unseen_test_full_13774.csv.gz",
        MODELS_DIR / "unseen_test_full_13774.csv.gz",
        MODELS_DIR / "unseen_test_full_13774.csv",
        APP_ROOT.parent / "unseen_test_full_13774.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            raw_bytes = path.read_bytes()
            raw_df = read_uploaded_dataframe(path.name, raw_bytes)
            prepared, display_df, mode = prepare_dataset_for_scoring(
                raw_df, bundle, DEFAULT_STORE, DEFAULT_DISPLAY_STORE
            )
            scored = _score_store(prepared)
            orig_df = raw_df.copy()
            if "Customer" in orig_df.columns:
                orig_keys = normalize_customer_id(orig_df["Customer"])
            elif "CUSTOMER_ID" in orig_df.columns:
                orig_keys = normalize_customer_id(orig_df["CUSTOMER_ID"])
            else:
                orig_keys = pd.Series(
                    [f"UPLOAD_{i + 1}" for i in range(len(orig_df))],
                    index=orig_df.index,
                )
            orig_df.index = orig_keys.values
            orig_df = orig_df[~orig_df.index.duplicated(keep="first")].reindex(scored.index)
            return ActiveState(
                store=scored,
                display_store=display_df,
                source_name="unseen_test_full_13774.csv",
                mode=mode,
                is_uploaded=True,
                original_df=orig_df,
            )
        except Exception:
            continue
    return None


def _load_initial_state() -> ActiveState:
    if ACTIVE_CACHE_PATH.exists():
        try:
            cached = joblib.load(ACTIVE_CACHE_PATH)
            return ActiveState(
                store=cached["store"],
                display_store=cached["display_store"],
                source_name=cached["source_name"],
                mode=cached["mode"],
                is_uploaded=True,
                original_df=cached.get("original_df"),
            )
        except Exception:
            pass
    default_state = _load_default_dataset_state()
    if default_state is not None:
        return default_state
    return ActiveState(
        store=DEFAULT_STORE,
        display_store=DEFAULT_DISPLAY_STORE,
        source_name=DEFAULT_SOURCE_NAME,
        mode=DEFAULT_MODE,
        is_uploaded=False,
    )


active_state = _load_initial_state()


def _risk_tier(prob: float) -> str:
    thr_pct = round(THRESHOLD * 100, 2)
    if prob >= THRESHOLD:
        return f"Bad (>={thr_pct}%)"
    return f"Good (<{thr_pct}%)"


def _policy_info(prob: float) -> dict[str, str]:
    thr_pct = round(THRESHOLD * 100, 2)
    if prob >= THRESHOLD:
        return {
            "tier_key": "high",
            "decision": "Bad",
            "risk_tier": f"Bad (>={thr_pct}%)",
            "recommended_action": "Decline credit or require full upfront payment.",
        }
    return {
        "tier_key": "low",
        "decision": "Good",
        "risk_tier": f"Good (<{thr_pct}%)",
        "recommended_action": "Approve sale automatically.",
    }


def _dataset_summary(state: ActiveState) -> dict[str, Any]:
    probs = state.store["RAW_RISK"].to_numpy()
    low_mask = probs < THRESHOLD
    high_mask = probs >= THRESHOLD

    low_count = int(low_mask.sum())
    high_count = int(high_mask.sum())

    good_ids = state.store.index[low_mask][:5].tolist()
    bad_ids = state.store.index[high_mask][:5].tolist()
    preview_rows = []
    top_df = state.store.sort_values("RAW_RISK", ascending=False).head(25)
    for cid, row in top_df.iterrows():
        p = float(row["RAW_RISK"])
        pol = _policy_info(p)
        conf = (1.0 - p) * 100 if pol["tier_key"] == "low" else p * 100
        preview_rows.append({
            "customer_id": str(cid),
            "raw_risk": round(p, 4),
            "risk_percent": round(p * 100, 2),
            "tier_key": pol["tier_key"],
            "decision": pol["decision"],
            "risk_tier": pol["risk_tier"],
            "confidence": round(conf, 2),
            "actual_outcome": str(row["ACTUAL_OUTCOME"]) if "ACTUAL_OUTCOME" in row.index and pd.notna(row["ACTUAL_OUTCOME"]) else None,
        })

    return {
        "source_name": state.source_name,
        "mode": state.mode,
        "is_uploaded": state.is_uploaded,
        "total_customers": int(len(state.store)),
        "predicted_good": low_count,
        "predicted_review": 0,
        "predicted_bad": high_count,
        "avg_risk_percent": round(float(probs.mean()) * 100, 2) if len(probs) else 0.0,
        "tiers": {
            "low": low_count,
            "high": high_count,
        },
        "sample_customer_ids": {
            "good_examples": good_ids,
            "bad_examples": bad_ids,
        },
        "preview_rows": preview_rows,
    }


app = FastAPI(
    title="Bad Debt Risk Screening API",
    description="Predicts customer bad-debt probability using the active serialized model bundle.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    customer_id: str


class ManualPredictRequest(BaseModel):
    applicant_id: str = "Manual Applicant"
    features: dict[str, Any]


def _manual_schema_items() -> list[dict[str, Any]]:
    tp = bundle["tree_preprocessor"]
    num_cols = list(tp.transformers_[0][2])
    num_stats = dict(zip(num_cols, tp.named_transformers_["num"].statistics_))
    key_fields = {
        "RISK_SCORE", "SCORE_CR22", "NO_SCORE", "DEFAULT_AMT",
        "EMPLOYED_NO_MTHS", "NO_ADDRESS_AT_MONTHS", "NO_MONTHS_OLDEST_ACCOUNT",
        "ENQUIRIES_6M", "ENQUIRIES_12M", "TOTAL_LOAN_AMT_CR22",
        "LICENCE_AVAILABLE", "RESIDENTIAL", "DOC_TYPE", "VISA_TYPE",
        "CD_OCCUPATION", "EMPLOYED_TYPE", "NO_STATUS_VCR183_CODE",
    }
    preferred_defaults = {
        "DOC_TYPE": "AU Driver Licence",
        "RESIDENTIAL": "Rented",
        "VISA_TYPE": "Resident",
        "LICENCE_AVAILABLE": "Driver Licence Check Yes",
        "EMPLOYED_TYPE": "F",
        "CD_OCCUPATION": "E",
        "NO_STATUS_VCR183_CODE": "-",
    }
    items: list[dict[str, Any]] = []
    for col in SELECTED_FEATURES:
        label, category = FEATURE_METADATA.get(col, (col.replace("_", " ").title(), "Other"))
        if col in CATEGORY_DECODERS:
            options = CATEGORY_DECODERS[col]
            default_val = preferred_defaults.get(col, options[0] if options else "Missing")
            if default_val not in options and options:
                default_val = options[0]
            items.append({
                "feature": col,
                "label": label,
                "category": category,
                "type": "categorical",
                "options": options,
                "default_value": default_val,
                "is_key": col in key_fields,
            })
        else:
            med = float(num_stats.get(col, 0.0))
            default_num = int(med) if med.is_integer() else round(med, 4)
            items.append({
                "feature": col,
                "label": label,
                "category": category,
                "type": "number",
                "options": None,
                "default_value": default_num,
                "is_key": col in key_fields,
            })
    return items


MANUAL_SCHEMA = _manual_schema_items()
MANUAL_DEFAULTS = {item["feature"]: item["default_value"] for item in MANUAL_SCHEMA}


@app.get("/health")
def root_health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_name": bundle.get("model_name", model_info["model_name"]),
        "num_features": len(SELECTED_FEATURES),
        "operating_threshold": THRESHOLD,
        "threshold_percent": round(THRESHOLD * 100, 2),
        "review_threshold": REVIEW_THRESHOLD,
        "decline_threshold": DECLINE_THRESHOLD,
        "test_metrics": bundle.get("test_metrics", model_info.get("test_metrics", {})),
        "active_dataset": _dataset_summary(active_state),
    }


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    summary = _dataset_summary(active_state)
    return {
        "source_name": active_state.source_name,
        "is_uploaded": active_state.is_uploaded,
        "sample_customer_ids": summary["sample_customer_ids"],
        "preview_rows": summary["preview_rows"],
    }


@app.get("/api/template-csv")
def download_template_csv() -> StreamingResponse:
    """Download a synthetic 5-row CSV template so anyone on any device can test upload."""
    buf = io.StringIO()
    pd.DataFrame(SYNTHETIC_DEMO_ROWS).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_upload_template.csv"},
    )


@app.post("/api/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    global active_state
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        raw_df = read_uploaded_dataframe(file.filename, raw_bytes)
        prepared, display_df, mode = prepare_dataset_for_scoring(
            raw_df, bundle, DEFAULT_STORE, DEFAULT_DISPLAY_STORE
        )
        scored = _score_store(prepared)

        # Keep exact original uploaded columns untouched, aligned to scored Customer ID index
        orig_df = raw_df.copy()
        if "Customer" in orig_df.columns:
            orig_keys = normalize_customer_id(orig_df["Customer"])
        elif "CUSTOMER_ID" in orig_df.columns:
            orig_keys = normalize_customer_id(orig_df["CUSTOMER_ID"])
        else:
            orig_keys = pd.Series([f"UPLOAD_{i + 1}" for i in range(len(orig_df))], index=orig_df.index)
        orig_df.index = orig_keys.values
        orig_df = orig_df[~orig_df.index.duplicated(keep="first")].reindex(scored.index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process uploaded dataset: {exc}") from exc

    active_state = ActiveState(
        store=scored,
        display_store=display_df,
        source_name=file.filename,
        mode=mode,
        is_uploaded=True,
        original_df=orig_df,
    )
    joblib.dump({
        "store": scored,
        "display_store": display_df,
        "source_name": file.filename,
        "mode": mode,
        "original_df": orig_df,
    }, ACTIVE_CACHE_PATH, compress=3)
    return {
        "message": f"Loaded and scored {len(scored):,} customers from {file.filename} ({mode} mode).",
        "dataset": _dataset_summary(active_state),
    }


@app.post("/api/reset-dataset")
def reset_dataset() -> dict[str, Any]:
    global active_state
    if ACTIVE_CACHE_PATH.exists():
        ACTIVE_CACHE_PATH.unlink(missing_ok=True)
    active_state = ActiveState(
        store=DEFAULT_STORE,
        display_store=DEFAULT_DISPLAY_STORE,
        source_name=DEFAULT_SOURCE_NAME,
        mode=DEFAULT_MODE,
        is_uploaded=False,
    )
    return {
        "message": "Dataset cleared. Upload a .csv, .csv.gz, or .xlsx file to screen customers.",
        "dataset": _dataset_summary(active_state),
    }


@app.post("/api/predict")
def predict_customer(req: PredictRequest) -> dict[str, Any]:
    if active_state.store.empty:
        raise HTTPException(
            status_code=400,
            detail="No dataset uploaded yet. Please upload a .csv, .csv.gz, or .xlsx file first.",
        )

    cid = normalize_customer_id(pd.Series([req.customer_id])).iloc[0]
    if not cid:
        raise HTTPException(status_code=400, detail="Please enter a Customer ID.")

    row = None
    display_row = None
    found_in = active_state.source_name
    decode_cats = active_state.mode in ("prebuilt", "id_lookup")
    if cid in active_state.store.index:
        row = active_state.store.loc[cid]
        display_row = active_state.display_store.loc[cid] if cid in active_state.display_store.index else row

    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Customer ID '{cid}' was not found in {active_state.source_name}.",
        )

    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    if isinstance(display_row, pd.DataFrame):
        display_row = display_row.iloc[0]

    # Run live model inference on the 50 selected features for this Customer ID
    X_single = pd.DataFrame([row[SELECTED_FEATURES].to_dict()], columns=SELECTED_FEATURES)
    raw_risk = float(bundle["model"].predict_proba(X_single)[0, 1])
    pol = _policy_info(raw_risk)
    confidence = ((1.0 - raw_risk) if pol["tier_key"] == "low" else raw_risk) * 100.0
    actual_outcome = (
        str(row["ACTUAL_OUTCOME"])
        if "ACTUAL_OUTCOME" in row.index and pd.notna(row["ACTUAL_OUTCOME"])
        else None
    )

    return {
        "customer_id": cid,
        "found_in": found_in,
        "raw_risk": round(raw_risk, 4),
        "risk_percent": round(raw_risk * 100, 2),
        "threshold": round(THRESHOLD, 4),
        "threshold_percent": round(THRESHOLD * 100, 2),
        "review_threshold_percent": round(REVIEW_THRESHOLD * 100, 2),
        "decline_threshold_percent": round(DECLINE_THRESHOLD * 100, 2),
        "tier_key": pol["tier_key"],
        "decision": pol["decision"],
        "is_bad": pol["tier_key"] == "high",
        "risk_tier": pol["risk_tier"],
        "recommended_action": pol["recommended_action"],
        "confidence": round(confidence, 2),
        "actual_outcome": actual_outcome,
        "key_signals": decode_customer_signals(row, CATEGORY_DECODERS),
        "all_features": decode_all_customer_features(display_row, CATEGORY_DECODERS, decode_cats=decode_cats),
    }


@app.get("/api/manual-schema")
def get_manual_schema() -> dict[str, Any]:
    return {"fields": MANUAL_SCHEMA}


@app.post("/api/predict-manual")
def predict_manual(req: ManualPredictRequest) -> dict[str, Any]:
    raw_inputs = {**MANUAL_DEFAULTS, **(req.features or {})}

    # Auto-derive consistent ratios if user left derived fields at defaults
    def _num_val(k: str) -> float:
        try:
            return float(raw_inputs.get(k, 0.0))
        except (TypeError, ValueError):
            return float(MANUAL_DEFAULTS.get(k, 0.0))

    if "SCORE_DIFF_CR22_RISK" not in (req.features or {}) or req.features.get("SCORE_DIFF_CR22_RISK") == MANUAL_DEFAULTS.get("SCORE_DIFF_CR22_RISK"):
        raw_inputs["SCORE_DIFF_CR22_RISK"] = _num_val("SCORE_CR22") - _num_val("RISK_SCORE")
    if "ENQUIRY_VELOCITY_6M_12M" not in (req.features or {}) or req.features.get("ENQUIRY_VELOCITY_6M_12M") == MANUAL_DEFAULTS.get("ENQUIRY_VELOCITY_6M_12M"):
        raw_inputs["ENQUIRY_VELOCITY_6M_12M"] = _num_val("ENQUIRIES_6M") / (_num_val("ENQUIRIES_12M") + 1.0)
    if "WORST_DIFF_24M_12M" not in (req.features or {}) or req.features.get("WORST_DIFF_24M_12M") == MANUAL_DEFAULTS.get("WORST_DIFF_24M_12M"):
        raw_inputs["WORST_DIFF_24M_12M"] = _num_val("WORST_24M") - _num_val("WORST_12M")
    if "VCR_13_24M" not in (req.features or {}) or req.features.get("VCR_13_24M") == MANUAL_DEFAULTS.get("VCR_13_24M"):
        raw_inputs["VCR_13_24M"] = max(0.0, _num_val("NO_MONTHS_VCR226") - _num_val("NO_MONTHS_VCR221"))

    upper_caps = bundle.get("upper_caps", {})
    encoded_row: dict[str, float] = {}
    display_dict: dict[str, Any] = {}

    for col in SELECTED_FEATURES:
        val = raw_inputs.get(col, MANUAL_DEFAULTS[col])
        if col in CATEGORY_DECODERS:
            cats = CATEGORY_DECODERS[col]
            val_str = str(val) if val is not None else "Missing"
            encoded_row[col] = float(cats.index(val_str)) if val_str in cats else -1.0
            display_dict[col] = val_str
        else:
            try:
                fval = float(val) if val != "" and val is not None else float(MANUAL_DEFAULTS[col])
            except (TypeError, ValueError):
                fval = float(MANUAL_DEFAULTS[col])
            if col in upper_caps:
                fval = min(fval, float(upper_caps[col]))
            encoded_row[col] = fval
            display_dict[col] = fval

    X_single = pd.DataFrame([encoded_row], columns=SELECTED_FEATURES)
    raw_risk = float(bundle["model"].predict_proba(X_single)[0, 1])
    pol = _policy_info(raw_risk)
    confidence = ((1.0 - raw_risk) if pol["tier_key"] == "low" else raw_risk) * 100.0

    row_series = pd.Series(encoded_row)
    display_series = pd.Series(display_dict)
    applicant_label = (req.applicant_id or "Manual Applicant").strip() or "Manual Applicant"

    return {
        "customer_id": applicant_label,
        "found_in": "Manual Entry Form",
        "raw_risk": round(raw_risk, 4),
        "risk_percent": round(raw_risk * 100, 2),
        "threshold": round(THRESHOLD, 4),
        "threshold_percent": round(THRESHOLD * 100, 2),
        "review_threshold_percent": round(REVIEW_THRESHOLD * 100, 2),
        "decline_threshold_percent": round(DECLINE_THRESHOLD * 100, 2),
        "tier_key": pol["tier_key"],
        "decision": pol["decision"],
        "is_bad": pol["tier_key"] == "high",
        "risk_tier": pol["risk_tier"],
        "recommended_action": pol["recommended_action"],
        "confidence": round(confidence, 2),
        "actual_outcome": None,
        "key_signals": decode_customer_signals(row_series, CATEGORY_DECODERS),
        "all_features": decode_all_customer_features(display_series, CATEGORY_DECODERS, decode_cats=False),
    }


@app.get("/api/dataset-preview")
def dataset_preview(offset: int = 0, limit: int = 50, q: str = "") -> dict[str, Any]:
    """Return raw uploaded dataset rows and columns in tabular format (no model predictions)."""
    df = active_state.original_df if active_state.original_df is not None else active_state.display_store
    if df is None or df.empty:
        raise HTTPException(status_code=400, detail="No uploaded dataset available to preview.")

    safe_limit = max(1, min(limit, 200))
    safe_offset = max(0, offset)
    query = q.strip().lower()

    if query:
        idx_match = df.index.astype(str).str.lower().str.contains(query, regex=False)
        row_match = df.astype(str).apply(lambda col: col.str.lower().str.contains(query, regex=False)).any(axis=1)
        filtered_df = df[idx_match | row_match]
    else:
        filtered_df = df

    total_rows = int(len(df))
    filtered_rows = int(len(filtered_df))
    page_df = filtered_df.iloc[safe_offset : safe_offset + safe_limit].copy()

    # Convert cleanly to JSON-safe strings/numbers without NaN/Inf errors
    columns = [str(c) for c in page_df.columns]
    records: list[dict[str, Any]] = []
    for _, r in page_df.iterrows():
        rec: dict[str, Any] = {}
        for col in page_df.columns:
            val = r[col]
            if pd.isna(val):
                rec[str(col)] = "—"
            elif isinstance(val, (float, np.floating)):
                fval = float(val)
                if np.isinf(fval):
                    rec[str(col)] = "—"
                elif fval.is_integer():
                    rec[str(col)] = int(fval)
                else:
                    rec[str(col)] = round(fval, 4)
            elif isinstance(val, (int, np.integer)):
                rec[str(col)] = int(val)
            else:
                rec[str(col)] = str(val)
        records.append(rec)

    return {
        "source_name": active_state.source_name,
        "total_rows": total_rows,
        "filtered_rows": filtered_rows,
        "total_columns": len(columns),
        "offset": safe_offset,
        "limit": safe_limit,
        "columns": columns,
        "rows": records,
    }


@app.get("/api/export-scored")
def export_scored_csv() -> StreamingResponse:
    if active_state.store.empty:
        raise HTTPException(status_code=400, detail="No dataset uploaded to export.")
    df = active_state.store.copy()
    probs = df["RAW_RISK"].to_numpy()

    pred_cols = pd.DataFrame({
        "Policy_Decision": [_policy_info(float(p))["decision"] for p in probs],
        "Risk_Tier": [_risk_tier(float(p)) for p in probs],
        "Default_Risk_Percent": np.round(probs * 100, 2),
    }, index=df.index)

    if active_state.original_df is not None:
        base_df = active_state.original_df.reindex(df.index).copy()
    else:
        base_df = active_state.display_store.reindex(df.index).copy()
        if "Customer" not in base_df.columns:
            base_df.insert(0, "Customer", df.index.astype(str))

    keep_cols = [c for c in base_df.columns if c not in pred_cols.columns]
    out = pd.concat([pred_cols, base_df[keep_cols]], axis=1)

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=scored_customers_report.csv"},
    )


if FRONTEND_DIST.exists():
    FRONTEND_DIST_RESOLVED = FRONTEND_DIST.resolve()
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        if full_path:
            candidate = (FRONTEND_DIST / full_path).resolve()
            if candidate.is_relative_to(FRONTEND_DIST_RESOLVED) and candidate.is_file():
                return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
