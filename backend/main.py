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
    build_category_decoders,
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


def _build_synthetic_demo_store() -> pd.DataFrame:
    empty_fallback = pd.DataFrame(columns=SELECTED_FEATURES)
    prepared, _ = prepare_dataset_for_scoring(pd.DataFrame(SYNTHETIC_DEMO_ROWS), bundle, empty_fallback)
    return _score_store(prepared)


def _load_default_store() -> tuple[pd.DataFrame, str, str]:
    if CUSTOMERS_PATH.exists():
        df = pd.read_csv(CUSTOMERS_PATH, compression="gzip", dtype={"Customer": str}, low_memory=False)
        df["Customer"] = normalize_customer_id(df["Customer"])
        df = df.drop_duplicates(subset=["Customer"], keep="first").set_index("Customer")
        return _score_store(df), "Built-in Test Dataset (customers.csv.gz)", "prebuilt"
    return _build_synthetic_demo_store(), "Synthetic Demo Profiles (Upload .csv.gz / .csv for full batch)", "synthetic_demo"


DEFAULT_STORE, DEFAULT_SOURCE_NAME, DEFAULT_MODE = _load_default_store()


class ActiveState:
    def __init__(self, store: pd.DataFrame, source_name: str, mode: str, is_uploaded: bool):
        self.store = store
        self.source_name = source_name
        self.mode = mode
        self.is_uploaded = is_uploaded


active_state = ActiveState(
    store=DEFAULT_STORE,
    source_name=DEFAULT_SOURCE_NAME,
    mode=DEFAULT_MODE,
    is_uploaded=False,
)


def _risk_tier(prob: float) -> str:
    if prob >= DECLINE_THRESHOLD:
        return "High Risk (Decline)"
    if prob >= REVIEW_THRESHOLD:
        return "Medium Risk (Manual Review)"
    return "Low Risk (Approve)"


def _dataset_summary(state: ActiveState) -> dict[str, Any]:
    probs = state.store["RAW_RISK"].to_numpy()
    bad_mask = probs >= THRESHOLD
    low_count = int((probs < REVIEW_THRESHOLD).sum())
    med_count = int(((probs >= REVIEW_THRESHOLD) & (probs < DECLINE_THRESHOLD)).sum())
    high_count = int((probs >= DECLINE_THRESHOLD).sum())

    good_ids = state.store.index[~bad_mask][:5].tolist()
    bad_ids = state.store.index[bad_mask][:5].tolist()
    preview_rows = []
    top_df = state.store.sort_values("RAW_RISK", ascending=False).head(15)
    for cid, row in top_df.iterrows():
        p = float(row["RAW_RISK"])
        is_bad = p >= THRESHOLD
        preview_rows.append({
            "customer_id": str(cid),
            "raw_risk": round(p, 4),
            "risk_percent": round(p * 100, 2),
            "decision": "Bad Profile" if is_bad else "Good Profile",
            "risk_tier": _risk_tier(p),
            "confidence": round((p if is_bad else (1.0 - p)) * 100, 2),
            "actual_outcome": str(row["ACTUAL_OUTCOME"]) if "ACTUAL_OUTCOME" in row.index and pd.notna(row["ACTUAL_OUTCOME"]) else None,
        })

    return {
        "source_name": state.source_name,
        "mode": state.mode,
        "is_uploaded": state.is_uploaded,
        "total_customers": int(len(state.store)),
        "predicted_good": int((~bad_mask).sum()),
        "predicted_bad": int(bad_mask.sum()),
        "avg_risk_percent": round(float(probs.mean()) * 100, 2) if len(probs) else 0.0,
        "tiers": {
            "low": low_count,
            "medium": med_count,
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
    description="Predicts customer bad-debt probability using Tuned LGBM (Top 50, Sigmoid Cal).",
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


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_name": model_info["model_name"],
        "num_features": len(SELECTED_FEATURES),
        "operating_threshold": THRESHOLD,
        "threshold_percent": round(THRESHOLD * 100, 2),
        "review_threshold": REVIEW_THRESHOLD,
        "decline_threshold": DECLINE_THRESHOLD,
        "test_metrics": model_info.get("test_metrics", {}),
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
        prepared, mode = prepare_dataset_for_scoring(raw_df, bundle, DEFAULT_STORE)
        scored = _score_store(prepared)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process uploaded dataset: {exc}") from exc

    active_state = ActiveState(
        store=scored,
        source_name=file.filename,
        mode=mode,
        is_uploaded=True,
    )
    return {
        "message": f"Loaded and scored {len(scored):,} customers from {file.filename} ({mode} mode).",
        "dataset": _dataset_summary(active_state),
    }


@app.post("/api/reset-dataset")
def reset_dataset() -> dict[str, Any]:
    global active_state
    active_state = ActiveState(
        store=DEFAULT_STORE,
        source_name=DEFAULT_SOURCE_NAME,
        mode=DEFAULT_MODE,
        is_uploaded=False,
    )
    return {
        "message": f"Reset to {DEFAULT_SOURCE_NAME}.",
        "dataset": _dataset_summary(active_state),
    }


@app.post("/api/predict")
def predict_customer(req: PredictRequest) -> dict[str, Any]:
    cid = normalize_customer_id(pd.Series([req.customer_id])).iloc[0]
    if not cid:
        raise HTTPException(status_code=400, detail="Please enter a Customer ID.")

    row = None
    found_in = active_state.source_name
    if cid in active_state.store.index:
        row = active_state.store.loc[cid]
    elif active_state.is_uploaded and cid in DEFAULT_STORE.index:
        row = DEFAULT_STORE.loc[cid]
        found_in = f"{DEFAULT_SOURCE_NAME} (fallback)"

    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Customer ID '{cid}' was not found in {active_state.source_name}.",
        )

    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    raw_risk = float(row["RAW_RISK"])
    is_bad = raw_risk >= THRESHOLD
    confidence = (raw_risk if is_bad else (1.0 - raw_risk)) * 100.0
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
        "decision": "Bad Profile" if is_bad else "Good Profile",
        "is_bad": is_bad,
        "risk_tier": _risk_tier(raw_risk),
        "confidence": round(confidence, 2),
        "actual_outcome": actual_outcome,
        "key_signals": decode_customer_signals(row, CATEGORY_DECODERS),
    }


@app.get("/api/export-scored")
def export_scored_csv() -> StreamingResponse:
    df = active_state.store.copy()
    probs = df["RAW_RISK"].to_numpy()
    out = pd.DataFrame({
        "Customer": df.index.astype(str),
        "Default_Risk_Prob": np.round(probs, 4),
        "Default_Risk_Percent": np.round(probs * 100, 2),
        "Decision": np.where(probs >= THRESHOLD, "Bad Profile", "Good Profile"),
        "Risk_Tier": [_risk_tier(float(p)) for p in probs],
        "Confidence_Percent": np.round(np.where(probs >= THRESHOLD, probs, 1.0 - probs) * 100, 2),
    })
    if "ACTUAL_OUTCOME" in df.columns:
        out["Actual_Outcome"] = df["ACTUAL_OUTCOME"].values

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=scored_customers_report.csv"},
    )


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
