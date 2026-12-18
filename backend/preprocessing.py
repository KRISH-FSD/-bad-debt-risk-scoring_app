"""Preprocessing and dataset-ingestion helpers for Bad Debt Risk Screening."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd


RAW_SIGNAL_COLS = ("RISK_SCORE", "SCORE_CR22", "NO_SCORE", "ENQUIRIES_12M", "DEFAULT_AMT")


def normalize_customer_id(series: pd.Series) -> pd.Series:
    """Normalize Customer IDs cleanly without trailing '.0' from float parsing."""
    s = series.astype(str).str.strip()
    return s.str.replace(r"\.0$", "", regex=True)


def clean_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply V2 deterministic row-level cleaning to raw merged customer/bureau columns."""
    df = df.copy()

    if "DOC_TYPE" in df.columns:
        df["DOC_TYPE"] = df["DOC_TYPE"].replace({"Australian Passport": "AU Passport"})

    for col in ["NO_STATUS_VCR183", "CD_STS_VCR184"]:
        if col in df.columns:
            s_str = df[col].astype(str).str.strip()
            num_vals = pd.to_numeric(s_str, errors="coerce")
            df[f"{col}_NUM"] = np.where(s_str == "-", 0.0, num_vals)
            df[f"{col}_CODE"] = np.where(
                num_vals.notna(),
                "NUMERIC",
                np.where(s_str.isin(["nan", "None", "", "<NA>"]), "Missing", s_str),
            )
            df = df.drop(columns=[col])

    for col in ["NO_SCORE", "NO_SCORE_CR21", "RISK_RELATIVE_CR21"]:
        if col in df.columns:
            num_col = pd.to_numeric(df[col], errors="coerce")
            sentinel_mask = num_col <= -900
            df[f"{col}_SENTINEL_FLAG"] = sentinel_mask.fillna(False).astype(int)
            df[col] = num_col.mask(sentinel_mask, np.nan)

    for col in ["RISK_SCORE", "SCORE_CR22"]:
        if col in df.columns:
            num_col = pd.to_numeric(df[col], errors="coerce")
            df[f"{col}_NEG_FLAG"] = (num_col < 0).fillna(False).astype(int)
            df[col] = num_col

    if "EMPLOYED_NO_MTHS" in df.columns:
        emp = pd.to_numeric(df["EMPLOYED_NO_MTHS"], errors="coerce")
        inv_emp = emp < 0
        df["EMPLOYED_NO_MTHS_INVALID_FLAG"] = inv_emp.fillna(False).astype(int)
        df["EMPLOYED_NO_MTHS"] = emp.mask(inv_emp, np.nan)

    if "NO_MONTHS_OLDEST_ACCOUNT" in df.columns:
        oldest = pd.to_numeric(df["NO_MONTHS_OLDEST_ACCOUNT"], errors="coerce")
        df["NO_MONTHS_OLDEST_ACCOUNT"] = oldest.mask(oldest < 0, np.nan)

    return df


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply V2 stateless domain feature engineering."""
    df = df.copy()

    def num(col: str) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype=float)

    enq6 = num("ENQUIRIES_6M")
    enq12 = num("ENQUIRIES_12M")
    df["ENQUIRIES_7_12M"] = (enq12 - enq6).clip(lower=0)

    e1_22 = num("ENQUIRY_CNT_1M_CR22")
    e3_22 = num("ENQUIRY_CNT_3M_CR22")
    e6_22 = num("ENQUIRY_CNT_6M_CR22")
    e12_22 = num("ENQUIRY_CNT_12M_CR22")
    df["ENQUIRY_CNT_2_3M_CR22"] = (e3_22 - e1_22).clip(lower=0)
    df["ENQUIRY_CNT_4_6M_CR22"] = (e6_22 - e3_22).clip(lower=0)
    df["ENQUIRY_CNT_7_12M_CR22"] = (e12_22 - e6_22).clip(lower=0)

    df["VCR_13_24M"] = (num("NO_MONTHS_VCR226") - num("NO_MONTHS_VCR221")).clip(lower=0)
    df["WORST_DIFF_24M_12M"] = num("WORST_24M") - num("WORST_12M")

    loan22_cols = [c for c in ["CREDIT_CARD_AMT_CR22", "OVERDRAFT_AMT_CR22", "PERSONAL_LOAN_AMT_CR22", "AUTO_LOAN_AMT_CR22"] if c in df.columns]
    df["TOTAL_LOAN_AMT_CR22"] = df[loan22_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1) if loan22_cols else np.nan

    loan21_cols = [c for c in ["OVERDRAFT_AMT_CR21", "PERSONAL_LOAN_AMT_CR21", "AUTO_LOAN_AMT_CR21"] if c in df.columns]
    df["TOTAL_LOAN_AMT_CR21"] = df[loan21_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1) if loan21_cols else np.nan

    df["ENQUIRY_VELOCITY_6M_12M"] = enq6 / (enq12 + 1.0)
    df["SCORE_DIFF_CR22_RISK"] = num("SCORE_CR22") - num("RISK_SCORE")
    df["DEFAULT_TO_OPEN_RATIO_CR22"] = num("DEFAULT_OPEN_CNT_CR22") / (num("OPEN_ACCT_CR22") + 1.0)

    df["MISSING_EMPLOYMENT_FLAG"] = df["EMPLOYED_TYPE"].isna().astype(int) if "EMPLOYED_TYPE" in df.columns else 1
    df["SCORE_CR22_MISSING_FLAG"] = num("SCORE_CR22").isna().astype(int)
    df["NO_ADDRESS_MISSING_FLAG"] = num("NO_ADDRESS_AT_MONTHS").isna().astype(int)

    if "HAS_ADDITIONAL_INFO" not in df.columns:
        df["HAS_ADDITIONAL_INFO"] = (~num("SCORE_CR22").isna()).astype(int) if "SCORE_CR22" in df.columns else 1

    return df


def read_uploaded_dataframe(filename: str, content: bytes) -> pd.DataFrame:
    """Parse an uploaded .csv, .csv.gz, .gz, or .xlsx/.xlsm file into a DataFrame."""
    lower = filename.lower()
    buf = io.BytesIO(content)
    if lower.endswith(".csv.gz") or lower.endswith(".gz"):
        return pd.read_csv(buf, compression="gzip", low_memory=False)
    if lower.endswith(".csv"):
        return pd.read_csv(buf, low_memory=False)
    if lower.endswith(".xlsx") or lower.endswith(".xlsm"):
        return pd.read_excel(buf)
    raise ValueError("Unsupported file format. Please upload a .csv, .csv.gz, or .xlsx/.xlsm file.")


def prepare_dataset_for_scoring(
    raw_df: pd.DataFrame,
    bundle: dict[str, Any],
    default_store: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """
    Convert an uploaded DataFrame into the 50 model features indexed by Customer ID.
    Supports:
      - 'prebuilt': file already contains all 50 selected_features
      - 'raw': file contains raw bureau/customer columns (applies full V2 pipeline)
      - 'id_lookup': file contains Customer IDs matched against default_store
    """
    df = raw_df.copy()
    selected_features: list[str] = bundle["selected_features"]

    if "Customer" not in df.columns:
        if "CUSTOMER_ID" in df.columns:
            df["Customer"] = df["CUSTOMER_ID"]
        else:
            df["Customer"] = [f"UPLOAD_{i + 1}" for i in range(len(df))]

    df["Customer"] = normalize_customer_id(df["Customer"])
    df = df.drop_duplicates(subset=["Customer"], keep="first").copy()

    actual_outcome = None
    for outcome_col in ["ACTUAL_OUTCOME", "OUTCOME"]:
        if outcome_col in df.columns:
            actual_outcome = df[outcome_col].astype(str).values
            break

    # 1. Prebuilt 50-feature matrix (e.g. customers.csv.gz format)
    if all(col in df.columns for col in selected_features):
        feature_df = df[selected_features].apply(pd.to_numeric, errors="coerce")
        # Fill any missing values via training medians if needed
        medians = default_store[selected_features].median()
        feature_df = feature_df.fillna(medians)
        mode = "prebuilt"

    # 2. Raw customer + bureau columns -> apply full V2 cleaning, features, caps & tree_preprocessor
    elif any(col in df.columns for col in RAW_SIGNAL_COLS):
        all_tree_features: list[str] = bundle["all_tree_features"]
        upper_caps: dict[str, float] = bundle["upper_caps"]
        tree_preprocessor = bundle["tree_preprocessor"]

        cleaned = clean_raw_features(df)
        engineered = engineer_domain_features(cleaned)

        _, _, cat_cols = zip(*[
            (n, t, list(c)) for n, t, c in tree_preprocessor.transformers_
        ])
        cat_col_set = set(cat_cols[1]) if len(cat_cols) > 1 else set()

        for col in all_tree_features:
            if col not in engineered.columns:
                engineered[col] = "Missing" if col in cat_col_set else np.nan

        for col, cap_val in upper_caps.items():
            if col in engineered.columns:
                engineered[col] = pd.to_numeric(engineered[col], errors="coerce").clip(upper=cap_val)

        transformed = tree_preprocessor.transform(engineered[all_tree_features])
        tree_df = pd.DataFrame(
            transformed,
            columns=tree_preprocessor.get_feature_names_out(),
            index=df.index,
        )
        feature_df = tree_df[selected_features].copy()
        mode = "raw"

    # 3. Customer ID list -> look up matching Customer IDs in the built-in store
    else:
        matched = default_store.loc[default_store.index.intersection(df["Customer"])]
        if matched.empty:
            raise ValueError(
                "Uploaded file does not match the 50 model features, raw credit columns, "
                "or any Customer IDs in the built-in dataset."
            )
        out = matched[selected_features].copy()
        if "ACTUAL_OUTCOME" in matched.columns:
            out["ACTUAL_OUTCOME"] = matched["ACTUAL_OUTCOME"].values
        return out, "id_lookup"

    result = feature_df.copy()
    result.index = df["Customer"].values
    result.index.name = "Customer"
    if actual_outcome is not None:
        result["ACTUAL_OUTCOME"] = actual_outcome
    return result, mode


def build_category_decoders(bundle: dict[str, Any]) -> dict[str, list[str]]:
    """Extract human-readable category labels from OrdinalEncoder inside tree_preprocessor."""
    decoders: dict[str, list[str]] = {}
    tree_preprocessor = bundle["tree_preprocessor"]
    cat_pipe = tree_preprocessor.named_transformers_.get("cat")
    if cat_pipe is None:
        return decoders
    enc = cat_pipe.named_steps.get("enc")
    if enc is None:
        return decoders
    cat_cols = []
    for name, _, cols in tree_preprocessor.transformers_:
        if name == "cat":
            cat_cols = list(cols)
            break
    for col, cats in zip(cat_cols, enc.categories_):
        decoders[col] = [str(x) for x in cats]
    return decoders


def decode_customer_signals(
    row: pd.Series,
    decoders: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Format key applicant risk indicators cleanly for UI display."""
    specs = [
        ("RISK_SCORE", "Risk Score", "num"),
        ("SCORE_CR22", "Bureau Score (CR22)", "num"),
        ("NO_SCORE", "Credit Rater Score (CR21)", "num"),
        ("DEFAULT_AMT", "Current Default Amt", "currency"),
        ("TOTAL_LOAN_AMT_CR22", "Total Loan Exposure (CR22)", "currency"),
        ("NO_MONTHS_OLDEST_ACCOUNT", "Oldest Account (Months)", "months"),
        ("NO_ADDRESS_AT_MONTHS", "Time at Address (Months)", "months"),
        ("EMPLOYED_NO_MTHS", "Employment Tenure (Months)", "months"),
        ("ENQUIRIES_12M", "Credit Enquiries (12M)", "int"),
        ("RESIDENTIAL", "Residential Status", "cat"),
        ("DOC_TYPE", "Document Type", "cat"),
        ("VISA_TYPE", "Visa / Residency", "cat"),
    ]
    signals: list[dict[str, str]] = []
    for col, label, kind in specs:
        if col not in row.index or pd.isna(row[col]):
            continue
        val = row[col]
        if kind == "cat":
            idx = int(round(float(val)))
            cats = decoders.get(col, [])
            display = cats[idx] if 0 <= idx < len(cats) else str(val)
        elif kind == "currency":
            display = f"${float(val):,.0f}"
        elif kind == "months":
            display = f"{int(round(float(val)))} mos"
        elif kind == "int":
            display = f"{int(round(float(val)))}"
        else:
            display = f"{float(val):.0f}" if float(val).is_integer() else f"{float(val):.2f}"
        signals.append({"feature": col, "label": label, "value": display})
    return signals
