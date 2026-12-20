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
    default_display_store: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Convert an uploaded DataFrame into:
      1) model_df (50 selected_features indexed by Customer ID)
      2) display_df (ALL columns present in the uploaded/lookup file indexed by Customer ID)
      3) mode ('prebuilt', 'raw', or 'id_lookup')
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

    # Preserve ALL original columns (except ID / outcome) for the 'View all information' popup
    excluded_display = {"Customer", "CUSTOMER_ID", "OUTCOME", "ACTUAL_OUTCOME", "RAW_RISK"}
    display_cols = [c for c in df.columns if c not in excluded_display]
    display_df = df[display_cols].copy()
    display_df.index = df["Customer"].values
    display_df.index.name = "Customer"

    # 1. Prebuilt 50-feature matrix (e.g. customers.csv.gz format)
    if all(col in df.columns for col in selected_features):
        feature_df = df[selected_features].apply(pd.to_numeric, errors="coerce")
        if not default_store.empty:
            medians = default_store[selected_features].median()
        else:
            tp = bundle["tree_preprocessor"]
            num_cols = list(tp.transformers_[0][2])
            num_stats = dict(zip(num_cols, tp.named_transformers_["num"].statistics_))
            medians = pd.Series({c: num_stats.get(c, 0.0) for c in selected_features})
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
        disp = (
            default_display_store.loc[matched.index].copy()
            if default_display_store is not None
            else out[selected_features].copy()
        )
        return out, disp, "id_lookup"

    result = feature_df.copy()
    result.index = df["Customer"].values
    result.index.name = "Customer"
    if actual_outcome is not None:
        result["ACTUAL_OUTCOME"] = actual_outcome
    return result, display_df, mode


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


FEATURE_METADATA: dict[str, tuple[str, str]] = {
    # Scores & Risk
    "RISK_SCORE": ("Overall Credit Risk Score", "Scores"),
    "SCORE_CR22": ("Bureau Score (CR22)", "Scores"),
    "NO_SCORE": ("Credit Rater Score (CR21)", "Scores"),
    "RISK_RELATIVE_CR21": ("Relative Risk Index (CR21)", "Scores"),
    "SCORECARD": ("Scorecard Segment", "Scores"),
    "SCORE_DIFF_CR22_RISK": ("Score Gap (CR22 - Risk Score)", "Scores"),
    # Applicant Profile
    "RESIDENTIAL": ("Residential Status", "Profile"),
    "DOC_TYPE": ("Identity Document Type", "Profile"),
    "VISA_TYPE": ("Visa / Residency Type", "Profile"),
    "LICENCE_AVAILABLE": ("Driver Licence Verification", "Profile"),
    "CD_OCCUPATION": ("Occupation Code", "Profile"),
    "EMPLOYED_TYPE": ("Employment Type", "Profile"),
    "EMPLOYED_NO_MTHS": ("Employment Tenure (Months)", "Profile"),
    "NO_ADDRESS_AT_MONTHS": ("Time at Current Address (Months)", "Profile"),
    "NO_MONTHS_OLDEST_ACCOUNT": ("Oldest Credit Account (Months)", "Profile"),
    "HAS_ADDITIONAL_INFO": ("Bureau Match Available", "Profile"),
    # Loans & Accounts
    "OPEN_ACCT_CR22": ("Open Accounts (CR22)", "Loans"),
    "CLOSED_ACCT_CR22": ("Closed Accounts (CR22)", "Loans"),
    "MORTGAGE_CR22": ("Mortgage Accounts (CR22)", "Loans"),
    "CREDIT_CARD_CR22": ("Credit Card Accounts (CR22)", "Loans"),
    "TELCO_CR22": ("Telecom Accounts (CR22)", "Loans"),
    "UTILITIES_CR22": ("Utilities Accounts (CR22)", "Loans"),
    "OVERDRAFT_CR22": ("Overdraft Accounts (CR22)", "Loans"),
    "PERSONAL_LOAN_CR22": ("Personal Loan Accounts (CR22)", "Loans"),
    "AUTO_LOAN_CR22": ("Auto Loan Accounts (CR22)", "Loans"),
    "CREDIT_CARD_AMT_CR22": ("Credit Card Balance (CR22)", "Loans"),
    "OVERDRAFT_AMT_CR22": ("Overdraft Balance (CR22)", "Loans"),
    "PERSONAL_LOAN_AMT_CR22": ("Personal Loan Balance (CR22)", "Loans"),
    "AUTO_LOAN_AMT_CR22": ("Auto Loan Balance (CR22)", "Loans"),
    "TOTAL_LOAN_AMT_CR22": ("Total Loan Exposure (CR22)", "Loans"),
    "OPEN_ACCT_CR21": ("Open Accounts (CR21)", "Loans"),
    "CLOSED_ACCT_CR21": ("Closed Accounts (CR21)", "Loans"),
    "MORTGAGE_CR21": ("Mortgage Accounts (CR21)", "Loans"),
    "CREDIT_CARD_CR21": ("Credit Card Accounts (CR21)", "Loans"),
    "TELCO_CR21": ("Telecom Accounts (CR21)", "Loans"),
    "UTILITIES_CR21": ("Utilities Accounts (CR21)", "Loans"),
    "OVERDRAFT_CR21": ("Overdraft Accounts (CR21)", "Loans"),
    "PERSONAL_LOAN_CR21": ("Personal Loan Accounts (CR21)", "Loans"),
    "AUTO_LOAN_CR21": ("Auto Loan Accounts (CR21)", "Loans"),
    "OVERDRAFT_AMT_CR21": ("Overdraft Balance (CR21)", "Loans"),
    "PERSONAL_LOAN_AMT_CR21": ("Personal Loan Balance (CR21)", "Loans"),
    "AUTO_LOAN_AMT_CR21": ("Auto Loan Balance (CR21)", "Loans"),
    "TOTAL_LOAN_AMT_CR21": ("Total Loan Exposure (CR21)", "Loans"),
    # Defaults & Delinquency
    "DEFAULT_AMT": ("Current Default Amount", "Defaults"),
    "DEFAULTS_12M": ("Defaults in Last 12M", "Defaults"),
    "DEROGATORIES": ("Total Derogatory Marks", "Defaults"),
    "NO_MONTHS_VCR221": ("Late Payments >30d (12M)", "Defaults"),
    "NO_MONTHS_VCR226": ("Late Payments >30d (24M)", "Defaults"),
    "VCR_13_24M": ("Late Payments >30d (13–24M)", "Defaults"),
    "NO_STATUS_VCR183_NUM": ("Credit Card Missed Payments", "Defaults"),
    "NO_STATUS_VCR183_CODE": ("Credit Card Status Code", "Defaults"),
    "CD_STS_VCR184_NUM": ("Personal Loan Missed Payments", "Defaults"),
    "CD_STS_VCR184_CODE": ("Personal Loan Status Code", "Defaults"),
    "DEFAULT_CNT_CR22": ("Default Count (CR22)", "Defaults"),
    "DEFAULT_OPEN_CNT_CR22": ("Open Default Accounts (CR22)", "Defaults"),
    "DEFAULT_CNT_3M_CR22": ("Defaults Last 3M (CR22)", "Defaults"),
    "DEFAULT_CNT_6M_CR22": ("Defaults Last 6M (CR22)", "Defaults"),
    "DEFAULT_CNT_12M_CR22": ("Defaults Last 12M (CR22)", "Defaults"),
    "DEFAULT_UNPAID_AMT_CR22": ("Unpaid Default Amount (CR22)", "Defaults"),
    "DEFAULT_TO_OPEN_RATIO_CR22": ("Default-to-Open Account Ratio", "Defaults"),
    "DEFAULT_CNT_CR21": ("Default Count (CR21)", "Defaults"),
    "DEFAULT_OPEN_CNT_CR21": ("Open Default Accounts (CR21)", "Defaults"),
    "DEFAULT_CNT_3M_CR21": ("Defaults Last 3M (CR21)", "Defaults"),
    "DEFAULT_CNT_6M_CR21": ("Defaults Last 6M (CR21)", "Defaults"),
    "DEFAULT_CNT_12M_CR21": ("Defaults Last 12M (CR21)", "Defaults"),
    "WORST_1M": ("Worst Account Status (1M)", "Defaults"),
    "WORST_3M": ("Worst Account Status (3M)", "Defaults"),
    "WORST_6M": ("Worst Account Status (6M)", "Defaults"),
    "WORST_12M": ("Worst Account Status (12M)", "Defaults"),
    "WORST_18M": ("Worst Account Status (18M)", "Defaults"),
    "WORST_24M": ("Worst Account Status (24M)", "Defaults"),
    "WORST_DIFF_24M_12M": ("Worst Status Trend (24M - 12M)", "Defaults"),
    # Credit Enquiries
    "ENQUIRIES_6M": ("Credit Enquiries (6M)", "Enquiries"),
    "ENQUIRIES_12M": ("Credit Enquiries (12M)", "Enquiries"),
    "ENQUIRIES_7_12M": ("Credit Enquiries (7–12M)", "Enquiries"),
    "ENQUIRY_VELOCITY_6M_12M": ("Enquiry Velocity (6M / 12M)", "Enquiries"),
    "ENQUIRY_CNT_CR22": ("Total Enquiry Count (CR22)", "Enquiries"),
    "ENQUIRY_CNT_1M_CR22": ("Enquiries Last 1M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_2_3M_CR22": ("Enquiries 2–3M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_3M_CR22": ("Enquiries Last 3M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_4_6M_CR22": ("Enquiries 4–6M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_6M_CR22": ("Enquiries Last 6M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_7_12M_CR22": ("Enquiries 7–12M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_12M_CR22": ("Enquiries Last 12M (CR22)", "Enquiries"),
    "ENQUIRY_CNT_CR21": ("Total Enquiry Count (CR21)", "Enquiries"),
    "ENQUIRY_CNT_1M_CR21": ("Enquiries Last 1M (CR21)", "Enquiries"),
    "ENQUIRY_CNT_3M_CR21": ("Enquiries Last 3M (CR21)", "Enquiries"),
    "ENQUIRY_CNT_6M_CR21": ("Enquiries Last 6M (CR21)", "Enquiries"),
    "ENQUIRY_CNT_12M_CR21": ("Enquiries Last 12M (CR21)", "Enquiries"),
    "ENQUIRY_MAX_AMT_1M": ("Max Enquiry Amount (1M)", "Enquiries"),
    "ENQUIRY_MAX_AMT_3M": ("Max Enquiry Amount (3M)", "Enquiries"),
    "ENQUIRY_MAX_AMT_6M": ("Max Enquiry Amount (6M)", "Enquiries"),
    "ENQUIRY_MAX_AMT_12M": ("Max Enquiry Amount (12M)", "Enquiries"),
    # Data Quality Flags
    "NO_SCORE_SENTINEL_FLAG": ("Missing CR21 Score Sentinel Flag", "Flags"),
    "RISK_RELATIVE_CR21_SENTINEL_FLAG": ("Relative Risk Sentinel Flag", "Flags"),
    "RISK_SCORE_NEG_FLAG": ("Negative Risk Score Flag", "Flags"),
    "SCORE_CR22_NEG_FLAG": ("Negative CR22 Score Flag", "Flags"),
    "EMPLOYED_NO_MTHS_INVALID_FLAG": ("Invalid Employment Tenure Flag", "Flags"),
    "MISSING_EMPLOYMENT_FLAG": ("Missing Employment Type Flag", "Flags"),
    "SCORE_CR22_MISSING_FLAG": ("Missing CR22 Score Flag", "Flags"),
    "NO_ADDRESS_MISSING_FLAG": ("Missing Address Tenure Flag", "Flags"),
}


def decode_all_customer_features(
    row: pd.Series,
    decoders: dict[str, list[str]],
    decode_cats: bool = True,
) -> list[dict[str, str]]:
    """Decode ALL available columns for a customer into human-readable pairs with categories."""
    items: list[dict[str, str]] = []
    skip_cols = {"Customer", "CUSTOMER_ID", "OUTCOME", "ACTUAL_OUTCOME", "RAW_RISK"}
    for col in row.index:
        if col in skip_cols:
            continue
        val = row[col]
        if pd.isna(val):
            display = "—"
        elif decode_cats and col in decoders:
            try:
                idx = int(round(float(val)))
                cats = decoders[col]
                display = cats[idx] if 0 <= idx < len(cats) else str(val)
            except (ValueError, TypeError):
                display = str(val)
        elif isinstance(val, (int, float, np.number)) or (
            isinstance(val, str) and _is_float_str(val)
        ):
            fval = float(val)
            if col.endswith("_FLAG") or col == "HAS_ADDITIONAL_INFO":
                display = "Yes (1)" if int(round(fval)) == 1 else "No (0)"
            elif "_AMT" in col:
                display = f"${fval:,.0f}" if fval.is_integer() else f"${fval:,.2f}"
            elif fval.is_integer():
                display = f"{int(fval):,}"
            else:
                display = f"{fval:.4f}".rstrip("0").rstrip(".")
        else:
            display = str(val)

        if col in FEATURE_METADATA:
            label, category = FEATURE_METADATA[col]
        else:
            label = col.replace("_", " ").title()
            category = "Other"

        items.append({
            "feature": col,
            "label": label,
            "category": category,
            "value": display,
        })
    return items


def _is_float_str(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
