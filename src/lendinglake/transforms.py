"""Bronze, silver and gold transforms for the loan table, implemented in pandas.

- Bronze: raw loan records as received, possibly with duplicate keys and invalid values.
- Silver: one validated row per ``loan_id``. Rows that fail a check are moved to a quarantine table
  with a reason instead of being dropped silently.
- Gold: the model-ready loan table, built from silver, with a derived FICO band.
"""

from __future__ import annotations

import pandas as pd

LOAN_COLUMNS = ["loan_id", "principal_usd", "dti", "fico", "ltv", "dpd_90_plus"]

# Column -> (min, max) inclusive. Values outside the range, or missing, are quarantined.
VALID_RANGES = {
    "principal_usd": (0.01, 10_000_000.0),
    "dti": (0.0, 1.5),
    "fico": (300.0, 850.0),
    "ltv": (0.0, 1.5),
    "dpd_90_plus": (0, 1),
}

FICO_BANDS = [(300, 580, "subprime"), (580, 670, "near_prime"), (670, 740, "prime"), (740, 851, "super_prime")]


def bronze_to_silver(bronze: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and deduplicate bronze rows. Returns ``(silver, quarantine)``.

    Every bronze row ends up in exactly one of the two outputs, so
    ``len(silver) + len(quarantine) == len(bronze)``.
    """
    df = bronze[LOAN_COLUMNS].copy()
    df["loan_id"] = df["loan_id"].astype("string").str.strip()
    for col in VALID_RANGES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    reason[df["loan_id"].isna() | (df["loan_id"] == "")] = "missing_loan_id"
    for col, (lo, hi) in VALID_RANGES.items():
        bad = reason.isna() & (df[col].isna() | (df[col] < lo) | (df[col] > hi))
        reason[bad] = f"invalid_{col}"
    dup = reason.isna() & df["loan_id"].duplicated(keep="first") & df["loan_id"].notna()
    reason[dup] = "duplicate_loan_id"

    quarantine = df[reason.notna()].assign(quarantine_reason=reason[reason.notna()])
    silver = df[reason.isna()].copy()
    silver["dpd_90_plus"] = silver["dpd_90_plus"].astype(int)
    silver["loan_id"] = silver["loan_id"].astype(str)
    return silver.reset_index(drop=True), quarantine.reset_index(drop=True)


def _fico_band(score: float) -> str:
    for lo, hi, name in FICO_BANDS:
        if lo <= score < hi:
            return name
    raise ValueError(f"FICO score out of range: {score}")


def silver_to_gold(silver: pd.DataFrame) -> pd.DataFrame:
    """Build the model-ready gold loan table from validated silver rows."""
    gold = silver[LOAN_COLUMNS].copy()
    gold["fico_band"] = gold["fico"].map(_fico_band)
    return gold.sort_values("loan_id").reset_index(drop=True)
