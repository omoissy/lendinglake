from __future__ import annotations

import pandas as pd
from pydantic import BaseModel


class ReconciliationReport(BaseModel):
    source_rows: int
    target_rows: int
    row_count_match: bool
    source_principal_sum: float
    target_principal_sum: float
    principal_diff: float
    duplicate_loan_ids: int
    passed: bool


def reconcile_bronze_to_gold(bronze: pd.DataFrame, gold: pd.DataFrame, tol: float = 1e-2) -> ReconciliationReport:
    """3-tier source-to-target reconciliation: row counts, principal totals, and primary-key uniqueness."""
    b_sum = float(bronze["principal_usd"].sum())
    g_sum = float(gold["principal_usd"].sum())
    diff = abs(b_sum - g_sum)
    dups = int(gold["loan_id"].duplicated().sum())
    row_ok = len(bronze) == len(gold)
    passed = row_ok and (diff <= tol) and (dups == 0)
    return ReconciliationReport(
        source_rows=len(bronze),
        target_rows=len(gold),
        row_count_match=row_ok,
        source_principal_sum=round(b_sum, 2),
        target_principal_sum=round(g_sum, 2),
        principal_diff=round(diff, 4),
        duplicate_loan_ids=dups,
        passed=passed,
    )
