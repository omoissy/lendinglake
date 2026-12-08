from __future__ import annotations

import pandas as pd
from pydantic import BaseModel

MAX_EXAMPLES = 10


class ReconciliationReport(BaseModel):
    source_rows: int
    target_rows: int
    row_count_match: bool
    source_principal_sum: float
    target_principal_sum: float
    principal_diff: float
    duplicate_loan_ids: int
    source_duplicate_loan_ids: int = 0
    missing_in_target: int = 0
    extra_in_target: int = 0
    amount_mismatches: int = 0
    missing_in_target_examples: list[str] = []
    extra_in_target_examples: list[str] = []
    amount_mismatch_examples: list[str] = []
    passed: bool


def reconcile_source_to_target(
    source: pd.DataFrame,
    target: pd.DataFrame,
    tol: float = 1e-2,
    key: str = "loan_id",
    amount: str = "principal_usd",
) -> ReconciliationReport:
    """Source-to-target reconciliation at three levels.

    1. Row counts.
    2. Control totals: the sum of ``amount`` in source and target.
    3. Keys: duplicate keys on either side, keys missing from the target, keys present only in the
       target, and keys whose ``amount`` differs by more than ``tol``.

    Matching totals alone do not pass: offsetting per-key differences are reported as mismatches.
    """
    s_sum = float(source[amount].sum())
    t_sum = float(target[amount].sum())
    diff = abs(s_sum - t_sum)
    row_ok = len(source) == len(target)

    src_dups = int(source[key].duplicated().sum())
    tgt_dups = int(target[key].duplicated().sum())

    s_amounts = source.groupby(key)[amount].sum()
    t_amounts = target.groupby(key)[amount].sum()
    missing = sorted(set(s_amounts.index) - set(t_amounts.index))
    extra = sorted(set(t_amounts.index) - set(s_amounts.index))
    common = s_amounts.index.intersection(t_amounts.index)
    per_key_diff = (s_amounts.loc[common] - t_amounts.loc[common]).abs()
    mismatched = sorted(per_key_diff[per_key_diff > tol].index)

    passed = (
        row_ok
        and diff <= tol
        and src_dups == 0
        and tgt_dups == 0
        and not missing
        and not extra
        and not mismatched
    )
    return ReconciliationReport(
        source_rows=len(source),
        target_rows=len(target),
        row_count_match=row_ok,
        source_principal_sum=round(s_sum, 2),
        target_principal_sum=round(t_sum, 2),
        principal_diff=round(diff, 4),
        duplicate_loan_ids=tgt_dups,
        source_duplicate_loan_ids=src_dups,
        missing_in_target=len(missing),
        extra_in_target=len(extra),
        amount_mismatches=len(mismatched),
        missing_in_target_examples=[str(k) for k in missing[:MAX_EXAMPLES]],
        extra_in_target_examples=[str(k) for k in extra[:MAX_EXAMPLES]],
        amount_mismatch_examples=[str(k) for k in mismatched[:MAX_EXAMPLES]],
        passed=passed,
    )


def reconcile_bronze_to_gold(bronze: pd.DataFrame, gold: pd.DataFrame, tol: float = 1e-2) -> ReconciliationReport:
    """Backward-compatible name for :func:`reconcile_source_to_target` on the loan table."""
    return reconcile_source_to_target(bronze, gold, tol=tol)
