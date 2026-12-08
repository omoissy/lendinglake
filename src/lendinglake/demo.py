from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lendinglake.credit_model import fit_logistic_pd, holdout_split
from lendinglake.monitoring import population_stability_index, validation_report
from lendinglake.reconcile import reconcile_source_to_target
from lendinglake.transforms import bronze_to_silver, silver_to_gold


def run_demo() -> dict:
    rng = np.random.default_rng(42)
    n = 200
    dti = rng.normal(0.35, 0.10, n).clip(0.05, 0.75)
    fico = rng.normal(690, 55, n).clip(520, 840)
    ltv = rng.normal(0.78, 0.12, n).clip(0.30, 1.0)
    logit = -2.2 + 4.5 * (dti - 0.35) - 0.02 * (fico - 690) + 2.0 * (ltv - 0.78)
    dpd90 = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)

    bronze = pd.DataFrame(
        {
            "loan_id": [f"LN-{i:04d}" for i in range(n)],
            "principal_usd": np.round(rng.uniform(120000, 550000, n), 2),
            "dti": np.round(dti, 4),
            "fico": np.round(fico, 1),
            "ltv": np.round(ltv, 4),
            "dpd_90_plus": dpd90,
        }
    )
    # Simulate raw-feed defects in bronze: three re-sent records and two rows with invalid values.
    defects = bronze.iloc[[5, 17, 42]].copy()
    bad_values = bronze.iloc[[60, 61]].copy()
    bad_values["loan_id"] = ["LN-9000", "LN-9001"]
    bad_values.loc[:, "fico"] = [950.0, np.nan]
    bronze = pd.concat([bronze, defects, bad_values], ignore_index=True)

    silver, quarantine = bronze_to_silver(bronze)
    gold = silver_to_gold(silver)
    bronze_to_silver_summary = {
        "bronze_rows": len(bronze),
        "silver_rows": len(silver),
        "quarantined_rows": len(quarantine),
        "all_rows_accounted_for": len(bronze) == len(silver) + len(quarantine),
        "quarantine_reasons": quarantine["quarantine_reason"].value_counts().sort_index().to_dict(),
    }
    recon = reconcile_source_to_target(silver, gold)

    train, test = holdout_split(gold, test_size=0.3, seed=42)
    model_res = fit_logistic_pd(train, ["dti", "fico", "ltv"], test_df=test)
    shifted_dti = rng.normal(0.42, 0.11, n).clip(0.05, 0.85)
    psi = population_stability_index(train["dti"].to_numpy(), shifted_dti)
    val = validation_report(
        psi,
        model_res["brier_score_holdout"],
        recon.passed and bronze_to_silver_summary["all_rows_accounted_for"],
    )

    out = {
        "bronze_to_silver": bronze_to_silver_summary,
        "silver_to_gold_reconciliation": recon.model_dump(),
        "credit_model": model_res,
        "validation": val,
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_demo()
