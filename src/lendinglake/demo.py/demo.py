from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lendinglake.credit_model import fit_logistic_pd
from lendinglake.monitoring import population_stability_index, validation_report
from lendinglake.reconcile import reconcile_bronze_to_gold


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
    gold = bronze.copy()
    recon = reconcile_bronze_to_gold(bronze, gold)
    model_res = fit_logistic_pd(gold, ["dti", "fico", "ltv"])
    shifted_dti = rng.normal(0.42, 0.11, n).clip(0.05, 0.85)
    psi = population_stability_index(dti, shifted_dti)
    val = validation_report(psi, model_res["brier_score"], recon.passed)

    out = {"reconciliation": (recon.model_dump() if hasattr(recon, 'model_dump') else recon.dict()), "credit_model": model_res, "validation": val}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_demo()
