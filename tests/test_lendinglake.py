import unittest

import numpy as np
import pandas as pd

from lendinglake.credit_model import fit_logistic_pd
from lendinglake.monitoring import population_stability_index, validation_report
from lendinglake.reconcile import reconcile_bronze_to_gold


class TestLendingLake(unittest.TestCase):
    def test_reconciliation_detects_mismatch_and_passes_clean(self):
        b = pd.DataFrame([{"loan_id": "L1", "principal_usd": 100000.0}, {"loan_id": "L2", "principal_usd": 200000.0}])
        self.assertTrue(reconcile_bronze_to_gold(b, b.copy()).passed)
        bad = b.copy()
        bad.loc[0, "principal_usd"] = 90000.0
        self.assertFalse(reconcile_bronze_to_gold(b, bad).passed)

    def test_psi_detects_shift_and_validation_flags_drift(self):
        rng = np.random.default_rng(7)
        base = rng.normal(0.30, 0.05, 500)
        same = rng.normal(0.30, 0.05, 500)
        shifted = rng.normal(0.45, 0.08, 500)
        self.assertLess(population_stability_index(base, same), 0.10)
        psi_high = population_stability_index(base, shifted)
        self.assertGreater(psi_high, 0.25)
        rep = validation_report(psi_high, 0.12, True)
        self.assertEqual(rep["drift_status"], "red")

    def test_credit_model_learns_expected_direction(self):
        rng = np.random.default_rng(1)
        n = 300
        dti = rng.normal(0.35, 0.10, n)
        fico = rng.normal(700, 50, n)
        y = (rng.random(n) < (1 / (1 + np.exp(-(-2.0 + 5 * (dti - 0.35) - 0.03 * (fico - 700)))))).astype(int)
        df = pd.DataFrame({"dti": dti, "fico": fico, "dpd_90_plus": y})
        res = fit_logistic_pd(df, ["dti", "fico"])
        self.assertGreater(res["weights"]["dti"], 0)
        self.assertLess(res["weights"]["fico"], 0)


if __name__ == "__main__":
    unittest.main()
