import unittest

import numpy as np
import pandas as pd

from lendinglake.credit_model import fit_logistic_pd, holdout_split
from lendinglake.monitoring import population_stability_index, validation_report
from lendinglake.reconcile import reconcile_bronze_to_gold, reconcile_source_to_target
from lendinglake.transforms import bronze_to_silver, silver_to_gold


class TestLendingLake(unittest.TestCase):
    def test_reconciliation_detects_mismatch_and_passes_clean(self):
        b = pd.DataFrame([{"loan_id": "L1", "principal_usd": 100000.0}, {"loan_id": "L2", "principal_usd": 200000.0}])
        self.assertTrue(reconcile_bronze_to_gold(b, b.copy()).passed)
        bad = b.copy()
        bad.loc[0, "principal_usd"] = 90000.0
        self.assertFalse(reconcile_bronze_to_gold(b, bad).passed)

    def test_reconciliation_catches_offsetting_per_key_differences(self):
        src = pd.DataFrame({"loan_id": ["L1", "L2", "L3"], "principal_usd": [100.0, 200.0, 300.0]})
        tgt = pd.DataFrame({"loan_id": ["L1", "L2", "L3"], "principal_usd": [150.0, 150.0, 300.0]})
        rep = reconcile_source_to_target(src, tgt)
        self.assertTrue(rep.row_count_match)
        self.assertEqual(rep.principal_diff, 0.0)
        self.assertEqual(rep.amount_mismatches, 2)
        self.assertEqual(rep.amount_mismatch_examples, ["L1", "L2"])
        self.assertFalse(rep.passed)

    def test_reconciliation_catches_missing_and_extra_keys_with_equal_counts_and_totals(self):
        src = pd.DataFrame({"loan_id": ["L1", "L2"], "principal_usd": [100.0, 200.0]})
        tgt = pd.DataFrame({"loan_id": ["L1", "L9"], "principal_usd": [100.0, 200.0]})
        rep = reconcile_source_to_target(src, tgt)
        self.assertTrue(rep.row_count_match)
        self.assertEqual(rep.principal_diff, 0.0)
        self.assertEqual((rep.missing_in_target, rep.extra_in_target), (1, 1))
        self.assertEqual(rep.missing_in_target_examples, ["L2"])
        self.assertEqual(rep.extra_in_target_examples, ["L9"])
        self.assertFalse(rep.passed)

    def test_reconciliation_flags_duplicate_keys(self):
        src = pd.DataFrame({"loan_id": ["L1", "L2"], "principal_usd": [100.0, 200.0]})
        tgt = pd.DataFrame({"loan_id": ["L1", "L1"], "principal_usd": [100.0, 200.0]})
        rep = reconcile_source_to_target(src, tgt)
        self.assertEqual(rep.duplicate_loan_ids, 1)
        self.assertFalse(rep.passed)

    def test_bronze_to_silver_to_gold_quarantines_and_reconciles(self):
        bronze = pd.DataFrame(
            {
                "loan_id": ["L1", "L2", "L2", " L3 ", "L4", "L5"],
                "principal_usd": [100.0, 200.0, 200.0, 300.0, -5.0, 400.0],
                "dti": [0.3, 0.4, 0.4, 0.2, 0.3, 0.3],
                "fico": [700.0, 650.0, 650.0, 760.0, 700.0, 990.0],
                "ltv": [0.8, 0.7, 0.7, 0.6, 0.8, 0.8],
                "dpd_90_plus": [0, 1, 1, 0, 0, 0],
            }
        )
        silver, quarantine = bronze_to_silver(bronze)
        self.assertEqual(len(silver) + len(quarantine), len(bronze))
        self.assertEqual(sorted(silver["loan_id"]), ["L1", "L2", "L3"])
        self.assertEqual(
            sorted(quarantine["quarantine_reason"]), ["duplicate_loan_id", "invalid_fico", "invalid_principal_usd"]
        )
        gold = silver_to_gold(silver)
        self.assertEqual(list(gold["fico_band"]), ["prime", "near_prime", "super_prime"])
        self.assertTrue(reconcile_source_to_target(silver, gold).passed)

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
        self.assertNotIn("brier_score_holdout", res)

    def test_brier_score_is_reported_on_held_out_rows(self):
        rng = np.random.default_rng(3)
        n = 400
        dti = rng.normal(0.35, 0.10, n)
        y = (rng.random(n) < (1 / (1 + np.exp(-(-1.5 + 6 * (dti - 0.35)))))).astype(int)
        df = pd.DataFrame({"loan_id": [f"L{i}" for i in range(n)], "dti": dti, "dpd_90_plus": y})
        train, test = holdout_split(df, test_size=0.25, seed=0)
        self.assertEqual((len(train), len(test)), (300, 100))
        self.assertFalse(set(train["loan_id"]) & set(test["loan_id"]))
        res = fit_logistic_pd(train, ["dti"], test_df=test)
        self.assertEqual((res["n_train"], res["n_test"]), (300, 100))
        self.assertLess(res["brier_score_holdout"], res["brier_score_holdout_baseline"])

    def test_time_based_holdout_keeps_latest_rows_for_test(self):
        df = pd.DataFrame({"month": [5, 1, 4, 2, 3], "x": range(5)})
        train, test = holdout_split(df, test_size=0.4, time_col="month")
        self.assertEqual(sorted(test["month"]), [4, 5])
        self.assertLess(train["month"].max(), test["month"].min())


if __name__ == "__main__":
    unittest.main()
