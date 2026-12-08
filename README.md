# LendingLake

Consumer lending medallion (bronze, silver, gold) pipeline in pandas, 3-tier source-to-target reconciliation, 90+ DPD credit risk modeling, and automated drift/validation reporting that references the revised interagency model risk management guidance issued by the Federal Reserve, OCC and FDIC on April 17, 2026 (SR 26-2 / OCC Bulletin 2026-13, which replaced SR 11-7). The validation output covers part of the evidence that guidance describes; it is not a complete model validation.

## What Is Built (Phase 1–2 MVP)
- **Medallion Transforms (`src/lendinglake/transforms.py`):** Bronze to silver validates ranges, trims keys and removes duplicate loan IDs, moving every rejected row to a quarantine table with a reason; silver to gold builds the model-ready loan table with a derived FICO band.
- **3-Tier Reconciliation (`src/lendinglake/reconcile.py`):** Verifies source-to-target row counts, principal control totals, and key-level matches: duplicate, missing and extra loan IDs and per-loan principal differences, so offsetting errors that leave totals unchanged still fail. The demo reconciles silver to gold and checks that every bronze row lands in silver or quarantine.
- **90+ DPD Credit Model (`src/lendinglake/credit_model.py`):** Regularized logistic PD baseline with standardized feature weights (reason codes). The Brier score is measured on a held-out 30% split and reported next to the in-sample Brier score and a base-rate baseline. The demo split is random with a fixed seed because the synthetic data has no dates; `holdout_split` holds out the latest loans when a date column is given.
- **Drift & Validation Reporting (`src/lendinglake/monitoring.py`):** Population Stability Index (PSI) drift detection (`green`/`amber`/`red`) and automated model validation evidence output. In the demo, drift is checked against a deliberately shifted synthetic DTI sample.

All data is synthetic and generated in `src/lendinglake/demo.py` with a fixed seed, including a few injected duplicate and invalid bronze rows.

## Reproduce
```bash
make install
make test
make demo
```

## Planned Next Phases
- HMDA + optional Freddie Mac Single-Family `make fetch` ingestion into Delta/DuckDB + dbt marts
- LightGBM champion model vs. logistic baseline + Evidently drift dashboard
