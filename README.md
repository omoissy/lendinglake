# LendingLake

Consumer lending medallion lakehouse, 3-tier source-to-target reconciliation, 90+ DPD credit risk modeling, and automated drift/validation reporting aligned to the April 2026 interagency model-risk guidance.

## What Is Built (Phase 1–2 MVP)
- **3-Tier Reconciliation (`src/lendinglake/reconcile.py`):** Verifies Bronze-to-Gold row counts, principal sum totals, and primary-key uniqueness.
- **90+ DPD Credit Model (`src/lendinglake/credit_model.py`):** Regularized logistic PD baseline with standardized feature weights (reason codes) and Brier score.
- **Drift & Validation Reporting (`src/lendinglake/monitoring.py`):** Population Stability Index (PSI) drift detection (`green`/`amber`/`red`) and automated model validation evidence output.

## Reproduce
```bash
make install
make test
make demo
```

## Planned Next Phases
- HMDA + optional Freddie Mac Single-Family `make fetch` ingestion into Delta/DuckDB + dbt marts
- LightGBM champion model vs. logistic baseline + Evidently drift dashboard
