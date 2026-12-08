from __future__ import annotations

import numpy as np


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 5) -> float:
    """Compute PSI between baseline training distribution and production scoring distribution."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_counts / max(len(expected), 1), 1e-4, 1.0)
    a_pct = np.clip(a_counts / max(len(actual), 1), 1e-4, 1.0)
    return round(float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct))), 4)


def validation_report(psi_score: float, brier_score: float, recon_passed: bool) -> dict:
    """Model validation evidence summary: drift status, out-of-sample Brier score, reconciliation result.

    The reference is to the revised interagency guidance on model risk management issued by the Federal
    Reserve, OCC and FDIC on April 17, 2026 (SR 26-2 / OCC Bulletin 2026-13), which replaced SR 11-7.
    This summary covers a small part of the validation evidence that guidance describes; it is not a
    complete validation. Pass a Brier score measured on held-out data.
    """
    drift_status = "green" if psi_score < 0.10 else ("amber" if psi_score < 0.25 else "red")
    return {
        "guidance_reference": "Revised Guidance on Model Risk Management, SR 26-2 / OCC Bulletin 2026-13 (April 17, 2026)",
        "reconciliation_passed": recon_passed,
        "psi_score": psi_score,
        "drift_status": drift_status,
        "brier_score": round(brier_score, 4),
    }
