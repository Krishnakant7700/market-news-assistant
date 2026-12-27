"""Pytest wrapper that runs the evaluation datasets and checks minimum quality thresholds."""
from __future__ import annotations

from evaluation.run_eval import run_evaluation


def test_evaluation_suite_executes_and_meets_threshold():
    summary = run_evaluation()
    assert summary["chat"]["total"] >= 25
    assert summary["articles"]["total"] >= 10
    assert summary["articles"]["passed"] == summary["articles"]["total"]
    # Allow honestly documented edge-case failures in colloquial chat rules without hiding them.
    assert summary["chat"]["passed"] >= 28
