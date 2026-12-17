"""Smoke tests for rendering the Streamlit dashboard without side effects."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import src.run_store as run_store_module
from src.pipeline_orchestrator import PipelineOrchestrator


def test_dashboard_loads_without_models_or_runs():
    app_path = Path(__file__).parents[1] / "app" / "dashboard.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not app.exception
    assert any("Self-Healing ML Pipeline" in item.value for item in app.title)
    assert len(app.tabs) == 5


def test_refresh_keeps_dashboard_rendered_without_pipeline_side_effects():
    app_path = Path(__file__).parents[1] / "app" / "dashboard.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert any("Self-Healing ML Pipeline" in item.value for item in app.title)


def test_page_rendering_does_not_start_mutating_pipeline_operations(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("pipeline operation ran during passive rendering")

    for name in (
        "initialize_baseline", "run_full_pipeline", "create_production_batch",
        "reconcile_run", "run_drift_detection", "run_retraining",
        "promote_candidate",
    ):
        monkeypatch.setattr(PipelineOrchestrator, name, fail_if_called)

    app_path = Path(__file__).parents[1] / "app" / "dashboard.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not app.exception


def test_history_read_warning_is_rendered_without_dashboard_failure(monkeypatch):
    diagnostic = "Could not read history file: invalid UTF-8"
    monkeypatch.setattr(
        run_store_module, "read_jsonl_history",
        lambda path: ([], [diagnostic]),
    )
    app_path = Path(__file__).parents[1] / "app" / "dashboard.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not app.exception
    assert any(diagnostic in warning.value for warning in app.warning)
