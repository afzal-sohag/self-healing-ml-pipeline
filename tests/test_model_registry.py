"""Tests for atomic local model version and registry behavior."""

import json

import pytest

from src.config import DEFAULT_CONFIG, PromotionConfig
from src.model_registry import LocalModelRegistry


class PicklableModel:
    """Minimal model-like object for persistence tests."""

    def __init__(self, marker: str) -> None:
        self.marker = marker


def _registry(tmp_path) -> LocalModelRegistry:
    config = type(DEFAULT_CONFIG)(
        promotion=PromotionConfig(
            registry_path=tmp_path / "registry.json",
            artifact_directory=tmp_path / "models",
            decision_history_path=tmp_path / "history.jsonl",
        ),
    )
    return LocalModelRegistry(config)


def test_versions_are_unique_and_artifacts_round_trip(tmp_path) -> None:
    registry = _registry(tmp_path)
    baseline = registry.register_initial_approved(PicklableModel("baseline"))
    first_candidate = registry.register_candidate(PicklableModel("first"))
    rejected = registry.transition_candidate(
        first_candidate.version, approve=False, decision_reason="gate failed")
    next_candidate = registry.register_candidate(PicklableModel("next"))
    assert baseline.version == "model-000001"
    assert first_candidate.version == "model-000002"
    assert next_candidate.version == "model-000003"
    assert rejected.updated
    assert registry.get_record(first_candidate.version).status == "rejected"
    assert registry.load_model(next_candidate.version).marker == "next"
    assert registry.current_approved_version() == baseline.version


def test_approval_preserves_previous_artifact_and_version(tmp_path) -> None:
    registry = _registry(tmp_path)
    baseline = registry.register_initial_approved(PicklableModel("baseline"))
    baseline_path = tmp_path / "models" / baseline.artifact_name
    candidate = registry.register_candidate(PicklableModel("candidate"))
    result = registry.transition_candidate(
        candidate.version, approve=True, decision_reason="all gates pass")
    assert result.updated
    assert result.current_approved_version == candidate.version
    assert registry.current_approved_version() == candidate.version
    assert registry.get_record(baseline.version).status == "superseded"
    assert baseline_path.is_file()
    assert registry.load_model(baseline.version).marker == "baseline"


def test_registry_metadata_write_failure_keeps_previous_pointer(
    tmp_path, monkeypatch,
) -> None:
    registry = _registry(tmp_path)
    baseline = registry.register_initial_approved(PicklableModel("baseline"))
    candidate = registry.register_candidate(PicklableModel("candidate"))
    original_write = registry._write_registry

    def fail_after_candidate_registered(state):
        raise OSError("simulated atomic metadata replace failure")

    monkeypatch.setattr(registry, "_write_registry", fail_after_candidate_registered)
    with pytest.raises(OSError, match="metadata replace failure"):
        registry.transition_candidate(
            candidate.version, approve=True, decision_reason="gates passed")
    monkeypatch.setattr(registry, "_write_registry", original_write)
    assert registry.current_approved_version() == baseline.version
    assert registry.get_record(baseline.version).status == "approved"
    assert registry.get_record(candidate.version).status == "candidate"


def test_artifact_save_failure_does_not_change_approved_pointer(
    tmp_path, monkeypatch,
) -> None:
    registry = _registry(tmp_path)
    baseline = registry.register_initial_approved(PicklableModel("baseline"))

    def fail_save(model, path):
        raise OSError("simulated artifact save failure")

    monkeypatch.setattr(registry, "_save_artifact", fail_save)
    with pytest.raises(OSError, match="artifact save failure"):
        registry.register_candidate(PicklableModel("candidate"))
    assert registry.current_approved_version() == baseline.version


def test_registry_metadata_is_json_and_load_current_approved(tmp_path) -> None:
    registry = _registry(tmp_path)
    initial = registry.register_initial_approved(PicklableModel("baseline"))
    state = json.loads((tmp_path / "registry.json").read_text(encoding="utf-8"))
    loaded = registry.load_current_approved()
    assert state["current_approved_version"] == initial.version
    assert loaded[0] == initial.version
    assert loaded[1].marker == "baseline"


def test_initial_approval_cannot_replace_existing_approved_model(tmp_path) -> None:
    registry = _registry(tmp_path)
    registry.register_initial_approved(PicklableModel("baseline"))
    with pytest.raises(ValueError, match="already has an approved"):
        registry.register_initial_approved(PicklableModel("other"))
