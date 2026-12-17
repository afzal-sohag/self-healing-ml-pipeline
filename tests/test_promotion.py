"""Tests for performance gates and promotion orchestration."""

from dataclasses import replace
import json

import numpy as np
import pytest

import src.promotion as promotion_module
from src.config import DEFAULT_CONFIG, PromotionConfig
from src.data_generation import DatasetSplits, generate_datasets
from src.evaluation import EvaluationResult
from src.model_registry import LocalModelRegistry, RegistryUpdateResult
from src.model import train_candidate_model, train_reference_model
from src.promotion import (
    PromotionDecisionStatus,
    evaluate_and_promote_candidate,
    evaluate_candidate_for_promotion,
)


class DummyEstimator:
    """Picklable placeholder used when evaluation itself is mocked."""


def _splits() -> DatasetSplits:
    return generate_datasets()


def _config(tmp_path, **thresholds):
    values = {
        "min_fraud_recall": 0.0,
        "min_f1_score": 0.0,
        "max_roc_auc_regression": 1.0,
        "min_recent_production_fraud_recall": 0.0,
        "min_recent_production_f1_score": 0.0,
        "registry_path": tmp_path / "registry.json",
        "artifact_directory": tmp_path / "models",
        "decision_history_path": tmp_path / "promotion.jsonl",
    }
    values.update(thresholds)
    return replace(
        DEFAULT_CONFIG, promotion=PromotionConfig(**values))


def _metrics(*, precision=0.6, recall=0.8, f1=0.65, auc=0.82):
    return EvaluationResult(
        precision=precision,
        recall=recall,
        f1_score=f1,
        roc_auc=auc,
        confusion_matrix=((100, 10), (5, 20)),
        evaluated_rows=135,
    )


def _install_metrics(monkeypatch, outputs, captured=None):
    calls = iter(outputs)

    def fake_evaluate(model, frame, config):
        if captured is not None:
            captured.append((model, frame.copy(deep=True)))
        return next(calls)

    monkeypatch.setattr(promotion_module, "evaluate_model", fake_evaluate)


def test_models_are_evaluated_on_exact_same_rows_and_batch_ids_recorded(
    tmp_path, monkeypatch,
) -> None:
    splits = _splits()
    approved, candidate = DummyEstimator(), DummyEstimator()
    captured = []
    metric = _metrics()
    _install_metrics(monkeypatch, [metric] * 4, captured)
    decision = evaluate_candidate_for_promotion(
        candidate, approved, splits, "model-0002", "model-0001",
        _config(tmp_path),
        {"fixed_validation": "validation-2026-01",
         "recent_production_evaluation": "production-week-42"},
    )
    assert decision.status is PromotionDecisionStatus.PROMOTABLE
    assert len(captured) == 4
    assert captured[0][0] is approved and captured[1][0] is candidate
    assert captured[2][0] is approved and captured[3][0] is candidate
    for start in (0, 2):
        np.testing.assert_array_equal(
            captured[start][1]["record_id"], captured[start + 1][1]["record_id"])
    refs = {ref.dataset_name: ref.batch_id for ref in decision.evaluation_datasets}
    assert refs == {
        "fixed_validation": "validation-2026-01",
        "recent_production_evaluation": "production-week-42",
    }


@pytest.mark.parametrize(
    ("metric_set", "expected_gate"),
    [
        ("fixed_recall", "fixed_validation_minimum_fraud_recall"),
        ("fixed_f1", "fixed_validation_minimum_f1_score"),
        ("production_recall", "recent_production_evaluation_minimum_fraud_recall"),
        ("production_f1", "recent_production_evaluation_minimum_f1_score"),
        ("fixed_auc", "fixed_validation_maximum_roc_auc_regression"),
        ("production_auc", "recent_production_evaluation_maximum_roc_auc_regression"),
    ],
)
def test_candidate_is_rejected_when_any_promotion_gate_fails(
    tmp_path, monkeypatch, metric_set, expected_gate,
) -> None:
    config_values = {
        "min_fraud_recall": 0.7,
        "min_f1_score": 0.5,
        "min_recent_production_fraud_recall": 0.7,
        "min_recent_production_f1_score": 0.5,
        "max_roc_auc_regression": 0.02,
    }
    config = _config(tmp_path, **config_values)
    approved_fixed, approved_prod = _metrics(auc=0.9), _metrics(auc=0.9)
    candidate_fixed, candidate_prod = _metrics(auc=0.9), _metrics(auc=0.9)
    if metric_set == "fixed_recall":
        candidate_fixed = _metrics(recall=0.6, f1=0.55, auc=0.9)
    elif metric_set == "fixed_f1":
        candidate_fixed = _metrics(recall=0.8, f1=0.4, auc=0.9)
    elif metric_set == "production_recall":
        candidate_prod = _metrics(recall=0.6, f1=0.55, auc=0.9)
    elif metric_set == "production_f1":
        candidate_prod = _metrics(recall=0.8, f1=0.4, auc=0.9)
    elif metric_set == "fixed_auc":
        candidate_fixed = _metrics(auc=0.85)
    else:
        candidate_prod = _metrics(auc=0.85)
    _install_metrics(monkeypatch, [
        approved_fixed, candidate_fixed, approved_prod, candidate_prod,
    ])
    decision = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), _splits(), "model-2", "model-1", config)
    assert decision.status is PromotionDecisionStatus.REJECTED
    failed = {gate.name for gate in decision.gates if not gate.passed}
    assert expected_gate in failed


def test_unavailable_roc_auc_rejects_candidate(tmp_path, monkeypatch) -> None:
    metric = _metrics(auc=None)
    _install_metrics(monkeypatch, [metric] * 4)
    decision = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), _splits(), "model-2", "model-1",
        _config(tmp_path),
    )
    assert decision.status is PromotionDecisionStatus.REJECTED
    assert not next(
        gate for gate in decision.gates
        if gate.name == "fixed_validation_maximum_roc_auc_regression"
    ).passed


def test_invalid_model_or_evaluation_data_returns_rejection(tmp_path) -> None:
    splits = _splits()
    missing_candidate = evaluate_candidate_for_promotion(
        None, DummyEstimator(), splits, "model-2", "model-1", _config(tmp_path))
    missing_approved = evaluate_candidate_for_promotion(
        DummyEstimator(), None, splits, "model-2", "model-1", _config(tmp_path))
    missing_splits = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), None, "model-2", "model-1", _config(tmp_path))
    assert missing_candidate.reason_codes == ("candidate_model_unavailable",)
    assert missing_approved.reason_codes == ("approved_model_unavailable",)
    assert missing_splits.reason_codes == ("evaluation_splits_invalid",)


def test_invalid_target_or_evaluation_exception_rejects_candidate(
    tmp_path, monkeypatch,
) -> None:
    splits = _splits()
    splits.fixed_validation.loc[0, "is_fraud"] = np.nan
    invalid_target = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), splits, "model-2", "model-1",
        _config(tmp_path),
    )
    assert invalid_target.status is PromotionDecisionStatus.REJECTED
    assert "evaluation_failed" in invalid_target.reason_codes

    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("prediction failed")

    monkeypatch.setattr(promotion_module, "evaluate_model", fail_evaluation)
    failed_prediction = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), _splits(), "model-2", "model-1",
        _config(tmp_path),
    )
    assert failed_prediction.status is PromotionDecisionStatus.REJECTED
    assert "RuntimeError: prediction failed" in failed_prediction.reason_codes


def test_overlapping_ids_across_any_splits_reject_evaluation(tmp_path) -> None:
    splits = _splits()
    splits.reference_train.loc[0, "record_id"] = (
        splits.recent_production_evaluation.loc[0, "record_id"])
    decision = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), splits, "model-2", "model-1",
        _config(tmp_path),
    )
    assert decision.status is PromotionDecisionStatus.REJECTED
    assert "evaluation_failed" in decision.reason_codes


def test_configured_id_mismatch_rejects_evaluation(tmp_path) -> None:
    config = replace(
        _config(tmp_path),
        features=replace(DEFAULT_CONFIG.features, id_column="transaction_key"),
    )
    decision = evaluate_candidate_for_promotion(
        DummyEstimator(), DummyEstimator(), _splits(), "model-2", "model-1", config)
    assert decision.status is PromotionDecisionStatus.REJECTED
    assert decision.reason_codes == ("configured_id_column_mismatch",)


def test_single_class_evaluation_data_rejects_candidate(tmp_path) -> None:
    splits = _splits()
    splits.fixed_validation.loc[:, "is_fraud"] = 0

    class Estimator:
        classes_ = np.array([0, 1])

        def predict(self, features):
            return np.zeros(len(features), dtype=int)

        def predict_proba(self, features):
            return np.tile([0.9, 0.1], (len(features), 1))

    decision = evaluate_candidate_for_promotion(
        Estimator(), Estimator(), splits, "model-2", "model-1", _config(tmp_path))
    assert decision.status is PromotionDecisionStatus.REJECTED
    assert decision.approved_metrics[0][1].roc_auc is None
    assert not next(
        gate for gate in decision.gates
        if gate.name == "fixed_validation_maximum_roc_auc_regression"
    ).passed


def test_promotion_orchestrator_preserves_previous_version_and_artifact(
    tmp_path, monkeypatch,
) -> None:
    config = _config(tmp_path)
    registry = LocalModelRegistry(config)
    approved = DummyEstimator()
    initial = registry.register_initial_approved(approved)
    previous_artifact = tmp_path / "models" / initial.artifact_name
    candidate = DummyEstimator()
    _install_metrics(monkeypatch, [_metrics()] * 4)
    result = evaluate_and_promote_candidate(
        candidate, _splits(), registry, config,
        {"fixed_validation": "fixed-v1", "recent_production_evaluation": "prod-v1"},
    )
    assert result.final_decision == "promoted"
    assert result.registry_updated
    assert result.current_approved_version == "model-000002"
    assert previous_artifact.is_file()
    assert registry.get_record(initial.version).status == "superseded"
    assert registry.get_record(result.current_approved_version).status == "approved"
    assert registry.load_model(initial.version).__class__ is DummyEstimator


def test_step_four_trained_models_integrate_with_local_promotion(
    tmp_path,
) -> None:
    splits = _splits()
    model_config = replace(
        _config(tmp_path),
        random_forest=replace(
            DEFAULT_CONFIG.random_forest, n_estimators=8, n_jobs=1,
        ),
    )
    approved = train_reference_model(splits, model_config)
    candidate = train_candidate_model(splits.candidate_train, model_config)
    before_mean = approved.named_steps["preprocessor"].named_transformers_[
        "numeric"].named_steps["imputer"].statistics_.copy()
    registry = LocalModelRegistry(model_config)
    registry.register_initial_approved(approved)
    result = evaluate_and_promote_candidate(
        candidate,
        splits,
        registry,
        model_config,
        {"fixed_validation": "fixed-validation-v1",
         "recent_production_evaluation": "production-eval-v1"},
    )
    assert result.final_decision == "promoted"
    assert result.decision.status is PromotionDecisionStatus.PROMOTABLE
    np.testing.assert_array_equal(
        approved.named_steps["preprocessor"].named_transformers_[
            "numeric"].named_steps["imputer"].statistics_,
        before_mean,
    )


def test_failed_registry_transition_keeps_previous_pointer(
    tmp_path, monkeypatch,
) -> None:
    config = _config(tmp_path)
    registry = LocalModelRegistry(config)
    initial = registry.register_initial_approved(DummyEstimator())
    _install_metrics(monkeypatch, [_metrics()] * 4)

    def fail_transition(*args, **kwargs):
        raise OSError("simulated registry replacement failure")

    monkeypatch.setattr(registry, "transition_candidate", fail_transition)
    result = evaluate_and_promote_candidate(
        DummyEstimator(), _splits(), registry, config)
    assert result.final_decision == "rejected"
    assert result.evaluation_outcome == "promotable"
    assert result.registry_transition_outcome == "failed"
    assert result.registry_updated is False
    assert "simulated registry replacement failure" in result.registry_transition_error
    assert registry.current_approved_version() == initial.version


@pytest.mark.parametrize("failure_mode", ["exception", "updated_false"])
def test_registry_transition_failure_preserves_evaluation_and_audit_evidence(
    tmp_path, monkeypatch, failure_mode,
) -> None:
    config = _config(tmp_path)
    registry = LocalModelRegistry(config)
    initial = registry.register_initial_approved(DummyEstimator())
    _install_metrics(monkeypatch, [
        _metrics(precision=0.61, recall=0.81, f1=0.66, auc=0.83),
        _metrics(precision=0.62, recall=0.82, f1=0.67, auc=0.84),
        _metrics(precision=0.63, recall=0.83, f1=0.68, auc=0.85),
        _metrics(precision=0.64, recall=0.84, f1=0.69, auc=0.86),
    ])

    def fail_with_exception(*args, **kwargs):
        raise OSError("simulated transition exception")

    def fail_with_false_result(*args, **kwargs):
        return RegistryUpdateResult(
            updated=False,
            current_approved_version=initial.version,
            error="simulated updated=False transition",
        )

    failed_transition = (fail_with_exception if failure_mode == "exception"
                         else fail_with_false_result)
    monkeypatch.setattr(registry, "transition_candidate", failed_transition)
    result = evaluate_and_promote_candidate(
        DummyEstimator(), _splits(), registry, config)

    assert result.evaluation_outcome == "promotable"
    assert result.decision.status is PromotionDecisionStatus.PROMOTABLE
    assert result.registry_transition_outcome == "failed"
    assert result.registry_transition_error
    assert result.final_decision == "rejected"
    assert result.registry_updated is False
    assert len(result.decision.gates) == 6
    assert all(gate.passed for gate in result.decision.gates)
    assert dict(result.decision.approved_metrics)["fixed_validation"].recall == 0.81
    assert dict(result.decision.candidate_metrics)["recent_production_evaluation"].roc_auc == 0.86
    assert registry.current_approved_version() == initial.version

    event = json.loads(
        config.promotion.decision_history_path.read_text(encoding="utf-8"))
    assert event["evaluation_decision"] == "promotable"
    assert event["registry_transition_outcome"] == "failed"
    assert event["registry_transition_error"] == result.registry_transition_error
    assert event["final_decision"] == "rejected"
    assert len(event["gates"]) == 6
    assert all(gate["passed"] for gate in event["gates"])
    assert event["approved_metrics"]["fixed_validation"]["recall"] == 0.81
    assert event["candidate_metrics"]["recent_production_evaluation"]["roc_auc"] == 0.86


def test_rejected_candidate_is_recorded_without_replacing_approved(
    tmp_path, monkeypatch,
) -> None:
    config = _config(
        tmp_path, min_fraud_recall=0.99, min_f1_score=0.99,
        min_recent_production_fraud_recall=0.99,
        min_recent_production_f1_score=0.99,
    )
    registry = LocalModelRegistry(config)
    initial = registry.register_initial_approved(DummyEstimator())
    _install_metrics(monkeypatch, [_metrics()] * 4)
    result = evaluate_and_promote_candidate(
        DummyEstimator(), _splits(), registry, config)
    assert result.final_decision == "rejected"
    assert result.decision.status is PromotionDecisionStatus.REJECTED
    assert result.current_approved_version == initial.version
    assert registry.get_record(initial.version).status == "approved"
    assert registry.get_record(result.decision.candidate_version).status == "rejected"


def test_promotion_audit_contains_metrics_gates_versions_and_dataset_ids(
    tmp_path, monkeypatch,
) -> None:
    config = _config(tmp_path)
    registry = LocalModelRegistry(config)
    registry.register_initial_approved(DummyEstimator())
    _install_metrics(monkeypatch, [_metrics()] * 4)
    result = evaluate_and_promote_candidate(
        DummyEstimator(), _splits(), registry, config,
        {"fixed_validation": "fixed-id"},
    )
    event = json.loads(
        config.promotion.decision_history_path.read_text(encoding="utf-8"))
    assert result.audit_written
    assert event["final_decision"] == "promoted"
    assert event["candidate_version"] == "model-000002"
    assert event["previous_approved_version"] == "model-000001"
    assert len(event["gates"]) == 6
    assert event["approved_metrics"]["fixed_validation"]["roc_auc"] == 0.82
    assert event["evaluation_datasets"][0]["batch_id"] == "fixed-id"


def test_audit_failure_is_reported_without_changing_registry_result(
    tmp_path, monkeypatch,
) -> None:
    config = _config(tmp_path)
    registry = LocalModelRegistry(config)
    initial = registry.register_initial_approved(DummyEstimator())
    _install_metrics(monkeypatch, [_metrics()] * 4)
    blocker = tmp_path / "file-blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    config = replace(config, promotion=replace(
        config.promotion, decision_history_path=blocker / "events.jsonl"))
    result = evaluate_and_promote_candidate(
        DummyEstimator(), _splits(), registry, config)
    assert result.final_decision == "promoted"
    assert result.registry_updated
    assert result.audit_written is False
    assert result.audit_error
    assert registry.current_approved_version() != initial.version
