"""End-to-end checks spanning generated data, training, evaluation, and registry."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import src.pipeline_orchestrator as orchestration
import src.promotion as promotion_module
import src.retraining as retraining_module
from src.evaluation import EvaluationResult
from src.model_registry import LocalModelRegistry
from src.promotion import (
    PromotionDecisionStatus,
    evaluate_and_promote_candidate,
)
from src.pipeline_orchestrator import PipelineOperationResult, PipelineOrchestrator
from src.data_generation import generate_datasets


def _create_batch(orchestrator):
    baseline = orchestrator.initialize_baseline()
    assert baseline.success and baseline.run_id and baseline.approved_version
    batch = orchestrator.create_production_batch()
    assert batch.success and batch.run_id
    return baseline, batch


def _metric(precision=0.8, recall=0.8, f1=0.8, auc=0.9):
    return EvaluationResult(
        precision=precision,
        recall=recall,
        f1_score=f1,
        roc_auc=auc,
        confusion_matrix=((40, 5), (4, 20)),
        evaluated_rows=69,
    )


def test_baseline_is_registered_once_and_loads_after_restart(
    tmp_path, orchestrator_factory,
):
    orchestrator = orchestrator_factory(tmp_path)
    first = orchestrator.initialize_baseline()
    assert first.success and first.status == "baseline_ready"

    registry = orchestrator.registry
    approved_record = registry.get_record(first.approved_version)
    assert approved_record.status == "approved"
    assert approved_record.decision_reason == "initial_approved_baseline"
    assert registry.load_model(first.approved_version) is not None

    restarted = orchestrator_factory(tmp_path)
    second = restarted.initialize_baseline()
    assert second.success and second.status == "baseline_already_initialized"
    assert second.approved_version == first.approved_version
    assert len(restarted.registry.list_records()) == 1


def test_successive_batches_keep_all_splits_isolated_and_history_unchanged(
    tmp_path, orchestrator_factory, assert_four_splits_isolated,
):
    orchestrator = orchestrator_factory(tmp_path)
    baseline, first_batch = _create_batch(orchestrator)
    first_stored = orchestrator.run_store.load_run(first_batch.run_id)
    baseline_manifest_before = orchestrator.run_store.load_run(
        baseline.run_id).manifest.copy()
    first_manifest_before = first_stored.manifest.copy()
    first_frames_before = {
        name: frame.copy(deep=True) for name, frame in first_stored.splits.as_dict().items()
    }
    assert_four_splits_isolated(first_stored.splits)

    second_batch = orchestrator.create_production_batch()
    assert second_batch.success and second_batch.run_id
    second_stored = orchestrator.run_store.load_run(second_batch.run_id)
    assert_four_splits_isolated(second_stored.splits)

    baseline_ids = set().union(*(
        set(frame.record_id) for frame in
        orchestrator.run_store.load_run(baseline.run_id).splits.as_dict().values()
    ))
    first_all_ids = set().union(*(
        set(frame.record_id) for frame in first_stored.splits.as_dict().values()
    ))
    second_new_ids = (
        set(second_stored.splits.candidate_train.record_id)
        | set(second_stored.splits.recent_production_evaluation.record_id)
    )
    assert not second_new_ids.intersection(baseline_ids)
    assert not second_new_ids.intersection(first_all_ids)
    assert set(first_stored.splits.reference_train.record_id) == set(
        second_stored.splits.reference_train.record_id)
    assert set(first_stored.splits.fixed_validation.record_id) == set(
        second_stored.splits.fixed_validation.record_id)
    pd.testing.assert_frame_equal(
        first_stored.splits.reference_train,
        second_stored.splits.reference_train,
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        first_stored.splits.fixed_validation,
        second_stored.splits.fixed_validation,
        check_exact=True,
    )

    baseline_after = orchestrator.run_store.load_run(baseline.run_id)
    first_after = orchestrator.run_store.load_run(first_batch.run_id)
    assert baseline_after.manifest == baseline_manifest_before
    assert first_after.manifest == first_manifest_before
    for name, frame_before in first_frames_before.items():
        pd.testing.assert_frame_equal(first_after.splits.as_dict()[name], frame_before)
    assert [entry["run_id"] for entry in orchestrator.run_store.list_runs()] == [
        baseline.run_id, first_batch.run_id, second_batch.run_id,
    ]


def test_drift_detection_receives_reference_and_recent_production_only(
    tmp_path, orchestrator_factory, monkeypatch,
):
    orchestrator = orchestrator_factory(tmp_path)
    _, batch = _create_batch(orchestrator)
    stored = orchestrator.run_store.load_run(batch.run_id)
    original_detector = orchestration.detect_data_drift
    observed = []

    def capture_and_detect(reference, production, config):
        observed.append((reference.copy(deep=True), production.copy(deep=True)))
        return original_detector(reference, production, config)

    monkeypatch.setattr(orchestration, "detect_data_drift", capture_and_detect)
    result = orchestrator.run_drift_detection(batch.run_id)

    assert result.success
    assert len(observed) == 1
    pd.testing.assert_frame_equal(observed[0][0], stored.splits.reference_train)
    pd.testing.assert_frame_equal(
        observed[0][1], stored.splits.recent_production_evaluation)
    assert observed[0][1]["record_id"].tolist() == (
        stored.splits.recent_production_evaluation["record_id"].tolist())
    assert set(observed[0][1].record_id).isdisjoint(
        set(stored.splits.candidate_train.record_id))


def test_retraining_is_skipped_without_drift_or_eligibility(
    tmp_path, config_factory, orchestrator_factory, drift_report_factory, monkeypatch,
):
    no_drift_root = tmp_path / "no_drift"
    no_drift_orchestrator = orchestrator_factory(no_drift_root)
    _, no_drift_batch = _create_batch(no_drift_orchestrator)
    monkeypatch.setattr(
        orchestration, "detect_data_drift",
        lambda *args: drift_report_factory(drifted=False),
    )
    monkeypatch.setattr(
        retraining_module, "train_candidate_model",
        lambda *args: (_ for _ in ()).throw(AssertionError("training without drift")),
    )
    no_drift_result = no_drift_orchestrator.run_retraining(no_drift_batch.run_id)
    assert no_drift_result.success and no_drift_result.status == "no_drift"
    assert not [record for record in no_drift_orchestrator.registry.list_records()
                if record.run_id == no_drift_batch.run_id]

    insufficient_root = tmp_path / "insufficient"
    config = config_factory(insufficient_root, min_labeled_samples=2_000)
    insufficient_orchestrator = orchestrator_factory(
        insufficient_root, min_labeled_samples=2_000)
    _, insufficient_batch = _create_batch(insufficient_orchestrator)
    monkeypatch.setattr(
        orchestration, "detect_data_drift",
        lambda *args: drift_report_factory(drifted=True),
    )
    result = insufficient_orchestrator.run_retraining(insufficient_batch.run_id)
    assert result.success and result.status == "insufficient_labeled_data"
    assert not [record for record in insufficient_orchestrator.registry.list_records()
                if record.run_id == insufficient_batch.run_id]
    assert config.retraining.min_labeled_samples > len(
        insufficient_orchestrator.run_store.load_run(
            insufficient_batch.run_id).splits.candidate_train)


def test_candidate_survives_restart_and_models_use_identical_ordered_holdouts(
    tmp_path, orchestrator_factory, drift_report_factory, monkeypatch,
):
    orchestrator = orchestrator_factory(tmp_path)
    baseline, batch = _create_batch(orchestrator)
    monkeypatch.setattr(
        orchestration, "detect_data_drift",
        lambda *args: drift_report_factory(drifted=True),
    )
    training = orchestrator.run_retraining(batch.run_id)
    assert training.success and training.candidate_version

    candidate_record = orchestrator.registry.get_record(training.candidate_version)
    assert candidate_record.status == "candidate"
    assert candidate_record.run_id == batch.run_id
    assert (orchestrator.config.promotion.artifact_directory
            / candidate_record.artifact_name).is_file()

    restarted = orchestrator_factory(tmp_path)
    assert restarted.registry.load_model(training.candidate_version) is not None
    run = restarted.run_store.load_run(batch.run_id)
    original_evaluator = orchestration.evaluate_model
    observations = []

    loaded_versions = {}
    original_load_model = restarted.registry.load_model

    def capture_load(version):
        model = original_load_model(version)
        loaded_versions[id(model)] = version
        return model

    def capture_evaluation(model, frame, config):
        observations.append((
            loaded_versions[id(model)], frame["record_id"].tolist(),
        ))
        return original_evaluator(model, frame, config)

    monkeypatch.setattr(restarted.registry, "load_model", capture_load)
    monkeypatch.setattr(orchestration, "evaluate_model", capture_evaluation)
    before_pointer = restarted.registry.current_approved_version()
    before_candidate_status = restarted.registry.get_record(
        training.candidate_version).status
    comparison = restarted.compare_model_versions(
        batch.run_id, baseline.approved_version, training.candidate_version)

    fixed_ids = run.splits.fixed_validation.record_id.tolist()
    production_ids = run.splits.recent_production_evaluation.record_id.tolist()
    assert observations == [
        (baseline.approved_version, fixed_ids),
        (training.candidate_version, fixed_ids),
        (baseline.approved_version, production_ids),
        (training.candidate_version, production_ids),
    ]
    assert len(comparison["fixed_validation"]) == 2
    assert len(comparison["recent_production_evaluation"]) == 2
    assert restarted.registry.current_approved_version() == before_pointer
    assert restarted.registry.get_record(training.candidate_version).status == (
        before_candidate_status)


def test_complete_pipeline_promotes_candidate_when_all_gates_pass(
    tmp_path, orchestrator_factory, drift_report_factory, monkeypatch,
):
    orchestrator = orchestrator_factory(tmp_path)
    monkeypatch.setattr(
        orchestration, "detect_data_drift",
        lambda *args: drift_report_factory(drifted=True),
    )
    result = orchestrator.run_full_pipeline()

    assert result.success and result.status == "promoted"
    assert result.run_id and result.candidate_version and result.approved_version
    manifest = orchestrator.run_store.load_run(result.run_id).manifest
    event = manifest["promotion_event"]
    assert manifest["promotion_final_decision"] == "promoted"
    assert manifest["registry_transition_outcome"] == "succeeded"
    assert len(event["gates"]) == 6
    assert all(gate["passed"] for gate in event["gates"])
    assert orchestrator.registry.current_approved_version() == result.candidate_version
    assert orchestrator.registry.get_record(result.candidate_version).status == "approved"
    prior_record = orchestrator.registry.get_record("model-000001")
    assert prior_record.status == "superseded"
    assert (orchestrator.config.promotion.artifact_directory
            / prior_record.artifact_name).is_file()
    assert orchestrator.registry.load_model("model-000001") is not None


def test_complete_pipeline_rejection_keeps_approved_pointer_and_artifact(
    tmp_path, orchestrator_factory, drift_report_factory, monkeypatch,
):
    gate_thresholds = {
        "min_fraud_recall": 0.70,
        "min_f1_score": 0.30,
        "min_recent_production_fraud_recall": 0.60,
        "min_recent_production_f1_score": 0.25,
        "max_roc_auc_regression": 0.02,
    }
    orchestrator = orchestrator_factory(tmp_path, promotion_overrides=gate_thresholds)
    monkeypatch.setattr(
        orchestration, "detect_data_drift",
        lambda *args: drift_report_factory(drifted=True),
    )
    approved_metrics = _metric(precision=0.7, recall=0.8, f1=0.74, auc=0.9)
    candidate_fixed = _metric(precision=0.28, recall=0.5, f1=0.36, auc=0.9)
    candidate_production = _metric(precision=0.7, recall=0.8, f1=0.74, auc=0.9)
    metrics = iter([
        approved_metrics, candidate_fixed, approved_metrics, candidate_production,
    ])
    monkeypatch.setattr(promotion_module, "evaluate_model",
                        lambda *args: next(metrics))

    result = orchestrator.run_full_pipeline()

    assert result.success and result.status == "rejected"
    assert result.candidate_version and result.run_id
    assert orchestrator.registry.current_approved_version() == "model-000001"
    assert orchestrator.registry.get_record("model-000001").status == "approved"
    assert orchestrator.registry.load_model("model-000001") is not None
    assert orchestrator.registry.get_record(result.candidate_version).status == "rejected"
    manifest = orchestrator.run_store.load_run(result.run_id).manifest
    failed = {gate["name"] for gate in manifest["promotion_event"]["gates"]
              if not gate["passed"]}
    assert failed == {"fixed_validation_minimum_fraud_recall"}


class _SerializableEstimator:
    """Picklable estimator stub for deterministic registry/gate integration."""

    classes_ = (0, 1)


@pytest.mark.parametrize(
    ("expected_gate", "dataset", "metric_name"),
    [
        ("fixed_validation_minimum_fraud_recall", "fixed", "recall"),
        ("fixed_validation_minimum_f1_score", "fixed", "f1"),
        ("recent_production_evaluation_minimum_fraud_recall", "production", "recall"),
        ("recent_production_evaluation_minimum_f1_score", "production", "f1"),
        ("fixed_validation_maximum_roc_auc_regression", "fixed", "auc"),
        ("recent_production_evaluation_maximum_roc_auc_regression", "production", "auc"),
    ],
)
def test_each_promotion_gate_independently_rejects_and_preserves_approved(
    tmp_path, config_factory, monkeypatch, expected_gate, dataset, metric_name,
):
    thresholds = {
        "min_fraud_recall": 0.70,
        "min_f1_score": 0.60,
        "min_recent_production_fraud_recall": 0.70,
        "min_recent_production_f1_score": 0.60,
        "max_roc_auc_regression": 0.02,
    }
    config = config_factory(tmp_path, promotion_overrides=thresholds)
    registry = LocalModelRegistry(config)
    approved = registry.register_initial_approved(_SerializableEstimator())
    candidate = _SerializableEstimator()
    approved_fixed = _metric()
    approved_production = _metric()
    candidate_fixed = _metric()
    candidate_production = _metric()
    if dataset == "fixed" and metric_name == "recall":
        candidate_fixed = _metric(precision=0.75, recall=0.5, f1=0.60)
    elif dataset == "fixed" and metric_name == "f1":
        candidate_fixed = _metric(precision=0.45, recall=0.80, f1=0.50)
    elif dataset == "production" and metric_name == "recall":
        candidate_production = _metric(precision=0.75, recall=0.5, f1=0.60)
    elif dataset == "production" and metric_name == "f1":
        candidate_production = _metric(precision=0.45, recall=0.80, f1=0.50)
    elif dataset == "fixed" and metric_name == "auc":
        candidate_fixed = _metric(auc=0.85)
    else:
        candidate_production = _metric(auc=0.85)
    metric_outputs = iter([
        approved_fixed, candidate_fixed,
        approved_production, candidate_production,
    ])
    monkeypatch.setattr(promotion_module, "evaluate_model",
                        lambda *args: next(metric_outputs))

    splits = generate_datasets(config)
    result = evaluate_and_promote_candidate(
        candidate, splits, registry, config,
        evaluation_batch_ids={
            "fixed_validation": "fixed-validation",
            "recent_production_evaluation": "recent-production",
        },
    )

    failed_gates = {gate.name for gate in result.decision.gates if not gate.passed}
    assert failed_gates == {expected_gate}
    assert result.decision.status is PromotionDecisionStatus.REJECTED
    assert result.registry_transition_outcome == "succeeded"
    assert result.final_decision == "rejected"
    assert result.current_approved_version == approved.version
    assert registry.current_approved_version() == approved.version
    assert registry.get_record(approved.version).status == "approved"
    candidate_record = next(
        record for record in registry.list_records()
        if record.version != approved.version
    )
    assert candidate_record.status == "rejected"


def test_dashboard_complete_pipeline_button_dispatches_orchestrator_once(
    monkeypatch,
):
    calls = []

    def complete_pipeline(self, progress=None):
        calls.append("run")
        if progress is not None:
            progress("Integration test pipeline action")
        return PipelineOperationResult(
            success=True,
            status="completed_without_candidate",
            message="Integration pipeline action completed.",
        )

    monkeypatch.setattr(PipelineOrchestrator, "run_full_pipeline", complete_pipeline)
    app_path = Path(__file__).parents[2] / "app" / "dashboard.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    action = next(button for button in app.button
                  if button.label == "Run complete pipeline")
    action.click().run(timeout=30)

    assert not app.exception
    assert calls == ["run"]
    assert any("Integration pipeline action completed" in item.value
               for item in app.success)
