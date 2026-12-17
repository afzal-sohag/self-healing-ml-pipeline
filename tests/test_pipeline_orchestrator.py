"""Integration tests for dashboard pipeline orchestration and persistence."""

from dataclasses import replace

import pytest

import src.pipeline_orchestrator as orchestration
import src.promotion as promotion_module
from src.config import (
    DashboardConfig,
    DatasetConfig,
    DEFAULT_CONFIG,
    DriftConfig,
    PromotionConfig,
    RandomForestConfig,
    RetrainingConfig,
)
from src.drift import DriftReport
from src.evaluation import EvaluationResult
from src.model_registry import RegistryUpdateResult
from src.promotion import (
    EvaluationDatasetReference,
    PromotionDecision,
    PromotionDecisionStatus,
    PromotionGate,
)
from src.pipeline_orchestrator import PipelineOrchestrator


def _config(tmp_path):
    return replace(
        DEFAULT_CONFIG,
        datasets=DatasetConfig(
            reference_train_size=800,
            fixed_validation_size=200,
            candidate_train_size=1_200,
            recent_production_evaluation_size=400,
        ),
        drift=DriftConfig(significance_level=0.1, psi_threshold=0.05,
                          min_samples_per_split=20),
        random_forest=RandomForestConfig(n_estimators=8, max_depth=6,
                                         min_samples_leaf=2, n_jobs=1),
        promotion=PromotionConfig(
            min_fraud_recall=0.0,
            min_f1_score=0.0,
            max_roc_auc_regression=1.0,
            min_recent_production_fraud_recall=0.0,
            min_recent_production_f1_score=0.0,
            registry_path=tmp_path / "registry.json",
            artifact_directory=tmp_path / "models",
            decision_history_path=tmp_path / "reports" / "promotion.jsonl",
        ),
        retraining=RetrainingConfig(
            min_labeled_samples=100,
            min_samples_per_class=1,
            decision_history_path=tmp_path / "reports" / "retraining.jsonl",
        ),
        dashboard=DashboardConfig(
            run_directory=tmp_path / "runs",
            operation_lock_path=tmp_path / "reports" / "pipeline.lock",
        ),
    )


def _forced_drift():
    return DriftReport(
        feature_results=(), overall_drift_detected=True,
        drifted_feature_count=1, total_features=1,
        evaluable_feature_count=1, not_evaluable_feature_count=0,
        statistical_test_count=1, reference_rows=800, production_rows=400,
        summary="synthetic test drift",
    )


def _new_batch(orchestrator, monkeypatch):
    baseline = orchestrator.initialize_baseline()
    batch = orchestrator.create_production_batch()
    assert baseline.success and batch.success and batch.run_id
    monkeypatch.setattr(orchestration, "detect_data_drift",
                        lambda *args: _forced_drift())
    return baseline, batch


def _ready_candidate(orchestrator, monkeypatch):
    baseline, batch = _new_batch(orchestrator, monkeypatch)
    trained = orchestrator.run_retraining(batch.run_id)
    return baseline, batch, trained


def test_baseline_initialization_is_idempotent_and_never_replaces_approved(tmp_path):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    first = orchestrator.initialize_baseline()
    second = orchestrator.initialize_baseline()
    assert first.success and first.status == "baseline_ready"
    assert second.success and second.status == "baseline_already_initialized"
    assert first.approved_version == second.approved_version
    assert len(orchestrator.registry.list_records()) == 1


def test_baseline_training_failure_is_reported_and_snapshot_is_retained(
    tmp_path, monkeypatch,
):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    monkeypatch.setattr(
        orchestration, "train_reference_model",
        lambda *args: (_ for _ in ()).throw(RuntimeError("training unavailable")),
    )
    result = orchestrator.initialize_baseline()
    assert not result.success
    assert result.status == "baseline_initialization_failed"
    assert "training unavailable" in result.message
    assert orchestrator.registry.current_approved_version() is None
    assert result.run_id
    assert orchestrator.run_store.load_run(result.run_id).manifest["status"] == (
        "baseline_initialization_failed")


def test_candidate_artifact_survives_new_orchestrator_and_comparison_is_read_only(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    first_process = PipelineOrchestrator(config)
    baseline = first_process.initialize_baseline()
    assert baseline.success
    batch = first_process.create_production_batch()
    assert batch.success and batch.run_id

    monkeypatch.setattr(orchestration, "detect_data_drift",
                        lambda *args: _forced_drift())
    trained = first_process.run_retraining(batch.run_id)
    assert trained.success and trained.candidate_version
    candidate_record = first_process.registry.get_record(trained.candidate_version)
    assert candidate_record.status == "candidate"
    assert candidate_record.run_id == batch.run_id

    restarted = PipelineOrchestrator(config)
    assert restarted.registry.load_model(trained.candidate_version) is not None
    before_pointer = restarted.registry.current_approved_version()
    before_status = restarted.registry.get_record(trained.candidate_version).status
    comparison = restarted.compare_model_versions(
        batch.run_id, baseline.approved_version, trained.candidate_version)
    assert set(comparison) == {"fixed_validation", "recent_production_evaluation"}
    assert restarted.registry.current_approved_version() == before_pointer
    assert restarted.registry.get_record(trained.candidate_version).status == before_status


def test_batch_ids_are_disjoint_across_baseline_and_new_run(tmp_path):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    baseline = orchestrator.initialize_baseline()
    batch = orchestrator.create_production_batch()
    assert baseline.success and batch.success
    stored = orchestrator.run_store.load_run(batch.run_id)
    id_sets = [set(frame.record_id) for frame in stored.splits.as_dict().values()]
    assert all(not left.intersection(right) for i, left in enumerate(id_sets)
               for right in id_sets[i + 1:])
    assert stored.splits.reference_train.equals(
        orchestrator.run_store.load_run(baseline.run_id).splits.reference_train)


def test_successive_batches_have_globally_fresh_candidate_and_evaluation_ids(tmp_path):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    assert orchestrator.initialize_baseline().success
    first = orchestrator.create_production_batch()
    second = orchestrator.create_production_batch()
    assert first.success and second.success
    earlier = orchestrator.run_store.load_run(first.run_id).splits
    later = orchestrator.run_store.load_run(second.run_id).splits
    prior_ids = set(earlier.candidate_train.record_id) | set(
        earlier.recent_production_evaluation.record_id)
    later_ids = set(later.candidate_train.record_id) | set(
        later.recent_production_evaluation.record_id)
    assert not prior_ids.intersection(later_ids)
    assert not set(later.candidate_train.record_id).intersection(
        earlier.recent_production_evaluation.record_id)
    assert not set(later.recent_production_evaluation.record_id).intersection(
        earlier.candidate_train.record_id)


def test_registered_candidate_is_reconciled_after_manifest_write_failure(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    orchestrator = PipelineOrchestrator(config)
    _, batch = _new_batch(orchestrator, monkeypatch)
    assert batch.run_id
    real_update = orchestrator.run_store.update_manifest

    def fail_candidate_manifest(run_id, updates):
        if "candidate_version" in updates:
            raise OSError("simulated manifest write failure")
        return real_update(run_id, updates)

    monkeypatch.setattr(orchestrator.run_store, "update_manifest", fail_candidate_manifest)
    result = orchestrator.run_retraining(batch.run_id)
    assert not result.success
    assert result.status == "candidate_manifest_persistence_failed"
    assert result.candidate_version
    record = orchestrator.registry.get_record(result.candidate_version)
    assert record.status == "candidate" and record.run_id == batch.run_id

    restarted = PipelineOrchestrator(config)
    recovered = restarted.reconcile_run(batch.run_id)
    assert recovered.success and recovered.status == "candidate_recovered"
    stored = restarted.run_store.load_run(batch.run_id)
    assert stored.manifest["status"] == "candidate_ready"
    assert stored.manifest["candidate_version"] == result.candidate_version
    assert stored.manifest["candidate_recovery"]["training_event_reconstructed"] is False
    assert "retraining_event" not in stored.manifest


def test_reconciliation_rejects_missing_candidate_artifact(tmp_path, monkeypatch):
    config = _config(tmp_path)
    orchestrator = PipelineOrchestrator(config)
    _, batch = _new_batch(orchestrator, monkeypatch)
    real_update = orchestrator.run_store.update_manifest

    def fail_candidate_manifest(run_id, updates):
        if "candidate_version" in updates:
            raise OSError("simulated manifest write failure")
        return real_update(run_id, updates)

    monkeypatch.setattr(orchestrator.run_store, "update_manifest", fail_candidate_manifest)
    failed = orchestrator.run_retraining(batch.run_id)
    assert failed.candidate_version
    record = orchestrator.registry.get_record(failed.candidate_version)
    (config.promotion.artifact_directory / record.artifact_name).unlink()

    restarted = PipelineOrchestrator(config)
    recovery = restarted.reconcile_run(batch.run_id)
    assert not recovery.success
    assert "artifact" in recovery.message.lower()
    manifest = restarted.run_store.load_run(batch.run_id).manifest
    assert manifest["status"] == "candidate_artifact_invalid"
    assert manifest["candidate_version"] == failed.candidate_version
    assert "failed verification" in manifest[
        "candidate_validation_error"].lower()


def test_candidate_registration_failure_never_marks_run_candidate_ready(
    tmp_path, monkeypatch,
):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    _, batch = _new_batch(orchestrator, monkeypatch)
    monkeypatch.setattr(
        orchestrator.registry, "register_candidate",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("artifact write failed")),
    )
    result = orchestrator.run_retraining(batch.run_id)
    assert not result.success and result.status == "candidate_registration_failed"
    assert "artifact write failed" in result.message
    assert orchestrator.run_store.load_run(batch.run_id).manifest["status"] == "data_ready"
    assert not [record for record in orchestrator.registry.list_records()
                if record.run_id == batch.run_id]


def _promotable_decision(candidate_version, approved_version):
    metric = EvaluationResult(.8, .8, .8, .9, ((10, 1), (1, 10)), 22)
    gate = PromotionGate("test_gate", True, .8, .7, .6, "test gate passed")
    return PromotionDecision(
        status=PromotionDecisionStatus.PROMOTABLE,
        candidate_version=candidate_version,
        previous_approved_version=approved_version,
        timestamp_utc="2026-01-01T00:00:00+00:00",
        reason_codes=("all_promotion_gates_passed",),
        gates=(gate,),
        approved_metrics=(("fixed_validation", metric),),
        candidate_metrics=(("fixed_validation", metric),),
        evaluation_datasets=(EvaluationDatasetReference(
            "fixed_validation", "test-validation", 22),),
    )


def test_registry_promotion_survives_manifest_failure_and_is_not_repeated(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    orchestrator = PipelineOrchestrator(config)
    baseline, batch, trained = _ready_candidate(orchestrator, monkeypatch)
    assert trained.success and trained.candidate_version and batch.run_id
    monkeypatch.setattr(
        promotion_module, "evaluate_candidate_for_promotion",
        lambda candidate, approved, splits, candidate_version, approved_version,
        *args: _promotable_decision(candidate_version, approved_version),
    )
    real_update = orchestrator.run_store.update_manifest

    def fail_promotion_manifest(run_id, updates):
        if "promotion_final_decision" in updates:
            raise OSError("simulated promotion manifest failure")
        return real_update(run_id, updates)

    monkeypatch.setattr(orchestrator.run_store, "update_manifest", fail_promotion_manifest)
    result = orchestrator.promote_candidate(batch.run_id)
    assert not result.success
    assert result.status == "registry_promotion_complete_manifest_pending"
    assert result.approved_version == trained.candidate_version
    assert orchestrator.registry.current_approved_version() == trained.candidate_version
    assert orchestrator.registry.get_record(trained.candidate_version).status == "approved"

    restarted = PipelineOrchestrator(config)
    recovered = restarted.reconcile_run(batch.run_id)
    assert recovered.success and recovered.status == "promotion_reconciled"
    manifest = restarted.run_store.load_run(batch.run_id).manifest
    assert manifest["status"] == "promoted"
    assert manifest["promotion_final_decision"] == "promoted"
    assert manifest["promotion_event"]["gates"][0]["name"] == "test_gate"
    assert manifest["promotion_event"]["candidate_metrics"]["fixed_validation"]["f1_score"] == .8
    assert restarted.registry.current_approved_version() == trained.candidate_version
    assert restarted.registry.get_record(baseline.approved_version).status == "superseded"

    def fail_if_transition_repeated(*args, **kwargs):
        raise AssertionError("a terminal promoted candidate must not transition again")

    monkeypatch.setattr(restarted.registry, "transition_candidate", fail_if_transition_repeated)
    second_attempt = restarted.promote_candidate(batch.run_id)
    assert second_attempt.success and second_attempt.status == "promotion_reconciled"


def test_failed_registry_transition_keeps_previous_approved_pointer(tmp_path, monkeypatch):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    baseline, batch, trained = _ready_candidate(orchestrator, monkeypatch)
    assert trained.success and trained.candidate_version and batch.run_id
    monkeypatch.setattr(
        orchestrator.registry, "transition_candidate",
        lambda *args, **kwargs: RegistryUpdateResult(
            False, baseline.approved_version, "injected transition failure"),
    )

    result = orchestrator.promote_candidate(batch.run_id)
    assert not result.success
    assert result.status == "registry_transition_failed"
    assert orchestrator.registry.current_approved_version() == baseline.approved_version
    assert orchestrator.registry.get_record(trained.candidate_version).status == "candidate"


def test_full_pipeline_completes_with_gated_registry_outcome(tmp_path, monkeypatch):
    orchestrator = PipelineOrchestrator(_config(tmp_path))
    forced_drift = DriftReport(
        feature_results=(), overall_drift_detected=True,
        drifted_feature_count=1, total_features=1,
        evaluable_feature_count=1, not_evaluable_feature_count=0,
        statistical_test_count=1, reference_rows=800, production_rows=400,
        summary="synthetic integration drift",
    )
    monkeypatch.setattr(orchestration, "detect_data_drift", lambda *args: forced_drift)
    result = orchestrator.run_full_pipeline()

    assert result.success
    assert result.run_id and result.candidate_version
    assert result.status in {"promoted", "rejected"}
    manifest = orchestrator.run_store.load_run(result.run_id).manifest
    assert manifest["promotion_evaluation_outcome"] in {"promotable", "rejected"}
    assert manifest["registry_transition_outcome"] == "succeeded"
    assert manifest["status"] == result.status
    if result.status == "rejected":
        assert orchestrator.registry.current_approved_version() == "model-000001"
