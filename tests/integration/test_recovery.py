"""Interrupted-operation recovery checks across orchestrator restarts."""

from pathlib import Path

import src.promotion as promotion_module
from src.evaluation import EvaluationResult
from src.promotion import (
    EvaluationDatasetReference,
    PromotionDecision,
    PromotionDecisionStatus,
    PromotionGate,
)


def test_candidate_manifest_failure_recovers_after_restart_and_remains_evaluable(
    tmp_path, orchestrator_factory, prepare_batch, monkeypatch,
):
    orchestrator, baseline, batch = prepare_batch(tmp_path)
    original_update = orchestrator.run_store.update_manifest

    def fail_candidate_link(run_id, updates):
        if "candidate_version" in updates:
            raise OSError("injected candidate manifest failure")
        return original_update(run_id, updates)

    monkeypatch.setattr(orchestrator.run_store, "update_manifest", fail_candidate_link)
    failed = orchestrator.run_retraining(batch.run_id)
    assert not failed.success
    assert failed.status == "candidate_manifest_persistence_failed"
    assert failed.candidate_version
    assert orchestrator.registry.get_record(failed.candidate_version).run_id == batch.run_id

    restarted = orchestrator_factory(tmp_path)
    recovery = restarted.reconcile_run(batch.run_id)
    assert recovery.success and recovery.status == "candidate_recovered"
    recovered_manifest = restarted.run_store.load_run(batch.run_id).manifest
    assert recovered_manifest["status"] == "candidate_ready"
    assert recovered_manifest["candidate_version"] == failed.candidate_version
    assert recovered_manifest["candidate_recovery"]["training_event_reconstructed"] is False
    assert "retraining_event" not in recovered_manifest
    assert restarted.registry.load_model(failed.candidate_version) is not None

    comparison = restarted.compare_model_versions(
        batch.run_id, baseline.approved_version, failed.candidate_version)
    assert set(comparison) == {"fixed_validation", "recent_production_evaluation"}


def test_candidate_recovery_fails_closed_for_missing_artifact(
    tmp_path, config_factory, orchestrator_factory, monkeypatch,
):
    import src.pipeline_orchestrator as orchestration
    from src.drift import DriftReport, FeatureDriftResult

    config = config_factory(tmp_path)
    orchestrator = orchestrator_factory(tmp_path)
    baseline = orchestrator.initialize_baseline()
    batch = orchestrator.create_production_batch()
    assert baseline.success and batch.success and batch.run_id
    report = DriftReport(
        feature_results=(FeatureDriftResult(
            feature_name="amount", feature_type="numerical",
            test_method="ks_permutation", test_statistic=0.8,
            raw_p_value=0.001, adjusted_p_value=0.01, psi=0.8,
            drift_detected=True, evaluable=True),),
        overall_drift_detected=True, drifted_feature_count=1, total_features=1,
        evaluable_feature_count=1, not_evaluable_feature_count=0,
        statistical_test_count=1, reference_rows=1_200, production_rows=900,
        summary="test drift",
    )
    monkeypatch.setattr(orchestration, "detect_data_drift", lambda *args: report)
    original_update = orchestrator.run_store.update_manifest

    def fail_candidate_link(run_id, updates):
        if "candidate_version" in updates:
            raise OSError("interrupted manifest update")
        return original_update(run_id, updates)

    monkeypatch.setattr(orchestrator.run_store, "update_manifest", fail_candidate_link)
    trained = orchestrator.run_retraining(batch.run_id)
    assert trained.candidate_version
    record = orchestrator.registry.get_record(trained.candidate_version)
    Path(config.promotion.artifact_directory, record.artifact_name).unlink()

    restarted = orchestrator_factory(tmp_path)
    result = restarted.reconcile_run(batch.run_id)
    assert not result.success
    assert "artifact" in result.message.lower()
    manifest = restarted.run_store.load_run(batch.run_id).manifest
    assert manifest["status"] == "candidate_artifact_invalid"
    assert manifest["candidate_version"] == trained.candidate_version
    assert "failed verification" in manifest[
        "candidate_validation_error"].lower()


def test_candidate_recovery_fails_safely_for_corrupted_present_artifact(
    tmp_path, orchestrator_factory, prepare_candidate,
):
    orchestrator, baseline, batch, training = prepare_candidate(tmp_path)
    assert training.candidate_version
    approved_before = orchestrator.registry.current_approved_version()
    candidate_record = orchestrator.registry.get_record(training.candidate_version)
    artifact_path = (
        orchestrator.config.promotion.artifact_directory
        / candidate_record.artifact_name
    )
    assert candidate_record.status == "candidate"
    assert candidate_record.run_id == batch.run_id
    assert artifact_path.is_file()

    artifact_path.write_bytes(b"corrupted model artifact contents")
    assert artifact_path.is_file()

    restarted = orchestrator_factory(tmp_path)
    recovery = restarted.reconcile_run(batch.run_id)

    assert not recovery.success
    assert recovery.status == "candidate_artifact_invalid"
    assert recovery.run_id == batch.run_id
    assert recovery.candidate_version == training.candidate_version
    assert recovery.message
    assert "artifact" in recovery.message.lower() or any(
        detail in recovery.message.lower()
        for detail in ("unpick", "pickle", "load", "corrupt", "invalid")
    )

    stored = restarted.run_store.load_run(batch.run_id)
    assert stored.manifest["status"] == "candidate_artifact_invalid"
    assert "failed verification" in stored.manifest[
        "candidate_validation_error"].lower()
    assert restarted.registry.current_approved_version() == approved_before
    assert approved_before == baseline.approved_version
    assert restarted.registry.get_record(approved_before).status == "approved"
    assert restarted.registry.load_model(approved_before) is not None
    assert restarted.registry.get_record(training.candidate_version).status == "candidate"

    promotion = restarted.promote_candidate(batch.run_id)
    assert not promotion.success
    assert promotion.status == "candidate_artifact_invalid"
    assert restarted.registry.current_approved_version() == approved_before


def _promotable_decision(candidate_version, approved_version):
    metric = EvaluationResult(.8, .8, .8, .9, ((40, 5), (4, 20)), 69)
    return PromotionDecision(
        status=PromotionDecisionStatus.PROMOTABLE,
        candidate_version=candidate_version,
        previous_approved_version=approved_version,
        timestamp_utc="2026-01-01T00:00:00+00:00",
        reason_codes=("all_promotion_gates_passed",),
        gates=(PromotionGate("integration_gate", True, .8, .8, .7, "pass"),),
        approved_metrics=(
            ("fixed_validation", metric),
            ("recent_production_evaluation", metric),
        ),
        candidate_metrics=(
            ("fixed_validation", metric),
            ("recent_production_evaluation", metric),
        ),
        evaluation_datasets=(
            EvaluationDatasetReference("fixed_validation", "fixed-id", 69),
            EvaluationDatasetReference("recent_production_evaluation", "recent-id", 69),
        ),
    )


def test_registry_promotion_survives_manifest_failure_and_is_reconciled_once(
    tmp_path, orchestrator_factory, prepare_candidate, monkeypatch,
):
    orchestrator, baseline, batch, training = prepare_candidate(tmp_path)
    monkeypatch.setattr(
        promotion_module, "evaluate_candidate_for_promotion",
        lambda candidate, approved, splits, candidate_version, approved_version,
        *args: _promotable_decision(candidate_version, approved_version),
    )
    original_update = orchestrator.run_store.update_manifest

    def fail_promotion_outcome(run_id, updates):
        if "promotion_final_decision" in updates:
            raise OSError("injected promotion manifest failure")
        return original_update(run_id, updates)

    monkeypatch.setattr(orchestrator.run_store, "update_manifest", fail_promotion_outcome)
    failed_operation = orchestrator.promote_candidate(batch.run_id)
    assert not failed_operation.success
    assert failed_operation.status == "registry_promotion_complete_manifest_pending"
    assert failed_operation.approved_version == training.candidate_version
    assert orchestrator.registry.current_approved_version() == training.candidate_version

    restarted = orchestrator_factory(tmp_path)
    recovered = restarted.reconcile_run(batch.run_id)
    assert recovered.success and recovered.status == "promotion_reconciled"
    manifest = restarted.run_store.load_run(batch.run_id).manifest
    assert manifest["status"] == "promoted"
    assert manifest["promotion_event"]["gates"][0]["name"] == "integration_gate"
    assert manifest["promotion_event"]["candidate_metrics"]["fixed_validation"]["roc_auc"] == .9
    assert restarted.registry.current_approved_version() == training.candidate_version
    assert restarted.registry.get_record(baseline.approved_version).status == "superseded"

    def fail_if_called(*args, **kwargs):
        raise AssertionError("promoted model must not be transitioned a second time")

    monkeypatch.setattr(restarted.registry, "transition_candidate", fail_if_called)
    second_attempt = restarted.promote_candidate(batch.run_id)
    assert second_attempt.success and second_attempt.status == "promotion_reconciled"


def test_candidate_registration_failure_does_not_create_candidate_ready_run(
    tmp_path, orchestrator_factory, drift_report_factory, monkeypatch,
):
    import src.pipeline_orchestrator as orchestration

    orchestrator = orchestrator_factory(tmp_path)
    orchestrator.initialize_baseline()
    batch = orchestrator.create_production_batch()
    assert batch.success and batch.run_id
    monkeypatch.setattr(
        orchestration, "detect_data_drift",
        lambda *args: drift_report_factory(drifted=True),
    )
    monkeypatch.setattr(
        orchestrator.registry, "register_candidate",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("artifact persistence failed")),
    )

    result = orchestrator.run_retraining(batch.run_id)
    assert not result.success and result.status == "candidate_registration_failed"
    assert "artifact persistence failed" in result.message
    assert orchestrator.run_store.load_run(batch.run_id).manifest["status"] == "data_ready"
    assert not [record for record in orchestrator.registry.list_records()
                if record.run_id == batch.run_id]
