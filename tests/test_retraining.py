"""Tests for conditional retraining eligibility, isolation, and audit history."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import src.retraining as retraining_module
from src.config import DEFAULT_CONFIG, RetrainingConfig
from src.data_generation import DatasetSplits, generate_datasets
from src.drift import DriftReport, FeatureDriftResult
from src.retraining import (
    RetrainingStatus,
    assess_retraining_eligibility,
    run_conditional_retraining,
)


@pytest.fixture
def splits() -> DatasetSplits:
    return generate_datasets()


def _drift_report(drifted: bool = True, evaluable: bool = True) -> DriftReport:
    feature = FeatureDriftResult(
        feature_name="amount",
        feature_type="numerical",
        test_method="ks_permutation",
        test_statistic=0.8 if drifted else 0.0,
        raw_p_value=0.001 if drifted else 1.0,
        adjusted_p_value=0.01 if drifted else 1.0,
        psi=0.8 if drifted else 0.0,
        drift_detected=drifted,
        evaluable=evaluable,
        not_evaluable_reason=None if evaluable else "no usable observations",
    )
    return DriftReport(
        feature_results=(feature,),
        overall_drift_detected=drifted,
        drifted_feature_count=int(drifted),
        total_features=1,
        evaluable_feature_count=int(evaluable),
        not_evaluable_feature_count=int(not evaluable),
        statistical_test_count=1,
        reference_rows=5_000,
        production_rows=1_500,
        summary="Feature drift detected." if drifted else "No feature drift detected.",
    )


def _config(history_path, **overrides):
    settings = {
        "min_labeled_samples": 500,
        "min_samples_per_class": 20,
        "decision_history_path": history_path,
    }
    settings.update(overrides)
    return replace(DEFAULT_CONFIG, retraining=RetrainingConfig(**settings))


def _custom_id_splits():
    config = replace(
        DEFAULT_CONFIG,
        features=replace(DEFAULT_CONFIG.features, id_column="transaction_key"),
    )
    return config, generate_datasets(config)


def test_no_drift_does_not_call_trainer(splits, tmp_path, monkeypatch) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("trainer must not run without drift")

    monkeypatch.setattr(retraining_module, "train_candidate_model", fail_if_called)
    result = run_conditional_retraining(
        _drift_report(drifted=False), splits, _config(tmp_path / "events.jsonl"))
    assert result.decision.status is RetrainingStatus.NO_DRIFT
    assert result.candidate_model is None
    assert result.audit_written


def test_non_evaluable_drift_does_not_call_trainer(splits, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        retraining_module, "train_candidate_model",
        lambda *args, **kwargs: pytest.fail("trainer called for non-evaluable drift"),
    )
    report = _drift_report(drifted=False, evaluable=False)
    result = run_conditional_retraining(report, splits, _config(tmp_path / "events.jsonl"))
    assert result.decision.status is RetrainingStatus.DRIFT_NOT_EVALUABLE
    assert result.candidate_model is None


def test_missing_drift_report_is_unavailable(splits) -> None:
    decision = assess_retraining_eligibility(None, splits)
    assert decision.status is RetrainingStatus.SKIPPED_UNAVAILABLE_DATA
    assert decision.reason_code == "drift_report_unavailable"


def test_missing_candidate_splits_are_unavailable() -> None:
    decision = assess_retraining_eligibility(_drift_report(), None)
    assert decision.status is RetrainingStatus.SKIPPED_UNAVAILABLE_DATA


def test_drift_with_too_few_labeled_rows_is_insufficient(splits, tmp_path) -> None:
    config = _config(tmp_path / "events.jsonl", min_labeled_samples=4_000)
    decision = assess_retraining_eligibility(_drift_report(), splits, config)
    assert decision.status is RetrainingStatus.INSUFFICIENT_LABELED_DATA
    assert decision.reason_code == "below_minimum_labeled_samples"
    assert decision.eligible_labeled_rows == len(splits.candidate_train)


def test_insufficient_examples_in_either_class_are_rejected(splits, tmp_path) -> None:
    candidate = splits.candidate_train.copy()
    candidate["is_fraud"] = 0
    candidate.loc[candidate.index[:19], "is_fraud"] = 1
    modified = replace(splits, candidate_train=candidate)
    decision = assess_retraining_eligibility(
        _drift_report(), modified,
        _config(tmp_path / "events.jsonl", min_samples_per_class=20),
    )
    assert decision.status is RetrainingStatus.INSUFFICIENT_LABELED_DATA
    assert decision.reason_code == "insufficient_class_examples"
    assert dict(decision.class_counts)[1] == 19


def test_missing_labels_are_excluded_and_counted(splits, tmp_path, monkeypatch) -> None:
    original_candidate = splits.candidate_train.copy(deep=True)
    candidate = splits.candidate_train.copy()
    candidate.loc[candidate.index[:7], "is_fraud"] = np.nan
    modified = replace(splits, candidate_train=candidate)
    captured = []

    def capture_training(candidate_training_data, config):
        captured.append(candidate_training_data)
        return object()

    monkeypatch.setattr(retraining_module, "train_candidate_model", capture_training)
    result = run_conditional_retraining(
        _drift_report(), modified, _config(tmp_path / "events.jsonl"),
        candidate_batch_id="batch-17",
    )
    assert result.decision.status is RetrainingStatus.CANDIDATE_TRAINED
    assert result.decision.excluded_unlabeled_rows == 7
    assert result.decision.eligible_labeled_rows == len(candidate) - 7
    assert captured[0]["is_fraud"].notna().all()
    assert result.decision.candidate_batch_id == "batch-17"
    pd.testing.assert_frame_equal(splits.candidate_train, original_candidate)


def test_invalid_nonbinary_labels_are_rejected(splits) -> None:
    splits.candidate_train.loc[splits.candidate_train.index[0], "is_fraud"] = 2
    decision = assess_retraining_eligibility(_drift_report(), splits)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA
    assert decision.reason_code == "target_labels_invalid"


def test_missing_required_columns_are_rejected(splits) -> None:
    modified = replace(
        splits,
        candidate_train=splits.candidate_train.drop(columns=["amount"]),
    )
    decision = assess_retraining_eligibility(_drift_report(), modified)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA
    assert decision.reason_code == "required_columns_missing"
    assert "amount" in splits.candidate_train.columns


def test_null_candidate_ids_are_rejected(splits) -> None:
    splits.candidate_train.loc[splits.candidate_train.index[0], "record_id"] = None
    decision = assess_retraining_eligibility(_drift_report(), splits)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA


def test_duplicate_candidate_ids_are_rejected(splits) -> None:
    splits.candidate_train.loc[splits.candidate_train.index[0], "record_id"] = (
        splits.candidate_train.loc[splits.candidate_train.index[1], "record_id"])
    decision = assess_retraining_eligibility(_drift_report(), splits)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA


def test_candidate_id_overlap_with_evaluation_split_is_rejected(splits) -> None:
    splits.candidate_train.loc[splits.candidate_train.index[0], "record_id"] = (
        splits.recent_production_evaluation.loc[0, "record_id"])
    decision = assess_retraining_eligibility(_drift_report(), splits)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA


def test_trainer_receives_only_sanitized_candidate_dataframe(
    splits, tmp_path, monkeypatch,
) -> None:
    candidate = splits.candidate_train.copy()
    candidate.loc[candidate.index[:5], "is_fraud"] = np.nan
    modified = replace(splits, candidate_train=candidate)
    original_candidate = splits.candidate_train.copy(deep=True)
    captured = []

    def capture_training(candidate_training_data, config):
        captured.append(candidate_training_data)
        return object()

    monkeypatch.setattr(retraining_module, "train_candidate_model", capture_training)
    result = run_conditional_retraining(
        _drift_report(), modified, _config(tmp_path / "events.jsonl"))
    sanitized = captured[0]
    assert result.decision.status is RetrainingStatus.CANDIDATE_TRAINED
    assert isinstance(sanitized, pd.DataFrame)
    assert sanitized["is_fraud"].notna().all()
    pd.testing.assert_frame_equal(
        sanitized,
        candidate.loc[candidate["is_fraud"].notna()].copy(deep=True),
    )
    pd.testing.assert_frame_equal(splits.candidate_train, original_candidate)


def test_trainer_is_not_called_until_eligibility_passes(splits, tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        retraining_module, "train_candidate_model",
        lambda *args, **kwargs: calls.append(args) or object(),
    )
    low_data = splits.candidate_train.iloc[:10].copy()
    low_splits = replace(splits, candidate_train=low_data)
    result = run_conditional_retraining(
        _drift_report(), low_splits, _config(tmp_path / "events.jsonl"))
    assert result.decision.status is RetrainingStatus.INSUFFICIENT_LABELED_DATA
    assert calls == []


def test_training_failure_preserves_approved_model(splits, tmp_path, monkeypatch) -> None:
    approved = {"fitted": True}

    def fail_training(*args, **kwargs):
        raise RuntimeError("synthetic fit failure")

    monkeypatch.setattr(retraining_module, "train_candidate_model", fail_training)
    result = run_conditional_retraining(
        _drift_report(), splits, _config(tmp_path / "events.jsonl"), approved_model=approved)
    assert result.decision.status is RetrainingStatus.TRAINING_FAILED
    assert result.candidate_model is None
    assert result.approved_model is approved
    assert approved == {"fitted": True}
    assert "synthetic fit failure" in result.training_error


def test_success_returns_new_candidate_and_preserves_approved(splits, tmp_path, monkeypatch) -> None:
    approved = object()
    candidate = object()
    monkeypatch.setattr(
        retraining_module, "train_candidate_model", lambda *args, **kwargs: candidate)
    result = run_conditional_retraining(
        _drift_report(), splits, _config(tmp_path / "events.jsonl"), approved_model=approved)
    assert result.decision.status is RetrainingStatus.CANDIDATE_TRAINED
    assert result.candidate_model is candidate
    assert result.candidate_model is not approved
    assert result.approved_model is approved
    assert result.audit_written


def test_trainer_cannot_return_approved_model_instance(splits, tmp_path, monkeypatch) -> None:
    approved = object()
    monkeypatch.setattr(
        retraining_module, "train_candidate_model", lambda *args, **kwargs: approved)
    result = run_conditional_retraining(
        _drift_report(), splits, _config(tmp_path / "events.jsonl"), approved_model=approved)
    assert result.decision.status is RetrainingStatus.TRAINING_FAILED
    assert result.candidate_model is None
    assert result.approved_model is approved


def test_audit_events_append_as_json_lines(splits, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        retraining_module, "train_candidate_model", lambda *args, **kwargs: object())
    history = tmp_path / "reports" / "events.jsonl"
    config = _config(history)
    first = run_conditional_retraining(
        _drift_report(), splits, config, candidate_batch_id="batch-a")
    second = run_conditional_retraining(
        _drift_report(drifted=False), splits, config, candidate_batch_id="batch-b")
    lines = history.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert first.audit_written and second.audit_written
    assert len(events) == 2
    assert events[0]["status"] == RetrainingStatus.CANDIDATE_TRAINED.value
    assert events[0]["candidate_batch_id"] == "batch-a"
    assert events[0]["training_succeeded"] is True
    assert events[1]["status"] == RetrainingStatus.NO_DRIFT.value
    assert events[1]["training_succeeded"] is None
    assert "amount" in events[0]["drifted_features"]
    assert "eligible_labeled_rows" in events[0]
    assert "class_counts" in events[0]
    assert "record_id" not in events[0]
    assert "is_fraud" not in events[0]


def test_audit_write_failure_is_reported(splits, tmp_path) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("block", encoding="utf-8")
    config = _config(blocker / "events.jsonl")
    result = run_conditional_retraining(_drift_report(drifted=False), splits, config)
    assert not result.audit_written
    assert result.audit_error


def test_audit_failure_is_visible_after_candidate_training(
    splits, tmp_path, monkeypatch,
) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("block", encoding="utf-8")
    candidate_model = object()
    monkeypatch.setattr(
        retraining_module, "train_candidate_model", lambda data, config: candidate_model)
    result = run_conditional_retraining(
        _drift_report(), splits, _config(blocker / "events.jsonl"))
    assert result.decision.status is RetrainingStatus.CANDIDATE_TRAINED
    assert result.candidate_model is candidate_model
    assert result.audit_written is False
    assert result.audit_error


def test_configured_id_column_must_match_split_id_column(splits, tmp_path) -> None:
    mismatched_config = replace(
        _config(tmp_path / "events.jsonl"),
        features=replace(DEFAULT_CONFIG.features, id_column="transaction_key"),
    )
    decision = assess_retraining_eligibility(
        _drift_report(), splits, mismatched_config)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA
    assert "ID column does not match" in decision.explanation


def test_duplicate_custom_configured_ids_are_rejected(tmp_path) -> None:
    config, custom_splits = _custom_id_splits()
    config = replace(
        config, retraining=_config(tmp_path / "events.jsonl").retraining)
    custom_splits.candidate_train.loc[0, "transaction_key"] = (
        custom_splits.candidate_train.loc[1, "transaction_key"])
    decision = assess_retraining_eligibility(
        _drift_report(), custom_splits, config,
    )
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA


def test_custom_configured_id_overlap_with_evaluation_is_rejected(tmp_path) -> None:
    config, custom_splits = _custom_id_splits()
    custom_splits.candidate_train.loc[0, "transaction_key"] = (
        custom_splits.recent_production_evaluation.loc[0, "transaction_key"])
    config = replace(
        config, retraining=_config(tmp_path / "events.jsonl").retraining)
    decision = assess_retraining_eligibility(
        _drift_report(), custom_splits, config)
    assert decision.status is RetrainingStatus.SKIPPED_INVALID_DATA


@pytest.mark.parametrize("batch_id", [0, "", "   ", [], {}])
def test_invalid_candidate_batch_ids_are_rejected_before_training(
    splits, tmp_path, monkeypatch, batch_id,
) -> None:
    monkeypatch.setattr(
        retraining_module, "train_candidate_model",
        lambda *args, **kwargs: pytest.fail("trainer called with invalid batch ID"),
    )
    result = run_conditional_retraining(
        _drift_report(), splits, _config(tmp_path / "events.jsonl"),
        candidate_batch_id=batch_id,
    )
    assert result.decision.status is RetrainingStatus.SKIPPED_INVALID_DATA
    assert result.decision.reason_code == "candidate_batch_id_invalid"
    assert result.decision.candidate_batch_id is None


def test_existing_splits_are_not_mutated_when_unlabeled_rows_are_excluded(
    splits, tmp_path, monkeypatch,
) -> None:
    original_candidate = splits.candidate_train.copy(deep=True)
    candidate = splits.candidate_train.copy()
    candidate.loc[candidate.index[:5], "is_fraud"] = np.nan
    modified = replace(splits, candidate_train=candidate)
    snapshots = {name: frame.copy(deep=True) for name, frame in modified.as_dict().items()}
    monkeypatch.setattr(
        retraining_module, "train_candidate_model", lambda *args, **kwargs: object())
    result = run_conditional_retraining(
        _drift_report(), modified, _config(tmp_path / "events.jsonl"))
    assert result.decision.status is RetrainingStatus.CANDIDATE_TRAINED
    for name, original in snapshots.items():
        pd.testing.assert_frame_equal(modified.as_dict()[name], original)
    pd.testing.assert_frame_equal(splits.candidate_train, original_candidate)


def test_retraining_thresholds_must_be_positive_integers(tmp_path) -> None:
    for field_name in ("min_labeled_samples", "min_samples_per_class"):
        for value in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match=field_name):
                RetrainingConfig(**{
                    "min_labeled_samples": 500,
                    "min_samples_per_class": 20,
                    "decision_history_path": tmp_path / "events.jsonl",
                    field_name: value,
                })
