"""Drift-gated validation and training of candidate fraud models.

This module creates candidate models only. It never evaluates or promotes them
and never refits or replaces the currently approved model.
"""

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_generation import (
    DatasetSplits,
    assert_split_isolation,
)
from src.drift import DriftReport
from src.model import train_candidate_model
from src.preprocessing import get_model_feature_columns


class RetrainingStatus(str, Enum):
    """Eligibility or execution outcome for one retraining attempt."""

    NO_DRIFT = "no_drift"
    DRIFT_NOT_EVALUABLE = "drift_not_evaluable"
    SKIPPED_UNAVAILABLE_DATA = "skipped_unavailable_data"
    SKIPPED_INVALID_DATA = "skipped_invalid_data"
    INSUFFICIENT_LABELED_DATA = "insufficient_labeled_data"
    RETRAINING_READY = "retraining_ready"
    CANDIDATE_TRAINED = "candidate_trained"
    TRAINING_FAILED = "training_failed"


@dataclass(frozen=True)
class RetrainingDecision:
    """Structured eligibility decision, without a fitted model."""

    status: RetrainingStatus
    reason_code: str
    explanation: str
    should_train: bool
    timestamp_utc: str
    drift_summary: str | None
    drifted_features: tuple[str, ...]
    candidate_batch_id: str | None
    candidate_rows: int
    eligible_labeled_rows: int
    excluded_unlabeled_rows: int
    class_counts: tuple[tuple[int, int], ...]

    def to_event(self, training_succeeded: bool | None = None,
                 training_error: str | None = None) -> dict[str, Any]:
        """Serialize decision metadata without transaction rows or labels."""
        event = asdict(self)
        event["status"] = self.status.value
        event["drifted_features"] = list(self.drifted_features)
        event["class_counts"] = {str(label): count for label, count in self.class_counts}
        event["training_succeeded"] = training_succeeded
        event["training_error"] = training_error
        return event


@dataclass(frozen=True)
class RetrainingRunResult:
    """Eligibility decision, optional candidate, and audit-write outcome."""

    decision: RetrainingDecision
    candidate_model: Pipeline | None
    approved_model: object | None
    audit_written: bool
    audit_error: str | None = None
    training_error: str | None = None


def _new_decision(
    status: RetrainingStatus,
    reason_code: str,
    explanation: str,
    *,
    should_train: bool = False,
    drift_report: DriftReport | None = None,
    candidate_batch_id: str | None = None,
    candidate_rows: int = 0,
    eligible_labeled_rows: int = 0,
    excluded_unlabeled_rows: int = 0,
    class_counts: dict[int, int] | None = None,
) -> RetrainingDecision:
    """Construct a consistent immutable decision record."""
    drifted = ()
    summary = None
    if drift_report is not None:
        summary = drift_report.summary
        drifted = tuple(
            feature.feature_name for feature in drift_report.feature_results
            if feature.drift_detected
        )
    counts = class_counts or {0: 0, 1: 0}
    return RetrainingDecision(
        status=status,
        reason_code=reason_code,
        explanation=explanation,
        should_train=should_train,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        drift_summary=summary,
        drifted_features=drifted,
        candidate_batch_id=candidate_batch_id,
        candidate_rows=candidate_rows,
        eligible_labeled_rows=eligible_labeled_rows,
        excluded_unlabeled_rows=excluded_unlabeled_rows,
        class_counts=tuple(sorted((int(label), int(count))
                                  for label, count in counts.items())),
    )


def _assess_and_prepare(
    drift_report: DriftReport | None,
    splits: DatasetSplits | None,
    config: PipelineConfig,
    candidate_batch_id: str | None,
) -> tuple[RetrainingDecision, pd.DataFrame | None]:
    """Validate eligibility and return a sanitized candidate frame when ready."""
    if candidate_batch_id is not None and (
        not isinstance(candidate_batch_id, str) or not candidate_batch_id.strip()
    ):
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA,
            "candidate_batch_id_invalid",
            "candidate_batch_id must be None or a non-empty string.",
        ), None)
    if drift_report is None:
        return (_new_decision(
            RetrainingStatus.SKIPPED_UNAVAILABLE_DATA,
            "drift_report_unavailable",
            "A drift report is required before retraining eligibility can be assessed.",
            candidate_batch_id=candidate_batch_id,
        ), None)
    if not isinstance(drift_report, DriftReport):
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "invalid_drift_report",
            "The supplied drift report has an invalid type.",
            candidate_batch_id=candidate_batch_id,
        ), None)
    if drift_report.evaluable_feature_count <= 0:
        return (_new_decision(
            RetrainingStatus.DRIFT_NOT_EVALUABLE, "drift_not_evaluable",
            "No usable feature tests were available; drift cannot be ruled out.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        ), None)
    if not drift_report.overall_drift_detected:
        return (_new_decision(
            RetrainingStatus.NO_DRIFT, "no_detected_drift",
            "No feature drift was detected; candidate training was not started.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        ), None)
    if drift_report.drifted_feature_count <= 0:
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "inconsistent_drift_report",
            "The report says drift is detected but contains no drifted features.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        ), None)
    if splits is None:
        return (_new_decision(
            RetrainingStatus.SKIPPED_UNAVAILABLE_DATA,
            "candidate_splits_unavailable",
            "Drift was detected, but candidate training data is unavailable.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        ), None)
    if not isinstance(splits, DatasetSplits):
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "invalid_dataset_splits",
            "Candidate data must be provided through a DatasetSplits object.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        ), None)

    candidate = splits.candidate_train
    if not isinstance(candidate, pd.DataFrame):
        return (_new_decision(
            RetrainingStatus.SKIPPED_UNAVAILABLE_DATA,
            "candidate_training_data_unavailable",
            "The candidate_train DataFrame is unavailable.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        ), None)
    candidate_rows = len(candidate)
    try:
        if splits.id_column != config.features.id_column:
            raise ValueError(
                "Dataset split ID column does not match the configured ID column: "
                f"{splits.id_column!r} != {config.features.id_column!r}"
            )
        assert_split_isolation(splits, id_column=config.features.id_column)
        feature_columns = get_model_feature_columns(config)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "split_isolation_or_config_invalid",
            str(error), drift_report=drift_report,
            candidate_batch_id=candidate_batch_id, candidate_rows=candidate_rows,
        ), None)

    id_column = config.features.id_column
    target_column = config.features.target_column
    if not candidate.columns.is_unique:
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "duplicate_candidate_columns",
            "Candidate data contains duplicate column names.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
            candidate_rows=candidate_rows,
        ), None)
    required_columns = {id_column, target_column, *feature_columns}
    missing_columns = sorted(required_columns.difference(candidate.columns))
    if missing_columns:
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "required_columns_missing",
            f"Candidate data is missing required columns: {missing_columns}.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
            candidate_rows=candidate_rows,
        ), None)
    extra_columns = sorted(set(candidate.columns).difference(required_columns))
    if extra_columns:
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "unexpected_candidate_columns",
            f"Candidate data contains unsupported columns: {extra_columns}.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
            candidate_rows=candidate_rows,
        ), None)

    # The full split isolation check above includes IDs on unlabeled rows.
    if candidate[id_column].isna().any() or candidate[id_column].duplicated().any():
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "candidate_ids_invalid",
            "Candidate record IDs must be present and unique.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
            candidate_rows=candidate_rows,
        ), None)

    labels = candidate[target_column]
    labeled_mask = labels.notna()
    labeled_labels = labels.loc[labeled_mask]
    if not labeled_labels.isin([0, 1]).all():
        return (_new_decision(
            RetrainingStatus.SKIPPED_INVALID_DATA, "target_labels_invalid",
            "Nonmissing candidate labels must be binary ground-truth values 0 or 1.",
            drift_report=drift_report, candidate_batch_id=candidate_batch_id,
            candidate_rows=candidate_rows,
            excluded_unlabeled_rows=int((~labeled_mask).sum()),
        ), None)

    eligible = candidate.loc[labeled_mask].copy(deep=True)
    class_counts = {
        0: int((eligible[target_column] == 0).sum()),
        1: int((eligible[target_column] == 1).sum()),
    }
    eligible_rows = len(eligible)
    excluded_rows = candidate_rows - eligible_rows
    minimum = config.retraining.min_labeled_samples
    minimum_per_class = config.retraining.min_samples_per_class
    common_fields = dict(
        drift_report=drift_report, candidate_batch_id=candidate_batch_id,
        candidate_rows=candidate_rows, eligible_labeled_rows=eligible_rows,
        excluded_unlabeled_rows=excluded_rows, class_counts=class_counts,
    )
    if eligible_rows < minimum:
        return (_new_decision(
            RetrainingStatus.INSUFFICIENT_LABELED_DATA,
            "below_minimum_labeled_samples",
            f"Found {eligible_rows} labeled rows; at least {minimum} are required.",
            **common_fields,
        ), None)
    if min(class_counts.values()) < minimum_per_class:
        return (_new_decision(
            RetrainingStatus.INSUFFICIENT_LABELED_DATA,
            "insufficient_class_examples",
            "Both target classes must meet the configured per-class minimum "
            f"of {minimum_per_class}; observed {class_counts}.",
            **common_fields,
        ), None)

    # Step 2's imputer handles NaN but not infinity; reject infinities rather
    # than silently converting them before model fitting.
    for feature_name in config.features.numerical_features:
        numeric = pd.to_numeric(eligible[feature_name], errors="coerce")
        invalid = eligible[feature_name].notna() & numeric.isna()
        if invalid.any() or np.isinf(numeric.to_numpy(dtype=float)).any():
            return (_new_decision(
                RetrainingStatus.SKIPPED_INVALID_DATA,
                "numerical_features_invalid",
                f"Numerical feature {feature_name!r} contains nonnumeric or infinite values.",
                **common_fields,
            ), None)

    return (_new_decision(
        RetrainingStatus.RETRAINING_READY, "eligibility_requirements_met",
        "Drift was detected and the labeled candidate training data meets eligibility requirements.",
        should_train=True, **common_fields,
    ), eligible)


def assess_retraining_eligibility(
    drift_report: DriftReport | None,
    splits: DatasetSplits | None,
    config: PipelineConfig = DEFAULT_CONFIG,
    candidate_batch_id: str | None = None,
) -> RetrainingDecision:
    """Decide whether candidate training is eligible; never fits a model."""
    decision, _ = _assess_and_prepare(
        drift_report, splits, config, candidate_batch_id)
    return decision


def _append_audit_event(path: Path, event: dict[str, Any]) -> None:
    """Append one object to a local, best-effort, non-transactional JSONL log.

    This local append does not guarantee persistence across process or machine
    failures.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(event, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8", newline="\n") as history_file:
        history_file.write(serialized + "\n")


def run_conditional_retraining(
    drift_report: DriftReport | None,
    splits: DatasetSplits | None,
    config: PipelineConfig = DEFAULT_CONFIG,
    approved_model: object | None = None,
    candidate_batch_id: str | None = None,
) -> RetrainingRunResult:
    """Train an isolated candidate only after eligibility succeeds.

    The approved model is retained by identity in the result and is never
    passed to the trainer. Every execution path attempts to append one audit
    event. Audit failures are returned explicitly and never misreported as
    successful writes.
    """
    decision, sanitized_candidate = _assess_and_prepare(
        drift_report, splits, config, candidate_batch_id)
    candidate_model: Pipeline | None = None
    training_error: str | None = None
    training_succeeded: bool | None = None
    if decision.should_train and sanitized_candidate is not None:
        try:
            candidate_model = train_candidate_model(sanitized_candidate, config)
            if candidate_model is approved_model:
                candidate_model = None
                raise RuntimeError("Candidate trainer returned the approved model instance")
            decision = replace(
                decision,
                status=RetrainingStatus.CANDIDATE_TRAINED,
                reason_code="candidate_training_succeeded",
                explanation="Candidate training completed; no promotion was attempted.",
            )
            training_succeeded = True
        except Exception as error:  # Return explicit failure and retain approved model.
            training_error = f"{type(error).__name__}: {error}"
            candidate_model = None
            decision = replace(
                decision,
                status=RetrainingStatus.TRAINING_FAILED,
                reason_code="candidate_training_failed",
                explanation="Candidate training failed; the approved model was not changed.",
            )
            training_succeeded = False

    audit_error: str | None = None
    try:
        _append_audit_event(
            Path(config.retraining.decision_history_path),
            decision.to_event(training_succeeded, training_error),
        )
    except (OSError, TypeError, ValueError) as error:
        audit_error = f"{type(error).__name__}: {error}"

    return RetrainingRunResult(
        decision=decision,
        candidate_model=candidate_model,
        approved_model=approved_model,
        audit_written=audit_error is None,
        audit_error=audit_error,
        training_error=training_error,
    )
