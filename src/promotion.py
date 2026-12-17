"""Performance evaluation and promotion decisions for candidate models.

Evaluation is side-effect free with respect to the model registry. A separate
orchestration function registers the candidate, applies the decision, and
records a best-effort local audit event. Feature drift is not used as evidence
of model performance or as authorization to promote.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_generation import DatasetSplits, assert_split_isolation
from src.evaluation import EvaluationResult, evaluate_model
from src.model_registry import LocalModelRegistry


class PromotionDecisionStatus(str, Enum):
    """Result of evaluating the promotion gates, before registry mutation."""

    PROMOTABLE = "promotable"
    REJECTED = "rejected"


@dataclass(frozen=True)
class PromotionGate:
    """One independently auditable candidate performance requirement."""

    name: str
    passed: bool
    candidate_value: float | None
    approved_value: float | None
    threshold: float
    explanation: str


@dataclass(frozen=True)
class EvaluationDatasetReference:
    """Identity and size of one evaluated holdout dataset."""

    dataset_name: str
    batch_id: str | None
    record_count: int


@dataclass(frozen=True)
class PromotionDecision:
    """Pure evaluation result; it does not alter registry or model objects."""

    status: PromotionDecisionStatus
    candidate_version: str | None
    previous_approved_version: str | None
    timestamp_utc: str
    reason_codes: tuple[str, ...]
    gates: tuple[PromotionGate, ...]
    approved_metrics: tuple[tuple[str, EvaluationResult | None], ...]
    candidate_metrics: tuple[tuple[str, EvaluationResult | None], ...]
    evaluation_datasets: tuple[EvaluationDatasetReference, ...]

    def to_event(self) -> dict[str, Any]:
        """Serialize evaluation and gate outcomes without model or row data."""
        event = asdict(self)
        event["status"] = self.status.value
        event["reason_codes"] = list(self.reason_codes)
        event["approved_metrics"] = {
            name: metrics.to_dict() if metrics is not None else None
            for name, metrics in self.approved_metrics
        }
        event["candidate_metrics"] = {
            name: metrics.to_dict() if metrics is not None else None
            for name, metrics in self.candidate_metrics
        }
        return event


@dataclass(frozen=True)
class PromotionRunResult:
    """Separate evaluation, registry-transition, and final outcomes."""

    decision: PromotionDecision
    evaluation_outcome: str
    registry_transition_outcome: str
    registry_transition_error: str | None
    final_decision: str
    candidate_model: object | None
    approved_model: object | None
    current_approved_version: str | None
    registry_updated: bool
    registry_error: str | None
    audit_written: bool
    audit_error: str | None


def _make_decision(
    status: PromotionDecisionStatus,
    candidate_version: str | None,
    approved_version: str | None,
    reason_codes: tuple[str, ...],
    gates: tuple[PromotionGate, ...] = (),
    approved_metrics: dict[str, EvaluationResult | None] | None = None,
    candidate_metrics: dict[str, EvaluationResult | None] | None = None,
    dataset_refs: tuple[EvaluationDatasetReference, ...] = (),
) -> PromotionDecision:
    """Build a complete immutable decision with consistent defaults."""
    return PromotionDecision(
        status=status,
        candidate_version=candidate_version,
        previous_approved_version=approved_version,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        reason_codes=reason_codes,
        gates=gates,
        approved_metrics=tuple((approved_metrics or {}).items()),
        candidate_metrics=tuple((candidate_metrics or {}).items()),
        evaluation_datasets=dataset_refs,
    )


def _metric_is_finite(result: EvaluationResult) -> bool:
    """Check all requested scalar metrics for finite numeric values."""
    values = (result.precision, result.recall, result.f1_score)
    return all(math.isfinite(value) for value in values) and (
        result.roc_auc is None or math.isfinite(result.roc_auc)
    )


def evaluate_candidate_for_promotion(
    candidate_model: object | None,
    approved_model: object | None,
    splits: DatasetSplits | None,
    candidate_version: str | None,
    approved_version: str | None,
    config: PipelineConfig = DEFAULT_CONFIG,
    evaluation_batch_ids: Mapping[str, str] | None = None,
) -> PromotionDecision:
    """Evaluate both models on the same two holdouts and return gate results.

    This function never fits a model and never reads or changes registry state.
    Both estimators receive independent deep copies of each same canonical
    evaluation frame so prediction code cannot contaminate the other run.
    """
    if candidate_model is None:
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("candidate_model_unavailable",),
        )
    if approved_model is None:
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("approved_model_unavailable",),
        )
    if candidate_model is approved_model:
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("candidate_is_approved_model",),
        )
    if not candidate_version or not approved_version:
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("model_version_unavailable",),
        )
    if not isinstance(splits, DatasetSplits):
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("evaluation_splits_invalid",),
        )
    if splits.id_column != config.features.id_column:
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("configured_id_column_mismatch",),
        )

    known_datasets = {"fixed_validation", "recent_production_evaluation"}
    batch_ids: dict[str, str] = {}
    if evaluation_batch_ids is not None:
        if not isinstance(evaluation_batch_ids, Mapping):
            return _make_decision(
                PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
                ("evaluation_batch_ids_invalid",),
            )
        for name, batch_id in evaluation_batch_ids.items():
            if (name not in known_datasets or not isinstance(batch_id, str)
                    or not batch_id.strip()):
                return _make_decision(
                    PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
                    ("evaluation_batch_ids_invalid",),
                )
            batch_ids[name] = batch_id

    try:
        assert_split_isolation(splits, id_column=config.features.id_column)
        validation = splits.fixed_validation
        production = splits.recent_production_evaluation
        if not isinstance(validation, pd.DataFrame) or not isinstance(
            production, pd.DataFrame
        ):
            raise ValueError("Evaluation datasets must be Pandas DataFrames")
        dataset_refs = (
            EvaluationDatasetReference(
                "fixed_validation", batch_ids.get("fixed_validation"), len(validation)),
            EvaluationDatasetReference(
                "recent_production_evaluation",
                batch_ids.get("recent_production_evaluation"), len(production)),
        )
        approved_metrics: dict[str, EvaluationResult | None] = {}
        candidate_metrics: dict[str, EvaluationResult | None] = {}
        for name, frame in (
            ("fixed_validation", validation),
            ("recent_production_evaluation", production),
        ):
            approved_metrics[name] = evaluate_model(
                approved_model, frame.copy(deep=True), config)
            candidate_metrics[name] = evaluate_model(
                candidate_model, frame.copy(deep=True), config)
            if not _metric_is_finite(approved_metrics[name]):
                raise ValueError(f"Approved model returned invalid metrics on {name}")
            if not _metric_is_finite(candidate_metrics[name]):
                raise ValueError(f"Candidate model returned invalid metrics on {name}")
    except Exception as error:
        return _make_decision(
            PromotionDecisionStatus.REJECTED, candidate_version, approved_version,
            ("evaluation_failed", f"{type(error).__name__}: {error}"),
            locals().get("gates", ()), locals().get("approved_metrics"),
            locals().get("candidate_metrics"), locals().get("dataset_refs", ()),
        )

    thresholds = config.promotion
    gates: list[PromotionGate] = []
    for dataset_name, recall_threshold, f1_threshold in (
        ("fixed_validation", thresholds.min_fraud_recall, thresholds.min_f1_score),
        ("recent_production_evaluation",
         thresholds.min_recent_production_fraud_recall,
         thresholds.min_recent_production_f1_score),
    ):
        approved_result = approved_metrics[dataset_name]
        candidate_result = candidate_metrics[dataset_name]
        gates.extend((
            PromotionGate(
                f"{dataset_name}_minimum_fraud_recall",
                candidate_result.recall >= recall_threshold,
                candidate_result.recall, approved_result.recall,
                recall_threshold,
                f"Candidate recall must be at least {recall_threshold:.6g}.",
            ),
            PromotionGate(
                f"{dataset_name}_minimum_f1_score",
                candidate_result.f1_score >= f1_threshold,
                candidate_result.f1_score, approved_result.f1_score,
                f1_threshold,
                f"Candidate F1 must be at least {f1_threshold:.6g}.",
            ),
        ))
        auc_available = (
            candidate_result.roc_auc is not None
            and approved_result.roc_auc is not None
        )
        regression = (
            approved_result.roc_auc - candidate_result.roc_auc
            if auc_available else None
        )
        auc_passed = auc_available and regression <= thresholds.max_roc_auc_regression
        gates.append(PromotionGate(
            f"{dataset_name}_maximum_roc_auc_regression",
            bool(auc_passed),
            candidate_result.roc_auc,
            approved_result.roc_auc,
            thresholds.max_roc_auc_regression,
            (f"ROC-AUC regression is {regression:.6g}; maximum allowed is "
             f"{thresholds.max_roc_auc_regression:.6g}."
             if regression is not None else "ROC-AUC is unavailable for one or both models."),
        ))

    failed_gates = tuple(gate.name for gate in gates if not gate.passed)
    status = (PromotionDecisionStatus.PROMOTABLE if not failed_gates
              else PromotionDecisionStatus.REJECTED)
    return _make_decision(
        status, candidate_version, approved_version,
        failed_gates or ("all_promotion_gates_passed",), tuple(gates),
        approved_metrics, candidate_metrics, dataset_refs,
    )


def _append_promotion_event(path: Path, event: dict[str, Any]) -> None:
    """Append a local, best-effort, non-transactional JSONL event."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as history:
        history.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")


def evaluate_and_promote_candidate(
    candidate_model: object | None,
    splits: DatasetSplits | None,
    registry: LocalModelRegistry,
    config: PipelineConfig = DEFAULT_CONFIG,
    evaluation_batch_ids: Mapping[str, str] | None = None,
    registered_candidate_version: str | None = None,
) -> PromotionRunResult:
    """Register or reload, evaluate, and conditionally approve one candidate.

    ``registered_candidate_version`` supports a candidate persisted by the
    dashboard before a Streamlit rerun or application restart. When supplied,
    that registry artifact is loaded and evaluated without registering a
    duplicate version. The approved estimator is never passed to a mutating
    API. Registry transitions use atomic metadata replacement; audit history
    is best-effort and its failure is returned separately.
    """
    candidate_version: str | None = registered_candidate_version
    approved_version: str | None = None
    approved_model: object | None = None
    registry_error: str | None = None
    registry_transition_error: str | None = None
    registry_transition_outcome = "not_attempted"
    decision: PromotionDecision | None = None
    if candidate_model is None and registered_candidate_version is None:
        try:
            approved_version = registry.current_approved_version()
        except Exception as error:
            registry_error = f"{type(error).__name__}: {error}"
        decision = _make_decision(
            PromotionDecisionStatus.REJECTED, None, approved_version,
            ("candidate_model_unavailable",),
        )
    else:
        try:
            if registered_candidate_version is not None:
                candidate_record = registry.get_record(registered_candidate_version)
                if candidate_record is None or candidate_record.status != "candidate":
                    raise ValueError(
                        "Registered model version is missing or is not a candidate")
                candidate_model = registry.load_model(registered_candidate_version)
            else:
                candidate_record = registry.register_candidate(candidate_model)
                candidate_version = candidate_record.version
            approved_version = registry.current_approved_version()
            approved_pair = registry.load_current_approved()
            if approved_pair is not None:
                loaded_version, approved_model = approved_pair
                if loaded_version != approved_version:
                    raise ValueError("Registry approved pointer changed during evaluation")
            decision = evaluate_candidate_for_promotion(
                candidate_model, approved_model, splits, candidate_version,
                approved_version, config, evaluation_batch_ids,
            )
            try:
                transition = registry.transition_candidate(
                    candidate_version,
                    approve=decision.status is PromotionDecisionStatus.PROMOTABLE,
                    decision_reason="; ".join(decision.reason_codes),
                )
                if transition.updated:
                    registry_transition_outcome = "succeeded"
                else:
                    registry_transition_outcome = "failed"
                    registry_transition_error = (
                        transition.error or "Registry transition returned updated=False")
            except Exception as error:
                registry_transition_outcome = "failed"
                registry_transition_error = f"{type(error).__name__}: {error}"
            if registry_transition_error:
                registry_error = registry_transition_error
        except Exception as error:
            registry_error = f"{type(error).__name__}: {error}"
            if decision is None:
                decision = _make_decision(
                    PromotionDecisionStatus.REJECTED,
                    candidate_version,
                    approved_version,
                    ("registry_or_promotion_failed", registry_error),
                )

    if decision is None:
        decision = _make_decision(
            PromotionDecisionStatus.REJECTED,
            candidate_version,
            approved_version,
            ("promotion_decision_unavailable",),
        )

    current_version = None
    try:
        current_version = registry.current_approved_version()
    except Exception as error:
        if registry_error is None:
            registry_error = f"{type(error).__name__}: {error}"
    audit_written = False
    audit_error: str | None = None
    final_decision = (
        "promoted"
        if decision.status is PromotionDecisionStatus.PROMOTABLE
        and registry_transition_outcome == "succeeded"
        else "rejected"
    )
    event = decision.to_event()
    event["evaluation_decision"] = decision.status.value
    event["registry_transition_outcome"] = registry_transition_outcome
    event["registry_transition_error"] = registry_transition_error
    event["final_decision"] = final_decision
    event["registry_updated"] = registry_transition_outcome == "succeeded"
    event["registry_error"] = registry_error
    try:
        _append_promotion_event(Path(config.promotion.decision_history_path), event)
        audit_written = True
    except (OSError, TypeError, ValueError) as error:
        audit_error = f"{type(error).__name__}: {error}"

    return PromotionRunResult(
        decision=decision,
        evaluation_outcome=decision.status.value,
        registry_transition_outcome=registry_transition_outcome,
        registry_transition_error=registry_transition_error,
        final_decision=final_decision,
        candidate_model=candidate_model,
        approved_model=approved_model,
        current_approved_version=current_version,
        registry_updated=registry_transition_outcome == "succeeded",
        registry_error=registry_error,
        audit_written=audit_written,
        audit_error=audit_error,
    )
