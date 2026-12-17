"""Sequential local orchestration for the complete synthetic ML lifecycle.

This module coordinates Steps 1–5. It contains no Streamlit rendering code;
the dashboard calls these operations and displays their structured results.
Training receives only reference or candidate training rows through the
existing training functions. Evaluation snapshots remain held out.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import DEFAULT_CONFIG, DatasetConfig, PipelineConfig
from src.data_generation import DatasetSplits, generate_datasets
from src.drift import DriftReport, detect_data_drift
from src.evaluation import EvaluationResult, evaluate_model
from src.model import train_reference_model
from src.model_registry import LocalModelRegistry
from src.promotion import evaluate_and_promote_candidate
from src.retraining import run_conditional_retraining
from src.run_store import (
    PipelineBusyError,
    RunStore,
    exclusive_pipeline_operation,
    read_jsonl_history,
)


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class PipelineOperationResult:
    """Serializable summary of one dashboard operation."""

    success: bool
    status: str
    message: str
    run_id: str | None = None
    candidate_version: str | None = None
    approved_version: str | None = None
    details: dict[str, Any] | None = None


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _progress(callback: ProgressCallback | None, message: str) -> None:
    if callback is not None:
        callback(message)


class PipelineOrchestrator:
    """Coordinate local data, drift, retraining, promotion, and run persistence."""

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.run_store = RunStore(config)
        self.registry = LocalModelRegistry(config)
        self._lock_path = Path(config.dashboard.operation_lock_path)

    def initialize_baseline(self) -> PipelineOperationResult:
        """Initialize only an empty registry; never overwrite an approved model."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                return self._initialize_baseline_locked()
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error))
        except Exception as error:
            return PipelineOperationResult(
                False, "initialization_failed", str(error))

    def _initialize_baseline_locked(
        self,
        progress: ProgressCallback | None = None,
    ) -> PipelineOperationResult:
        active = self.registry.load_current_approved()
        baseline_run = self._find_baseline_run()
        if active is not None:
            version, _ = active
            if baseline_run is None:
                return PipelineOperationResult(
                    False,
                    "baseline_snapshot_missing",
                    "An approved model already exists, but its baseline dataset snapshot "
                    "is unavailable. Initialization did not alter the registry.",
                    approved_version=version,
                )
            baseline_stored = self.run_store.load_run(baseline_run)
            if baseline_stored.manifest.get("status") != "baseline_ready":
                # Recover a previous run where snapshots and the initial
                # registry artifact were saved but final manifest update failed.
                validation = evaluate_model(
                    active[1], baseline_stored.splits.fixed_validation, self.config)
                production = evaluate_model(
                    active[1], baseline_stored.splits.recent_production_evaluation,
                    self.config)
                self.run_store.update_manifest(baseline_run, {
                    "status": "baseline_ready",
                    "approved_version": version,
                    "baseline_metrics": {
                        "fixed_validation": validation.to_dict(),
                        "recent_production_evaluation": production.to_dict(),
                    },
                    "completed_at_utc": _now_utc(),
                    "recovered_after_initialization": True,
                })
            return PipelineOperationResult(
                True,
                "baseline_already_initialized",
                "The existing approved model and baseline run were loaded; no model was replaced.",
                run_id=baseline_run,
                approved_version=version,
            )

        run_id, id_offset = self.run_store.allocate_run_identity()
        splits = generate_datasets(self.config, id_start_offset=id_offset)
        datasets = self.config.datasets
        manifest: dict[str, Any] = {
            "run_type": "baseline",
            "status": "baseline_snapshot_saved",
            "created_at_utc": _now_utc(),
            "candidate_batch_id": None,
            "data_generation": {
                "id_start_offset": id_offset,
                "sizes": asdict(datasets),
            },
        }
        self.run_store.create_run(run_id, splits, manifest)
        _progress(progress, "Baseline snapshots saved. Training the reference model…")
        try:
            model = train_reference_model(splits, self.config)
            record = self.registry.register_initial_approved(model)
            validation = evaluate_model(model, splits.fixed_validation, self.config)
            production = evaluate_model(
                model, splits.recent_production_evaluation, self.config)
            self.run_store.update_manifest(run_id, {
                "status": "baseline_ready",
                "approved_version": record.version,
                "baseline_metrics": {
                    "fixed_validation": validation.to_dict(),
                    "recent_production_evaluation": production.to_dict(),
                },
                "completed_at_utc": _now_utc(),
            })
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            try:
                self.run_store.update_manifest(run_id, {
                    "status": "baseline_initialization_failed",
                    "failure_reason": detail,
                    "completed_at_utc": _now_utc(),
                })
            except Exception as persistence_error:
                detail += f"; run status could not be saved: {persistence_error}"
            return PipelineOperationResult(
                False, "baseline_initialization_failed", detail, run_id=run_id,
                approved_version=self.registry.current_approved_version(),
            )
        return PipelineOperationResult(
            True, "baseline_ready", "Reference model registered as the initial approved model.",
            run_id=run_id, approved_version=record.version,
        )

    def _find_baseline_run(self) -> str | None:
        for manifest in reversed(self.run_store.list_runs()):
            if manifest.get("run_type") == "baseline":
                return str(manifest["run_id"])
        return None

    def create_production_batch(self) -> PipelineOperationResult:
        """Create and persist a fresh, labeled candidate/production batch."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                return self._create_production_batch_locked()
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error))
        except Exception as error:
            return PipelineOperationResult(
                False, "batch_creation_failed", str(error))

    def _create_production_batch_locked(self) -> PipelineOperationResult:
        baseline_id = self._find_baseline_run()
        if baseline_id is None:
            return PipelineOperationResult(
                False, "baseline_required", "Initialize and persist a baseline before creating batches.")
        baseline = self.run_store.load_run(baseline_id)
        run_id, id_offset = self.run_store.allocate_run_identity()
        sequence = int(run_id.removeprefix("run-"))
        seed_base = 100_000 + sequence * 10
        seeds = (seed_base + 1, seed_base + 2, seed_base + 3, seed_base + 4)
        batch_datasets = DatasetConfig(
            reference_train_size=self.config.datasets.reference_train_size,
            fixed_validation_size=self.config.datasets.fixed_validation_size,
            candidate_train_size=self.config.datasets.candidate_train_size,
            recent_production_evaluation_size=(
                self.config.datasets.recent_production_evaluation_size),
            reference_seed=seeds[0],
            validation_seed=seeds[1],
            candidate_seed=seeds[2],
            production_evaluation_seed=seeds[3],
        )
        batch_config = PipelineConfig(
            features=self.config.features,
            datasets=batch_datasets,
            drift=self.config.drift,
            random_forest=self.config.random_forest,
            promotion=self.config.promotion,
            retraining=self.config.retraining,
            dashboard=self.config.dashboard,
        )
        fresh = generate_datasets(batch_config, id_start_offset=id_offset)
        splits = DatasetSplits(
            reference_train=baseline.splits.reference_train.copy(deep=True),
            fixed_validation=baseline.splits.fixed_validation.copy(deep=True),
            candidate_train=fresh.candidate_train.copy(deep=True),
            recent_production_evaluation=(
                fresh.recent_production_evaluation.copy(deep=True)),
            id_column=self.config.features.id_column,
        )
        manifest = {
            "run_type": "production_batch",
            "status": "data_ready",
            "created_at_utc": _now_utc(),
            "baseline_run_id": baseline_id,
            "candidate_batch_id": run_id,
            "data_generation": {
                "id_start_offset": id_offset,
                "seeds": {
                    "reference": seeds[0],
                    "validation": seeds[1],
                    "candidate": seeds[2],
                    "recent_production_evaluation": seeds[3],
                },
                "sizes": asdict(batch_datasets),
            },
        }
        self.run_store.create_run(run_id, splits, manifest)
        return PipelineOperationResult(
            True, "data_ready", "Fresh candidate and held-out production data were saved.",
            run_id=run_id, approved_version=self.registry.current_approved_version(),
        )

    def run_drift_detection(self, run_id: str) -> PipelineOperationResult:
        """Detect and persist feature drift without drawing performance conclusions."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                return self._run_drift_locked(run_id)
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error), run_id=run_id)
        except Exception as error:
            return PipelineOperationResult(
                False, "drift_failed", str(error), run_id=run_id)

    def _run_drift_locked(self, run_id: str) -> PipelineOperationResult:
        stored = self.run_store.load_run(run_id)
        report = detect_data_drift(
            stored.splits.reference_train,
            stored.splits.recent_production_evaluation,
            self.config,
        )
        current_status = stored.manifest.get("status")
        preserved_statuses = {"candidate_ready", "promoted", "rejected"}
        manifest = self.run_store.update_manifest(run_id, {
            "status": (current_status if current_status in preserved_statuses
                       else "drift_complete"),
            "drift_report": self._drift_to_dict(report),
            "drift_completed_at_utc": _now_utc(),
        })
        return PipelineOperationResult(
            True,
            "drift_detected" if report.overall_drift_detected else "no_drift",
            report.summary,
            run_id=run_id,
            approved_version=self.registry.current_approved_version(),
            details={"drift_report": manifest["drift_report"]},
        )

    @staticmethod
    def _drift_to_dict(report: DriftReport) -> dict[str, Any]:
        return asdict(report)

    def reconcile_run(self, run_id: str) -> PipelineOperationResult:
        """Reconcile a run with registered model state without fitting or promoting."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                return self._reconcile_run_locked(run_id)
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error), run_id=run_id)
        except Exception as error:
            return PipelineOperationResult(
                False, "reconciliation_failed", str(error), run_id=run_id)

    def _verified_run_model(self, record, run_id: str) -> object:
        """Load a run-linked fitted binary classifier after metadata checks."""
        if record.run_id != run_id:
            raise ValueError("Registry model run_id does not match the selected run")
        if record.artifact_name != f"{record.version}.joblib":
            raise ValueError("Registry artifact name does not match its model version")
        model = self.registry.load_model(record.version)
        if not callable(getattr(model, "predict", None)):
            raise ValueError("Registered artifact is not a prediction-capable model")
        classes = getattr(model, "classes_", None)
        if classes is None or not {0, 1}.issubset(set(classes)):
            raise ValueError("Registered artifact is not a fitted binary fraud classifier")
        return model

    def _promotion_event_for_version(self, version: str) -> dict[str, Any] | None:
        """Return the latest valid Step 5 audit event for one model version."""
        events, _ = read_jsonl_history(self.config.promotion.decision_history_path)
        return next((event for event in reversed(events)
                     if event.get("candidate_version") == version), None)

    def _reconcile_run_locked(self, run_id: str) -> PipelineOperationResult:
        """Recover only states supported by a valid registry record and artifact."""
        stored = self.run_store.load_run(run_id)
        manifest = stored.manifest
        linked_records = [record for record in self.registry.list_records()
                          if record.run_id == run_id]
        manifest_version = manifest.get("candidate_version")

        if manifest_version:
            record = self.registry.get_record(str(manifest_version))
            if record is None or record.run_id != run_id:
                return PipelineOperationResult(
                    False, "candidate_reconciliation_failed",
                    "The run manifest names a candidate that is absent from or linked to "
                    "another registry run.",
                    run_id=run_id, candidate_version=str(manifest_version),
                )
            if any(linked.version != record.version for linked in linked_records):
                return PipelineOperationResult(
                    False, "candidate_reconciliation_ambiguous",
                    "Multiple registry candidates are linked to this run; no candidate was selected.",
                    run_id=run_id,
                )
        else:
            if len(linked_records) > 1:
                return PipelineOperationResult(
                    False, "candidate_reconciliation_ambiguous",
                    "Multiple registry models are linked to this run; no candidate was selected.",
                    run_id=run_id,
                )
            record = linked_records[0] if linked_records else None

        if record is None:
            if (manifest.get("promotion_registry_updated")
                    or manifest.get("status") in {"promoted", "rejected"}):
                return PipelineOperationResult(
                    False, "registry_reconciliation_failed",
                    "The run records a terminal registry transition, but no linked model "
                    "record is available to verify it.",
                    run_id=run_id,
                    approved_version=self.registry.current_approved_version(),
                )
            return PipelineOperationResult(
                True, "no_reconciliation_needed",
                "No run-linked candidate or promotion transition needs reconciliation.",
                run_id=run_id,
                approved_version=self.registry.current_approved_version(),
            )

        current_approved = self.registry.current_approved_version()
        try:
            self._verified_run_model(record, run_id)
        except Exception as error:
            if record.status != "candidate":
                raise
            failure = (
                "Registered candidate artifact failed verification: "
                f"{type(error).__name__}: {error}"
            )
            updates = {
                "candidate_version": record.version,
                "candidate_artifact": record.artifact_name,
                "status": "candidate_artifact_invalid",
                "candidate_validation_error": failure,
                "candidate_validation_failed_at_utc": _now_utc(),
            }
            try:
                self.run_store.update_manifest(run_id, updates)
            except Exception as manifest_error:
                failure += f" Manifest update also failed: {manifest_error}"
            return PipelineOperationResult(
                False,
                "candidate_artifact_invalid",
                failure,
                run_id=run_id,
                candidate_version=record.version,
                approved_version=current_approved,
                details={"artifact_validation_failed": True},
            )
        common = {
            "candidate_version": record.version,
            "candidate_artifact": record.artifact_name,
        }

        if record.status == "candidate":
            if manifest.get("status") in {"promoted", "rejected"}:
                return PipelineOperationResult(
                    False, "candidate_reconciliation_failed",
                    "The manifest is terminal while the registry still marks this model "
                    "as a candidate; state was left unchanged.",
                    run_id=run_id, candidate_version=record.version,
                    approved_version=current_approved,
                )
            already_ready = (
                manifest.get("status") == "candidate_ready"
                and manifest.get("candidate_version") == record.version
            )
            if not already_ready:
                try:
                    self.run_store.update_manifest(run_id, {
                        **common,
                        "status": "candidate_ready",
                        "candidate_recovery": {
                            "outcome": "registered_artifact_verified",
                            "recovered_at_utc": _now_utc(),
                            "training_metrics_reconstructed": False,
                            "training_event_reconstructed": False,
                        },
                    })
                except Exception as error:
                    return PipelineOperationResult(
                        False, "candidate_reconciliation_pending",
                        "A valid candidate artifact is registered for this run, but its "
                        f"manifest could not be repaired: {error}",
                        run_id=run_id, candidate_version=record.version,
                        approved_version=current_approved,
                    )
                return PipelineOperationResult(
                    True, "candidate_recovered",
                    "The registered candidate artifact was verified and linked to this run. "
                    "No missing training metrics or training event were reconstructed.",
                    run_id=run_id, candidate_version=record.version,
                    approved_version=current_approved,
                )
            return PipelineOperationResult(
                True, "candidate_ready", "The run's registered candidate is available.",
                run_id=run_id, candidate_version=record.version,
                approved_version=current_approved,
            )

        if record.status in {"approved", "superseded"}:
            if record.status == "approved" and current_approved != record.version:
                return PipelineOperationResult(
                    False, "registry_reconciliation_failed",
                    "The candidate is marked approved but does not match the registry's "
                    "approved-version pointer.",
                    run_id=run_id, candidate_version=record.version,
                    approved_version=current_approved,
                )
            final_status = "promoted"
            event = self._promotion_event_for_version(record.version)
            updates: dict[str, Any] = {
                **common,
                "status": final_status,
                "promotion_registry_updated": True,
                "registry_transition_outcome": "succeeded",
                "promotion_final_decision": final_status,
                "promotion_reconciliation": {
                    "outcome": "verified_from_registry",
                    "reconciled_at_utc": _now_utc(),
                    "registry_status": record.status,
                    "evaluation_audit_available": event is not None,
                },
            }
            if event is not None:
                updates["promotion_event"] = event
                updates["promotion_evaluation_outcome"] = event.get(
                    "evaluation_decision", "unavailable")
            else:
                updates["promotion_evaluation_outcome"] = "unavailable_after_registry_transition"
            try:
                already_reconciled = (
                    manifest.get("status") == final_status
                    and manifest.get("candidate_version") == record.version
                    and manifest.get("promotion_registry_updated") is True
                )
                if not already_reconciled:
                    self.run_store.update_manifest(run_id, updates)
            except Exception as error:
                return PipelineOperationResult(
                    False, "registry_promotion_complete_manifest_pending",
                    "The registry confirms this model was promoted, but run-manifest "
                    f"reconciliation is still pending: {error}",
                    run_id=run_id, candidate_version=record.version,
                    approved_version=current_approved,
                    details={"registry_status": record.status,
                             "evaluation_audit_available": event is not None},
                )
            return PipelineOperationResult(
                True, "promotion_reconciled",
                "The registry confirms this candidate was already promoted. The run "
                "manifest is reconciled; no second promotion was attempted.",
                run_id=run_id, candidate_version=record.version,
                approved_version=current_approved,
                details={"evaluation_audit_available": event is not None},
            )

        if record.status == "rejected":
            event = self._promotion_event_for_version(record.version)
            updates = {
                **common,
                "status": "rejected",
                "promotion_registry_updated": True,
                "registry_transition_outcome": "succeeded",
                "promotion_final_decision": "rejected",
                "promotion_reconciliation": {
                    "outcome": "verified_from_registry",
                    "reconciled_at_utc": _now_utc(),
                    "registry_status": record.status,
                    "evaluation_audit_available": event is not None,
                },
            }
            if event is not None:
                updates["promotion_event"] = event
                updates["promotion_evaluation_outcome"] = event.get(
                    "evaluation_decision", "unavailable")
            else:
                updates["promotion_evaluation_outcome"] = "unavailable_after_registry_transition"
            try:
                already_reconciled = (
                    manifest.get("status") == "rejected"
                    and manifest.get("candidate_version") == record.version
                    and manifest.get("promotion_registry_updated") is True
                )
                if not already_reconciled:
                    self.run_store.update_manifest(run_id, updates)
            except Exception as error:
                return PipelineOperationResult(
                    False, "registry_rejection_complete_manifest_pending",
                    "The registry confirms this candidate was rejected, but run-manifest "
                    f"reconciliation is still pending: {error}",
                    run_id=run_id, candidate_version=record.version,
                    approved_version=current_approved,
                )
            return PipelineOperationResult(
                True, "candidate_rejection_reconciled",
                "The registry confirms this candidate was already rejected; it will not be retried.",
                run_id=run_id, candidate_version=record.version,
                approved_version=current_approved,
            )

        return PipelineOperationResult(
            False, "registry_reconciliation_failed",
            f"Run-linked registry status {record.status!r} is not recoverable.",
            run_id=run_id, candidate_version=record.version,
            approved_version=current_approved,
        )

    def run_retraining(self, run_id: str) -> PipelineOperationResult:
        """Recompute drift, enforce Step 4, and durably register trained candidates."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                return self._run_retraining_locked(run_id)
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error), run_id=run_id)
        except Exception as error:
            return PipelineOperationResult(
                False, "retraining_failed", str(error), run_id=run_id)

    def _run_retraining_locked(
        self,
        run_id: str,
        progress: ProgressCallback | None = None,
    ) -> PipelineOperationResult:
        reconciliation = self._reconcile_run_locked(run_id)
        if not reconciliation.success:
            return reconciliation
        if (reconciliation.candidate_version is not None
                or reconciliation.status in {
                    "promotion_reconciled", "candidate_rejection_reconciled",
                }):
            return reconciliation
        stored = self.run_store.load_run(run_id)
        drift_report = detect_data_drift(
            stored.splits.reference_train,
            stored.splits.recent_production_evaluation,
            self.config,
        )
        approved_pair = self.registry.load_current_approved()
        approved_model = approved_pair[1] if approved_pair else None
        _progress(progress, "Checking Step 4 retraining eligibility…")
        retraining_result = run_conditional_retraining(
            drift_report,
            stored.splits,
            self.config,
            approved_model=approved_model,
            candidate_batch_id=run_id,
        )
        decision_event = retraining_result.decision.to_event(
            training_succeeded=(
                retraining_result.decision.status.value == "candidate_trained"),
            training_error=retraining_result.training_error,
        )
        updates: dict[str, Any] = {
            "drift_report": self._drift_to_dict(drift_report),
            "retraining_event": decision_event,
            "retraining_audit_written": retraining_result.audit_written,
            "retraining_audit_error": retraining_result.audit_error,
            "retraining_completed_at_utc": _now_utc(),
        }
        status = retraining_result.decision.status.value
        if retraining_result.candidate_model is None:
            updates["status"] = status
            manifest = self.run_store.update_manifest(run_id, updates)
            return PipelineOperationResult(
                True, status,
                retraining_result.decision.explanation,
                run_id=run_id,
                approved_version=self.registry.current_approved_version(),
                details={"manifest": manifest},
            )

        _progress(progress, "Retraining is eligible. Persisting candidate artifact…")
        try:
            candidate_record = self.registry.register_candidate(
                retraining_result.candidate_model, run_id=run_id)
        except Exception as error:
            return PipelineOperationResult(
                False,
                "candidate_registration_failed",
                "Candidate training completed, but its artifact or registry record could "
                f"not be persisted: {type(error).__name__}: {error}",
                run_id=run_id,
                approved_version=self.registry.current_approved_version(),
                details={"candidate_ready": False},
            )
        updates.update({
            "status": "candidate_ready",
            "candidate_version": candidate_record.version,
            "candidate_artifact": candidate_record.artifact_name,
            "candidate_persisted_at_utc": _now_utc(),
        })
        try:
            manifest = self.run_store.update_manifest(run_id, updates)
        except Exception as error:
            return PipelineOperationResult(
                False,
                "candidate_manifest_persistence_failed",
                "The candidate artifact is registered, but its run manifest could not be "
                f"updated; promotion is blocked until the run metadata is repaired: {error}",
                run_id=run_id,
                candidate_version=candidate_record.version,
                approved_version=self.registry.current_approved_version(),
                details={
                    "registered_candidate": True,
                    "registry_run_id": candidate_record.run_id,
                    "reconciliation_available": True,
                },
            )
        return PipelineOperationResult(
            True,
            "candidate_ready",
            "Step 4 eligibility passed and the candidate artifact and run/version metadata were saved.",
            run_id=run_id,
            candidate_version=candidate_record.version,
            approved_version=self.registry.current_approved_version(),
            details={"manifest": manifest},
        )

    def promote_candidate(self, run_id: str) -> PipelineOperationResult:
        """Evaluate a persisted candidate using the unchanged Step 5 gates."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                return self._promote_candidate_locked(run_id)
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error), run_id=run_id)
        except Exception as error:
            return PipelineOperationResult(
                False, "promotion_failed", str(error), run_id=run_id)

    def _promote_candidate_locked(self, run_id: str) -> PipelineOperationResult:
        reconciliation = self._reconcile_run_locked(run_id)
        if not reconciliation.success:
            return reconciliation
        if reconciliation.status in {
            "promotion_reconciled", "candidate_rejection_reconciled",
        }:
            return reconciliation
        stored = self.run_store.load_run(run_id)
        candidate_version = stored.manifest.get("candidate_version")
        if stored.manifest.get("status") != "candidate_ready" or not candidate_version:
            return PipelineOperationResult(
                False,
                "candidate_unavailable",
                "This run has no durably persisted candidate eligible for evaluation.",
                run_id=run_id,
                approved_version=self.registry.current_approved_version(),
            )
        batch_ids = {
            "fixed_validation": f"{run_id}:fixed_validation",
            "recent_production_evaluation": f"{run_id}:recent_production_evaluation",
        }
        result = evaluate_and_promote_candidate(
            candidate_model=None,
            splits=stored.splits,
            registry=self.registry,
            config=self.config,
            evaluation_batch_ids=batch_ids,
            registered_candidate_version=str(candidate_version),
        )
        transition_succeeded = result.registry_transition_outcome == "succeeded"
        run_status = (
            result.final_decision if transition_succeeded else "candidate_ready")
        updates = {
            "status": run_status,
            "promotion_event": result.decision.to_event(),
            "promotion_evaluation_outcome": result.evaluation_outcome,
            "registry_transition_outcome": result.registry_transition_outcome,
            "registry_transition_error": result.registry_transition_error,
            "promotion_final_decision": result.final_decision,
            "promotion_registry_updated": result.registry_updated,
            "promotion_audit_written": result.audit_written,
            "promotion_audit_error": result.audit_error,
            "promotion_completed_at_utc": _now_utc(),
        }
        try:
            manifest = self.run_store.update_manifest(run_id, updates)
        except Exception as error:
            if transition_succeeded:
                completed_status = (
                    "promoted" if result.final_decision == "promoted" else "rejected")
                pending_status = (
                    "registry_promotion_complete_manifest_pending"
                    if completed_status == "promoted"
                    else "registry_rejection_complete_manifest_pending"
                )
                description = (
                    "The registry transition completed as "
                    f"{completed_status}; run-manifest reconciliation is pending. "
                    "The registry remains authoritative and no second transition will be attempted."
                )
            else:
                pending_status = "promotion_manifest_persistence_failed"
                description = (
                    "The registry transition did not complete and the promotion outcome "
                    "could not be saved to the run manifest. The approved pointer remains "
                    "the registry's current value."
                )
            return PipelineOperationResult(
                False,
                pending_status,
                f"{description} Manifest error: {error}",
                run_id=run_id,
                candidate_version=str(candidate_version),
                approved_version=result.current_approved_version,
                details={
                    "evaluation_outcome": result.evaluation_outcome,
                    "registry_transition_outcome": result.registry_transition_outcome,
                    "registry_transition_error": result.registry_transition_error,
                    "final_decision": result.final_decision,
                    "registry_updated": result.registry_updated,
                    "promotion_event": result.decision.to_event(),
                    "audit_written": result.audit_written,
                    "audit_error": result.audit_error,
                },
            )
        message = (
            "Candidate passed all gates and is now approved."
            if result.final_decision == "promoted"
            else "Candidate was not promoted; the previous approved version remains active."
        )
        if result.registry_transition_error:
            message += f" Registry transition failed: {result.registry_transition_error}"
        if result.audit_error:
            message += f" Promotion audit write failed: {result.audit_error}"
        return PipelineOperationResult(
            transition_succeeded,
            result.final_decision if transition_succeeded else "registry_transition_failed",
            message,
            run_id=run_id,
            candidate_version=str(candidate_version),
            approved_version=result.current_approved_version,
            details={"manifest": manifest, "promotion_event": result.decision.to_event()},
        )

    def run_full_pipeline(
        self,
        progress: ProgressCallback | None = None,
    ) -> PipelineOperationResult:
        """Run baseline assurance, a fresh batch, drift, eligible training, and promotion."""
        try:
            with exclusive_pipeline_operation(self._lock_path):
                baseline = self._initialize_baseline_locked(progress)
                if not baseline.success:
                    return baseline
                _progress(progress, "Generating a new isolated production batch…")
                batch = self._create_production_batch_locked()
                if not batch.success or batch.run_id is None:
                    return batch
                _progress(progress, "Detecting feature drift…")
                drift = self._run_drift_locked(batch.run_id)
                if not drift.success:
                    return drift
                retraining = self._run_retraining_locked(batch.run_id, progress)
                if not retraining.success:
                    return retraining
                if retraining.candidate_version is None:
                    return PipelineOperationResult(
                        True,
                        "completed_without_candidate",
                        "Pipeline run completed; retraining was not eligible or no drift was detected.",
                        run_id=batch.run_id,
                        approved_version=self.registry.current_approved_version(),
                        details={"drift": drift.details, "retraining": retraining.status},
                    )
                _progress(progress, "Evaluating candidate on both holdouts and applying promotion gates…")
                return self._promote_candidate_locked(batch.run_id)
        except PipelineBusyError as error:
            return PipelineOperationResult(False, "busy", str(error))
        except Exception as error:
            return PipelineOperationResult(
                False, "pipeline_failed", f"{type(error).__name__}: {error}")

    def compare_model_versions(
        self,
        run_id: str,
        approved_version: str,
        candidate_version: str,
    ) -> dict[str, dict[str, EvaluationResult]]:
        """Read-only comparison on exactly the same persisted evaluation records."""
        with exclusive_pipeline_operation(self._lock_path):
            stored = self.run_store.load_run(run_id)
            approved_record = self.registry.get_record(approved_version)
            candidate_record = self.registry.get_record(candidate_version)
            if approved_record is None or candidate_record is None:
                raise ValueError("One or both selected model versions are unavailable")
            approved_model = self.registry.load_model(approved_version)
            candidate_model = self.registry.load_model(candidate_version)
            outputs: dict[str, dict[str, EvaluationResult]] = {}
            for dataset_name, frame in (
                ("fixed_validation", stored.splits.fixed_validation),
                ("recent_production_evaluation",
                 stored.splits.recent_production_evaluation),
            ):
                outputs[dataset_name] = {
                    approved_version: evaluate_model(
                        approved_model, frame.copy(deep=True), self.config),
                    candidate_version: evaluate_model(
                        candidate_model, frame.copy(deep=True), self.config),
                }
            return outputs

    def evaluate_approved_model_on_run(
        self,
        run_id: str,
    ) -> dict[str, EvaluationResult]:
        """Evaluate the approved version read-only on one run's persisted holdouts."""
        with exclusive_pipeline_operation(self._lock_path):
            stored = self.run_store.load_run(run_id)
            approved = self.registry.load_current_approved()
            if approved is None:
                raise ValueError("No approved model is registered")
            model = approved[1]
            return {
                name: evaluate_model(model, frame.copy(deep=True), self.config)
                for name, frame in (
                    ("fixed_validation", stored.splits.fixed_validation),
                    ("recent_production_evaluation",
                     stored.splits.recent_production_evaluation),
                )
            }
