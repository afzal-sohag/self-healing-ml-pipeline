"""Small local registry for versioned model artifacts and approval state.

Registry metadata is the source of truth for the current approved version.
Artifact and metadata writes use same-directory temporary files and atomic
replacement. The implementation targets a local, single-writer workflow; it
does not provide cross-process locking or a distributed transaction.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from threading import RLock
from typing import Any

import joblib

from src.config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class ModelVersionRecord:
    """Metadata for a local model artifact."""

    version: str
    status: str
    artifact_name: str
    created_at_utc: str
    decision_reason: str | None = None
    run_id: str | None = None


@dataclass(frozen=True)
class RegistryUpdateResult:
    """Outcome of a registry transition, including the active version."""

    updated: bool
    current_approved_version: str | None
    error: str | None = None


class LocalModelRegistry:
    """Persist model versions and the approved-version pointer locally."""

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG) -> None:
        self._registry_path = Path(config.promotion.registry_path)
        self._artifact_directory = Path(config.promotion.artifact_directory)
        self._lock = RLock()

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "current_approved_version": None,
            "models": {},
        }

    def _read_state(self) -> dict[str, Any]:
        if not self._registry_path.exists():
            return self._empty_state()
        state = json.loads(self._registry_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or state.get("schema_version") != 1
            or not isinstance(state.get("models"), dict)
            or "current_approved_version" not in state
        ):
            raise ValueError("Model registry metadata has an invalid schema")
        return state

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        """Replace JSON metadata atomically after a complete same-volume write."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n",
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
                json.dump(payload, temporary, ensure_ascii=False, allow_nan=False,
                          indent=2)
                temporary.write("\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_name, path)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def _write_registry(self, state: dict[str, Any]) -> None:
        self._atomic_write_json(self._registry_path, state)

    def _next_version(self, state: dict[str, Any]) -> str:
        versions = [
            int(version.removeprefix("model-"))
            for version in state["models"]
            if version.startswith("model-")
            and version.removeprefix("model-").isdigit()
        ]
        return f"model-{max(versions, default=0) + 1:06d}"

    def _save_artifact(self, model: object, artifact_path: Path) -> None:
        self._artifact_directory.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self._artifact_directory, prefix=f".{artifact_path.name}.",
                suffix=".tmp", delete=False,
            ) as temporary:
                temporary_name = temporary.name
            joblib.dump(model, temporary_name, compress=3)
            with open(temporary_name, "rb+") as artifact_file:
                os.fsync(artifact_file.fileno())
            os.replace(temporary_name, artifact_path)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def register_candidate(
        self,
        model: object,
        run_id: str | None = None,
    ) -> ModelVersionRecord:
        """Persist a new candidate artifact and register its unique version."""
        if model is None:
            raise ValueError("A candidate model is required")
        with self._lock:
            state = self._read_state()
            version = self._next_version(state)
            artifact_name = f"{version}.joblib"
            self._save_artifact(model, self._artifact_directory / artifact_name)
            created_at = datetime.now(timezone.utc).isoformat()
            record = {
                "version": version,
                "status": "candidate",
                "artifact_name": artifact_name,
                "created_at_utc": created_at,
                "decision_reason": None,
                "run_id": run_id,
            }
            updated = dict(state)
            updated["models"] = {**state["models"], version: record}
            self._write_registry(updated)
            return ModelVersionRecord(**record)

    def register_initial_approved(self, model: object) -> ModelVersionRecord:
        """Persist the initial baseline as approved when the registry is empty."""
        if model is None:
            raise ValueError("An initial approved model is required")
        with self._lock:
            state = self._read_state()
            if state["current_approved_version"] is not None:
                raise ValueError("The registry already has an approved model")
            version = self._next_version(state)
            artifact_name = f"{version}.joblib"
            self._save_artifact(model, self._artifact_directory / artifact_name)
            created_at = datetime.now(timezone.utc).isoformat()
            record = {
                "version": version,
                "status": "approved",
                "artifact_name": artifact_name,
                "created_at_utc": created_at,
                "decision_reason": "initial_approved_baseline",
            }
            updated = dict(state)
            updated["models"] = {**state["models"], version: record}
            updated["current_approved_version"] = version
            self._write_registry(updated)
            return ModelVersionRecord(**record)

    def transition_candidate(
        self,
        candidate_version: str,
        *,
        approve: bool,
        decision_reason: str,
    ) -> RegistryUpdateResult:
        """Atomically approve or reject a candidate without mutating artifacts.

        When approved, the previous model record becomes ``superseded`` and
        its artifact and version remain available. A failed metadata replace
        leaves the prior approved pointer unchanged.
        """
        with self._lock:
            state = self._read_state()
            records = dict(state["models"])
            candidate = records.get(candidate_version)
            if candidate is None or candidate.get("status") != "candidate":
                return RegistryUpdateResult(
                    False, state["current_approved_version"],
                    "Candidate version is missing or is not in candidate status.",
                )
            previous_version = state["current_approved_version"]
            if approve and previous_version:
                previous = dict(records[previous_version])
                previous["status"] = "superseded"
                records[previous_version] = previous
            changed_candidate = dict(candidate)
            changed_candidate["status"] = "approved" if approve else "rejected"
            changed_candidate["decision_reason"] = decision_reason
            records[candidate_version] = changed_candidate
            updated = dict(state)
            updated["models"] = records
            if approve:
                updated["current_approved_version"] = candidate_version
            self._write_registry(updated)
            return RegistryUpdateResult(
                True, updated["current_approved_version"])

    def current_approved_version(self) -> str | None:
        """Return the registry's currently approved version, if any."""
        with self._lock:
            return self._read_state()["current_approved_version"]

    def get_record(self, version: str) -> ModelVersionRecord | None:
        """Return metadata for a version without loading its artifact."""
        with self._lock:
            record = self._read_state()["models"].get(version)
            return ModelVersionRecord(**record) if record is not None else None

    def list_records(self) -> tuple[ModelVersionRecord, ...]:
        """Return all model metadata records in deterministic version order."""
        with self._lock:
            records = self._read_state()["models"]
            return tuple(
                ModelVersionRecord(**records[version])
                for version in sorted(records)
            )

    def load_model(self, version: str) -> object:
        """Load a trusted local model artifact by version."""
        record = self.get_record(version)
        if record is None:
            raise KeyError(f"Unknown model version: {version}")
        artifact_path = self._artifact_directory / record.artifact_name
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Model artifact is missing: {artifact_path}")
        return joblib.load(artifact_path)

    def load_current_approved(self) -> tuple[str, object] | None:
        """Load the current approved version and its model artifact."""
        version = self.current_approved_version()
        if version is None:
            return None
        return version, self.load_model(version)
