"""Safe local persistence for synthetic pipeline runs and event histories."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Lock
from typing import Any, Iterator
import uuid

import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_generation import DatasetSplits, assert_split_isolation


class PipelineBusyError(RuntimeError):
    """Raised when another dashboard pipeline operation owns the local lock."""


class RunStoreError(RuntimeError):
    """Raised when a run snapshot or manifest cannot be safely read or saved."""


_PROCESS_OPERATION_LOCK = Lock()
_RUN_ID_PATTERN = re.compile(r"^run-(\d{6,})$")
_SPLIT_NAMES = (
    "reference_train", "fixed_validation", "candidate_train",
    "recent_production_evaluation",
)


@contextmanager
def exclusive_pipeline_operation(lock_path: Path | str) -> Iterator[None]:
    """Acquire both a process-wide and OS file lock for sequential operations.

    The lock file may remain after shutdown; operating-system locks are released
    when the handle closes or the process exits.
    """
    if not _PROCESS_OPERATION_LOCK.acquire(blocking=False):
        raise PipelineBusyError("Another pipeline operation is already running")
    handle = None
    os_locked = False
    try:
        path = Path(lock_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+b")
        if path.stat().st_size == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            os_locked = True
        except (OSError, BlockingIOError) as error:
            raise PipelineBusyError(
                "Another process is using the local pipeline registry") from error
        yield
    finally:
        if handle is not None:
            if os_locked:
                try:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            handle.close()
        _PROCESS_OPERATION_LOCK.release()


@dataclass(frozen=True)
class StoredRun:
    """Loaded run identifier, manifest, and isolated split snapshots."""

    run_id: str
    manifest: dict[str, Any]
    splits: DatasetSplits


class RunStore:
    """Store immutable CSV split snapshots and atomically updated manifests."""

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG) -> None:
        self.root = Path(config.dashboard.run_directory)
        self.id_column = config.features.id_column

    def _run_path(self, run_id: str) -> Path:
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(f"Invalid run identifier: {run_id!r}")
        return self.root / run_id

    @staticmethod
    def _atomic_json(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as temporary:
                temporary_name = temporary.name
                json.dump(value, temporary, ensure_ascii=False, allow_nan=False,
                          indent=2)
                temporary.write("\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_name, path)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def allocate_run_identity(self) -> tuple[str, int]:
        """Return the next monotonic run ID and globally fresh synthetic ID."""
        self.root.mkdir(parents=True, exist_ok=True)
        sequence = 0
        max_record_id = -1
        for directory in self.root.iterdir():
            if not directory.is_dir() or not _RUN_ID_PATTERN.fullmatch(directory.name):
                continue
            sequence = max(sequence, int(directory.name.removeprefix("run-")))
            manifest_path = directory / "run.json"
            if not manifest_path.is_file():
                raise RunStoreError(f"Run manifest is missing: {manifest_path}")
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                max_record_id = max(max_record_id, int(manifest["max_record_id"]))
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                raise RunStoreError(
                    f"Cannot safely allocate IDs because {manifest_path} is invalid") from error
        return f"run-{sequence + 1:06d}", max_record_id + 1

    def create_run(
        self,
        run_id: str,
        splits: DatasetSplits,
        manifest: dict[str, Any],
    ) -> Path:
        """Persist four checked split snapshots and a manifest as one directory."""
        target = self._run_path(run_id)
        if target.exists():
            raise RunStoreError(f"Run already exists: {run_id}")
        if splits.id_column != self.id_column:
            raise RunStoreError("Run split ID column does not match configuration")
        assert_split_isolation(splits, id_column=self.id_column)
        all_ids = [
            int(value)
            for frame in splits.as_dict().values()
            for value in frame[self.id_column].tolist()
        ]
        if not all_ids:
            raise RunStoreError("Cannot store an empty pipeline run")
        complete_manifest = {
            **manifest,
            "run_id": run_id,
            "id_column": self.id_column,
            "max_record_id": max(all_ids),
            "created_at_utc": manifest.get("created_at_utc"),
        }
        staging = self.root / f".{run_id}.{uuid.uuid4().hex}.tmp"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            for split_name, frame in splits.as_dict().items():
                # 17 significant digits preserve IEEE-754 float values across
                # CSV serialization and pandas' inferred numeric reload.
                frame.to_csv(
                    staging / f"{split_name}.csv",
                    index=False,
                    float_format="%.17g",
                )
            self._atomic_json(staging / "run.json", complete_manifest)
            os.replace(staging, target)
        except Exception as error:
            shutil.rmtree(staging, ignore_errors=True)
            raise RunStoreError(f"Could not persist run {run_id}: {error}") from error
        return target

    def update_manifest(self, run_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        """Atomically merge metadata into an existing immutable run snapshot."""
        path = self._run_path(run_id) / "run.json"
        if not path.is_file():
            raise RunStoreError(f"Run manifest is missing: {path}")
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest.update(updates)
            self._atomic_json(path, manifest)
            return manifest
        except (OSError, ValueError, TypeError) as error:
            raise RunStoreError(f"Could not update run {run_id}: {error}") from error

    def load_run(self, run_id: str) -> StoredRun:
        """Load and revalidate all four persisted dataset snapshots."""
        path = self._run_path(run_id)
        manifest_path = path / "run.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Run manifest must be a JSON object")
            if manifest.get("id_column") != self.id_column:
                raise ValueError("Stored run ID column differs from current configuration")
            frames = {
                name: pd.read_csv(path / f"{name}.csv") for name in _SPLIT_NAMES
            }
            splits = DatasetSplits(
                **frames, id_column=self.id_column,
            )
            assert_split_isolation(splits, id_column=self.id_column)
        except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
            raise RunStoreError(f"Could not load run {run_id}: {error}") from error
        return StoredRun(run_id=run_id, manifest=manifest, splits=splits)

    def list_runs_with_warnings(
        self,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Return valid manifests and diagnostics for skipped run directories."""
        if not self.root.exists():
            return [], []
        summaries: list[dict[str, Any]] = []
        warnings: list[str] = []
        try:
            directories = list(self.root.iterdir())
        except OSError as error:
            return [], [f"Could not inspect run directory {self.root}: {error}"]
        for directory in directories:
            if directory.is_dir() and _RUN_ID_PATTERN.fullmatch(directory.name):
                path = directory / "run.json"
                try:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(manifest, dict):
                        warnings.append(
                            f"Skipped invalid run manifest {path}: expected a JSON object")
                        continue
                    if manifest.get("run_id") != directory.name:
                        warnings.append(
                            f"Skipped invalid run manifest {path}: run_id does not match directory")
                        continue
                    summaries.append(manifest)
                except (OSError, ValueError, TypeError) as error:
                    warnings.append(f"Skipped unreadable run manifest {path}: {error}")
        return sorted(summaries, key=lambda entry: entry["run_id"]), warnings

    def list_runs(self) -> list[dict[str, Any]]:
        """Return valid run manifests ordered by run sequence.

        Call ``list_runs_with_warnings`` in user interfaces that should display
        diagnostics for invalid run directories.
        """
        summaries, _ = self.list_runs_with_warnings()
        return summaries


def read_jsonl_history(path: Path | str) -> tuple[list[dict[str, Any]], list[str]]:
    """Read valid JSON object events and return warnings for malformed lines."""
    history_path = Path(path)
    if not history_path.exists():
        return [], []
    events: list[dict[str, Any]] = []
    warnings: list[str] = []
    try:
        lines = history_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        return [], [f"Could not read history file {history_path}: {error}"]
    for line_number, line in enumerate(lines, start=1):
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("event must be a JSON object")
            events.append(event)
        except (json.JSONDecodeError, ValueError) as error:
            warnings.append(f"Skipped invalid history line {line_number}: {error}")
    return events, warnings
