"""Durable snapshot and operation-lock tests for the dashboard run store."""

import json

import pandas as pd
import pytest

from src.config import DashboardConfig, DEFAULT_CONFIG
from src.data_generation import generate_datasets
from src.run_store import (
    PipelineBusyError,
    RunStore,
    RunStoreError,
    exclusive_pipeline_operation,
    read_jsonl_history,
)


def _config(tmp_path):
    return type(DEFAULT_CONFIG)(
        dashboard=DashboardConfig(
            run_directory=tmp_path / "runs",
            operation_lock_path=tmp_path / "reports" / "lock",
        ),
    )


def test_run_snapshots_and_manifest_round_trip(tmp_path):
    store = RunStore(_config(tmp_path))
    splits = generate_datasets()
    store.create_run("run-000001", splits, {"run_type": "test", "status": "saved"})

    loaded = store.load_run("run-000001")
    assert loaded.manifest["max_record_id"] == max(
        frame["record_id"].max() for frame in splits.as_dict().values())
    for name, frame in splits.as_dict().items():
        # CSV does not preserve narrow integer dtypes such as int8 labels;
        # values and exact float values must still round-trip unchanged.
        pd.testing.assert_frame_equal(
            loaded.splits.as_dict()[name], frame,
            check_dtype=False, check_exact=True,
        )
    assert store.allocate_run_identity() == ("run-000002", loaded.manifest["max_record_id"] + 1)


def test_failed_snapshot_persistence_does_not_publish_run_directory(tmp_path, monkeypatch):
    store = RunStore(_config(tmp_path))
    real_replace = __import__("os").replace

    def fail_directory_replace(source, destination):
        if str(destination).endswith("run-000001"):
            raise OSError("simulated snapshot commit failure")
        return real_replace(source, destination)

    monkeypatch.setattr("src.run_store.os.replace", fail_directory_replace)
    with pytest.raises(RunStoreError, match="snapshot commit failure"):
        store.create_run("run-000001", generate_datasets(), {"status": "saved"})
    assert not (tmp_path / "runs" / "run-000001").exists()


def test_single_writer_lock_rejects_overlapping_operation(tmp_path):
    path = tmp_path / "lock"
    with exclusive_pipeline_operation(path):
        with pytest.raises(PipelineBusyError):
            with exclusive_pipeline_operation(path):
                pass


def test_history_reader_reports_invalid_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"event": "ok"}) + "\nnot-json\n", encoding="utf-8")
    events, warnings = read_jsonl_history(path)
    assert events == [{"event": "ok"}]
    assert len(warnings) == 1
    assert "line 2" in warnings[0]


@pytest.mark.parametrize("payload", [[], "manifest", 7, None])
def test_list_runs_reports_non_object_json_manifests(tmp_path, payload):
    store = RunStore(_config(tmp_path))
    run_directory = tmp_path / "runs" / "run-000001"
    run_directory.mkdir(parents=True)
    (run_directory / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    manifests, warnings = store.list_runs_with_warnings()
    assert manifests == []
    assert len(warnings) == 1
    assert "expected a JSON object" in warnings[0]
    assert store.list_runs() == []


def test_history_reader_reports_invalid_utf8(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"event":"ok"}\n\xff\xfe')

    events, warnings = read_jsonl_history(path)
    assert events == []
    assert len(warnings) == 1
    assert "Could not read history file" in warnings[0]
