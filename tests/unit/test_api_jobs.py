from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from src.api.jobs import JobCapacityError, JobManager


def _wait_for_status(manager: JobManager, job_id: str, expected: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        record = manager.get(job_id)
        if record["status"] == expected:
            return record
        time.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach status {expected}.")


def test_jobs_run_off_request_thread_persist_and_enforce_capacity(
    tmp_path: Path,
) -> None:
    manager = JobManager(tmp_path / "api", max_workers=1, max_jobs=1)
    started = threading.Event()
    release = threading.Event()

    def work(job_id: str, log_path: Path) -> dict:
        started.set()
        assert release.wait(timeout=5)
        log_path.write_text(f"finished {job_id}", encoding="utf-8")
        return {"items": 2}

    try:
        submitted = manager.submit("generation", work)
        assert started.wait(timeout=5)
        with pytest.raises(JobCapacityError):
            manager.submit("training_baseline", lambda _job_id, _log: {})
        release.set()
        completed = _wait_for_status(manager, submitted["id"], "completed")
        assert completed["result"] == {"items": 2}
        assert Path(completed["log_path"]).read_text(encoding="utf-8").startswith(
            "finished "
        )
    finally:
        release.set()
        manager.shutdown()

    restored = JobManager(tmp_path / "api", max_workers=1, max_jobs=1)
    try:
        assert restored.get(submitted["id"])["status"] == "completed"
    finally:
        restored.shutdown()


def test_failed_job_error_is_visible_and_incomplete_job_is_recovered(
    tmp_path: Path,
) -> None:
    storage = tmp_path / "api"
    manager = JobManager(storage, max_workers=1)
    try:
        failed = manager.submit(
            "training_baseline",
            lambda _job_id, _log: (_ for _ in ()).throw(RuntimeError("training failed")),
        )
        record = _wait_for_status(manager, failed["id"], "failed")
        assert record["error"] == "training failed"
        assert "RuntimeError: training failed" in Path(record["log_path"]).read_text(
            encoding="utf-8"
        )
    finally:
        manager.shutdown()

    jobs_dir = storage / "jobs"
    interrupted_id = "a" * 32
    (jobs_dir / f"{interrupted_id}.json").write_text(
        json.dumps(
            {
                "id": interrupted_id,
                "kind": "generation",
                "status": "running",
                "created_at": "2025-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    (jobs_dir / "malformed-id.json").write_text(
        json.dumps(
            {
                "id": "malformed-id",
                "kind": "generation",
                "status": "running",
            }
        ),
        encoding="utf-8",
    )
    recovered = JobManager(storage, max_workers=1)
    try:
        record = recovered.get(interrupted_id)
        assert record["status"] == "interrupted"
        assert "restarted" in record["error"]
    finally:
        recovered.shutdown()
