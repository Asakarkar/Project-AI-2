"""Persistent asynchronous job execution for long-running GPU and CPU tasks."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)
_JOB_ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")


class JobCapacityError(RuntimeError):
    """Raised when the configured API job queue is full."""


class JobManager:
    """Run jobs off the request event loop and persist observable job state."""

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        max_workers: int = 1,
        max_jobs: int = 100,
    ):
        if max_workers < 1 or max_jobs < 1:
            raise ValueError("max_workers and max_jobs must be positive.")
        self.storage_dir = Path(storage_dir).expanduser().resolve() / "jobs"
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.max_jobs = max_jobs
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="wildlife-api-job",
        )
        self._closed = False
        self._recover_interrupted_jobs()

    def _record_path(self, job_id: str) -> Path:
        if not _JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError("Invalid job identifier.")
        return self.storage_dir / f"{job_id}.json"

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _write(self, record: dict[str, Any]) -> None:
        destination = self._record_path(str(record["id"]))
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.stem}.",
            suffix=".tmp",
            dir=self.storage_dir,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(record, file, indent=2, ensure_ascii=False, sort_keys=True)
                file.write("\n")
            os.replace(temporary_name, destination)
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    def _recover_interrupted_jobs(self) -> None:
        for path in self.storage_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                logger.warning("Cannot read persisted API job %s: %s", path, error)
                continue
            if not isinstance(record, dict) or record.get("id") != path.stem:
                logger.warning("Ignoring malformed persisted API job %s.", path)
                continue
            if record.get("status") in {"queued", "running"}:
                record["status"] = "interrupted"
                record["error"] = (
                    "The API process restarted before this job completed. "
                    "Submit it again to resume through the stage checkpoint."
                )
                record["updated_at"] = self._now()
                try:
                    self._write(record)
                except (OSError, ValueError):
                    logger.exception("Cannot mark persisted job interrupted: %s", path)

    def submit(
        self,
        kind: str,
        work: Callable[[str, Path], dict[str, Any]],
    ) -> dict[str, Any]:
        if not kind or not kind.strip():
            raise ValueError("Job kind must be non-empty.")
        with self._lock:
            if self._closed:
                raise RuntimeError("The API job manager has been shut down.")
            records = self._read_all()
            active_count = sum(
                record.get("status") in {"queued", "running"}
                for record in records
            )
            if active_count >= self.max_jobs:
                raise JobCapacityError(
                    f"API job queue is full ({self.max_jobs} active jobs)."
                )
            job_id = uuid.uuid4().hex
            log_path = self.storage_dir / f"{job_id}.log"
            record: dict[str, Any] = {
                "id": job_id,
                "kind": kind,
                "status": "queued",
                "created_at": self._now(),
                "updated_at": self._now(),
                "started_at": None,
                "completed_at": None,
                "result": None,
                "error": None,
                "log_path": str(log_path),
            }
            self._write(record)
            self._executor.submit(self._execute, job_id, work, log_path)
            return dict(record)

    def _execute(
        self,
        job_id: str,
        work: Callable[[str, Path], dict[str, Any]],
        log_path: Path,
    ) -> None:
        with self._lock:
            record = self._read_one(job_id)
            record["status"] = "running"
            record["started_at"] = self._now()
            record["updated_at"] = record["started_at"]
            self._write(record)
        try:
            result = work(job_id, log_path)
            if not isinstance(result, dict):
                raise TypeError("Background job must return a JSON object.")
            json.dumps(result, ensure_ascii=False, allow_nan=False)
        except Exception as error:
            logger.exception("API job %s (%s) failed.", job_id, record["kind"])
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as log_file:
                    traceback.print_exception(
                        type(error),
                        error,
                        error.__traceback__,
                        file=log_file,
                    )
            except OSError:
                logger.exception("Cannot write API job failure log: %s", log_path)
            with self._lock:
                record = self._read_one(job_id)
                record["status"] = "failed"
                record["error"] = str(error)
                record["completed_at"] = self._now()
                record["updated_at"] = record["completed_at"]
                self._write(record)
            return
        with self._lock:
            record = self._read_one(job_id)
            record["status"] = "completed"
            record["result"] = result
            record["completed_at"] = self._now()
            record["updated_at"] = record["completed_at"]
            self._write(record)

    def _read_one(self, job_id: str) -> dict[str, Any]:
        path = self._record_path(job_id)
        if not path.is_file():
            raise FileNotFoundError(f"API job was not found: {job_id}")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Cannot read API job state {job_id}: {error}") from error
        if not isinstance(record, dict):
            raise RuntimeError(f"Invalid API job record: {job_id}")
        return record

    def _read_all(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for path in self.storage_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                logger.warning("Cannot read API job record %s: %s", path, error)
                continue
            if isinstance(record, dict) and record.get("id") == path.stem:
                records.append(record)
        return records

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._read_one(job_id)

    def list(self, *, kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive.")
        with self._lock:
            records = self._read_all()
        if kind:
            records = [record for record in records if record.get("kind") == kind]
        records.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
        return records[:limit]

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=False)
