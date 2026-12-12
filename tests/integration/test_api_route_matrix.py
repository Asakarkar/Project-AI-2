from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.api.config import APISettings
from src.api.main import create_app
from src.api.services import APIService


def _settings(monkeypatch, root: Path) -> APISettings:
    for name, path in {
        "WILDLIFE_DATA_ROOT": root / "raw",
        "WILDLIFE_EXTRACTION_DIR": root / "extracted",
        "WILDLIFE_PROCESSED_DIR": root / "processed",
        "WILDLIFE_SYNTHETIC_DIR": root / "synthetic",
        "WILDLIFE_CHECKPOINT_DIR": root / "checkpoints",
        "WILDLIFE_YOLO_PROJECT_DIR": root / "yolo",
        "WILDLIFE_REPORTS_DIR": root / "reports",
        "WILDLIFE_LOG_DIR": root / "logs",
        "WILDLIFE_API_STORAGE": root / "api-storage",
        "WILDLIFE_MANIFEST_PATH": root / "manifest.csv",
    }.items():
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("WILDLIFE_API_CORS_ORIGINS", "http://testserver")
    return APISettings.from_env("local")


def test_api_route_matrix_with_fixture_reports_and_safe_failure_paths(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    settings.dataset_root.mkdir()
    image_path = settings.dataset_root / "fixture.png"
    Image.new("RGB", (16, 12), color=(30, 50, 70)).save(image_path)
    annotation_path = settings.dataset_root / "fixture.txt"
    annotation_path.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "image_path",
                "image_filename",
                "species",
                "domain",
                "image_width",
                "image_height",
                "file_size",
                "annotation_path",
                "annotation_format",
                "dataset_split",
                "checksum",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": str(image_path),
                "image_filename": image_path.name,
                "species": "test-animal",
                "domain": "night",
                "image_width": 16,
                "image_height": 12,
                "file_size": image_path.stat().st_size,
                "annotation_path": str(annotation_path),
                "annotation_format": "yolo",
                "dataset_split": "train",
                "checksum": "fixture-checksum",
            }
        )

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "dataset_summary.json").write_text(
        json.dumps(
            {
                "total_image_count": 1,
                "images_by_species": {"test-animal": 1},
                "images_by_domain": {"night": 1},
                "images_by_split": {"train": 1},
            }
        ),
        encoding="utf-8",
    )
    (settings.reports_dir / "species_distribution.csv").write_text(
        "species,image_count\ntest-animal,1\n", encoding="utf-8"
    )
    data_yaml = settings.processed_dir / "detection" / "data.yaml"
    data_yaml.parent.mkdir(parents=True)
    data_yaml.write_text("names: [test-animal]\nnc: 1\n", encoding="utf-8")

    service = APIService(settings)
    submissions: list[tuple[str, list[str]]] = []

    def submit(kind, command, *, dependencies):
        submissions.append((kind, command))
        return {"id": f"test-job-{len(submissions)}", "kind": kind, "status": "queued"}

    monkeypatch.setattr(service, "_job_command", submit)
    png = io.BytesIO()
    Image.new("RGB", (12, 12), color=(20, 40, 60)).save(png, format="PNG")
    unknown_job_id = "00000000000000000000000000000001"

    try:
        with TestClient(create_app(settings, services=service)) as client:
            assert client.get("/api/health").status_code == 200
            assert client.get("/api/dataset/statistics").json()["total_image_count"] == 1
            assert client.get("/api/dataset/species").json()["species"][0]["species"] == "test-animal"
            assert client.get("/api/dataset/distribution").json()["images_by_domain"] == {
                "night": 1
            }

            page = client.get("/api/dataset/images", params={"domain": "night"})
            assert page.status_code == 200 and page.json()["total"] == 1
            record = page.json()["items"][0]
            assert client.get(
                "/api/dataset/images/preview",
                params={"image_path": record["resolved_path"]},
            ).status_code == 200
            assert client.get(
                "/api/dataset/annotations",
                params={"annotation_path": record["resolved_annotation_path"]},
            ).json()["content"] == "0 0.5 0.5 0.25 0.25\n"

            assert client.get("/api/generation/statistics").json()["total_synthetic_images"] == 0
            assert client.get("/api/generation/images").json()["total"] == 0
            assert client.get("/api/generation/jobs").json()["jobs"] == []
            assert client.get(f"/api/generation/jobs/{unknown_job_id}").status_code == 404
            assert client.post(
                "/api/generation/generate",
                json={"input_path": str(image_path), "checkpoint_id": "missing"},
            ).status_code == 404

            assert client.get("/api/models").json() == {"models": []}
            assert client.get("/api/models/missing/metrics").status_code == 404
            assert client.post(
                "/api/detection/predict",
                json={"model_id": "missing", "image_path": str(image_path)},
            ).status_code == 404
            upload_response = client.post(
                "/api/detection/predict-upload",
                data={"model_id": "missing"},
                files={"file": ("fixture.png", png.getvalue(), "image/png")},
            )
            assert upload_response.status_code == 404
            assert list((settings.storage_dir / "uploads").iterdir()) == []
            assert client.post(
                "/api/detection/predict-upload",
                data={"model_id": "missing"},
                files={"file": ("fixture.txt", b"not an image", "text/plain")},
            ).status_code == 415

            assert client.get("/api/training/status").json()["jobs"] == []
            assert client.get(
                "/api/training/status",
                params={"job_id": unknown_job_id},
            ).status_code == 404
            assert client.get(
                f"/api/training/jobs/{unknown_job_id}/logs"
            ).status_code == 404
            training = client.post(
                "/api/training/start",
                json={"mode": "baseline", "epochs": 1},
            )
            assert training.status_code == 202
            assert training.json()["status"] == "queued"

            assert client.get("/api/experiments").json()["status"] == "not_available"
            assert client.get("/api/experiments/compare").status_code == 404
            experiment = client.post(
                "/api/experiments/run",
                json={"data_yaml": str(data_yaml), "ratios": [0, 0.25]},
            )
            assert experiment.status_code == 202
            assert experiment.json()["status"] == "queued"

            assert client.get("/api/analytics/overview").status_code == 200
            assert client.get("/api/analytics/performance").status_code == 200
            assert client.get("/api/analytics/curves").status_code == 200
            assert client.get("/api/system-info").status_code == 200
            assert client.get("/openapi.json").status_code == 200
    finally:
        service.shutdown()

    assert [kind for kind, _command in submissions] == [
        "training_baseline",
        "experiment",
    ]
