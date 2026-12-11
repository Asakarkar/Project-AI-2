from __future__ import annotations

import json
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.api.config import APISettings
from src.api.main import create_app
from src.api.services import APIService, APIServiceError


def _settings(monkeypatch, tmp_path: Path) -> APISettings:
    paths = {
        "WILDLIFE_DATA_ROOT": tmp_path / "raw",
        "WILDLIFE_EXTRACTION_DIR": tmp_path / "extracted",
        "WILDLIFE_PROCESSED_DIR": tmp_path / "processed",
        "WILDLIFE_SYNTHETIC_DIR": tmp_path / "synthetic",
        "WILDLIFE_CHECKPOINT_DIR": tmp_path / "checkpoints",
        "WILDLIFE_YOLO_PROJECT_DIR": tmp_path / "yolo",
        "WILDLIFE_REPORTS_DIR": tmp_path / "reports",
        "WILDLIFE_LOG_DIR": tmp_path / "logs",
        "WILDLIFE_API_STORAGE": tmp_path / "api-storage",
        "WILDLIFE_MANIFEST_PATH": tmp_path / "manifest.csv",
    }
    for name, value in paths.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.setenv("WILDLIFE_API_CORS_ORIGINS", "http://testserver")
    return APISettings.from_env("local")


def test_api_starts_without_dataset_and_publishes_required_routes(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    assert not settings.dataset_root.exists()

    with TestClient(create_app(settings)) as client:
        assert client.get("/api/health").json() == {
            "status": "ok",
            "profile": "local",
        }
        assert client.get("/api/dataset/statistics").status_code == 404
        assert client.get("/api/models").json() == {"models": []}
        assert client.get("/api/system-info").json()["profile"] == "local"
        assert client.get("/api/analytics/curves").json()["status"] == "not_available"
        assert (
            client.post(
                "/api/detection/predict",
                content=(
                    b'{"model_id":"missing","image_path":"missing.jpg",'
                    b'"confidence":NaN}'
                ),
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
        assert client.get("/docs").status_code == 200
        paths = client.get("/openapi.json").json()["paths"]

    assert {
        "/api/dataset/statistics",
        "/api/dataset/species",
        "/api/dataset/distribution",
        "/api/dataset/images",
        "/api/dataset/images/preview",
        "/api/dataset/annotations",
        "/api/generation/generate",
        "/api/generation/statistics",
        "/api/generation/images",
        "/api/generation/jobs",
        "/api/detection/predict",
        "/api/models",
        "/api/models/{model_id}/metrics",
        "/api/training/start",
        "/api/training/status",
        "/api/training/jobs/{job_id}/logs",
        "/api/experiments/run",
        "/api/experiments",
        "/api/experiments/compare",
        "/api/analytics/overview",
        "/api/analytics/performance",
        "/api/analytics/curves",
        "/api/system-info",
    }.issubset(paths)


def test_dataset_and_experiment_reports_are_served_from_configured_storage(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    settings.reports_dir.mkdir(parents=True)
    (settings.reports_dir / "dataset_summary.json").write_text(
        json.dumps(
            {
                "total_image_count": 3,
                "images_by_species": {"elephant": 2, "unknown": 1},
                "images_by_domain": {"night": 3},
                "images_by_split": {"train": 2, "test": 1},
            }
        ),
        encoding="utf-8",
    )
    (settings.reports_dir / "species_distribution.csv").write_text(
        "species,image_count\nelephant,2\nunknown,1\n",
        encoding="utf-8",
    )
    experiment_dir = settings.reports_dir / "experiments"
    experiment_dir.mkdir()
    (experiment_dir / "experiment_comparison.json").write_text(
        json.dumps(
            {
                "results": [{"ratio": 0.25, "status": "completed"}],
                "comparisons_vs_real_only": {"0.25": {"decision": "no_clear_change"}},
            }
        ),
        encoding="utf-8",
    )

    with TestClient(create_app(settings)) as client:
        assert client.get("/api/dataset/statistics").json()["total_image_count"] == 3
        assert client.get("/api/dataset/species").json()["species"][0] == {
            "species": "elephant",
            "image_count": 2,
        }
        assert client.get("/api/dataset/distribution").json()["images_by_domain"] == {
            "night": 3
        }
        assert client.get("/api/experiments").json()["experiments"] == [
            {"ratio": 0.25, "status": "completed"}
        ]
        assert client.get("/api/experiments/compare").json()[
            "comparisons_vs_real_only"
        ] == {"0.25": {"decision": "no_clear_change"}}


def test_training_endpoint_submits_job_and_returns_accepted(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    yaml_path = settings.processed_dir / "detection" / "data.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text("names: [wildlife]\nnc: 1\n", encoding="utf-8")
    service = APIService(settings)
    observed: dict[str, object] = {}

    def submit(kind, command, *, dependencies):
        observed.update(kind=kind, command=command, dependencies=dependencies)
        return {"id": "test-job", "kind": kind, "status": "queued"}

    monkeypatch.setattr(service, "_job_command", submit)
    try:
        with TestClient(create_app(settings, services=service)) as client:
            response = client.post(
                "/api/training/start",
                json={"mode": "baseline", "epochs": 1, "model": "yolo11s.yaml"},
            )
        assert response.status_code == 202
        assert response.json()["id"] == "test-job"
        assert observed["kind"] == "training_baseline"
        assert "scripts.train_yolo" in observed["command"]
        command = observed["command"]
        assert isinstance(command, list)
        assert command[command.index("--model") + 1] == "yolo11s.yaml"
    finally:
        service.shutdown()


def test_service_rejects_paths_outside_configured_storage(
    monkeypatch,
    tmp_path: Path,
) -> None:
    service = APIService(_settings(monkeypatch, tmp_path))
    outside = tmp_path / "private.png"
    outside.write_bytes(b"not an image")
    try:
        try:
            service.resolve_path(outside)
        except APIServiceError as error:
            assert error.status_code == 403
        else:
            raise AssertionError("An outside path was accepted.")
    finally:
        service.shutdown()


def test_dataset_manifest_filter_preview_and_annotation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    settings.dataset_root.mkdir()
    image_path = settings.dataset_root / "night-lion.png"
    Image.new("RGB", (20, 12), color=(25, 45, 28)).save(image_path)
    annotation_path = settings.dataset_root / "night-lion.txt"
    annotation_path.write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    settings.manifest_path.write_text(
        "image_path,image_filename,species,domain,image_width,image_height,"
        "file_size,annotation_path,annotation_format,dataset_split,checksum\n"
        f"night-lion.png,night-lion.png,lion,night,20,12,{image_path.stat().st_size},"
        "night-lion.txt,yolo,test,abc123\n",
        encoding="utf-8",
    )

    with TestClient(create_app(settings)) as client:
        page = client.get(
            "/api/dataset/images",
            params={"species": "lion", "domain": "night", "split": "test"},
        )
        assert page.status_code == 200
        image_record = page.json()["items"][0]
        assert image_record["resolved_path"] == str(image_path.resolve())
        preview = client.get(
            "/api/dataset/images/preview",
            params={"image_path": image_record["resolved_path"]},
        )
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        annotation = client.get(
            "/api/dataset/annotations",
            params={"annotation_path": str(annotation_path)},
        )
        assert annotation.json()["content"] == "0 0.5 0.5 0.25 0.5\n"


def test_upload_prediction_validates_and_cleans_temporary_image(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    service = APIService(settings)
    observed: dict[str, object] = {}

    async def predict(payload, *, image_roots):
        image_path = Path(payload.image_path)
        observed["exists_during_inference"] = image_path.is_file()
        observed["allowed_root"] = image_roots[0]
        return {"model_id": payload.model_id, "predictions": []}

    monkeypatch.setattr(service, "predict", predict)
    stream = io.BytesIO()
    Image.new("RGB", (12, 12), color=(20, 30, 40)).save(stream, format="PNG")
    try:
        with TestClient(create_app(settings, services=service)) as client:
            response = client.post(
                "/api/detection/predict-upload",
                data={"model_id": "test-model", "confidence": "0.3", "iou": "0.5"},
                files={"file": ("sample.png", stream.getvalue(), "image/png")},
            )
        assert response.status_code == 200
        assert observed["exists_during_inference"] is True
        assert list((settings.storage_dir / "uploads").iterdir()) == []
    finally:
        service.shutdown()


def test_generation_gallery_counts_only_images_in_manifests(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    generated_path = settings.synthetic_dir / "run-01" / "images" / "night.png"
    generated_path.parent.mkdir(parents=True)
    Image.new("RGB", (18, 18), color=(18, 34, 24)).save(generated_path)
    manifest_path = generated_path.parents[1] / "generation_manifest.csv"
    manifest_path.write_text(
        "generated_image_id,generated_image_path,source_image_id,source_image_path,"
        "species,domain,model_checkpoint,generation_timestamp,validation_status,"
        "generation_settings\n"
        f"generated-1,{generated_path},source-1,,\"[\"\"lion\"\"]\",night,model.pt,"
        "2026-12-01T10:00:00Z,manual_review_required,{}\n",
        encoding="utf-8",
    )
    service = APIService(settings)
    try:
        stats = service.generation_statistics()
        assert stats["total_synthetic_images"] == 1
        assert stats["images_by_species"] == {"lion": 1}
        page = service.list_generation_images()
        assert page["total"] == 1
        assert page["items"][0]["generated_image_path"] == str(generated_path.resolve())
    finally:
        service.shutdown()


def test_invalid_api_output_format_is_rejected(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _settings(monkeypatch, tmp_path)
    monkeypatch.setenv("WILDLIFE_API_OUTPUT_FORMAT", "bmp")
    try:
        APISettings.from_env("local")
    except ValueError as error:
        assert "WILDLIFE_API_OUTPUT_FORMAT" in str(error)
    else:
        raise AssertionError("An unsupported API output format was accepted.")
