import json
import zipfile
from pathlib import Path

from PIL import Image

from src.data.cli import main


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 18), "darkgreen").save(path)


def test_cli_manual_zip_to_reports_offline(tmp_path, capsys):
    source = tmp_path / "source"
    _image(source / "lion" / "lion-1.png")
    archive_path = tmp_path / "manual.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(source / "lion" / "lion-1.png", "outer/lion/lion-1.png")

    assert main(["inspect", "--zip", str(archive_path)]) == 0
    inspect_output = json.loads(capsys.readouterr().out)
    assert inspect_output["archive"]["image_count"] == 1
    assert inspect_output["structure"]["image_count"] == 1

    extracted = tmp_path / "custom-extracted"
    assert main(
        ["extract", "--zip", str(archive_path), "--output", str(extracted)]
    ) == 0
    capsys.readouterr()

    assert main(["inspect", "--input", str(extracted)]) == 0
    assert json.loads(capsys.readouterr().out)["valid_image_count"] == 1

    reports = tmp_path / "reports"
    manifest = tmp_path / "manifest.csv"
    assert main(
        [
            "report",
            "--input",
            str(extracted),
            "--report-dir",
            str(reports),
            "--manifest",
            str(manifest),
        ]
    ) == 0
    report_output = json.loads(capsys.readouterr().out)
    assert report_output["total_image_count"] == 1
    assert (reports / "dataset_validation.json").is_file()
    assert manifest.is_file()

    assert main(
        [
            "validate",
            "--input",
            str(extracted),
            "--report-dir",
            str(reports),
            "--manifest",
            str(manifest),
        ]
    ) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True

    assert main(
        [
            "analyze",
            "--input",
            str(extracted),
            "--report-dir",
            str(reports),
            "--manifest",
            str(manifest),
        ]
    ) == 0
    assert json.loads(capsys.readouterr().out)["total_image_count"] == 1
