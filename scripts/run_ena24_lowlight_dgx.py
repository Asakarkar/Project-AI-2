"""Prepare portable Linux splits and run ENA24 real-vs-synthetic YOLO on DGX."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_synthetic import _load_class_names

logger = logging.getLogger("ena24_dgx")


def check_dgx_environment(*, require_cuda: bool = True) -> dict[str, Any]:
    import torch
    import ultralytics

    cuda_ok = bool(torch.cuda.is_available())
    gpus = [
        {
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
            "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2),
        }
        for i in range(torch.cuda.device_count())
    ]
    if require_cuda and not cuda_ok:
        raise RuntimeError("CUDA GPU is required for DGX execution, but torch.cuda.is_available() is False.")
    return {
        "python": platform.python_version(),
        "os": platform.system(),
        "torch": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_ok,
        "gpus": gpus,
        "ultralytics": str(ultralytics.__version__),
    }


def prepare_portable_splits(config: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Path]:
    ds = config["datasets"]
    real_root = (root / ds["real_root"]).resolve()
    real_manifest = (root / ds["real_manifest"]).resolve()
    real_data_yaml = (root / ds["real_data_yaml"]).resolve()
    syn_images_dir = (root / ds["synthetic_overlay_dir"] / "images").resolve()
    audit_csv = (root / ds["visual_audit_csv"]).resolve()
    dgx_exp_dir = (root / ds["dgx_experiment_dir"]).resolve()
    splits_dir = dgx_exp_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    class_names = _load_class_names(real_data_yaml)

    with real_manifest.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_split: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for row in rows:
        sp = row["split"].strip().lower()
        if sp in by_split:
            img_path = (real_root / row["image_path"]).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing real image: {img_path}")
            by_split[sp].append(img_path.as_posix())

    for sp in by_split:
        by_split[sp].sort()

    if len(by_split["train"]) != 6152 or len(by_split["validation"]) != 1318 or len(by_split["test"]) != 1319:
        raise ValueError(f"Unexpected split counts: { {k: len(v) for k, v in by_split.items()} }")

    # Verify exact 20 PASS synthetic images
    with audit_csv.open("r", encoding="utf-8", newline="") as f:
        pass_files = {r["source_filename"] for r in csv.DictReader(f) if r["audit_status"].strip() == "PASS"}
    if len(pass_files) != 20:
        raise ValueError(f"Expected 20 PASS files in {audit_csv}, found {len(pass_files)}.")

    syn_paths = sorted(p.resolve().as_posix() for p in syn_images_dir.iterdir() if p.is_file())
    if len(syn_paths) != 20:
        raise ValueError(f"Expected 20 synthetic images in {syn_images_dir}, found {len(syn_paths)}.")

    train_a = splits_dir / "train_real_only.txt"
    train_b = splits_dir / "train_real_plus_synthetic.txt"
    val_txt = splits_dir / "val_real.txt"
    test_txt = splits_dir / "test_real.txt"

    train_a.write_text("\n".join(by_split["train"]) + "\n", encoding="utf-8")
    train_b.write_text("\n".join(by_split["train"] + syn_paths) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(by_split["validation"]) + "\n", encoding="utf-8")
    test_txt.write_text("\n".join(by_split["test"]) + "\n", encoding="utf-8")

    data_a = dgx_exp_dir / "data_exp_a.yaml"
    data_b = dgx_exp_dir / "data_exp_b.yaml"
    for yaml_path, tr_path in [(data_a, train_a), (data_b, train_b)]:
        doc = {
            "train": tr_path.as_posix(),
            "val": val_txt.as_posix(),
            "test": test_txt.as_posix(),
            "nc": len(class_names),
            "names": class_names,
        }
        yaml_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    return {"data_exp_a": data_a, "data_exp_b": data_b}


def run_experiment(name: str, data_yaml: Path, project_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    from ultralytics import YOLO

    m = config["model"]
    r = config["reproducibility"]
    env = config["environment"]
    model = YOLO(m["architecture"])
    train_results = model.train(
        data=data_yaml.as_posix(),
        epochs=int(m["epochs"]),
        imgsz=int(m["image_size"]),
        batch=int(m["batch_size"]),
        workers=int(env["workers"]),
        device=str(env["device"]),
        amp=bool(env["amp"]),
        seed=int(r["seed"]),
        deterministic=bool(r["deterministic"]),
        patience=int(m["patience"]),
        save_period=int(m["save_period"]),
        close_mosaic=int(m["close_mosaic"]),
        val=bool(m["val"]),
        plots=bool(m["plots"]),
        project=project_dir.as_posix(),
        name=name,
        exist_ok=False,
    )
    best_weights = project_dir / name / "weights" / "best.pt"
    eval_model = YOLO(best_weights.as_posix()) if best_weights.is_file() else model
    test_metrics = eval_model.val(
        data=data_yaml.as_posix(),
        split="test",
        imgsz=int(m["image_size"]),
        batch=int(m["batch_size"]),
        device=str(env["device"]),
        project=project_dir.as_posix(),
        name=f"{name}_test_eval",
        exist_ok=False,
    )
    return {
        "name": name,
        "save_dir": str(getattr(train_results, "save_dir", project_dir / name)),
        "best_weights": best_weights.as_posix(),
        "test_results_dict": getattr(test_metrics, "results_dict", {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and run ENA24 YOLO experiments on DGX.")
    parser.add_argument("--config", default="configs/experiments_ena24_lowlight_dgx_v1.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Verify environment, prepare Linux splits, and print plan without training.")
    parser.add_argument("--prepare-only", action="store_true", help="Generate portable Linux splits/YAMLs without requiring CUDA or training.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    env_info = check_dgx_environment(require_cuda=not (args.dry_run or args.prepare_only))
    yamls = prepare_portable_splits(config)

    if args.dry_run or args.prepare_only:
        print(json.dumps({"environment": env_info, "prepared_yamls": {k: v.as_posix() for k, v in yamls.items()}, "mode": "dry_run"}, indent=2))
        return 0

    report_dir = (PROJECT_ROOT / config["outputs"]["report_dir"]).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    proj_a = (PROJECT_ROOT / config["outputs"]["experiment_a_project"]).resolve()
    proj_b = (PROJECT_ROOT / config["outputs"]["experiment_b_project"]).resolve()

    res_a = run_experiment(config["outputs"]["experiment_a_name"], yamls["data_exp_a"], proj_a, config)
    res_b = run_experiment(config["outputs"]["experiment_b_name"], yamls["data_exp_b"], proj_b, config)
    summary = {"environment": env_info, "experiment_a": res_a, "experiment_b": res_b}
    (report_dir / "dgx_experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("DGX experiments complete: %s", report_dir / "dgx_experiment_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
