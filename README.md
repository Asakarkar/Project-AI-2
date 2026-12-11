# Project_AI_2

A hardware-independent research scaffold for **Synthetic Image Generation for Night-Time Wildlife Detection Using Deep Learning**. The project is designed to use a small local sample during development and scale to Snapshot Serengeti on an NVIDIA DGX without source-code changes.

> Dataset archives are never downloaded automatically. You may manually supply a ZIP for inspection and safe extraction. Original images should remain read-only.

## Requirements

- Python 3.11+
- PyYAML, Pillow, and NumPy for configuration, image inspection, and preprocessing
- Optional training dependencies: PyTorch, torchvision, OpenCV, Pandas, TensorBoard
- Optional API, detector, and test dependencies are listed in `requirements.txt` and `pyproject.toml`

Install the core project and test dependencies:

```powershell
python -m pip install -e ".[dev]"
```

For model development install the training extra. Install a PyTorch wheel appropriate for the host/CUDA environment when necessary:

```powershell
python -m pip install -e ".[training]"
```

The `requirements.txt` file lists the complete intended runtime stack; on a CUDA host, select the matching PyTorch distribution for the installed CUDA driver/toolkit.

## Quick start

```powershell
python main.py --help
python main.py config --profile local
python main.py config --profile dgx
python main.py system-info
python -m pytest
```

`system-info` does not inspect or require a dataset. It reports whether PyTorch is installed and, if so, its CUDA and GPU availability. Configuration inspection does not start training.

## Configuration

Configuration is YAML-based. `configs/base.yaml` provides shared defaults; `configs/local.yaml` and `configs/dgx.yaml` override environment-specific values. The loader deep-merges the selected profile, expands `${VARIABLE}` and `${VARIABLE:default}` references, then validates required sections and key settings.

Precedence for the current scaffold is:

1. `base.yaml`
2. selected profile overlay
3. environment-variable expansion in YAML values

All filesystem paths are configurable. The defaults are relative to the project working directory and are intended as placeholders, not assumptions about a machine's storage. Set these environment variables before using a non-default dataset or output location:

| Variable | Purpose | Default |
|---|---|---|
| `WILDLIFE_DATA_ROOT` | Root of the configured dataset | `datasets/sample` locally; `datasets` on DGX |
| `WILDLIFE_ZIP_PATH` | Manually supplied ZIP path | `datasets/raw/my_wildlife_dataset.zip` |
| `WILDLIFE_EXTRACTION_DIR` | ZIP extraction directory | `datasets/extracted` |
| `WILDLIFE_CHECKPOINT_DIR` | Model checkpoint output | `checkpoints` |
| `WILDLIFE_REPORTS_DIR` | Dataset analysis report directory | `reports` |
| `WILDLIFE_MANIFEST_PATH` | Canonical manifest output | `data/manifests/sample_manifest.csv` |
| `WILDLIFE_PROCESSED_DIR` | Preprocessed image output | `datasets/processed` |
| `WILDLIFE_IMAGE_CACHE_DIR` | Optional preprocessing cache | `datasets/processed/.cache` |
| `WILDLIFE_SYNTHETIC_DIR` | Generated image output root | `datasets/synthetic` |
| `WILDLIFE_YOLO_PROJECT_DIR` | YOLO run/checkpoint output | `models/yolo` |
| `WILDLIFE_EXPERIMENT_DIR` | Experiment reports and trial manifests | `reports` |
| `WILDLIFE_PROFILE` | YAML profile used for CLI output defaults | `local` |

Copy `.env.example` to `.env` for reference, but note that the CLI does not load `.env` automatically. Export variables in the shell or use your environment manager. `.env` is ignored by Git.

The modular settings in `configs/cyclegan.yaml`, `generation.yaml`, `yolo.yaml`, and `experiments.yaml` establish defaults for later pipeline commands. They do not trigger work when inspecting a profile.

## Dataset ingestion and inspection

The ingestion commands operate only on a ZIP you supply or on an existing directory. They never download data. Paths can be passed explicitly or configured with the YAML/environment values above.

```powershell
# Inspect ZIP members and infer a likely structure before extraction
python -m src.data.cli inspect --zip datasets/raw/my_wildlife_dataset.zip

# Extract safely; --output may point to a custom destination
python -m src.data.cli extract --zip datasets/raw/my_wildlife_dataset.zip

# Inspect a directory directly (no Snapshot Serengeti files are needed)
python -m src.data.cli inspect --input datasets/sample/

# Generate canonical manifest, statistics, visual summaries, and validation
python -m src.data.cli analyze --input datasets/extracted/
python -m src.data.cli validate --input datasets/extracted/
python -m src.data.cli report --input datasets/extracted/
```

Detection recognizes species/day-night folder classification, YOLO layouts, schema-checked COCO JSON, and custom image directories. It examines discovered paths and metadata before selecting an adapter. Non-high-confidence results are reported with the observed layout; use `--format classification_species`, `classification_domain`, `yolo_detection`, `coco_detection`, or `custom_images` to explicitly configure an ambiguous dataset.

Extraction checks ZIP integrity and member paths, rejects traversal paths and symbolic links, writes to a staging directory, and preserves the archive. A completed extraction is reused when its archive checksum matches. A non-empty unrelated extraction destination is not overwritten. Image contents are read one at a time; original images are not rearranged. See [docs/dataset-ingestion.md](./docs/dataset-ingestion.md) for metadata schema and validation details.

Analysis writes `dataset_summary.json`, `dataset_validation.json`, `dataset_structure.json`, species/domain CSVs, an image-quality CSV, a distribution chart, and an explicitly labelled preview grid under the configured report directory. The reproducible canonical CSV manifest is written separately. Missing metadata stays null/unknown. Classification datasets do not fail validation for lacking detection annotations.

Optional artificial fixtures can be generated with `python -m src.data.cli make-fixtures --output datasets/fixtures`. They are explicitly labelled as software-test data and are not wildlife images or scientific evidence.

## Preprocessing and leakage-safe partitions

The preparation command inspects an existing directory, partitions source images by capture sequence/group/location/camera (and always joins byte-identical checksums), then writes resized RGB images and reproducible manifests under a separate output directory. Original files are read-only; outputs and optional cache files are rejected if configured inside the source dataset. Synthetic descendants must identify their source and may only be assigned to training.

```powershell
# Preprocess an image directory without requiring both domains
python -m scripts.prepare_dataset --profile local --input datasets/sample --images-only

# Override output and split settings; no training is started
python -m scripts.prepare_dataset --profile dgx --input D:\datasets\wildlife `
  --output D:\runs\wildlife\prepared --resolution 512 --workers 8
```

By default the command also builds unpaired CycleGAN domain folders: `trainA`/`trainB`, `valA`/`valB`, and `testA`/`testB`, where A is day and B is night. The separate `species_manifest.csv` preserves species and source metadata. At least one real daytime and one real night-time training image with known domain labels are required; use `--images-only` when preparing a dataset that does not contain both. `--cache` and `--no-cache` override the profile cache setting. Group-aware splits require enough independent groups to populate every non-zero split; reduce split fractions or add data rather than weakening the grouping.

The preprocessed manifest retains annotation references, but annotations are not rewritten or copied. Use the detector-specific conversion step below to transform supported labels alongside images.

## Annotation conversion and YOLO dataset preparation

Convert COCO JSON or YOLO TXT bounding boxes into a canonical representation, validate coordinates/classes, create annotation previews and reports, and write `images/{train,val,test}`, `labels/{train,val,test}`, and `data.yaml` without modifying source files:

```powershell
python -m scripts.prepare_annotations --help
python -m scripts.prepare_annotations --input datasets/sample/annotated --profile local
python -m scripts.prepare_annotations --input datasets/extracted/wildlife `
  --class-map D:\configs\wildlife-class-map.yaml `
  --synthetic-dir datasets/synthetic `
  --manual-synthetic-labels datasets/manual-synthetic-labels
```

Classes are derived dynamically from valid object annotations. An optional YAML mapping can rename/merge observed classes; image-level classification labels are reported but never converted into invented bounding boxes. Existing splits are preserved only when complete and group-safe; otherwise the configured reproducible group splitter is used. Synthetic boxes are copied only for quality-accepted images with matching source provenance and successful global/per-animal geometry checks. Unverified or changed geometry requires human-authored YOLO labels. Synthetic samples are training-only and cannot descend from validation/test sources. See [docs/annotation-preparation.md](./docs/annotation-preparation.md) for the annotation policy and report fields.

## Real-only YOLO baseline training

The baseline trainer uses the prepared detection dataset and its `manifest.csv`; it verifies every YAML split against the manifest and rejects synthetic records. Training uses the real train split, Ultralytics validation is available during fitting, and the configured held-out test split is evaluated only after training with `best.pt`. It writes resumable `last.pt`, selected `best.pt`, TensorBoard logs, run metadata, and `reports/baseline_metrics.json`. Metrics not supplied by the evaluator remain null/not available rather than being presented as zero.

The default model is the local Ultralytics `yolo11n.yaml` architecture, initialized without pretrained weights. No checkpoint or dataset is downloaded automatically. The adapter disables Ultralytics update checks and third-party experiment integrations during training/evaluation and uses an installed system font, without changing persistent Ultralytics settings. To initialize from pretrained weights, pass `--weights` with a checkpoint already present on the machine. Install the optional adapter with `python -m pip install -e ".[yolo]"` (along with the appropriate PyTorch build).

```powershell
python -m scripts.train_yolo --help
python -m scripts.train_yolo --profile local --data-yaml datasets/processed/detection/data.yaml --device cpu --epochs 1 --no-resume
python -m scripts.train_yolo --profile dgx --data-yaml D:\runs\wildlife\detection\data.yaml --device 0,1
```

Profile defaults in `configs/local.yaml` are sized for a short smoke run; `configs/dgx.yaml` uses larger settings. Override any training values on the command line or in the profile. Resume is enabled by default and continues a run only when its `last.pt` exists; use `--no-resume` for a fresh run and a new/empty run directory. To change the detector architecture, update `configs/yolo.yaml`; to use pretrained weights, supply a local file explicitly. Model output root is configurable with `WILDLIFE_YOLO_PROJECT_DIR`.

Automated detector checks use artificial images. A tiny one-epoch CPU training/evaluation integration smoke test exercises the installed Ultralytics runtime when available; these results are software checks, not research metrics.

## Real-versus-synthetic experiments

The experiment runner compares the four default ratios in `configs/experiments.yaml`: real only, then synthetic images equal to 25%, 50%, or 100% of the real training count. Edit that list or pass `--ratios` to configure another set. Synthetic samples are drawn deterministically, without replacement, from the already prepared detection dataset; an insufficient eligible pool fails before training. Trial data YAMLs and manifests point to existing files through image lists, so source images are not duplicated.

The runner keeps the real training and validation partitions identical, filters the existing real test partition to images whose manifest `domain` is explicitly night, and verifies source provenance so synthetic rows cannot descend from validation/test images. Unknown test domains are not assumed to be nighttime. `scripts.prepare_annotations` now preserves the source `domain`; re-prepare older datasets if their manifest predates this field. Every trial uses the same model, image size, batch size, seed, and data-processing settings. The default `same_optimizer_steps` budget policy adjusts whole-epoch counts to keep expected optimizer updates close; actual epochs and expected updates are recorded per trial.

```powershell
# Inspect the fixed splits, ratios, and training plan without starting training
python -m scripts.run_experiments --profile local `
  --input datasets/processed/detection/data.yaml --device cpu --dry-run

# Explicitly run the configured trials; use a prepared real+synthetic dataset
python -m scripts.run_experiments --profile local `
  --input datasets/processed/detection/data.yaml --device cpu --no-resume

# Override ratios or resource settings for a local smoke run
python -m scripts.run_experiments --profile local `
  --input datasets/processed/detection/data.yaml --ratios 0,0.25,0.5,1 `
  --epochs 1 --image-size 128 --batch-size 1 --device cpu
```

By default, `reports/experiment_results.csv`, `reports/experiment_comparison.json`, `reports/performance_comparison.png`, the resolved plan, and resumable trial manifests are written under `reports/`. YOLO checkpoints and TensorBoard event files are placed under `models/yolo/experiments/` (configurable via `WILDLIFE_YOLO_PROJECT_DIR`). Each trial has its own `best.pt` and `last.pt`; completed trials are reused, and interrupted trials resume when a checkpoint exists. The experiment state rejects a changed dataset manifest or configuration in the same output directory.

Aggregate precision, recall, F1, mAP@50, mAP@50–95, and species-wise metrics come from the real-night YOLO evaluation. Paired bootstrap intervals and comparisons use per-image precision/recall/F1 at the configured confidence and IoU thresholds on the same night-test image IDs; the report labels `improved`, `reduced`, or `no_clear_change` from the interval, without asserting equivalence when it crosses zero. Aggregate mAP values are reported as measured point estimates, not bootstrapped. Small test sets can produce unstable intervals. Fixture-based tests and smoke metrics are not scientific results.

## End-to-end pipeline CLI

`main.py` orchestrates the existing stage CLIs. Each stage is still independently runnable; `run-all` records status and logs, skips completed stages on resume, and delegates model checkpoint recovery to the training/generation modules. The CLI never downloads datasets or weights. Input datasets must be available locally and remain read-only.

```powershell
python main.py --help
python main.py system-info

# Inspect and validate a manually supplied dataset
python main.py inspect --profile local --input datasets/sample
python main.py validate --profile local --kind dataset --input datasets/sample

# Review the planned commands without creating outputs or starting training
python main.py run-all --profile local --input datasets/sample --dry-run

# Explicitly authorize the full training workflow
python main.py run-all --profile local --input datasets/sample --yes
python main.py status --profile local
```

`run-all` executes inspection, dataset reports/validation, preprocessing and leakage-safe domain preparation, CycleGAN training, generation from **real daytime training images only**, synthetic-quality validation, annotation preparation, the real-only baseline, configured real-versus-synthetic experiments, and a final `research_report.json`. The prepared CycleGAN manifest carries each input's original path, checksum, species, split, and stable annotation ID through generation so annotation transfer can match the original real image; only daytime training rows are eligible. All output locations can be overridden with the `run-all` options or the existing `WILDLIFE_*` path variables. Local/DGX differences are selected with `--profile`; source code and datasets are not rewritten to switch machines.

Training commands ask for confirmation unless `--yes` is supplied. Resume validation includes the configuration, planned commands, and a streaming source-tree signature (relative paths, file sizes, and modification times); it rejects changed inputs rather than silently reusing completed stages. `--no-resume` starts a run in a separate timestamped output tree; its state is retained so a later default `--resume` can continue that same run. When protected annotation or experiment outputs already exist without a matching state file, a fresh run also uses an isolated timestamped tree. State is written to `reports/pipeline_state_<profile>.json` by default, and per-stage command output is logged under the configured log directory. `status` reads this state without requiring the dataset.

For individual operations, use `python main.py prepare`, `train-cyclegan`, `generate`, `validate --kind synthetic`, `prepare-yolo`, or `train-yolo --mode baseline|synthetic`. Synthetic mode runs the configured ratio experiments; `evaluate` republishes a report from completed experiment artifacts and does not silently launch training.

The end-to-end sequence expects a dataset with known day/night domains and valid object annotations for detection. A species classifier is optional (`run-all --classifier-plugin module:factory`), but without independent species validation generated samples remain marked for manual review and are not presumed eligible for training. If annotation or quality checks leave too few eligible synthetic training images, the experiment stage fails with the underlying validation reason rather than inventing labels or results. The final research report contains only recorded artifacts and clearly distinguishes missing outputs from measured metrics.

## FastAPI backend

Install the optional API dependencies and start the backend from the project root:

```powershell
python -m pip install -e ".[api]"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The service also supports `python -m src.api.main`. Startup does not inspect a dataset,
load model weights, or start training; model inference and synthetic generation load
their checkpoint on demand. Interactive API documentation is available at
`http://127.0.0.1:8000/docs`.

The API reads input images and detector data only from configured dataset, extracted,
processed, synthetic, checkpoint, and YOLO directories. Set the same path variables
listed in [Configuration](#configuration) for local or DGX storage. API-specific
settings are:

| Variable | Purpose | Default |
|---|---|---|
| `WILDLIFE_API_PROFILE` | Profile used by the API (falls back to `WILDLIFE_PROFILE`) | `local` |
| `WILDLIFE_API_STORAGE` | Persistent job state and log directory; must not be inside the raw dataset | `<configured logs>/api` |
| `WILDLIFE_API_CORS_ORIGINS` | Comma-separated allowed browser origins | localhost Vite/React origins |
| `WILDLIFE_API_JOB_WORKERS` | Background job worker count | `1` |
| `WILDLIFE_API_MAX_JOBS` | Maximum queued and running jobs | `100` |
| `WILDLIFE_API_MODEL_CACHE_SIZE` | Maximum number of lazily loaded inference models | `2` |
| `WILDLIFE_API_OUTPUT_FORMAT` | Synthetic output image format (`jpg`, `jpeg`, `png`, `webp`) | `jpg` |

Long-running generation, training, and experiment requests return HTTP `202` with a
job ID. Poll `/api/generation/jobs/{id}` or `/api/training/status?job_id={id}`; submitted
jobs and their logs are persisted under the API storage directory. A process restart
marks unfinished jobs as interrupted rather than reporting false success. Detection
inference runs outside the HTTP event loop, and GPU work is serialized to avoid
concurrent inference/training contention. Report values are read from artifacts
produced by the pipeline; unavailable or unmeasured metrics are not fabricated.

Available endpoint families include dataset statistics/species/distributions,
paginated manifest browsing and safe image/annotation previews, asynchronous synthetic
generation with provenance gallery, path-based or multipart-upload detector prediction
(uploads are limited to 25 MB), model/checkpoint catalog and metrics, training jobs and
worker-log tails, experiment execution/comparison, runtime diagnostics, and analytics.

## React research dashboard

The Vite/React dashboard lives in `frontend/`. Start the FastAPI backend in one
terminal, then install and run the dashboard in another:

```powershell
Set-Location frontend
Copy-Item .env.example .env
npm install
npm run dev
```

By default the dashboard calls `http://127.0.0.1:8000`. Set
`VITE_API_BASE_URL` in `frontend/.env` when the API runs on another host (including
DGX). `VITE_DEMO_MODE=true` opens an explicitly labelled illustrative workspace; demo
values are not measurements, and generation, training, and inference actions are
disabled in demo mode. Disable demo mode in the header to use live API data.

Run the browser checks against a running API with `npm run test:e2e` from `frontend/`.
The command starts Vite, exercises the dashboard with Chromium, and expects the API at
`http://127.0.0.1:8000`; install the browser once with `npx playwright install chromium`.

The dashboard includes a research overview, manifest-backed dataset explorer, CycleGAN
generation controls and provenance history, upload-based detector inference with
downloadable box overlays, resumable training job status/logs, experiment comparisons,
and artifact-backed analytics. Training can use the configured YOLO architecture or
select a YOLO11 size, and accepts single- or multi-GPU device indices. Unavailable
reports and metrics are shown as empty or unmeasured rather than estimated.

## CycleGAN training

Training consumes the prepared CycleGAN folders and their species manifest; it never downloads or prepares a dataset implicitly. Local and DGX profiles control resolution, batch size, workers, AMP, and epoch count, while `configs/cyclegan.yaml` sets architecture, loss weights, learning-rate schedule, and checkpoint frequency.

```powershell
python -m scripts.train_cyclegan --help
python -m scripts.train_cyclegan --profile local --data-dir datasets/processed/sample/cyclegan --device cpu --epochs 1
```

The trainer uses ResNet generators, PatchGAN discriminators, LSGAN by default, configurable cycle/identity/adversarial losses, TensorBoard, periodic atomic checkpoints, and per-epoch translation/reconstruction samples. Resume is enabled by profile and can be disabled with `--no-resume`. Geometry and perceptual scores remain explicitly `not_configured` unless validated evaluator callbacks are supplied; identity consistency is reported as an L1 measure. These hooks do not establish perfect wildlife-structure preservation. A short local run is a smoke test, not a research result.

## Synthetic image generation

Use the trained `G_A2B` generator to translate one image or a directory of JPG/JPEG/PNG/WebP images. Generation is inference-only and never starts training. Each output image has a JSON sidecar and is listed in `generation_manifest.csv` under the synthetic output directory. Metadata records source/generated IDs, original filename, optional species, checkpoint path/hash, timestamp, settings, and integrity/validation status. Species consistency and animal geometry are marked unverified unless independently evaluated.

```powershell
python -m scripts.generate_synthetic --help
python -m scripts.generate_synthetic datasets/sample/day --checkpoint checkpoints/cyclegan/local/latest.pt --profile local --device cpu --species zebra
python -m scripts.generate_synthetic datasets/sample/day/frame.jpg --checkpoint checkpoints/cyclegan/local/latest.pt --output-dir datasets/synthetic/night-runs --condition low_illumination --condition-intensity low_illumination=0.35
```

Batch processing is image-by-image to bound memory. Successful images are atomically saved with sidecar metadata; rerunning the same inputs/settings/checkpoint skips validated outputs, so interrupted runs can be continued. Optional `low_illumination`, `infrared_grayscale`, `moonlight`, `fog`, and `rain` effects are explicit deterministic post-generation simulations, recorded separately from learned translation. A standard CycleGAN does not precisely control these conditions; no learned-conditioning or species-preservation claim is implied.

### Simulation-only low-light images

Use `--mode simulation` to apply the existing pixel-based `low_illumination` effect without loading a CycleGAN model or checkpoint. This is a controlled brightness simulation, **not** a genuine night photograph or a CycleGAN translation. It preserves the source dimensions and pixel geometry; it does not add sensor noise or model night-time illumination.

Create a separate approval CSV after visually reviewing candidate images as daytime-looking. Only rows with `approved_daytime=true` are eligible. Use the source ID and source path from the prepared detection `manifest.csv`; the command additionally requires a real `train` row and its corresponding YOLO label. Validation/test approvals are rejected. The selected source list, order, seed, and input-manifest checksums are recorded under `reports/source_selection.json`.

```csv
source_image_id,source_image_path,approved_daytime,approved_by,approved_at,review_notes
<source-id-from-manifest>,ena24/<filename>.jpg,true,<reviewer>,<ISO-8601 timestamp>,Visually checked as daytime
```

The output directory must not already exist. By default the versioned output root is `datasets/synthetic/ena24_lowlight_sim_v1/`. `--source-limit` counts distinct source images; each repeated `--intensity` creates another variant per selected source. For example, 50 selected sources at one intensity yields 50 images; 50 sources at two intensities yields 100.

```powershell
python main.py generate --mode simulation --profile local `
  --dataset-root datasets\processed\ena24_detection `
  --raw-root datasets\raw `
  --approval-manifest data\approvals\ena24_daytime_approvals.csv `
  --source-limit 50 --intensity 0.35 --seed 42

python main.py generate --mode simulation --profile local `
  --dataset-root datasets\processed\ena24_detection `
  --raw-root datasets\raw `
  --approval-manifest data\approvals\ena24_daytime_approvals.csv `
  --source-limit 50 --intensity 0.35 --intensity 0.55 --seed 42
```

Each image is saved under `images/` with a JSON sidecar under `metadata/`; `generation_manifest.csv` indexes the sidecars, `reports/source_selection.json` records the selected inputs, and `reports/` is reserved for reports. Metadata includes source/output checksums and dimensions, original COCO image/annotation/category IDs where present, transform/intensity/seed, null checkpoint, `pixel_simulation` model type, and annotation review state. Source boxes are carried unchanged in pixel coordinates and checked against image bounds. Annotation review and transfer status remain pending; successful file/dimension checks are not semantic verification. Inspect images and annotations before any downstream training.

## Synthetic image quality validation

Run the evaluator against a generation output root containing `metadata/*.json`. It writes `reports/synthetic_quality_report.json`, comparison/quality/illumination charts, and a perceptual-duplicate candidate CSV; it also adds per-image quality labels to sidecars and the generation manifest. Without an independent classifier, every image remains **Manual review required** rather than being presumed species-correct. See [docs/synthetic-quality.md](./docs/synthetic-quality.md) for metric comparisons, limitations, classifier contracts, and label rules.

```powershell
python -m scripts.validate_synthetic --help
python -m scripts.validate_synthetic --synthetic-dir datasets/synthetic --profile local --device cpu
python -m scripts.validate_synthetic --synthetic-dir datasets/synthetic --real-night-dir D:\datasets\held-out-night --feature-extractor-plugin wildlife_metrics:build_feature_extractor
```

FID/KID are distribution-level comparisons and require a fixed, already-available offline feature-extractor plugin plus representative held-out real night images; daytime source images are not a valid reference distribution. LPIPS requires a separately supplied perceptual model and source/generated pairs; SSIM is only a limited paired structure comparison, not a realism or species score. The project does not download pretrained weights or fabricate unavailable metric values. Plugins use `module:factory` syntax: feature factories return callables that accept RGB NCHW tensors in `[0,1]`; LPIPS factories return callables accepting aligned NCHW tensors in `[-1,1]`; independent species classifiers implement `predict(PIL.Image)` and return a species label with confidence. Per-image brightness, contrast, blur and pHash duplicates are descriptive/review signals; configured blur thresholds are not universal quality rules.

## Local PC development

1. Put a small, user-provided test sample under the configured `WILDLIFE_DATA_ROOT` (default: `datasets/sample`).
2. Select `local.yaml` or `--profile local`. It uses small image/batch sizes, few workers, and short smoke-test epoch settings; `device: auto` allows CPU or an available local GPU.
3. Run unit tests using generated/synthetic fixtures. No test requires the target wildlife dataset.
4. Keep checkpoints, logs, processed images, generated images, and reports in their configured output directories.

Example PowerShell override:

```powershell
$env:WILDLIFE_DATA_ROOT = "D:\datasets\wildlife-sample"
$env:WILDLIFE_CHECKPOINT_DIR = "D:\runs\wildlife\checkpoints"
python main.py config --profile local
```

## NVIDIA DGX deployment

Use the same code and select `dgx`. Configure paths to the dataset already present on DGX via `WILDLIFE_DATA_ROOT`, and configure checkpoint/experiment storage independently. The DGX profile opts into CUDA, larger batches/resolution, higher worker count, and mixed precision settings. The Ultralytics adapter accepts comma-separated GPU indices (for example `--device 0,1`) for multi-GPU YOLO runs. CycleGAN's configurable `runtime.distributed` settings do not currently implement distributed training.

Keep the source dataset read-only. Manifests and derived outputs belong under configured processed/synthetic/output paths. CycleGAN checkpoints are written under the configured checkpoint directory and can resume after interruption. The DGX profile does not download, extract, or inspect a dataset merely by being loaded.

## Project layout

```text
configs/              Shared, local, DGX, and model-specific YAML
datasets/             Sample input placeholder and derived-data locations
src/data/             ZIP ingestion, format adapters, inspection and reporting
src/models/           CycleGAN and detector model components
src/training/         Training loops and checkpoint handling
src/generation/       Synthetic image generation and validation
src/annotations/      Species mapping and bounding-box tools
src/evaluation/       Evaluation and reporting
src/experiments/      Run metadata and experiment tracking
src/api/              FastAPI services
src/utils/            Configuration and shared utilities
frontend/             React/Vite research dashboard
scripts/              User-invoked helpers
tests/                Unit/integration tests and fixtures
models/, checkpoints/  Model artifacts and resumable training state
logs/, reports/       Runtime output
docs/                 Project documentation
```

The pipeline will split by source group before generation. Synthetic descendants must inherit their source split; only training sources may produce training synthetic images. Model comparison should use the same held-out, real night-time test set for both the real-only baseline and real-plus-synthetic detector. Species IDs must come from one canonical mapping.

## Current scope

The implemented scope includes project/profile configuration, offline ZIP inspection and safe extraction, dataset structure detection, metadata normalization, image/duplicate checks, COCO and YOLO validation and dataset preparation, reports/fixtures, image preprocessing, group-aware splits, CycleGAN folder/DataLoader preparation, CycleGAN training, checkpoint-based synthetic generation, synthetic-image quality/species-validation hooks, a real-only YOLO baseline trainer, resumable real-versus-synthetic YOLO comparisons, end-to-end CLI orchestration, a modular FastAPI backend, and the React research dashboard. A production-trained wildlife classifier and full-scale Snapshot Serengeti experiments remain future work. Inspection and preparation commands do not start training; training and experiment commands run only when explicitly invoked. The model pipeline does not require external network access or download datasets/weights.
