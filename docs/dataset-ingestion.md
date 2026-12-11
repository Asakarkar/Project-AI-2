# Dataset ingestion and inspection

## Input and safety model

The expected workspace locations are `datasets/raw/`, `datasets/extracted/`, `datasets/sample/`, and `datasets/fixtures/`. These are defaults only; `WILDLIFE_ZIP_PATH`, `WILDLIFE_EXTRACTION_DIR`, and explicit command arguments can point to user-selected locations. The archive is treated as an immutable input.

`inspect --zip` lists archive entries, checks ZIP integrity and reports uncompressed/compressed sizes before extraction. It detects organization from entry paths and inspects JSON schemas in-place to recognize COCO where possible. If it cannot confidently identify the format, it reports the detected directories and a low-confidence result rather than guessing.

Extraction rejects absolute paths, drive-qualified paths, `..` traversal, symbolic links, duplicate normalized member names, and a reserved extraction-marker collision. Members stream from the archive to disk. A temporary staging directory is atomically moved to the selected destination after successful extraction. The destination is reused only when its completion marker has the same SHA-256 as the input ZIP. Existing non-empty unrelated directories are not overwritten. File count, aggregate sizes, corruption checking, and per-file progress are available.

## Format adapters

- **Folder classification:** infers species labels from class folders, day/night labels from recognized domain folders, and split labels from `train`, `val`/`validation`, and `test` path components.
- **YOLO:** recognizes `images/` and matching `labels/` trees, with optional `data.yaml`/`dataset.yaml` class names.
- **COCO:** activated only after inspecting a JSON object with `images`, `annotations`, and `categories` lists. It maps image references, category names, boxes, dimensions and optional capture timestamps.
- **COCO Camera Traps:** an optional specialization maps camera/timestamp fields only when those fields are present in inspected image records. It never derives day/night from timestamps or requires Snapshot Serengeti.
- **CSV/generic JSON metadata:** recognized image-path columns/keys are normalized; unrecognized schemas are reported and not interpreted as a known external schema.
- **Custom image directory:** preserves all relative image paths and records missing optional metadata as unknown/null. `--format` can explicitly select an adapter for ambiguous input.

The COCO adapter and optional COCO Camera Traps specialization do not require Snapshot Serengeti or make it a local-development dependency.

Folder-derived labels are treated as fallback metadata; recognized CSV/JSON fields and detected annotation labels take precedence for the same image. Optional `capture_sequence`, `location_id`, and `group_id` fields are retained for leakage-safe dataset partitioning.

## Manifest and reports

The CSV manifest uses the stable field order:

`image_path,image_filename,species,domain,image_width,image_height,file_size,annotation_path,annotation_format,dataset_split,source_dataset,checksum,capture_timestamp,camera_id,capture_sequence,location_id,group_id`

Image paths are relative to the inspected dataset root. Missing species/split/annotation/timestamp/camera metadata remains blank in CSV (`null` in normalized in-memory/JSON data); an unknown domain is represented as `unknown`. A SHA-256 checksum is streamed per file by default and used for byte-identical duplicate detection.

`analyze` and `report` write:

- `reports/dataset_summary.json`
- `reports/dataset_validation.json`
- `reports/dataset_structure.json`
- `reports/species_distribution.csv`
- `reports/domain_distribution.csv`
- `reports/image_quality_report.csv`
- visual distribution chart and a sample image preview grid (both clearly not research metrics)
- `data/manifests/sample_manifest.csv`

`--report-dir` and `--manifest` override output locations. Reports contain observed counts only; no model performance metrics are inferred or fabricated.

## Validation behavior

Invalid/corrupt images, unresolved metadata image references, malformed recognized COCO schemas, invalid annotation references, class IDs, empty labels and invalid boxes are reported. Missing labels for detection datasets are warnings; classification-only datasets do not require bounding boxes. Split inconsistencies are flagged when duplicate image content or a known camera ID crosses splits. These checks report evidence; they do not move or correct files.

## Artificial test fixtures

`make-fixtures` produces simple generated raster patterns containing a visible `ARTIFICIAL TEST IMAGE` label and a `NOT_SCIENTIFIC_DATA.txt` notice. These exist only to test I/O and reporting code and must not be used as wildlife or scientific evidence.
