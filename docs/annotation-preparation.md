# Annotation conversion and YOLO dataset preparation

The preparation command reads an existing annotated dataset and writes a separate YOLO dataset. It never downloads data, moves source images, or synthesizes missing boxes.

```powershell
python -m scripts.prepare_annotations --help
python -m scripts.prepare_annotations --input datasets/sample/annotated --profile local

# Optional class aliases and reviewed synthetic labels
python -m scripts.prepare_annotations `
  --input datasets/extracted/wildlife `
  --synthetic-dir datasets/synthetic `
  --class-map D:\configs\wildlife-class-map.yaml `
  --manual-synthetic-labels datasets/manual-synthetic-labels `
  --output datasets/processed/detection
```

By default the output is `<configured processed path>/detection`. Any existing output directory is refused so stale images and labels cannot be overwritten or mixed with the current run. The generated structure is:

```text
detection/
├── images/{train,val,test}/
├── labels/{train,val,test}/
├── data.yaml
├── manifest.csv
├── class_distribution.csv
├── annotation_validation.json
├── reports/
│   ├── annotation_validation.json
│   ├── class_distribution.csv
│   └── dataset_validation.json
└── visualizations/annotations/
```

COCO boxes are converted from pixel `xywh`; YOLO TXT boxes are validated and converted through a canonical pixel-space `xyxy` representation. COCO category IDs are ordered as declared by their numeric IDs, then assigned contiguous YOLO IDs; source classes without boxes remain in `data.yaml`. YOLO input class order is preserved. An optional YAML class map can merge or rename labels:

```yaml
mapping:
  "African elephant": elephant
  "elephant": elephant
```

Image-level species labels are retained in validation findings but never turned into bounding boxes. COCO images with no object boxes are retained as negative examples with empty YOLO label files; image-level classification datasets without boxes remain excluded. Invalid coordinates, class IDs, missing annotation files, and missing source images are reported. Missing COCO image references are reported as explicit warnings and are not treated as available images. Previews are selected round-robin across classes and written to `visualizations/annotations/`.

Existing complete train/validation/test assignments are preserved after checking that the configured capture-sequence/group/location/camera/checksum grouping does not cross partitions. If no assignments exist, the project's reproducible group-aware splitter creates them using the profile fractions and seed. Partial or conflicting existing split metadata is rejected rather than silently repartitioned. Checksums are always grouped, even when no other grouping fields are selected. Real test images remain real-only.

For ENA24, whose metadata does not provide reliable camera or capture-sequence groups, prepare a reproducible 70/15/15 split using content hashes only:

```powershell
python main.py prepare-yolo `
  --profile local `
  --input datasets/raw `
  --output datasets/processed/ena24_detection `
  --seed 42 `
  --train-fraction 0.7 `
  --validation-fraction 0.15 `
  --test-fraction 0.15 `
  --group-fields checksum `
  --preview-limit 24
```

The report records the requested fractions, seed, assignment digest, missing-image references, image/annotation/class counts, empty and missing labels, normalized-label checks, and cross-split duplicate-hash checks. ENA24's absent capture-sequence/camera grouping limits leakage control to exact SHA-256 duplicate detection; no group identifiers are inferred.

## Synthetic image labels

Synthetic metadata must link to an unambiguously matched annotated real source. Automatic box transfer is allowed only for a sample marked `Accepted` by the synthetic-quality workflow, whose species metadata agrees with the source box classes, and with usable generation `resolution`/`resize_mode` metadata. The source boxes are transformed with the same letterbox/crop/stretch geometry used to create the generated image. An ORB/RANSAC feature-alignment check compares the entire image and each annotated animal region; non-identity alignment or insufficient local evidence prevents automatic transfer.

This visual alignment check is a conservative screen, **not proof** that animal anatomy, pose, or species is preserved. Samples that cannot be checked are omitted for manual review; they are not assigned copied boxes by default. To manually correct a generated image, place a YOLO TXT file with the same basename as that generated image in `--manual-synthetic-labels`. Its class IDs use the output `data.yaml` order. A non-empty valid human-authored label serves as the manual box/species review for that sample. Images rejected by synthetic quality validation remain excluded.

Synthetic descendants are assigned to `train` only. If the source belongs to validation/test, the synthetic image is rejected and recorded in the validation report. The output manifest records source and generated IDs, source annotation, sidecar path, geometry result, split, image domain (`day`, `night`, or `unknown`), and whether manual labels were used. Real-versus-synthetic experiments require explicit `domain=night` on the held-out real test images; unknown domains are not treated as night.

No sample dataset or pretrained model is needed for tests. The automated test fixtures are artificial software data and are not research evidence.
