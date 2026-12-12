# Synthetic image quality validation

Run `python -m scripts.validate_synthetic --synthetic-dir datasets/synthetic`. The command reads generation sidecars, checks generated image decoding, measures image diagnostics, updates each sidecar and the generation CSV with a quality class, and writes `reports/synthetic_quality_report.json` plus visual reports. It does not download pretrained weights or produce model-based scores unless a trusted local plugin is explicitly supplied.

## Pixel-based low-light simulation

`python main.py generate --mode simulation` applies the existing `ConditionManager` `low_illumination` brightness transform directly to manually approved daytime-looking sources. It does not load a CycleGAN checkpoint. The condition remains pixel-based: it does not simulate exposure dynamics, sensor noise, infrared response, or guarantee realistic night appearance. Label outputs as **simulated low-light images**, not real night photographs or CycleGAN translations.

Simulation sources are drawn only from the prepared detection manifest's real `train` rows, must have an existing corresponding YOLO label, and must be explicitly listed with `approved_daytime=true` in a human-prepared approval CSV. Seeded selection and the selected source IDs/paths are written to `reports/source_selection.json`. Each repeated `--intensity` writes a variant for every selected source. For example, 50 sources and two intensities produce 100 images.

### Daytime source approval workflow

1. Inspect the paginated contact sheets under `datasets/reports/ena24_daytime_contact_sheets/` (`ena24_daytime_review_page_01.jpg` through `ena24_daytime_review_page_05.jpg`).
2. Open `datasets/reports/ena24_daytime_approval.csv` and locate each candidate by `source_image_id` or `filename`.
3. Set `approved_daytime` to `true` **only** for clearly daytime-looking color images, and set `approved_daytime` to `false` for nighttime, infrared/grayscale, or ambiguous images. Optionally record `approved_by`, `approved_at`, and `review_notes`.
4. Only rows with `approved_daytime` set to `true` (or `yes`, `1`, `approved`) are eligible for simulation-mode generation.

The simulation saves new images at their original dimensions and records source/output SHA-256, source and generated dimensions, split, source path, class/box lineage, COCO image/annotation/category IDs when available, intensity, seed, timestamp, `model_type=pixel_simulation`, and `source_checkpoint=null`. Bounding boxes remain at their original pixel coordinates and are checked against image bounds. Annotation review/transfer remains **pending** until visual inspection; integrity checks do not prove species identity or semantic quality. The versioned output directory must be new and is never resumed or overwritten.

### Configurable low-light simulation effects and safeguards

In addition to `low_illumination` (`--intensity`), `ConditionManager` supports four independently configurable, seeded pixel effects:
- `gamma_adjustment` (`--gamma-intensity`)
- `sensor_noise` (`--noise-intensity`)
- `spatial_illumination` (`--spatial-intensity`)
- `vignette` (`--vignette-intensity`)

Named presets (`baseline`, `gamma_only`, `noise_only`, `spatial_only`, `combined`), per-effect intensity caps (`simulation.intensity_limits`), and minimum luma/contrast safeguards (`simulation.safeguards`) are configured in `configs/generation.yaml`. Samples falling below `min_mean_luma` or `min_std_luma` are flagged as `manual_review_excessive_darkness` and classified as `Manual review required` during validation.

## Metric comparison guidance

| Metric | Appropriate comparison | Interpretation and limitations |
|---|---|---|
| FID | Generated night images versus a representative, held-out **real night** image distribution, using one fixed offline feature extractor | Distribution-level distance, not a per-image score. It is sample-size-sensitive, depends on the feature model/domain, and can hide species or geometry errors. Daytime source images are not an appropriate reference for generated night imagery. |
| KID | Same generated-versus-held-out-real-night feature comparison as FID | Polynomial-kernel MMD estimate with subset mean/std. It can be noisy on small samples and does not establish semantic identity or usefulness for detection. |
| LPIPS | A source image and its own generated translation, with an explicit LPIPS-compatible model | Measures perceptual feature distance. A large value may be expected from night-style changes; it is not a realism, species, or annotation-preservation metric. |
| SSIM | A source image aligned to its own generated translation after the recorded resize operation | Limited paired structural signal. Illumination, contrast, fog, rain, and other legitimate style changes affect SSIM. It must not be interpreted as image realism. |
| Brightness / contrast | Per-image grayscale intensity mean and standard deviation; distributions may be compared across source, generated, and real-night sets | Descriptive illumination/tonal summaries. Sensor, exposure, scene, and preprocessing differences matter; no universal “night” or “good image” threshold is inferred. |
| Blur | Per-image variance of a discrete Laplacian | A focus/sharpness proxy; texture and noise affect it. A rejection threshold is optional and user-configured, not universally calibrated. |
| Perceptual duplicates | Pairwise 64-bit DCT pHash with configurable Hamming distance among generated images | A candidate-match signal only. Similar scenes can match; transformed duplicates can fail to match. Candidates require review and only move an otherwise accepted sample to manual review. |

FID/KID report `not_computed` with a reason when the real-night reference or offline feature extractor is missing, or there are too few images. A feature plugin receives RGB `NCHW` float tensors in `[0,1]`; it must return a finite `(N, D)` tensor. Model weights and any required preprocessing are the plugin author's responsibility.

An LPIPS plugin receives aligned `NCHW` RGB tensors in `[-1,1]` and returns a finite tensor. SSIM is implemented locally. The report includes comparison notes and sample counts so missing values are not confused with zero scores.

## Independent species review and labels

An optional classifier plugin implements `predict(PIL.Image)` and returns `SpeciesPrediction(species, confidence)` or a mapping with `species`/`label` and `confidence`. It must be independent of image generation and appropriate to the target species/domain. A high-confidence match to the source metadata is recorded as a verified classifier agreement, not ground truth.

- **Accepted**: generated image integrity passes, the configured blur rule (if any) passes, and the independent classifier agrees with the known source species above threshold.
- **Rejected**: image is missing/undecodable, the configured blur rule fails, or a confident independent classifier predicts a different species.
- **Manual review required**: classifier/species metadata is missing, confidence is low, a perceptual-duplicate candidate exists, or the sample has not otherwise been verified.

Without a suitable classifier, samples are never silently marked accepted. Automated results do not replace expert review or downstream detector evaluation on held-out real night imagery.

## Offline plugin CLI

Plugins must be trusted local Python code and are loaded with `module.path:factory_name`; factories take no arguments. Example:

```powershell
python -m scripts.validate_synthetic `
  --synthetic-dir datasets/synthetic `
  --real-night-dir D:\datasets\held-out-night `
  --feature-extractor-plugin wildlife_metrics:build_feature_extractor `
  --classifier-plugin wildlife_species:build_classifier `
  --lpips-plugin wildlife_metrics:build_lpips
```

The evaluator uses CPU by default on the local profile and supports CUDA with `--device cuda` when available. It limits feature extraction to a deterministic sample (`max_metric_images`) for memory control; the report records the actual metric sample counts.
