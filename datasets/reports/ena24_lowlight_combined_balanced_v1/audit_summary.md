# Final Visual Quality Audit: `ena24_lowlight_combined_balanced_v1`

- **Target directory:** `datasets/synthetic/ena24_lowlight_combined_balanced_v1`
- **Parameters:** `low_illumination=0.25`, `gamma_adjustment=0.30`, `sensor_noise=0.12`, `spatial_illumination=0.20`, `vignette=0.10`, `seed=42`
- **Per-image CSV:** `datasets/reports/ena24_lowlight_combined_balanced_v1/visual_quality_audit.csv`
- **Provenance & integrity JSON:** `datasets/reports/ena24_lowlight_combined_balanced_v1/provenance_and_integrity_check.json`
- **Contact sheets:** `datasets/reports/ena24_lowlight_combined_balanced_v1/comparison_page_01.jpg` – `comparison_page_06.jpg`

## 1. Integrity & Provenance Verification (26 / 26 PASS)
- **Image / metadata / manifest counts:** `26 / 26 / 26`
- **Reopen & decode failures:** `0`
- **Source & generated SHA-256 mismatches:** `0 / 0`
- **Dimension mismatches:** `0` (`1920x1080` and `2048x1536` preserved exactly)
- **Annotation, class ID, or bound mismatches:** `0`
- **Train-only & review status:** All 26 belong to `train`, with `annotation_human_verified=false` and `annotation_review_status="pending"`.

## 2. Visual Quality Evaluation (26 / 26 Inspected)
- **PASS:** `20` / `26` (76.9%)
- **NEEDS_REVIEW:** `6` / `26` (23.1%)
- **FAIL:** `0` / `26` (0.0%)

### Evaluation Criteria
- **Animal visibility & species recognizability:** 20/26 samples are clearly visible and species-recognizable. Unlike earlier `combined` (`noise=0.25`), small distant birds (`1608.jpg`, `luma=61.85`, `SSIM=0.6473`) remain clean and legible.
- **Small, dark-coated, occluded, & edge-located animals (`NEEDS_REVIEW` = 6):**
  - `1472.jpg` (`Wild Turkey`, `luma=37.2`): Small, partially occluded turkey at far-right edge in forest shadow.
  - `5624.jpg` (`Dog`, `luma=41.85`): Black-coated dog in shaded garden with reduced internal coat detail.
  - `6188.jpg` & `6192.jpg` (`Chicken`, `luma=42.46` / `39.41`): Partial chicken in shadowed bottom-left corner next to dark compost bin.
  - `7469.jpg` (`Bobcat`, `luma=47.45`): Small camouflaged bobcat among trees/leaves.
  - `8407.jpg` (`American Crow` + `Eastern Cottontail`, `luma=39.97`): Tiny edge-cropped cottontail at far right and dark crow at left.
- **Background realism & illumination consistency:** Cohesive low-light tone (`mean brightness = 47.51`, `mean contrast = 39.74`) with natural spatial falloff and no harsh corner blackouts (`0/26` safeguard flags).
- **Noise, blur, & artifacts:** Mild, realistic low-light sensor texture (`mean blur = 599.56` vs. `601.46` baseline; `mean SSIM = 0.5816`) with no visible compression or clipping artifacts.
- **Bounding-box alignment & annotation usefulness:** 26/26 bounding boxes align tightly with the visible animals and remain inside image bounds.

## 3. Conclusion
**`combined-balanced` is ready for a controlled detection experiment.** All 26 images pass file integrity, provenance, and annotation-preservation checks with `0` `FAIL` samples. The 6 `NEEDS_REVIEW` cases are inherent to small, edge-cropped, or dark-coated subjects in the source frames rather than simulation artifacts; they can either be reviewed/excluded in a quick pass or retained as challenging hard examples in a controlled real-vs-synthetic training experiment.
