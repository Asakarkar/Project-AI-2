# ENA24 Low-Light Simulation Comparison: Baseline (`0.35`) vs. Combined

- **Baseline:** `datasets/synthetic/ena24_lowlight_sim_v1` (`low_illumination=0.35`)
- **Combined:** `datasets/synthetic/ena24_lowlight_combined_v1` (`low_illumination=0.25`, `gamma_adjustment=0.30`, `sensor_noise=0.25`, `spatial_illumination=0.35`, `vignette=0.20`)
- **Metrics CSV:** `datasets/reports/ena24_lowlight_comparison_v1/comparison_metrics.csv`
- **Annotation Check:** `datasets/reports/ena24_lowlight_comparison_v1/annotation_integrity_check.json`
- **Contact Sheets:** `datasets/reports/ena24_lowlight_comparison_v1/comparison_3way_page_01.jpg` – `comparison_3way_page_06.jpg`

## 1. Annotation Integrity Check (26 / 26 PASS)
- **Dimensions match:** `true` (all 26 source, baseline, and combined images share identical `W x H`).
- **Bounding boxes & class IDs unchanged:** `true` (0 failures; all boxes match prepared YOLO labels and remain within image bounds).

## 2. Quantitative Summary (26-Image Means)

| Metric | Source | Baseline (`0.35`) | Combined |
|---|---:|---:|---:|
| Brightness (mean luma) | `103.07` | `71.94` | `44.74` |
| Contrast (std luma) | — | `42.55` | `37.28` |
| Blur (Laplacian var) | — | `601.46` | `837.88` *(elevated by sensor noise)* |
| SSIM (vs. Source) | `1.0000` | `0.8977` | `0.5151` |
| Safeguard Flagged | — | `0 / 26` | `0 / 26` |

## 3. Animal Visibility & Focus Sample Assessment
- **Baseline (`0.35`)** better preserves animal visibility across all 26 images, especially for small, dark-coated, or edge/corner-located animals.
- **Focus samples:**
  - `1472.jpg` (Wild Turkey, right edge): Combined's vignette + spatial falloff darken the right edge (`34.8` luma), reducing turkey separation from leaf litter.
  - `1608.jpg` (2 small Birds): Legible in both, though combined's `sensor_noise=0.25` competes slightly with small bird texture.
  - `5624.jpg` (Black Dog): Dark coat loses more internal detail in combined (`40.1` luma) than baseline (`65.1`).
  - `6188.jpg` & `6192.jpg` (Chicken, bottom-left corner): Corner vignette + spatial falloff compound on the shadowed corner (`39.8` / `37.4` luma), reducing visibility vs. baseline.
  - `7469.jpg` (Bobcat): Small camouflaged bobcat loses coat contrast in combined (`44.8` luma).
  - `8407.jpg` (Crow at left edge, Cottontail at right edge): Both edge subjects sit in the strongest vignette/spatial falloff zone (`38.2` luma), making the tiny partial cottontail harder to see.

## 4. Conclusion
**The `combined` preset needs tuning** (retain as an experimental variant for now, not yet as the default replacement for baseline). It achieves a much more realistic low-light appearance on well-lit central subjects, but stacking `vignette=0.20` + `spatial_illumination=0.35` + `gamma_adjustment=0.30` + `low_illumination=0.25` over-darkens image corners/edges where several ENA24 animals appear (`1472.jpg`, `6188.jpg`, `6192.jpg`, `8407.jpg`). Reducing `vignette` (e.g., `0.08–0.10`), softening `spatial_illumination` (`0.20`), and lowering `sensor_noise` (`0.15`) should preserve edge visibility while keeping the improved tonal realism.
