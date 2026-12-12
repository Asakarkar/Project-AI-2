# ENA24 Low-Light Simulation Ablation Study

- **Dataset:** 26 approved ENA24 `train` images (`seed=42`, `1920x1080` / `2048x1536`)
- **Metrics CSV:** `datasets/reports/ena24_lowlight_ablation_v1/ablation_metrics.csv`
- **Annotation Check:** `datasets/reports/ena24_lowlight_ablation_v1/annotation_integrity_check.json`
- **Contact Sheets:**
  - All 26 images (9 pages): `ablation_all_page_01.jpg` – `ablation_all_page_09.jpg`
  - Focus samples (3 pages): `ablation_focus_page_01.jpg` – `ablation_focus_page_03.jpg`

## 1. Variant Configurations

| Variant | Output Directory | `low_illumination` | `gamma` | `sensor_noise` | `spatial` | `vignette` |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | `ena24_lowlight_sim_v1` | `0.35` | — | — | — | — |
| `combined` | `ena24_lowlight_combined_v1` | `0.25` | `0.30` | `0.25` | `0.35` | `0.20` |
| `combined-soft` | `ena24_lowlight_combined_soft_v1` | `0.25` | `0.30` | `0.25` | `0.18` | `0.08` |
| `combined-low-noise` | `ena24_lowlight_combined_low_noise_v1` | `0.25` | `0.30` | `0.10` | `0.35` | `0.20` |
| `combined-balanced` | `ena24_lowlight_combined_balanced_v1` | `0.25` | `0.30` | `0.12` | `0.20` | `0.10` |

## 2. Annotation & Lineage Integrity (26 / 26 × 5 Variants = PASS)
- `all_dimensions_match`: `true`
- `all_boxes_classes_lineage_unchanged`: `true`
- `failures`: `[]`
- `safeguard_flagged`: `0` across all 5 variants (`min_mean_luma=18.0`, `min_std_luma=6.0`).

## 3. Quantitative Summary (26-Image Means)

| Variant | Brightness (Mean Luma) | Contrast (Std Luma) | Blur (Laplacian Var) | SSIM (vs. Source) | Safeguard Flagged |
|---|---:|---:|---:|---:|---:|
| `baseline` | `71.94` | `42.55` | `601.46` | `0.8977` | `0 / 26` |
| `combined` | `44.74` | `37.28` | `837.88` | `0.5151` | `0 / 26` |
| `combined-soft` | `48.07` | `40.09` | `972.19` | `0.5437` | `0 / 26` |
| `combined-low-noise` | `44.51` | `37.09` | `497.17` | `0.5540` | `0 / 26` |
| **`combined-balanced`** | **`47.51`** | **`39.74`** | **`599.56`** | **`0.5816`** | **`0 / 26`** |

## 4. Focus Sample Observations
- **`1472.jpg` (Wild Turkey, right edge):** `combined-soft` (`37.3`) and `combined-balanced` (`37.2`) recover edge visibility over `combined` (`34.8`) and `combined-low-noise` (`34.5`).
- **`1608.jpg` (2 small Birds):** `combined-low-noise` (`58.0`) and `combined-balanced` (`61.9`) avoid the distracting grain seen in `combined` and `combined-soft` (`noise=0.25`).
- **`5624.jpg` (Black Dog):** `combined-soft` (`42.6`) and `combined-balanced` (`41.8`) retain slightly better coat separation than `combined` (`40.1`) and `combined-low-noise` (`40.0`).
- **`6188.jpg` & `6192.jpg` (Chicken, bottom-left corner):** Reducing `vignette` + `spatial_illumination` in `combined-soft` (`43.5` / `39.8`) and `combined-balanced` (`42.5` / `39.4`) lifts the shadowed corner noticeably compared to `combined` (`39.8` / `37.4`).
- **`7469.jpg` (Bobcat):** `combined-balanced` (`47.4`) preserves coat contrast and clean texture better than `combined` (`44.8`) and `combined-low-noise` (`43.8`).
- **`8407.jpg` (Crow left edge, Cottontail right edge):** `combined-soft` (`40.6`) and `combined-balanced` (`40.0`) improve edge visibility over `combined` (`38.2`) and `combined-low-noise` (`38.0`), with `combined-balanced` keeping cleaner edges.

## 5. Conclusion
**`combined-balanced` (`low_illumination=0.25, gamma=0.30, sensor_noise=0.12, spatial_illumination=0.20, vignette=0.10`) best balances nighttime appearance and wildlife visibility.** It delivers a convincing low-light tonal shift (`47.51` mean luma vs. `103.07` source and `71.94` baseline), avoids the corner over-darkening of `combined` and `combined-low-noise`, avoids the grain inflation of `combined-soft` (`599.56` vs. `972.19` Laplacian variance), and achieves the highest structural similarity (`0.5816` SSIM) among all multi-effect variants.
