# ENA24 Low-Light Simulation v1 — Quality Audit Report

- **Target batch:** `datasets/synthetic/ena24_lowlight_sim_v1/`
- **Total generated images:** `26` (26 approved daytime `train` sources × 1 intensity `0.35`, `seed=42`)
- **Model type:** `pixel_simulation` (`simulated_low_light`, `low_illumination=0.35`, `source_checkpoint=null`)
- **Review materials:** `datasets/reports/ena24_lowlight_sim_v1/comparison_page_01.jpg` through `comparison_page_06.jpg`

---

## 1. File Integrity Results

| Check | Result | Details |
|---|---|---|
| Generated image count | **PASS** | 26 / 26 images present in `images/` |
| Metadata sidecar count | **PASS** | 26 / 26 JSON files present in `metadata/` |
| Manifest record count | **PASS** | 26 / 26 rows in `generation_manifest.csv` |
| Image reopen & decode | **PASS** | 0 failures (`PIL.Image.verify()` + `load()`) |
| Metadata JSON validity | **PASS** | 0 invalid JSON files |
| Source SHA-256 match | **PASS** | 0 mismatches against `datasets/raw/ena24/` |
| Generated SHA-256 match | **PASS** | 0 mismatches against saved outputs |
| Missing outputs / failures | **PASS** | 0 missing outputs |

---

## 2. Annotation Preservation Results

| Check | Result | Details |
|---|---|---|
| Original vs generated dimensions | **PASS** | 26 / 26 match (`1920x1080` or `2048x1536`) |
| Bounding-box coordinates & bounds | **PASS** | All boxes identical to source and within `[0, W] x [0, H]` |
| Class IDs & YOLO label match | **PASS** | 0 mismatches against prepared YOLO labels |
| Split & lineage | **PASS** | 26 / 26 belong to `train`; COCO & SHA-256 lineage intact |
| Human verification status | **PASS** | `annotation_human_verified=false`, `annotation_review_status="pending"` on all 26 |

---

## 3. Visual Quality Results

All 26 original-versus-generated pairs with bounding-box overlays were visually inspected across `comparison_page_01.jpg`–`comparison_page_06.jpg`:

- **PASS:** `19` / `26` (73.1%)
- **NEEDS_REVIEW:** `7` / `26` (26.9%)
- **FAIL:** `0` / `26` (0.0%)

Across all 26 pairs, `low_illumination=0.35` reduces mean grayscale luma by ~30% (e.g., `96.95 -> 67.64`, `121.67 -> 85.02`, `200.25 -> 140.22`) while preserving geometry and bounding-box alignment.

### Examples Requiring Manual Review (`NEEDS_REVIEW`)

| # | Source File | Species | Luma (Orig → Gen) | Reason |
|---|---|---|---|---|
| 03 | `1472.jpg` | Wild Turkey | `85.67 → 59.71` | Small, partially occluded turkey at far right edge; darkens into leaf litter. |
| 04 | `1608.jpg` | Bird (2 boxes) | `127.81 → 89.32` | Two small distant birds on forest floor with low contrast against twigs/leaves. |
| 11 | `5624.jpg` | Dog | `93.30 → 65.09` | Black dog in shaded garden; dark coat loses internal detail in shadows. |
| 15 | `6188.jpg` | Chicken | `93.40 → 65.16` | Partial chicken in shadowed bottom-left corner next to dark compost bin. |
| 16 | `6192.jpg` | Chicken | `88.43 → 61.67` | Partial chicken in shadowed bottom-left corner next to dark compost bin. |
| 20 | `7469.jpg` | Bobcat | `106.11 → 74.07` | Small distant bobcat camouflaged against trees/leaves. |
| 24 | `8407.jpg` | American Crow, Eastern Cottontail | `95.09 → 66.31` | Tiny partial Eastern Cottontail at far right edge and dark American Crow on left. |

---

## 4. Species-Wise Results

*(Note: 26 images contain 28 species-image occurrences because `8407.jpg` and `8493.jpg` each contain both `American Crow` and `Eastern Cottontail`.)*

| Species | Total | PASS | NEEDS_REVIEW | FAIL |
|---|---:|---:|---:|---:|
| American Crow | 6 | 5 | 1 | 0 |
| Bird | 1 | 0 | 1 | 0 |
| Bobcat | 1 | 0 | 1 | 0 |
| Chicken | 3 | 1 | 2 | 0 |
| Dog | 6 | 5 | 1 | 0 |
| Domestic Cat | 1 | 1 | 0 | 0 |
| Eastern Chipmunk | 1 | 1 | 0 | 0 |
| Eastern Cottontail | 2 | 1 | 1 | 0 |
| Eastern Fox Squirrel | 1 | 1 | 0 | 0 |
| Eastern Gray Squirrel | 1 | 1 | 0 | 0 |
| Wild Turkey | 4 | 3 | 1 | 0 |
| Woodchuck | 1 | 1 | 0 | 0 |

---

## 5. Overall Readiness Assessment

- **Pipeline & Annotation Readiness:** **READY** — File integrity, SHA-256 provenance, dimension preservation, and bounding-box transfer passed 26/26 checks with zero errors.
- **Visual & Domain Readiness:** **CONDITIONAL (Simulated Low-Light Only)** — At `intensity=0.35`, images remain legible with no `FAIL` blackouts, and 19/26 pass cleanly. The 7 `NEEDS_REVIEW` cases involve small, edge-cropped, or dark-coated subjects where darkening further reduces figure-ground contrast. Because `pixel_simulation` only scales brightness uniformly, these images should be treated as **controlled low-light augmentations** (not genuine night/IR photographs) and paired with a higher intensity variant (e.g., `0.55`) only after reviewing the 7 flagged cases.
