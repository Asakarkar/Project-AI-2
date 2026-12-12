# Controlled YOLO Experiment — Dataset Counts & Class Distribution

> **Domain Note:** ENA24 `test` split domain labels are `unknown` (1,319 real images). This is **not** a night-only evaluation. Validation (`1,318`) and test (`1,319`) are real-only and identical across both experiments.

## Dataset Counts

| Split | Experiment A (Real-Only) | Experiment B (Real + 20 PASS Synthetic) |
|---|---:|---:|
| Train images | `6,152` | `6,172` (`6,152` real + `20` synthetic) |
| Train boxes | `6804` | `6830` (+`26` synthetic) |
| Validation images (real-only) | `1,318` | `1,318` |
| Validation boxes | `1481` | `1481` |
| Test images (real-only, `domain=unknown`) | `1,319` | `1,319` |
| Test boxes | `1487` | `1487` |

## Class Distribution (Bounding Boxes)

| ID | Class Name | Exp A Train | +Synthetic | Exp B Train | Val | Test |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Bird | 148 | +2 | 150 | 34 | 43 |
| 1 | Eastern Gray Squirrel | 235 | +1 | 236 | 35 | 49 |
| 2 | Eastern Chipmunk | 216 | +1 | 217 | 44 | 51 |
| 3 | Woodchuck | 144 | +1 | 145 | 33 | 29 |
| 4 | Wild Turkey | 302 | +4 | 306 | 69 | 56 |
| 5 | White_Tailed_Deer | 261 | +0 | 261 | 51 | 69 |
| 6 | Virginia Opossum | 513 | +0 | 513 | 122 | 90 |
| 7 | Eastern Cottontail | 248 | +1 | 249 | 46 | 46 |
| 8 | Human | 0 | +0 | 0 | 0 | 0 |
| 9 | Vehicle | 97 | +0 | 97 | 19 | 22 |
| 10 | Striped Skunk | 213 | +0 | 213 | 39 | 45 |
| 11 | Red Fox | 286 | +0 | 286 | 65 | 62 |
| 12 | Eastern Fox Squirrel | 242 | +1 | 243 | 47 | 54 |
| 13 | Northern Raccoon | 201 | +0 | 201 | 48 | 43 |
| 14 | Grey Fox | 316 | +0 | 316 | 67 | 55 |
| 15 | Horse | 42 | +0 | 42 | 12 | 9 |
| 16 | Dog | 501 | +6 | 507 | 113 | 112 |
| 17 | American Crow | 848 | +7 | 855 | 216 | 214 |
| 18 | Chicken | 509 | +1 | 510 | 94 | 129 |
| 19 | Domestic Cat | 317 | +1 | 318 | 85 | 80 |
| 20 | Coyote | 245 | +0 | 245 | 47 | 52 |
| 21 | Bobcat | 247 | +0 | 247 | 47 | 39 |
| 22 | American Black Bear | 673 | +0 | 673 | 148 | 138 |
