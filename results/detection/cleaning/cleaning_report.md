# TACO Dataset Cleaning & Validation Report

## Safety & Immutability

- Original dataset (`datasets/detection/taco-trash-dataset/`) was never modified; `annotations.json` and all 1,500 original images remain untouched.
- Cleaned dataset is written to `datasets/detection/taco-cleaned/` (`data/annotations.json`, `data/images/batch_1..15/`, `cleaning/`).
- Images are materialized via hard links where supported (with `shutil.copy2` fallback), avoiding unnecessary disk duplication.

## Phase 1 — Dimension Mismatch Investigation (All 152 Images)

- **Raw decoded vs COCO metadata**: `152` of `1,500` images showed swapped `(width, height)` when decoded without EXIF orientation (`raw_width == coco_height` and `raw_height == coco_width` for all `152`).
- **EXIF orientation breakdown of the 152 images**:
  - Orientation `6` (90° CW): `149` images
  - Orientation `8` (270° CW): `3` images
- **EXIF-normalized vs COCO metadata**: After applying `ImageOps.exif_transpose`, **1,500 / 1,500** images match COCO `width` and `height` exactly (`0` mismatches).
- **Root-cause classification**: All `152` cases fall under **Case A (EXIF orientation causing raw decoded width/height swap)** while COCO metadata and annotation coordinates are already in EXIF-normalized display coordinates.
- **Coordinate scaling**: None applied (`coordinate_scaling_applied: false`).

## Phase 2 — Visual Validation

- Visual evidence saved under `results/detection/cleaning_review/` with `review_manifest.csv`:
  - `correctly_aligned_image_*.png` (4 samples)
  - `exif_orientation_cases_image_*.png` (4 samples confirming boxes align with EXIF-normalized orientation)
  - `outside_boundary_candidates_image_*.png` (4 samples covering the out-of-bounds candidates)

## Phase 3 — Cleaning & Repairs Applied

- **Boundary & segmentation clipping (`7` annotations)**: Annotations `371`, `387`, `707`, `859`, `1621`, `1777`, `2186` had slightly negative coordinates (`-0.5`, `-1.0`, `-1.3166667`) in `bbox` and/or `segmentation` polygons; clipped to `[0, width] x [0, height]` and updated `area`.
- **Duplicate annotation-ID repairs (`2` annotations)**: Duplicate IDs `309` (image `101`) and `4040` (image `1300`) were reassigned to `4784` and `4785` while preserving the first occurrence.
- **Excluded annotations (`0`)**: None required exclusion.
- **Images requiring manual review (`0`)**: None.
- All `60` original categories and all `1,500` image IDs are preserved; every change is recorded in `correction_log.csv` and `exclusion_log.csv`.

## Phase 4 — Re-Audit & Before/After Summary

| Metric | Initial Audit (Raw Decode) | EXIF-Normalized Pre-Clean | Cleaned Dataset Re-Audit |
|---|---:|---:|---:|
| Images | 1,500 | 1,500 | 1,500 |
| Categories | 60 | 60 | 60 |
| Annotations | 4,784 | 4,784 | 4,784 |
| Valid annotations | 4,619 | 4,777 | 4,784 |
| Invalid annotations | 165 | 7 | 0 |
| Dimension mismatches | 152 | 0 | 0 |
| Duplicate annotation-ID occurrences | 2 | 2 | 0 |
| Missing / corrupt images | 0 / 0 | 0 / 0 | 0 / 0 |

- Remaining validation errors after re-audit: `0`.
- See `correction_log.csv`, `exclusion_log.csv`, `cleaning_summary.json`, and `before_after_summary.json` for full records.
