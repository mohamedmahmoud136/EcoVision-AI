# Classification Dataset Audit & Integrity Report

- **Generated (UTC)**: `2026-11-28T13:54:01.058533+00:00`
- **Dataset Path**: `M:\instant\sptints\sprint2\Smart-Waste-AI\datasets\classification\Garbage Classification\garbage_classification`
- **Total Files Scanned**: `15,515`
- **Valid Images**: `15,515`
- **Corrupted / Unreadable Images**: `0`
- **Actual Classes**: `12`

## 1. Folder Structure & Class Inventory

- **Top-level unexpected files**: `[]`
- **Nested subdirectories inside classes**: `[]`
- **Unusual / non-image files**: `0`

| # | Class Name | Image Count | Share (%) |
|---:|---|---:|---:|
| 1 | `battery` | 945 | 6.09% |
| 2 | `biological` | 985 | 6.35% |
| 3 | `brown-glass` | 607 | 3.91% |
| 4 | `cardboard` | 891 | 5.74% |
| 5 | `clothes` | 5,325 | 34.32% |
| 6 | `green-glass` | 629 | 4.05% |
| 7 | `metal` | 769 | 4.96% |
| 8 | `paper` | 1,050 | 6.77% |
| 9 | `plastic` | 865 | 5.58% |
| 10 | `shoes` | 1,977 | 12.74% |
| 11 | `trash` | 697 | 4.49% |
| 12 | `white-glass` | 775 | 5.00% |

## 2. Class Imbalance Analysis

- **Largest Class**: `clothes` (5,325 images)
- **Smallest Class**: `brown-glass` (607 images)
- **Imbalance Ratio (Max / Min)**: `8.77x`
- **Mean / Median per Class**: `1292.92` / `878.00` (Std: `1319.58`)
- **Normalized Shannon Entropy**: `0.8761` (1.0 = perfectly balanced)

## 3. Image Formats, Color Modes & Dimensions

- **File Extensions**: `{'.jpg': 15515}`
- **Actual Decoded Formats**: `{'JPEG': 15481, 'PNG': 34}`
- **Color Modes**: `{'RGB': 15481, 'P': 34}`
- **Non-default EXIF Orientations (!= 1)**: `0`
- **Width (px)**: min=51.0, median=400.0, mean=349.82, max=888.0
- **Height (px)**: min=100.0, median=384.0, mean=351.71, max=936.0
- **Aspect Ratio (W/H)**: min=0.13, median=1.0, max=5.02
- **File Size (KB)**: min=1.05, median=12.76, mean=15.77, max=85.66

## 4. Integrity & Duplicate Findings

- **Zero-byte files**: `0`
- **Corrupted images**: `0`
- **Exact Byte-Level Duplicate Groups**: `18` (37 files; 19 redundant copies; 3 cross-class groups)
- **Exact Pixel-Level Duplicate Groups**: `18` (37 files; 19 redundant copies; 3 cross-class groups)
- **Potential Near-Duplicates (dHash <= 4, excluding exact byte matches)**: `3,512` pairs (1,355 cross-class pairs)

## 5. Generated Artifacts

- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\audit\dataset_inventory.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\audit\exact_duplicates.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\audit\pixel_duplicates.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\audit\potential_duplicates.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\audit\dataset_summary.json`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\audit\dataset_audit_report.md`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\01_class_distribution.png`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\01_image_dimensions_analysis.png`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\01_representative_samples.png`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\01_duplicate_examples.png`
