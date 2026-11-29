# Classification Exploratory Data Analysis (EDA) Report

- **Generated (UTC)**: `2026-11-28T14:34:36.121680+00:00`
- **Valid Images Analyzed**: `15,515`

## 1. Dataset-Wide RGB & ImageNet Comparison

- **Dataset RGB Mean**: `[0.658, 0.6162, 0.5856]` (ImageNet: `[0.485, 0.456, 0.406]`)
- **Dataset RGB Std**: `[0.2162, 0.2159, 0.2201]` (ImageNet: `[0.229, 0.224, 0.225]`)
- *Implication*: Because we are fine-tuning ImageNet-pretrained ResNet50 and EfficientNetB0 backbones, we should keep ImageNet channel normalization (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) while using the higher overall dataset brightness (white studio backgrounds) as a cue for augmentation design.

## 2. Per-Class Quality, White-Background & Resolution Bias

| Class | Count | Unique Clusters | White-BG Median | Sharpness Median (LapVar) | Top Resolution Share |
|---|---:|---:|---:|---:|---|
| `battery` | 945 | 917 | 59.1% | 783.0 | `225x225` (40.2%) |
| `biological` | 985 | 977 | 0.2% | 559.1 | `275x183` (20.7%) |
| `brown-glass` | 607 | 585 | 15.8% | 385.4 | `225x225` (29.6%) |
| `cardboard` | 891 | 885 | 0.3% | 306.8 | `512x384` (45.2%) |
| `clothes` | 5,325 | 5,314 | 0.0% | 956.3 | `400x533` (46.1%) |
| `green-glass` | 629 | 565 | 12.9% | 341.2 | `225x225` (21.9%) |
| `metal` | 769 | 765 | 1.1% | 682.8 | `512x384` (53.3%) |
| `paper` | 1,050 | 1,027 | 1.1% | 2059.3 | `512x384` (56.6%) |
| `plastic` | 865 | 847 | 0.2% | 385.6 | `512x384` (55.3%) |
| `shoes` | 1,977 | 1,956 | 5.9% | 663.6 | `225x225` (18.8%) |
| `trash` | 697 | 619 | 65.9% | 143.2 | `225x225` (44.0%) |
| `white-glass` | 775 | 736 | 10.8% | 325.0 | `512x384` (36.1%) |

## 3. Image Quality Outliers

- **Very Low Resolution (`min(width, height) < 150 px`)**: `119` images
- **Very Small JPEG/PNG (`< 3 KB`)**: `859` images
- **Low Sharpness (`Laplacian var < 50` at 224x224)**: `298` images
- **High White-Background (`>= 50%` near-white pixels)**: `3,063` images

## 4. Refined Duplicate & Data Leakage Analysis

- **Exact Byte-Level Duplicate Groups**: `18` (3 cross-class)
- **Grayscale dHash `<= 4` Candidates**: `3,512` pairs
- **Verified Color-Aware Near-Duplicates (`RGB cosine >= 0.992 & MAE <= 0.045`)**: `1,739` pairs (297 cross-class)
- **Filtered White-BG / Studio False Positives**: `1,773` pairs
- **Connected-Component Leakage Clusters**: `15,175` total clusters (`141` clusters with >= 2 images; `12` cross-class clusters)

## 5. Key Implications for Phase 3–6 Modeling

1. **Group-Aware Stratified Splitting Mandatory**: Splitting by `cluster_id` ensures exact and verified near-duplicate copies never straddle Train / Validation / Test.
2. **Resolve Cross-Class Conflicts**: Exact cross-class duplicates (`metal`/`white-glass`, `plastic`/`white-glass`) and cross-class near-duplicate clusters must be cleaned/excluded before splitting.
3. **Mitigate Source/Resolution Bias**: Strong resolution signatures (e.g., `400x533` in `clothes` vs `512x384` in TrashNet classes) require consistent resizing + random resized crop + color jitter during training.
4. **Address 8.77x Class Imbalance**: Use class-weighted loss (`1 / count^alpha` or inverse frequency normalized) and evaluate primarily via **Macro F1-Score** and per-class Recall/Precision.

## 6. Generated Artifacts

- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\eda\eda_image_metrics.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\eda\verified_near_duplicates.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\eda\leakage_clusters.csv`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\eda\eda_summary.json`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\classification\eda\eda_report.md`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\02_per_class_dimensions_and_bias.png`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\02_color_and_background_analysis.png`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\02_duplicate_and_leakage_analysis.png`
- `M:\instant\sptints\sprint2\Smart-Waste-AI\results\visualizations\classification\02_interclass_visual_comparison.png`
