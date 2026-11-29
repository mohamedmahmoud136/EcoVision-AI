# TACO COCO-to-YOLO11 Conversion Report

## Split Strategy & Reproducibility

- **Strategy**: Iterative multilabel stratification at image level (`train=70%`, `val=20%`, `test=10%`).
- **Random seed**: `42`
- **Source dataset**: `M:\instant\sptints\sprint2\Smart-Waste-AI\datasets\detection\taco-cleaned` (unmodified)
- **YOLO output**: `M:\instant\sptints\sprint2\Smart-Waste-AI\datasets\detection\taco-yolo`

## Split Counts

| Split | Images | Annotations | Categories Present |
|---|---:|---:|---:|
| train | 1050 | 3363 | 59 / 60 |
| val | 300 | 927 | 56 / 60 |
| test | 150 | 494 | 46 / 60 |

## Rare / Absent Categories per Split

- **train** (1 absent): Plastified paper bag
- **val** (4 absent): Battery, Carded blister pack, Other plastic cup, Plastified paper bag
- **test** (14 absent): Battery, Carded blister pack, Toilet tube, Pizza box, Glass cup, Other plastic cup, Glass jar, Magazine paper, Plastified paper bag, Six pack rings, Polypropylene bag, Tupperware, Plastic glooves, Paper straw

## Conversion Validation

- **Validation passed**: `True`
- **COCO boxes vs YOLO lines**: `4784` / `4784`
- **Max bounding-box reconstruction error**: `3.7e-05` px
- **Duplicate image IDs / paths across splits**: `0` / `0`
- **Missing images / missing labels / orphan labels**: `0` / `0` / `0`
- **Invalid class IDs / out-of-range coords / nonpositive dims**: `0` / `0` / `0`

See `category_split_distribution.csv`, `category_mapping.json`, `data.yaml`, and `visual_verification_manifest.csv` for full details.
