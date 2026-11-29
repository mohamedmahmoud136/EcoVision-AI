# EfficientNetB0 Classification Results

## Run summary

- Device: NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 12.8)
- Best validation accuracy: 0.9668 (epoch 11, finetune)
- Test accuracy: 0.9689
- Test macro precision / recall / F1: 0.9564 / 0.9604 / 0.9580
- Test weighted F1: 0.9689
- Model forward latency: 0.789 ms/image
- Checkpoint size: 15.64 MB
- Training time: 7.0 minutes
- AMP enabled: True

## Per-class test results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| battery | 0.9412 | 0.9922 | 0.9660 | 129 |
| biological | 0.9437 | 0.9710 | 0.9571 | 138 |
| brown-glass | 0.9429 | 0.9802 | 0.9612 | 101 |
| cardboard | 0.9615 | 0.9690 | 0.9653 | 129 |
| clothes | 0.9987 | 0.9851 | 0.9919 | 805 |
| green-glass | 0.9810 | 0.9537 | 0.9671 | 108 |
| metal | 0.9478 | 0.9621 | 0.9549 | 132 |
| paper | 0.9699 | 0.8716 | 0.9181 | 148 |
| plastic | 0.9113 | 0.9187 | 0.9150 | 123 |
| shoes | 0.9656 | 0.9929 | 0.9791 | 283 |
| trash | 0.9773 | 0.9773 | 0.9773 | 132 |
| white-glass | 0.9360 | 0.9512 | 0.9435 | 123 |

## Configuration

```json
{
  "splits_dir": "M:\\instant\\sptints\\sprint2\\Smart-Waste-AI\\results\\classification\\splits",
  "output_dir": "M:\\instant\\sptints\\sprint2\\Smart-Waste-AI\\models\\classification",
  "input_size": 224,
  "batch_size": 32,
  "num_workers": 4,
  "head_epochs": 4,
  "finetune_epochs": 8,
  "patience": 3,
  "head_learning_rate": 0.001,
  "finetune_learning_rate": 0.0001,
  "weight_decay": 0.0001,
  "random_seed": 42,
  "pretrained": true,
  "use_amp": true
}
```

## Artifacts

- `efficientnet_b0_best.pt` — best checkpoint selected by validation accuracy.
- `efficientnet_b0_training_history.csv` and `efficientnet_b0_training_curves.png` — training history.
- `efficientnet_b0_test_metrics.json` and `efficientnet_b0_test_classification_report.csv` — held-out test metrics.
- `efficientnet_b0_test_confusion_matrix.csv` and `efficientnet_b0_test_confusion_matrix.png` — held-out test confusion matrix.

The test set was evaluated once after selecting the checkpoint using validation data.
