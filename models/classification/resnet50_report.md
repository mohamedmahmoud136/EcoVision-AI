# ResNet50 Classification Results

## Run summary

- Device: NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 12.8)
- Best validation accuracy: 0.9784 (epoch 11, finetune)
- Test accuracy: 0.9783
- Test macro precision / recall / F1: 0.9717 / 0.9740 / 0.9727
- Test weighted F1: 0.9783
- Model forward latency: 1.087 ms/image
- Checkpoint size: 90.08 MB
- Training time: 4.4 minutes
- AMP enabled: True

## Per-class test results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| battery | 0.9769 | 0.9845 | 0.9807 | 129 |
| biological | 0.9648 | 0.9928 | 0.9786 | 138 |
| brown-glass | 0.9528 | 1.0000 | 0.9758 | 101 |
| cardboard | 0.9920 | 0.9612 | 0.9764 | 129 |
| clothes | 0.9975 | 0.9863 | 0.9919 | 805 |
| green-glass | 0.9811 | 0.9630 | 0.9720 | 108 |
| metal | 0.9624 | 0.9697 | 0.9660 | 132 |
| paper | 0.9859 | 0.9459 | 0.9655 | 148 |
| plastic | 0.9286 | 0.9512 | 0.9398 | 123 |
| shoes | 0.9589 | 0.9894 | 0.9739 | 283 |
| trash | 0.9850 | 0.9924 | 0.9887 | 132 |
| white-glass | 0.9750 | 0.9512 | 0.9630 | 123 |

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

- `resnet50_best.pt` — best checkpoint selected by validation accuracy.
- `resnet50_training_history.csv` and `resnet50_training_curves.png` — training and validation history.
- `resnet50_test_metrics.json` and `resnet50_test_classification_report.csv` — held-out test metrics.
- `resnet50_test_confusion_matrix.csv` and `resnet50_test_confusion_matrix.png` — held-out test confusion matrix.

The test set was evaluated once after selecting the checkpoint using validation data.
