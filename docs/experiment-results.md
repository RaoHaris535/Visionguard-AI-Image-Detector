# Experiment Results

All VisionGuard results use the same duplicate-free stratified split: 681 training, 146 validation,
and 146 held-out test images. The decision threshold was selected on validation data; the test set was
used only for the final comparison.

## Final model comparison

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN baseline | 0.395 | 0.548 | 0.552 | 0.975 | 0.705 | 0.612 |
| MobileNetV2 transfer model | 0.550 | **0.774** | **0.808** | 0.778 | **0.792** | **0.828** |

The transfer model is the registered champion. Compared with the baseline, it raises F1 by 0.087
and ROC-AUC by 0.216 while avoiding the baseline's tendency to call almost every image AI-generated.
For this product, a false accusation that a real photograph is fake is the more harmful error, so the
stronger precision and better class balance matter alongside F1 and ROC-AUC.

## Controlled MLflow experiments

Each run changed one primary fine-tuning choice. These experiments are comparisons on the validation
set, not repeated tests on the held-out test set.

| Variant | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fewer unfrozen layers | **0.795** | 0.778 | **0.875** | **0.824** | **0.852** |
| Reference configuration | 0.781 | **0.812** | 0.789 | 0.800 | 0.802 |
| More unfrozen layers | 0.760 | 0.762 | 0.810 | 0.785 | 0.790 |
| Higher dropout | 0.753 | 0.788 | 0.703 | 0.743 | 0.727 |
| Lower learning rate | 0.637 | 0.611 | 0.918 | 0.734 | 0.666 |
| No fine-tuning | 0.637 | 0.613 | 0.899 | 0.729 | 0.677 |

The fewer-unfrozen-layers run produced the best short validation screening result. The final champion
still uses the fully trained, reproducible transfer-learning run because the controlled experiments were
short ablations rather than full retraining candidates. This avoids silently promoting a model merely
because it won a small validation search.

## Keras Tuner

Eight random-search trials varied the learning rate, dropout, and number of unfrozen MobileNetV2
layers. The best screening trial used 40 unfrozen layers, dropout 0.20, and a learning rate of
`3e-5`, reaching validation ROC-AUC 0.863. Unfrozen depth had the clearest effect because it controls
how much ImageNet representation is adapted to synthetic-image cues. Selecting the maximum score
from many trials can overfit the validation set, so the tuning result is treated as a hypothesis for a
new full run, not as test evidence.

## Reproducibility and registry

MLflow records parameters, epoch metrics, final metrics, figures, split manifests, package versions,
the Git revision, DVC data version, and seed. The DagsHub model registry contains two versions of
`visionguard-classifier`; version 1 is the transfer model and carries the `champion` alias, while
version 2 preserves the baseline. Serving downloads the aliased artifact once during release and never
contacts DagsHub per request.
