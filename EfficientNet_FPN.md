# EfficientNet + FPN (Feature Pyramid Network)

The fourth architecture combines an EfficientNetB0 backbone with a Feature Pyramid Network (FPN) head, which merges features from multiple resolutions to better detect deforested regions at different scales.

## What it does

- `fpn_block` takes three feature maps (`p3`, `p4`, `p5`) from different depths of the backbone, progressively upsamples and adds the deeper (more semantic) features into the shallower (higher-resolution) ones — the standard top-down FPN pattern.
- `EfficientNet_FPN` loads EfficientNetB0 (ImageNet weights, no top), pulls `p3`/`p4`/`p5` from three of its expansion-activation layers, merges them with `fpn_block`, and upsamples back to the patch resolution with a sigmoid output.
- Training, prediction, visualization, and evaluation (weighted IoU/Precision/Recall/F1, confusion matrix) follow the same pattern established for PSPNet.
- Predictions are saved to `efn_fpn_predictions.csv`.

## Output

Trained EfficientNet+FPN model, evaluation metrics/confusion matrix, and `efn_fpn_predictions.csv`.
