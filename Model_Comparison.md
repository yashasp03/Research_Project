# Cross-Model Evaluation & Comparison

The final step loads each model's saved test-set predictions (from the U-Net, SegNet, PSPNet, EfficientNet+FPN, and HRFormer steps) and compares them side by side on a common set of metrics.

## What it does

- Loads the predictions CSVs saved by each modelling step, plus the ground truth masks.
- Resizes the ground truth masks to match the `64x64` patch resolution used by the models.
- Thresholds every model's predictions at 0.5 to get binary masks.
- `calculate_metrics` computes per-sample IoU, Precision, Recall, and F1 (binary averaging) for each model, then averages across all test samples.
- Bar charts compare all five models — UNet, SegNet, PSPNet, EfficientNet+FPN, HRFormer — across IoU, Precision, Recall, and F1-Score.

## Output

Four comparison bar charts (IoU, Precision, Recall, F1-Score) showing how the five architectures — including the effect of hybrid sampling on U-Net — perform relative to each other on deforestation detection. This is the basis for the model comparison and conclusions discussed in the dissertation report.

## Note

This script expects `unet_predictions.csv` specifically (the earlier `UNet_Hybrid_Sampling.py` step saves its output as `test_predictions.csv` — rename or re-save it to `unet_predictions.csv` before running this step). This mismatch, along with `effnet_fpn_predictions.csv` here vs. `efn_fpn_predictions.csv` saved by `EfficientNet_FPN.py`, reflects the original notebook's file naming and should be reconciled when running the full pipeline end-to-end.
