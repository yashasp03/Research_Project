# U-Net (After Hybrid Sampling)

U-Net is retrained — this time on the patch-based, class-balanced dataset produced by the hybrid sampling step — to measure how much the sampling correction improves segmentation performance compared to the Step 5 baseline.

## What it does

- `build_unet_for_patches` defines the same U-Net architecture as the baseline, but sized for `64x64` patches instead of full `256x256` images.
- The model is trained on `balanced_images`/`balanced_masks` (from hybrid sampling) and validated on `val_image_patches`/`val_mask_patches`, with early stopping on validation loss.
- Test-patch predictions are thresholded at 0.5 and visualized against the original patch and ground truth mask.
- `calculate_metrics` computes weighted IoU, Precision, Recall, and F1 across all test patches; a confusion matrix is also generated and plotted.
- Predictions are saved to CSV (`test_predictions.csv`) alongside the corresponding test patches, so they can be reloaded later for cross-model comparison without re-running training.

## Output

Trained U-Net (post-sampling), evaluation metrics/confusion matrix, and `test_image_patches.csv` / `test_predictions.csv` — used as the "after" comparison point against the Step 5 baseline, and as one of the five models compared in the final step.
