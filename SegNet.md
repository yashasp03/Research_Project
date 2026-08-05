# SegNet

The second architecture evaluated is SegNet, a classic encoder-decoder segmentation network, trained and evaluated on the same balanced patch dataset as the post-sampling U-Net so results are directly comparable.

## What it does

- `SegNet` builds a symmetric encoder-decoder: three downsampling conv blocks (with BatchNorm + ReLU) followed by three upsampling blocks back to the original patch resolution, ending in a sigmoid output for binary segmentation.
- The model is compiled with Adam and binary cross-entropy loss, then trained on `balanced_images`/`balanced_masks` with early stopping on validation loss.
- Test-patch predictions are thresholded at 0.5 and visualized against the original patch and ground truth mask.
- The same weighted IoU/Precision/Recall/F1 metrics and confusion matrix used for U-Net are computed here for consistency.
- Predictions are saved to `segnet_predictions.csv` for later cross-model comparison.

## Output

Trained SegNet model, evaluation metrics/confusion matrix, and `segnet_predictions.csv`.
