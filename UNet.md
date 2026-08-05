# Baseline U-Net (Assessing Data Imbalance)

A baseline U-Net is trained directly on the raw, class-imbalanced dataset from the previous steps. This serves as a reference point to show how much the class imbalance (few deforested pixels vs. many forested pixels, per Step 4) hurts model performance before any correction is applied.

## What it does

- A `DataGenerator` (Keras `Sequence`) batches images and masks, shuffling between epochs.
- `build_unet_model` defines a small encoder-decoder U-Net: two downsampling conv blocks, one upsampling block with a skip connection, and a sigmoid output for binary (deforested/forested) segmentation.
- The model is trained with `EarlyStopping` on validation loss (patience 5, up to 200 epochs) to avoid overfitting.
- Predictions on the test set are thresholded at 0.5 into binary masks and visualized against the original image, ground truth mask, and an overlay.
- `calculate_metrics` computes weighted Precision, Recall, F1, and IoU, plus a confusion matrix, to quantify how the imbalance affects the model.

## Output

Trained baseline U-Net, test-set predictions, and evaluation metrics/confusion matrix that establish the "before" state — motivating the hybrid sampling step that follows.
