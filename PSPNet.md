# PSPNet (Pyramid Scene Parsing Network)

The third architecture is PSPNet, which uses a pretrained ResNet50 backbone plus a pyramid pooling module to capture context at multiple scales — useful for distinguishing deforested regions of varying size.

## What it does

- `pyramid_pooling_block` pools the backbone's feature map at several bin sizes (`[1, 2, 4]`), upsamples each back to the same resolution, and concatenates them — combining local and global context.
- `PSPNet` loads ResNet50 (ImageNet weights, no top) as the encoder, takes an early feature map (`conv2_block3_out`) to limit downsampling, applies the pyramid pooling block, and upsamples back to the patch resolution with a sigmoid output.
- Training, prediction, visualization, and evaluation follow the same pattern as U-Net/SegNet: trained on the balanced patch dataset with early stopping, evaluated with weighted IoU/Precision/Recall/F1 and a confusion matrix (this step introduces `calculate_weighted_metrics`, a flattened-across-all-patches version of the earlier per-patch-averaged metric function).
- Predictions are saved to `pspnet_predictions.csv`.

## Output

Trained PSPNet model, evaluation metrics/confusion matrix, and `pspnet_predictions.csv`.
