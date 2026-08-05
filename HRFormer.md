# HRFormer (High-Resolution Transformer)

The fifth and final architecture is a simplified HRFormer — a transformer-based model that maintains high-resolution representations while using multi-head self-attention instead of (or alongside) convolutions to capture long-range spatial dependencies.

## What it does

- `transformer_block` applies multi-head self-attention with a residual connection and layer norm, followed by a convolutional feed-forward layer with its own residual connection and layer norm.
- `hrformer_block` stacks several transformer blocks, then downsamples with a strided convolution.
- `HRFormer` builds an initial high-resolution conv stage, passes it through two HRFormer blocks (downsampling each time), then upsamples back to the original patch resolution with a sigmoid output.
- Training, prediction, visualization, and evaluation follow the same pattern as the other models — weighted IoU/Precision/Recall/F1 (computed per-patch and averaged here) plus a confusion matrix.
- Predictions are saved to `hrformer_predictions.csv`.

## Output

Trained HRFormer model, evaluation metrics/confusion matrix, and `hrformer_predictions.csv` — the last of the five models feeding into the final comparison step.
