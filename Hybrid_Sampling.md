# Hybrid Sampling

To correct the class imbalance quantified in Step 4 and demonstrated by the baseline U-Net in Step 5, this step applies patch-level hybrid sampling — a combination of under-sampling majority (background-dominant) regions and over-sampling minority (deforested-dominant) regions.

## What it does

- `extract_patches` tiles an image and its mask into `64x64` patches.
- `hybrid_sampling` extracts patches per image, classifies each patch as background-dominant or foreground-dominant based on pixel counts, then:
  - **Under-samples** background-dominant patches (without replacement) so they don't dominate the dataset.
  - **Over-samples** foreground-dominant (deforested) patches (with replacement) so they're better represented.
- The same patch extraction (without the sampling correction) is applied to the validation and test sets, so all splits are compared at the same patch granularity.
- Masks are reshaped to add a channel dimension for training.

## Output

- `balanced_images` / `balanced_masks` — the class-balanced training patch set used to retrain U-Net in the next step.
- `val_image_patches` / `val_mask_patches` and `test_image_patches` / `test_mask_patches` — patch-level validation and test sets used consistently by every model from this point on (U-Net after sampling, SegNet, PSPNet, EfficientNet+FPN, HRFormer).
