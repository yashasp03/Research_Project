# Binary Mask Generation

The K-Means cluster outputs from the previous step are converted into binary masks — a single "deforested vs. forested" label per pixel — which is the actual target used to train the segmentation models.

## What it does

- `create_binary_mask_from_segment` takes a segmented (cluster-labelled) image and a `target_segment_id` (the cluster treated as background/forested), and produces a binary mask where that segment is `0` and everything else is `1`.
- This is applied to the training, validation, and test segmented image sets.
- `visualize_binary_masks` plots a sample of the resulting masks for a visual check.

## Output

`binary_masks_train`, `binary_masks_test`, `binary_masks_val` — lists of binary (0/1) masks, one per image, used as ground truth labels for all the segmentation models trained in later steps.
