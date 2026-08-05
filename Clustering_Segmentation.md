# Clustering-Based Segmentation (K-Means)

Before any deep learning model is trained, K-Means clustering is used as an unsupervised segmentation step to group pixels in each satellite image into visually distinct regions (e.g. forested vs. non-forested land cover).

## What it does

- `segment_images` flattens each image into per-pixel feature vectors, fits a K-Means model (default `n_clusters=3`) across all pixels, and reshapes the resulting cluster labels back into image dimensions.
- This is applied separately to the training, validation, and test sets.
- The segmented outputs (one cluster label per pixel) are visualized against the original image, both as raw cluster masks and side-by-side with the source image.

## Output

- `segmented_Training_Images`, `segmented_Testing_Images`, `segmented_Validation_Images` — per-pixel cluster label arrays, matching the spatial dimensions of the input images.
- Matplotlib figures comparing each original image to its K-Means segments, used to visually sanity-check that clustering is separating meaningful regions before mask generation.
