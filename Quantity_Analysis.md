# Quantity / Class-Imbalance Analysis

Before modelling, this step quantifies how much of each image is forested vs. deforested. This matters because deforested regions are typically a small minority of pixels — a class imbalance that later motivates the hybrid sampling step.

## What it does

- `calculate_area_proportions` computes the forested/deforested pixel proportion for every training mask.
- `summarize_statistics` aggregates those proportions into average/max/min deforested and forested area statistics across the dataset.
- `plot_boxplot` visualizes the spread of deforested vs. forested proportions as a box plot.
- `display_binary_masks_with_proportions` pairs each binary mask with its numeric forested/deforested breakdown for a visual sanity check across many samples.

## Output

- Per-image printed proportions and dataset-wide summary statistics (average/max/min deforested and forested area).
- A box plot comparing the distribution of deforested vs. forested proportions.
- Figures showing masks side-by-side with their proportion breakdown, confirming the class imbalance that Steps 5–7 (baseline U-Net → hybrid sampling → re-trained U-Net) are designed to address.
