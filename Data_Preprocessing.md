# Data Loading & Preprocessing

The first step imports all the packages used across the project (TensorFlow/Keras for modelling, OpenCV/PIL for image handling, scikit-learn for clustering and metrics) and prepares the satellite imagery dataset for use.

## What it does

- `load_and_preprocess_image` loads a single image, resizes it to `256x256`, and applies VGG16-style preprocessing (`preprocess_input`) so pixel values are normalized in a way that suits downstream CNN-based models.
- `create_dataset` walks an image directory, loads and preprocesses every image in it, and stacks the results into a single NumPy array.
- The Training, Validation, and Test image sets are loaded from the Amazon Forest satellite imagery dataset.

## Output

Three NumPy arrays — `training_Images`, `validation_Images`, `testing_Images` — each of shape `(num_images, 256, 256, 3)`, printed to confirm the dataset loaded correctly.
