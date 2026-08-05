## Hybrid Sampling

# Hybrid sampling is employed to solve data imbalance issue
def extract_patches(image, mask, patch_size=(64, 64)):
    # Extracting patches from images and masks. Patches are extracted to apply hybrid sampling from patch level
    patches = []
    mask_patches = []

    img_h, img_w = image.shape[:2]
    patch_h, patch_w = patch_size

    for i in range(0, img_h, patch_h):
        for j in range(0, img_w, patch_w):
            img_patch = image[i:i+patch_h, j:j+patch_w]
            mask_patch = mask[i:i+patch_h, j:j+patch_w]
            patches.append(img_patch)
            mask_patches.append(mask_patch)

    return np.array(patches), np.array(mask_patches)

def hybrid_sampling(images, masks, patch_size=(64, 64), minority_ratio=0.2):
    sampled_images = []
    sampled_masks = []

    for image, mask in zip(images, masks):
        # Extracting patches from image and mask
        img_patches, mask_patches = extract_patches(image, mask, patch_size)

        # Flattening the mask patches to analyze class balance
        flattened_patches = mask_patches.reshape(len(mask_patches), -1)
        background_pixels = (flattened_patches == 0).sum(axis=1)
        foreground_pixels = (flattened_patches == 1).sum(axis=1)

        # Applying Under-sampling (for background-dominant patches)
        majority_patches = np.where(background_pixels > foreground_pixels * (1 / minority_ratio))[0]

        # Checking if there are enough majority patches to sample from and Sampling without replacement
        if len(majority_patches) > 0:
            under_sample_size = min(len(majority_patches), int(len(img_patches) * (1 - minority_ratio)))
            under_sampled_images, under_sampled_masks = resample(
                img_patches[majority_patches],
                mask_patches[majority_patches],
                replace=False,
                n_samples=under_sample_size,
                random_state=42
            )
        else:
            under_sampled_images, under_sampled_masks = np.array([]), np.array([])

        # Applying Over-sampling (for foreground-dominant patches) by duplicating patches and Sampling with replacement to oversample minorit
        minority_patches = np.where(foreground_pixels > background_pixels * minority_ratio)[0]

        if len(minority_patches) > 0:
            over_sampled_images, over_sampled_masks = resample(
                img_patches[minority_patches],
                mask_patches[minority_patches],
                replace=True,
                n_samples=int(len(img_patches) * minority_ratio),
                random_state=42
            )
        else:
            over_sampled_images, over_sampled_masks = np.array([]), np.array([])

        # Ensuring that both over-sampled and under-sampled results are not empty before combining
        if len(over_sampled_images) > 0 and len(under_sampled_images) > 0:
            sampled_images.append(np.concatenate([under_sampled_images, over_sampled_images], axis=0))
            sampled_masks.append(np.concatenate([under_sampled_masks, over_sampled_masks], axis=0))
        elif len(over_sampled_images) > 0:
            sampled_images.append(over_sampled_images)
            sampled_masks.append(over_sampled_masks)
        elif len(under_sampled_images) > 0:
            sampled_images.append(under_sampled_images)
            sampled_masks.append(under_sampled_masks)
        else:
            # In case no sampling occurred, append the original patches
            sampled_images.append(img_patches)
            sampled_masks.append(mask_patches)

    # Converting the lists of patches into NumPy arrays
    sampled_images = np.concatenate(sampled_images, axis=0)
    sampled_masks = np.concatenate(sampled_masks, axis=0)

    return sampled_images, sampled_masks

# Applying hybrid sampling on your dataset
balanced_images, balanced_masks = hybrid_sampling(training_Images, binary_masks_train)

# Patches are extracted from valiadtion and test dataset also in order maintain uniformity

# Extracting patches from validation images and masks
val_image_patches, val_mask_patches = [], []
for image, mask in zip(validation_Images, binary_masks_val):
    img_patches, mask_patches = extract_patches(image, mask, patch_size=(64, 64))
    val_image_patches.append(img_patches)
    val_mask_patches.append(mask_patches)

val_image_patches = np.concatenate(val_image_patches, axis=0)  # Combine all patches
val_mask_patches = np.concatenate(val_mask_patches, axis=0)  # Combine all patches

# Extracting patches from test images and masks (for later evaluation)
test_image_patches, test_mask_patches = [], []
for image, mask in zip(testing_Images, binary_masks_test):
    img_patches, mask_patches = extract_patches(image, mask, patch_size=(64, 64))
    test_image_patches.append(img_patches)
    test_mask_patches.append(mask_patches)

test_image_patches = np.concatenate(test_image_patches, axis=0)
test_mask_patches = np.concatenate(test_mask_patches, axis=0)

# Reshaping masks to have an additional channel dimension for training and validation
balanced_masks = balanced_masks[:, :, :, np.newaxis]
val_mask_patches = val_mask_patches[:, :, :, np.newaxis]
test_mask_patches = test_mask_patches[:, :, :, np.newaxis]
