## Mask Generation

# Defining function to create a binary mask from segmented images
def create_binary_mask_from_segment(segmented_image, target_segment_id=0):
    # Create binary mask
    binary_mask = np.where(segmented_image == target_segment_id, 0, 1)
    return binary_mask

# Visualizing a few binary masks
def visualize_binary_masks(binary_masks, num_images=3):
    """
    Visualize a few binary masks from the dataset.
    """
    for i in range(min(num_images, len(binary_masks))):
        plt.figure(figsize=(10, 5))
        plt.imshow(binary_masks[i], cmap='gray')
        plt.title(f'Binary Mask for Image {i}')
        plt.axis('off')
        plt.show()

# Creating and visualizing binary masks for training images
print("Creating and visualizing binary masks for training images:")
binary_masks_train = [create_binary_mask_from_segment(img) for img in segmented_Training_Images]
visualize_binary_masks(binary_masks_train)

# Creating and visualizing binary masks for test images
print("Creating and visualizing binary masks for test images:")
binary_masks_test = [create_binary_mask_from_segment(img) for img in segmented_Testing_Images]
visualize_binary_masks(binary_masks_test)

# Creating and visualizing binary masks for validation images
print("Creating and visualizing binary masks for validation images:")
binary_masks_val = [create_binary_mask_from_segment(img) for img in segmented_Validation_Images]
visualize_binary_masks(binary_masks_val)
