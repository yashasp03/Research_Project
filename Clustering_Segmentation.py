## Clustering-Based Segmentation using K-means Clustering

# Segmenting images using KMeans clustering
def segment_images(images, n_clusters=3):
    num_images, height, width, channels = images.shape

    # Flattening each image's pixels into a 2D array
    flattened_images = images.reshape(num_images, -1)

    # Further flattening for clustering
    flattened_for_clustering = flattened_images.reshape(-1, channels)

    # Initializing and fitting KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(flattened_for_clustering)

    # Predicting cluster labels for each pixel
    labels = kmeans.predict(flattened_for_clustering)  # Shape: (num_images * height * width)

    # Check if the number of labels matches the expected number of pixels
    expected_size = num_images * height * width
    if len(labels) != expected_size:
        raise ValueError(f"Size mismatch: labels size {len(labels)} does not match expected size {expected_size}")

    # Reshaping labels to image dimensions
    labels = labels.reshape(num_images, height, width)

    return kmeans, labels

# Segmenting the train, test, and validation images
kmeans_train, segmented_Training_Images = segment_images(training_Images)
kmeans_test, segmented_Testing_Images = segment_images(testing_Images)
kmeans_val, segmented_Validation_Images = segment_images(validation_Images)


# Displaying segmented training images
print("Segmented Training Images:")
for i in range(min(3, len(segmented_Training_Images))):
    plt.figure(figsize=(12, 4))
    for j in range(min(3, kmeans_train.n_clusters)):
        plt.subplot(1, 3, j + 1)
        plt.imshow(segmented_training_images[i] == j, cmap='tab20b')
        plt.title(f'Segment {j}')
        plt.axis('off')
    plt.show()

# Displaying segmented testing images
print("Segmented Test Images:")
for i in range(min(3, len(segmented_Testing_Images))):
    plt.figure(figsize=(12, 4))
    for j in range(min(3, kmeans_test.n_clusters)):
        plt.subplot(1, 3, j + 1)
        plt.imshow(segmented_Testing_Images[i] == j, cmap='tab20b')
        plt.title(f'Segment {j}')
        plt.axis('off')
    plt.show()

# Displaying segmented validation images
print("Segmented Validation Images:")
for i in range(min(3, len(segmented_Validation_Images))):
    plt.figure(figsize=(12, 4))
    for j in range(min(3, kmeans_val.n_clusters)):
        plt.subplot(1, 3, j + 1)
        plt.imshow(segmented_Validation_Images[i] == j, cmap='tab20b')
        plt.title(f'Segment {j}')
        plt.axis('off')
    plt.show()

## Visualising clusters

# Visualizing the segmented images
def visualize_segmented_images(segmented_images, original_images, n_clusters=3, num_images=3):
    for i in range(min(num_images, len(segmented_images))):
        plt.figure(figsize=(15, 5))

        # Original image
        plt.subplot(1, n_clusters + 1, 1)
        plt.imshow(original_images[i].astype(np.uint8))
        plt.title('Original Image')
        plt.axis('off')

        # Each cluster (segment)
        for j in range(n_clusters):
            plt.subplot(1, n_clusters + 1, j + 2)
            plt.imshow(segmented_images[i] == j, cmap='gray')
            plt.title(f'Cluster {j}')
            plt.axis('off')

        plt.show()

# Visualizing clusters for training images
print("Visualizing clusters for training images:")
visualize_segmented_images(segmented_Training_Images, training_Images, n_clusters=kmeans_train.n_clusters)

# Visualizing clusters for test images
print("Visualizing clusters for test images:")
visualize_segmented_images(segmented_Testing_Images, testing_Images, n_clusters=kmeans_test.n_clusters)

# Visualizing clusters for validation images
print("Visualizing clusters for validation images:")
visualize_segmented_images(segmented_Validation_Images, validation_Images, n_clusters=kmeans_val.n_clusters)
