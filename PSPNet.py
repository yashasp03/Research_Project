## Pyramid Scene Parsing Network (PSPNet) Modelling

## Model Definition

# Pyramid Pooling Block Definition
def pyramid_pooling_block(input_tensor, bin_sizes):

    pooled_outputs = []
    h, w = input_tensor.shape[1:3]

    for bin_size in bin_sizes:
        x = tf.keras.layers.AveragePooling2D(pool_size=(h//bin_size, w//bin_size))(input_tensor)
        x = tf.keras.layers.UpSampling2D(size=(h // x.shape[1], w // x.shape[2]))(x)
        pooled_outputs.append(x)

    return tf.keras.layers.Concatenate()(pooled_outputs)

# PSPNet Model Definition
def PSPNet(input_shape=(64, 64, 3), num_classes=1):

    # Loading ResNet50 as the backbone
    resnet = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)

    # Extracting features from an earlier layer (conv2_block3_out) for less downsampling
    c2 = resnet.get_layer('conv2_block3_out').output

    # Pyramid Pooling Module with smaller bin sizes
    psp = pyramid_pooling_block(c2, bin_sizes=[1, 2, 4])  # Adjusted bin sizes

    # Convolution after the Pyramid Pooling
    x = Conv2D(512, (3, 3), padding='same')(psp)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # First Upsampling
    x = UpSampling2D(size=(2, 2), interpolation='bilinear')(x)  # 32x32 -> 64x64

    # Second Upsampling
    x = UpSampling2D(size=(2, 2), interpolation='bilinear')(x)  # 64x64 -> 128x128

    # Output layer to match the number of classes
    x = Conv2D(num_classes, (1, 1), padding='same')(x)
    x = Activation('sigmoid')(x)
    model = Model(inputs=resnet.input, outputs=x)

    return model

## Traning and Validation

# Defining the input shape for the patch-based training
input_shape = (64, 64, 3)

# Building the PSPNet model
pspnet_model = PSPNet(input_shape=input_shape, num_classes=1)  # For binary segmentation

# Compiling the model
pspnet_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                      loss='binary_crossentropy',
                      metrics=['accuracy'])

# Add Early Stopping callback to avoid model overfitting
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Training the model using the patch-based training and validation datasets
history = pspnet_model.fit(
    balanced_images, balanced_masks,
    validation_data=(val_image_patches, val_mask_patches),
    epochs=50,
    batch_size=16,
    callbacks=[early_stopping]
)

## Prediction

# Predicting on the test patches using the trained PSPNet model
pspnet_predictions = pspnet_model.predict(test_image_patches)

# Converting the predicted probabilities into binary masks
pspnet_predictions = (pspnet_predictions > 0.5).astype(np.uint8)

# Visualizing the results of PSPNet predictions on test patches
def visualize_pspnet_predictions(predictions, test_patches, ground_truth_patches, num_images=3):
    for i in range(min(num_images, len(predictions))):
        plt.figure(figsize=(15, 5))

        # Original test patch
        plt.subplot(1, 3, 1)
        plt.imshow(test_patches[i])
        plt.title('Original Test Patch')
        plt.axis('off')

        # Predicted mask
        plt.subplot(1, 3, 2)
        plt.imshow(predictions[i].reshape(64, 64), cmap='gray')
        plt.title('Predicted Mask (PSPNet)')
        plt.axis('off')

        # Ground truth mask
        plt.subplot(1, 3, 3)
        plt.imshow(ground_truth_patches[i].reshape(64, 64), cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        plt.show()

# Visualize the first few test patch predictions
visualize_pspnet_predictions(pspnet_predictions, test_image_patches, test_mask_patches, num_images=3)

## Evaluation

# Calculating weighted metrics for PSPNet predictions
def calculate_weighted_metrics(true_masks, predicted_masks):
    # Flattening all masks for comparison
    true_masks_flattened = np.concatenate([mask.ravel() for mask in true_masks])
    predicted_masks_flattened = np.concatenate([pred.ravel() for pred in predicted_masks])

    # Calculating weighted metrics
    iou = jaccard_score(true_masks_flattened, predicted_masks_flattened, average='weighted')
    precision = precision_score(true_masks_flattened, predicted_masks_flattened, average='weighted')
    recall = recall_score(true_masks_flattened, predicted_masks_flattened, average='weighted')
    f1 = f1_score(true_masks_flattened, predicted_masks_flattened, average='weighted')

    return iou, precision, recall, f1

# Calculating and printing the weighted metrics for the PSPNet model on the test set
iou_weighted, precision_weighted, recall_weighted, f1_weighted = calculate_weighted_metrics(test_mask_patches, pspnet_predictions)

print(f"Weighted IoU (PSPNet): {iou_weighted:.4f}")
print(f"Weighted Precision (PSPNet): {precision_weighted:.4f}")
print(f"Weighted Recall (PSPNet): {recall_weighted:.4f}")
print(f"Weighted F1-Score (PSPNet): {f1_weighted:.4f}")

# Calculating the confusion matrix for PSPNet predictions
def calculate_confusion_matrix(true_masks, predicted_masks):
    true_masks_flattened = np.concatenate([mask.ravel() for mask in true_masks])
    predicted_masks_flattened = np.concatenate([pred.ravel() for pred in predicted_masks])

    # Computing the confusion matrix
    cm = confusion_matrix(true_masks_flattened, predicted_masks_flattened)

    return cm

# Calculating the confusion matrix for PSPNet predictions
cm_pspnet = calculate_confusion_matrix(test_mask_patches, pspnet_predictions)

# Plotting confusion matrix
def plot_confusion_matrix(cm):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (PSPNet)")
    plt.show()

# Display the confusion matrix for PSPNet
plot_confusion_matrix(cm_pspnet)

## Saving Predictions

# Reshape each array to 2D for saving
pspnet_predictions_reshaped = pspnet_predictions.reshape(pspnet_predictions.shape[0], -1)

# Converting to DataFrame and save as CSV
pd.DataFrame(pspnet_predictions_reshaped).to_csv('pspnet_predictions.csv', index=False)

# Downloading the files in Google Colab
from google.colab import files

files.download('pspnet_predictions.csv')
