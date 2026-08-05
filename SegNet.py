## SegNet Modelling

## Model Definition

# Defining the SegNet Model
def SegNet(input_shape=(64, 64, 3), num_classes=1):

    inputs = Input(input_shape)

    # Encoding
    conv1 = Conv2D(64, (3, 3), padding='same')(inputs)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)
    conv1 = Conv2D(64, (3, 3), padding='same')(conv1)
    conv1 = BatchNormalization()(conv1)
    conv1 = Activation('relu')(conv1)
    pool1 = MaxPooling2D((2, 2))(conv1)  # Downsample (32x32)

    conv2 = Conv2D(128, (3, 3), padding='same')(pool1)
    conv2 = BatchNormalization()(conv2)
    conv2 = Activation('relu')(conv2)
    conv2 = Conv2D(128, (3, 3), padding='same')(conv2)
    conv2 = BatchNormalization()(conv2)
    conv2 = Activation('relu')(conv2)
    pool2 = MaxPooling2D((2, 2))(conv2)  # Downsample (16x16)

    conv3 = Conv2D(256, (3, 3), padding='same')(pool2)
    conv3 = BatchNormalization()(conv3)
    conv3 = Activation('relu')(conv3)
    conv3 = Conv2D(256, (3, 3), padding='same')(conv3)
    conv3 = BatchNormalization()(conv3)
    conv3 = Activation('relu')(conv3)
    pool3 = MaxPooling2D((2, 2))(conv3)  # Downsample (8x8)

    # Decoding
    up1 = UpSampling2D((2, 2))(pool3)  # Upsample (16x16)
    up_conv1 = Conv2D(256, (3, 3), padding='same')(up1)
    up_conv1 = BatchNormalization()(up_conv1)
    up_conv1 = Activation('relu')(up_conv1)

    up2 = UpSampling2D((2, 2))(up_conv1)  # Upsample (32x32)
    up_conv2 = Conv2D(128, (3, 3), padding='same')(up2)
    up_conv2 = BatchNormalization()(up_conv2)
    up_conv2 = Activation('relu')(up_conv2)

    up3 = UpSampling2D((2, 2))(up_conv2)  # Upsample (64x64)
    up_conv3 = Conv2D(64, (3, 3), padding='same')(up3)
    up_conv3 = BatchNormalization()(up_conv3)
    up_conv3 = Activation('relu')(up_conv3)

    # Output Layer for binary classification
    output = Conv2D(num_classes, (1, 1), activation='sigmoid')(up_conv3)

    # Building the model
    model = Model(inputs=inputs, outputs=output)

## Traning and Validation

# Defining the input shape for the patch-based training
input_shape = (64, 64, 3)

# Building the SegNet model
segnet_model = SegNet(input_shape=input_shape, num_classes=1)

# Compiling the model
segnet_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                      loss='binary_crossentropy',
                      metrics=['accuracy'])

# Adding Early Stopping callback to avoid overfitting
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Training the model using the patch-based training and validation datasets
history = segnet_model.fit(
    balanced_images, balanced_masks,
    validation_data=(val_image_patches, val_mask_patches),
    epochs=50,
    batch_size=16,
    callbacks=[early_stopping]
)

## Prediction

# Predicting on the test patches using the trained SegNet model
segnet_predictions = segnet_model.predict(test_image_patches)

# Converting the predicted probabilities into binary masks
segnet_predictions = (segnet_predictions > 0.5).astype(np.uint8)

# Visualizing the results of SegNet predictions on test patches
def visualize_segnet_predictions(predictions, test_patches, ground_truth_patches, num_images=3):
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
        plt.title('Predicted Mask (SegNet)')
        plt.axis('off')

        # Ground truth mask
        plt.subplot(1, 3, 3)
        plt.imshow(ground_truth_patches[i].reshape(64, 64), cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        plt.show()

# Visualizing the first few test patch predictions
visualize_segnet_predictions(segnet_predictions, test_image_patches, test_mask_patches, num_images=3)

## Evaluation

# Calculating evalaution metrics
def calculate_metrics(true_masks, predicted_masks):
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(len(true_masks)):
        true_mask = true_masks[i].ravel()
        pred_mask = predicted_masks[i].ravel()

        iou = jaccard_score(true_mask, pred_mask, average='weighted')
        precision = precision_score(true_mask, pred_mask, average='weighted')
        recall = recall_score(true_mask, pred_mask, average='weighted')
        f1 = f1_score(true_mask, pred_mask, average='weighted')

        iou_scores.append(iou)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    avg_iou = np.mean(iou_scores)
    avg_precision = np.mean(precision_scores)
    avg_recall = np.mean(recall_scores)
    avg_f1 = np.mean(f1_scores)

    return avg_iou, avg_precision, avg_recall, avg_f1

# Calculating metrics on the test set
avg_iou, avg_precision, avg_recall, avg_f1 = calculate_metrics(test_mask_patches, segnet_predictions)
print(f"Average IoU (Weighted): {avg_iou:.4f}")
print(f"Average Precision (Weighted): {avg_precision:.4f}")
print(f"Average Recall (Weighted): {avg_recall:.4f}")
print(f"Average F1-Score (Weighted): {avg_f1:.4f}")

# Generatoing Confusion Matrix for the entire test dataset
def calculate_confusion_matrix(true_masks, predicted_masks):
    true_masks_flattened = np.concatenate([mask.ravel() for mask in true_masks])
    predicted_masks_flattened = np.concatenate([pred.ravel() for pred in predicted_masks])

    # Computing the confusion matrix
    cm = confusion_matrix(true_masks_flattened, predicted_masks_flattened)

    return cm

# Calculating the confusion matrix
cm = calculate_confusion_matrix(test_mask_patches, segnet_predictions)

# Plotting the confusion matrix
def plot_confusion_matrix(cm):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()

# Displaying the confusion matrix
plot_confusion_matrix(cm)

## Saving Predictions

# Reshaping each array to 2D before saving
segnet_predictions_reshaped = segnet_predictions.reshape(segnet_predictions.shape[0], -1)

# Converting to DataFrame and save as CSV
pd.DataFrame(segnet_predictions_reshaped).to_csv('segnet_predictions.csv', index=False)

# Downloading the files in Google Colab
from google.colab import files

files.download('segnet_predictions.csv')
