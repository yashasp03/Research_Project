## U-Net Modelling after appication of Hybrid Sampling

## Training and Validation

# Defining U-Net model for patch-based training
def build_unet_for_patches(input_shape=(64, 64, 3)):
    inputs = Input(input_shape)

    # Encoding
    c1 = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    u1 = UpSampling2D((2, 2))(c2)
    u1 = concatenate([u1, c1])
    c3 = Conv2D(64, (3, 3), activation='relu', padding='same')(u1)
    c3 = Conv2D(64, (3, 3), activation='relu', padding='same')(c3)

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c3)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

    return model

# Building the U-Net model
model = build_unet_for_patches(input_shape=(64, 64, 3))

# Defining early stopping callback
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Training the model using patch-based training and validation datasets
history = model.fit(
    balanced_images, balanced_masks,
    validation_data=(val_image_patches, val_mask_patches),
    epochs=50,
    batch_size=16,
    callbacks=[early_stopping]
)

## Prediction

# Predicting on the test patches
test_predictions = model.predict(test_image_patches)
test_predictions = (test_predictions > 0.5).astype(np.uint8)  # Convert to binary

# Visualizing the first few test patches and their predictions
def visualize_test_patches(predictions, test_patches, ground_truth_patches, num_images=3):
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
        plt.title('Predicted Mask')
        plt.axis('off')

        # Ground truth mask
        plt.subplot(1, 3, 3)
        plt.imshow(ground_truth_patches[i].reshape(64, 64), cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        plt.show()

## Evaluation

# Evalauting the model with the help of Quantity metrics
def calculate_metrics(true_masks, predicted_masks):
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(len(true_masks)):
        true_mask = true_masks[i].ravel()  # Flatten the masks
        pred_mask = predicted_masks[i].ravel()

        # Calculate metrics for each mask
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
avg_iou, avg_precision, avg_recall, avg_f1 = calculate_metrics(test_mask_patches, test_predictions)
print(f"Average IoU (Weighted): {avg_iou:.4f}")
print(f"Average Precision (Weighted): {avg_precision:.4f}")
print(f"Average Recall (Weighted): {avg_recall:.4f}")
print(f"Average F1-Score (Weighted): {avg_f1:.4f}")

# Generating Confusion Matrix for the entire test dataset
def calculate_confusion_matrix(true_masks, predicted_masks):
    true_masks_flattened = np.concatenate([mask.ravel() for mask in true_masks])
    predicted_masks_flattened = np.concatenate([pred.ravel() for pred in predicted_masks])

    # Computing the confusion matrix
    cm = confusion_matrix(true_masks_flattened, predicted_masks_flattened)

    return cm

# Calculate the confusion matrix
cm = calculate_confusion_matrix(test_mask_patches, test_predictions)

# Plotting the confusion matrix
def plot_confusion_matrix(cm):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()

# Display the confusion matrix
plot_confusion_matrix(cm)

## Saving Model Predictions

# Reshaping each array to 2D before saving
test_image_patches_reshaped = test_image_patches.reshape(test_image_patches.shape[0], -1)
test_predictions_reshaped = test_predictions.reshape(test_predictions.shape[0], -1)

# Converting to DataFrame and save as CSV
pd.DataFrame(test_image_patches_reshaped).to_csv('test_image_patches.csv', index=False)
pd.DataFrame(test_predictions_reshaped).to_csv('test_predictions.csv', index=False)

# Downloading the files in Google Colab
from google.colab import files

files.download('test_image_patches.csv')
files.download('test_predictions.csv')
