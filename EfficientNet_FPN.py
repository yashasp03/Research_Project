## EfficientNet + FPN (Feature Pyramid Network) Modelling

## Model Definition

# Feature Pyramid Network block for collecting features from EfficientNet
def fpn_block(p3, p4, p5):
    # p5 channels
    p5_upsampled = UpSampling2D(size=(2, 2), interpolation='bilinear')(p5)
    p5_upsampled = Conv2D(256, (1, 1), padding='same')(p5_upsampled)

    # p4 channels
    p4 = Conv2D(256, (1, 1), padding='same')(p4)
    p4 = Add()([p4, p5_upsampled])
    p4 = Conv2D(256, (3, 3), padding='same')(p4)
    p4 = BatchNormalization()(p4)
    p4 = Activation('relu')(p4)

    p4_upsampled = UpSampling2D(size=(2, 2), interpolation='bilinear')(p4)
    p4_upsampled = Conv2D(256, (1, 1), padding='same')(p4_upsampled)

    # p3 channels
    p3 = Conv2D(256, (1, 1), padding='same')(p3)
    p3 = Add()([p3, p4_upsampled])
    p3 = Conv2D(256, (3, 3), padding='same')(p3)
    p3 = BatchNormalization()(p3)
    p3 = Activation('relu')(p3)

    return p3

# EfficientNet block for segmentation
def EfficientNet_FPN(input_shape=(64, 64, 3), num_classes=1):
    # The EfficientNet backbone used is EfficientNetB0
    efficientnet = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)

    # Extracting features from three different levels (p3, p4, p5) of Feature Pyramid
    p3 = efficientnet.get_layer('block3a_expand_activation').output
    p4 = efficientnet.get_layer('block4a_expand_activation').output
    p5 = efficientnet.get_layer('block6a_expand_activation').output

    # Applying FPN to add the features
    fpn_output = fpn_block(p3, p4, p5)

    # Upsampling to original resolution
    x = UpSampling2D(size=(4, 4), interpolation='bilinear')(fpn_output)

    # Final convolution layer
    output = Conv2D(num_classes, (1, 1), activation='sigmoid')(x)

    # Building the model
    model = Model(inputs=efficientnet.input, outputs=output)
    return model

## Training and Validation

# Defining input shape for the patch-based training
input_shape = (64, 64, 3)

# Building EfficientNet + FPN model
efn_fpn_model = EfficientNet_FPN(input_shape=input_shape, num_classes=1)

# Compiling the model
efn_fpn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                       loss='binary_crossentropy',
                       metrics=['accuracy'])

# Adding Early Stopping callback
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Training the model using training and validation datasets
history = efn_fpn_model.fit(
    balanced_images, balanced_masks,
    validation_data=(val_image_patches, val_mask_patches),
    epochs=50,
    batch_size=16,
    callbacks=[early_stopping]
)

## Prediction

# Predicting on the test set using trained EfficientNet + FPN model
efn_fpn_predictions = efn_fpn_model.predict(test_image_patches)

# Converting the predicted probabilities into binary values
efn_fpn_predictions = (efn_fpn_predictions > 0.5).astype(np.uint8)

# Visualizing the results of EfficientNet + FPN predictions on test set
def visualize_efn_fpn_predictions(predictions, test_patches, ground_truth_patches, num_images=3):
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
        plt.title('Predicted Mask (EfficientNet + FPN)')
        plt.axis('off')

        # Ground truth mask
        plt.subplot(1, 3, 3)
        plt.imshow(ground_truth_patches[i].reshape(64, 64), cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        plt.show()

# Visualizing the first few predictions
visualize_efn_fpn_predictions(efn_fpn_predictions, test_image_patches, test_mask_patches, num_images=3)

## Evaluation

# calculating weighted metrics for EfficientNet + FPN model predictions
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

# Calculating and printing the weighted metrics
iou_weighted, precision_weighted, recall_weighted, f1_weighted = calculate_weighted_metrics(test_mask_patches, efn_fpn_predictions)

print(f"Weighted IoU (EfficientNet + FPN): {iou_weighted:.4f}")
print(f"Weighted Precision (EfficientNet + FPN): {precision_weighted:.4f}")
print(f"Weighted Recall (EfficientNet + FPN): {recall_weighted:.4f}")
print(f"Weighted F1-Score (EfficientNet + FPN): {f1_weighted:.4f}")

# calculating the confusion matrix
def calculate_confusion_matrix(true_masks, predicted_masks):
    true_masks_flattened = np.concatenate([mask.ravel() for mask in true_masks])
    predicted_masks_flattened = np.concatenate([pred.ravel() for pred in predicted_masks])

    # Computing the confusion matrix
    cm = confusion_matrix(true_masks_flattened, predicted_masks_flattened)

    return cm

# Calculating the confusion matrix
cm_efn_fpn = calculate_confusion_matrix(test_mask_patches, efn_fpn_predictions)

# Ploting the confusion matrix
def plot_confusion_matrix(cm):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (EfficientNet + FPN)")
    plt.show()

# Displaying the confusion matrix for EfficientNet + FPN
plot_confusion_matrix(cm_efn_fpn)

## Saving Predictions

# Reshaping each array to 2D before saving
efn_fpn_predictions_reshaped = efn_fpn_predictions.reshape(efn_fpn_predictions.shape[0], -1)

# Converting to DataFrame and save as CSV
pd.DataFrame(efn_fpn_predictions_reshaped).to_csv('efn_fpn_predictions.csv', index=False)

# Downloading the files in Google Colab
from google.colab import files

files.download('efn_fpn_predictions.csv')
