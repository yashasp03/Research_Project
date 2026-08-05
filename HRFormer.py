## HRFormer (High-Resolution Transformer) Modelling

## Model Definition

# Transformer Block consisting of multi-head attention and feed-forward network
def transformer_block(x, num_heads, key_dim):
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
    attn_output = Add()([attn_output, x])  # Residual connection
    attn_output = LayerNormalization()(attn_output)

    # Feed-forward layer
    ffn_output = Conv2D(key_dim, (1, 1), padding='same', activation='relu')(attn_output)
    ffn_output = Add()([ffn_output, attn_output])  # Residual connection
    ffn_output = LayerNormalization()(ffn_output)

    return ffn_output

# HRFormer Block with multiple transformer blocks
def hrformer_block(x, filters, num_heads, key_dim, num_transformer_blocks):
    for _ in range(num_transformer_blocks):
        x = transformer_block(x, num_heads=num_heads, key_dim=key_dim)

    # Downsampling with a convolutional layer to change resolution
    downsampled = Conv2D(filters, (3, 3), strides=2, padding='same')(x)
    downsampled = BatchNormalization()(downsampled)
    downsampled = Activation('relu')(downsampled)

    return downsampled

# HRFormer Model for Image Segmentation
def HRFormer(input_shape=(64, 64, 3), num_classes=1, num_transformer_blocks=2):
    inputs = Input(input_shape)

    # High-Resolution Features
    stage1 = Conv2D(64, (3, 3), padding='same')(inputs)
    stage1 = BatchNormalization()(stage1)
    stage1 = Activation('relu')(stage1)

    # HRFormer block downsampled
    stage2 = hrformer_block(stage1, filters=128, num_heads=4, key_dim=64, num_transformer_blocks=num_transformer_blocks)

    # HRFormer block again for downsampling
    stage3 = hrformer_block(stage2, filters=256, num_heads=8, key_dim=128, num_transformer_blocks=num_transformer_blocks)

    # Upsampling to recover original resolution
    up1 = UpSampling2D(size=(2, 2), interpolation='bilinear')(stage3)
    up_conv1 = Conv2D(128, (3, 3), padding='same')(up1)
    up_conv1 = BatchNormalization()(up_conv1)
    up_conv1 = Activation('relu')(up_conv1)

    up2 = UpSampling2D(size=(2, 2), interpolation='bilinear')(up_conv1)
    up_conv2 = Conv2D(64, (3, 3), padding='same')(up2)
    up_conv2 = BatchNormalization()(up_conv2)
    up_conv2 = Activation('relu')(up_conv2)

    # Final output layer
    output = Conv2D(num_classes, (1, 1), activation='sigmoid')(up_conv2)

    # Building the model
    model = Model(inputs=inputs, outputs=output)

    return model

## Traning and Validation

# Defining the input shape for the patch-based training
input_shape = (64, 64, 3)

# Building the HRFormer model
hrformer_model = HRFormer(input_shape=input_shape, num_classes=1, num_transformer_blocks=2)

# Compiling the model
hrformer_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                        loss='binary_crossentropy',
                        metrics=['accuracy'])

# Add Early Stopping callback to avoid overfitting
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Training the model using training and validation datasets
history = hrformer_model.fit(
    balanced_images, balanced_masks,
    validation_data=(val_image_patches, val_mask_patches),
    epochs=50,
    batch_size=16,
    callbacks=[early_stopping]
)

## Prediction

# Predicting on the test sets using trained HRFormer model
hrformer_predictions = hrformer_model.predict(test_image_patches)

# Converting the predicted probabilities into binary values
hrformer_predictions = (hrformer_predictions > 0.5).astype(np.uint8)

# Visualizing the results of HRFormer predictions
def visualize_hrformer_predictions(predictions, test_patches, ground_truth_patches, num_images=3):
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
        plt.title('Predicted Mask (HRFormer)')
        plt.axis('off')

        # Ground truth mask
        plt.subplot(1, 3, 3)
        plt.imshow(ground_truth_patches[i].reshape(64, 64), cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        plt.show()

# Visualizing the first few predictions
visualize_hrformer_predictions(hrformer_predictions, test_image_patches, test_mask_patches, num_images=3)

## Evaluation

# Calculating weighted metrics for HRFormer model predictions
def calculate_weighted_metrics(true_masks, predicted_masks):
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(len(true_masks)):
        true_mask = true_masks[i].flatten()
        pred_mask = predicted_masks[i].flatten()

        iou = jaccard_score(true_mask, pred_mask, average='weighted')
        precision = precision_score(true_mask, pred_mask, average='weighted')
        recall = recall_score(true_mask, pred_mask, average='weighted')
        f1 = f1_score(true_mask, pred_mask, average='weighted')

        iou_scores.append(iou)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return {
        "iou_weighted": np.mean(iou_scores),
        "precision_weighted": np.mean(precision_scores),
        "recall_weighted": np.mean(recall_scores),
        "f1_weighted": np.mean(f1_scores)
    }

# Calculating the weighted metrics for HRFormer predictions
metrics_hrformer = calculate_weighted_metrics(test_mask_patches, hrformer_predictions)

# Displaying the metrics
print(f"Weighted IoU (HRFormer): {metrics_hrformer['iou_weighted']:.4f}")
print(f"Weighted Precision (HRFormer): {metrics_hrformer['precision_weighted']:.4f}")
print(f"Weighted Recall (HRFormer): {metrics_hrformer['recall_weighted']:.4f}")
print(f"Weighted F1-Score (HRFormer): {metrics_hrformer['f1_weighted']:.4f}")

# Confusion matrix
# Flattening the masks for confusion matrix calculation
def calculate_confusion_matrix(true_masks, predicted_masks):
    true_masks_flat = true_masks.flatten()
    predicted_masks_flat = predicted_masks.flatten()
    return confusion_matrix(true_masks_flat, predicted_masks_flat)

# Calculating the confusion matrix for HRFormer predictions
cm_hrformer = calculate_confusion_matrix(test_mask_patches, hrformer_predictions)

# Plotting the confusion matrix
def plot_confusion_matrix(cm):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title("Confusion Matrix (HRFormer)")
    plt.show()

# Display the confusion matrix
plot_confusion_matrix(cm_hrformer)

## Saving the Predictions

# Reshaping each array to 2D before saving
hrformer_predictions_reshaped = hrformer_predictions.reshape(hrformer_predictions.shape[0], -1)

# Converting to DataFrame and save as CSV
pd.DataFrame(hrformer_predictions_reshaped).to_csv('hrformer_predictions.csv', index=False)

# Downloading the files in Google Colab
from google.colab import files

files.download('hrformer_predictions.csv')
