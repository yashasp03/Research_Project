## Modelling for Assesing Data Imbalance

## U-Net Model

## Training and Validation

# Defining the batch size
batch_size = 16

# Data Generator Class
class DataGenerator(Sequence):
    def __init__(self, images, masks, batch_size=16):
        self.images = images
        self.masks = masks
        self.batch_size = batch_size
        self.n = len(images)

    def __len__(self):
        return int(np.ceil(self.n / self.batch_size))

    def __getitem__(self, index):
        batch_images = self.images[index * self.batch_size:(index + 1) * self.batch_size]
        batch_masks = self.masks[index * self.batch_size:(index + 1) * self.batch_size]

        return batch_images, batch_masks

    def on_epoch_end(self):
        indices = np.arange(self.n)
        np.random.shuffle(indices)
        self.images = self.images[indices]
        self.masks = self.masks[indices]

# Preparing binary masks and data generators
binary_masks_train = np.array(binary_masks_train)  # Training binary masks
binary_masks_train = binary_masks_train[:, :, :, np.newaxis]  # Add channel dimension

binary_masks_val = np.array(binary_masks_val)  # Validation binary masks
binary_masks_val = binary_masks_val[:, :, :, np.newaxis]  # Add channel dimension

binary_masks_test = np.array(binary_masks_test)  # Test binary masks
binary_masks_test = binary_masks_test[:, :, :, np.newaxis]  # Add channel dimension

# Creating data generators
train_gen = DataGenerator(training_Images, binary_masks_train, batch_size=batch_size)
val_gen = DataGenerator(validation_Images, binary_masks_val, batch_size=batch_size)
test_gen = DataGenerator(testing_Images, binary_masks_test, batch_size=batch_size)

# Defining U-Net model
def build_unet_model(input_shape):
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

# Input
input_shape = (256, 256, 3)
model = build_unet_model(input_shape)

# Defining early stopping callback to avoid overfitting
early_stopping = EarlyStopping(monitor='val_loss',
                                patience=5,
                                restore_best_weights=True)

# Training the model
history = model.fit(train_gen,
                     steps_per_epoch=len(train_gen),
                     epochs=200,
                     validation_data=val_gen,
                     callbacks=[early_stopping])

## Prediction

# Predicting on test dataset
def predict_on_dataset(model, data_generator):
    predictions = []
    for i in range(len(data_generator)):
        batch_images, _ = data_generator[i]
        preds = model.predict(batch_images, batch_size=batch_size)
        predictions.append(preds)
    return np.vstack(predictions)

# Making predictions on the test set
predictions = predict_on_dataset(model, test_gen)
predictions = (predictions > 0.5).astype(np.uint8)  # Convert probabilities to binary masks

# Visualizing predictions compared to ground truth masks
def visualize_predictions(predictions, ground_truth_masks, num_images=3):
    for i in range(min(num_images, len(predictions))):
        plt.figure(figsize=(15, 5))

        # Original image
        plt.subplot(1, 4, 1)
        plt.imshow(testing_Images[i])
        plt.title('Original Image')
        plt.axis('off')

        # Predicted mask
        plt.subplot(1, 4, 2)
        plt.imshow(predictions[i].reshape(256, 256), cmap='gray')
        plt.title('Predicted Mask')
        plt.axis('off')

        # Ground truth mask
        plt.subplot(1, 4, 3)
        plt.imshow(ground_truth_masks[i].reshape(256, 256), cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        # Overlay
        plt.subplot(1, 4, 4)
        plt.imshow(test_images[i])
        plt.imshow(predictions[i].reshape(256, 256), cmap='jet', alpha=0.5)
        plt.title('Overlay')
        plt.axis('off')

        plt.show()

# Visualizing predictions for a few test images
visualize_predictions(predictions, binary_masks_test, num_images=3)

## Evaluation

# Evaluating the model to check data imbalance

# Calculating metrics and getting confusion matrix display
avg_precision, avg_recall, avg_f1, avg_iou, conf_matrix_display = calculate_metrics(binary_predictions, binary_masks_test)

# Print
print(f'Average Precision (Weighted): {avg_precision:.4f}')
print(f'Average Recall (Weighted): {avg_recall:.4f}')
print(f'Average F1-Score (Weighted): {avg_f1:.4f}')
print(f'Average IoU Score: {avg_iou:.4f}')

# Plotting confusion matrix
conf_matrix_display.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()
