## Visualising Models using evaluation metrics

# Loading Saved Predictions
unet_preds = pd.read_csv('unet_predictions.csv').values
segnet_preds = pd.read_csv('segnet_predictions.csv').values
pspnet_preds = pd.read_csv('pspnet_predictions.csv').values
effnet_fpn_preds = pd.read_csv('effnet_fpn_predictions.csv').values
hrformer_preds = pd.read_csv('hrformer_predictions.csv').values
ground_truth = pd.read_csv('ground_truth_masks.csv').values

# Resizing ground truth masks to 64x64 to match predictions
ground_truth_resized = np.array([cv2.resize(mask.reshape(96, 128), (64, 64)).flatten() for mask in ground_truth])

# Flattening predictions and resized ground truth
unet_preds_flat = unet_preds.reshape(unet_preds.shape[0], -1)
segnet_preds_flat = segnet_preds.reshape(segnet_preds.shape[0], -1)

# The resized ground truth is now 64x64
ground_truth_resized_flat = ground_truth_resized

# Convert probabilities to binary values
threshold = 0.5

unet_preds_binary = (unet_preds > threshold).astype(np.uint8)
segnet_preds_binary = (segnet_preds > threshold).astype(np.uint8)
pspnet_preds_binary = (pspnet_preds > threshold).astype(np.uint8)
effnet_fpn_preds_binary = (effnet_fpn_preds > threshold).astype(np.uint8)
hrformer_preds_binary = (hrformer_preds > threshold).astype(np.uint8)

# Calculating evaluation metrics
def calculate_metrics(true_masks, predicted_masks):
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(len(true_masks)):
        true_mask = true_masks[i].flatten()
        pred_mask = predicted_masks[i].flatten()

        # Converting predictions to binary
        pred_mask = np.where(pred_mask > 0.5, 1, 0)

        # Converting ground truth to binary
        true_mask = np.where(true_mask > 0.5, 1, 0)

        iou = jaccard_score(true_mask, pred_mask, average='binary')
        precision = precision_score(true_mask, pred_mask, average='binary')
        recall = recall_score(true_mask, pred_mask, average='binary')
        f1 = f1_score(true_mask, pred_mask, average='binary')

        iou_scores.append(iou)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return {
        "iou": np.mean(iou_scores),
        "precision": np.mean(precision_scores),
        "recall": np.mean(recall_scores),
        "f1": np.mean(f1_scores)
    }

# Metrics calculation with binary predictions
unet_metrics = calculate_metrics(ground_truth_resized, unet_preds_binary)
segnet_metrics = calculate_metrics(ground_truth_resized, segnet_preds_binary)
pspnet_metrics = calculate_metrics(ground_truth_resized, pspnet_preds_binary)
effnet_fpn_metrics = calculate_metrics(ground_truth_resized, effnet_fpn_preds_binary)
hrformer_metrics = calculate_metrics(ground_truth_resized, hrformer_preds_binary)

# Visualizing evalaution metrics for different models

# All the evaluation metrics are in binary format for convenience. The bar plots
# assists to evaluate the models.

# Preparing data for bar plots
models = ['UNet', 'SegNet', 'PSPNet', 'EffNet + FPN', 'HRFormer']
iou_scores = [unet_metrics['iou'], segnet_metrics['iou'], pspnet_metrics['iou'], effnet_fpn_metrics['iou'], hrformer_metrics['iou']]
precision_scores = [unet_metrics['precision'], segnet_metrics['precision'], pspnet_metrics['precision'], effnet_fpn_metrics['precision'], hrformer_metrics['precision']]
recall_scores = [unet_metrics['recall'], segnet_metrics['recall'], pspnet_metrics['recall'], effnet_fpn_metrics['recall'], hrformer_metrics['recall']]
f1_scores = [unet_metrics['f1'], segnet_metrics['f1'], pspnet_metrics['f1'], effnet_fpn_metrics['f1'], hrformer_metrics['f1']]

# Plotting IoU Comparison
plt.figure(figsize=(10, 6))
plt.bar(models, iou_scores, color='skyblue')
plt.title('IoU Comparison Across Models')
plt.ylabel('IoU')
plt.show()

# Plotting Precision Comparison
plt.figure(figsize=(10, 6))
plt.bar(models, precision_scores, color='lightgreen')
plt.title('Precision Comparison Across Models')
plt.ylabel('Precision')
plt.show()

# Plotting Recall Comparison
plt.figure(figsize=(10, 6))
plt.bar(models, recall_scores, color='salmon')
plt.title('Recall Comparison Across Models')
plt.ylabel('Recall')
plt.show()

# Plotting F1-Score Comparison
plt.figure(figsize=(10, 6))
plt.bar(models, f1_scores, color='orchid')
plt.title('F1-Score Comparison Across Models')
plt.ylabel('F1-Score')
plt.show()
