import numpy as np
import matplotlib.pyplot as plt


# -------------------------------
# Confusion Matrix
# -------------------------------
def calculate_confusion_matrix(y_true, y_pred, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1

    return matrix


# -------------------------------
# IoU
# -------------------------------
def calculate_iou(mask_true, mask_pred, class_id):
    intersection = np.logical_and(mask_true == class_id,
                                  mask_pred == class_id).sum()

    union = np.logical_or(mask_true == class_id,
                           mask_pred == class_id).sum()

    if union == 0:
        return 0.0

    return intersection / union


# -------------------------------
# Dice Coefficient
# -------------------------------
def calculate_dice_coefficient(mask_true, mask_pred, class_id):
    intersection = np.logical_and(mask_true == class_id,
                                  mask_pred == class_id).sum()

    total = (mask_true == class_id).sum() + (mask_pred == class_id).sum()

    if total == 0:
        return 0.0

    return 2 * intersection / total


# -------------------------------
# Mean IoU
# -------------------------------
def calculate_mean_iou(mask_true, mask_pred, num_classes):
    ious = []

    for cls in range(num_classes):
        iou = calculate_iou(mask_true, mask_pred, cls)
        ious.append(iou)

    return np.mean(ious)


# -------------------------------
# Precision, Recall, F1
# -------------------------------
def precision_recall_f1(y_true, y_pred, class_id):
    tp = np.sum((y_true == class_id) & (y_pred == class_id))
    fp = np.sum((y_true != class_id) & (y_pred == class_id))
    fn = np.sum((y_true == class_id) & (y_pred != class_id))

    precision = tp / (tp + fp) if (tp + fp) != 0 else 0
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


# -------------------------------
# MAIN (Fake Data + Output)
# -------------------------------
if __name__ == "__main__":

    np.random.seed(42)

    num_classes = 4
    height, width = 6, 6

    # Fake segmentation masks
    mask_true = np.random.randint(0, num_classes, (height, width))
    mask_pred = np.random.randint(0, num_classes, (height, width))

    print("Ground Truth Mask:\n", mask_true)
    print("\nPredicted Mask:\n", mask_pred)

    # Flatten for classification metrics
    y_true = mask_true.flatten()
    y_pred = mask_pred.flatten()

    # Confusion Matrix
    cm = calculate_confusion_matrix(y_true, y_pred, num_classes)
    print("\nConfusion Matrix:\n", cm)

    # IoU & Dice per class
    for cls in range(num_classes):
        iou = calculate_iou(mask_true, mask_pred, cls)
        dice = calculate_dice_coefficient(mask_true, mask_pred, cls)
        precision, recall, f1 = precision_recall_f1(y_true, y_pred, cls)

        print(f"\nClass {cls}:")
        print(f"IoU = {iou:.3f}")
        print(f"Dice = {dice:.3f}")
        print(f"Precision = {precision:.3f}")
        print(f"Recall = {recall:.3f}")
        print(f"F1-score = {f1:.3f}")

    # Mean IoU
    miou = calculate_mean_iou(mask_true, mask_pred, num_classes)
    print("\nMean IoU (mIoU):", round(miou, 3))

    # -------------------------------
    # Confusion Matrix Heatmap
    # -------------------------------
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix Heatmap")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.colorbar()

    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, cm[i, j],
                     ha="center", va="center")

    plt.show()
# Challenge 2.3 metrics here
