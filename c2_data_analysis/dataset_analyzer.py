import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# CONFIG
# ==============================
MASK_FOLDER = r"D:\Desktop\New folder (2)\your-github-repo\c2_data_analysis\masks"
NUM_CLASSES = 10          # apne dataset ke hisaab se
SMALL_OBJECT_THRESHOLD = 32


# ==============================
# 1. LOAD MASK SAFELY
# ==============================
def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return mask.astype(np.int32)


# ==============================
# 2. CLASS DISTRIBUTION
# ==============================
def calculate_class_distribution(mask_folder):
    class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    total_pixels = 0

    for file in os.listdir(mask_folder):
        if not file.endswith(".png"):
            continue

        mask = load_mask(os.path.join(mask_folder, file))
        if mask is None:
            continue

        total_pixels += mask.size
        for c in range(NUM_CLASSES):
            class_counts[c] += np.sum(mask == c)

    return {c: (class_counts[c] / total_pixels) * 100 for c in range(NUM_CLASSES)}


# ==============================
# 3. CLASS IMBALANCE
# ==============================
def find_class_imbalance_ratio(mask_folder):
    dist = calculate_class_distribution(mask_folder)
    non_zero = [v for v in dist.values() if v > 0]
    return max(non_zero) / min(non_zero) if non_zero else 0


# ==============================
# 4. MEAN OBJECT SIZE
# ==============================
def calculate_mean_object_size(mask_folder, class_id):
    sizes = []

    for file in os.listdir(mask_folder):
        if not file.endswith(".png"):
            continue

        mask = load_mask(os.path.join(mask_folder, file))
        if mask is None:
            continue

        binary = (mask == class_id).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary)

        for i in range(1, num_labels):
            sizes.append(stats[i, cv2.CC_STAT_AREA])

    return np.mean(sizes) if sizes else 0


# ==============================
# 5. SMALL OBJECT DETECTION
# ==============================
def detect_small_objects(mask_folder, threshold=32):
    result = []

    for file in os.listdir(mask_folder):
        if not file.endswith(".png"):
            continue

        mask = load_mask(os.path.join(mask_folder, file))
        if mask is None:
            continue

        for c in range(NUM_CLASSES):
            binary = (mask == c).astype(np.uint8)
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary)

            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] < threshold:
                    result.append(file)
                    break

    return list(set(result))


# ==============================
# 6. CO-OCCURRENCE MATRIX
# ==============================
def create_class_cooccurrence_matrix(mask_folder):
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int32)

    for file in os.listdir(mask_folder):
        if not file.endswith(".png"):
            continue

        mask = load_mask(os.path.join(mask_folder, file))
        if mask is None:
            continue

        present = np.unique(mask)

        for i in present:
            for j in present:
                if i < NUM_CLASSES and j < NUM_CLASSES:
                    matrix[i, j] += 1

    return matrix


# ==============================
# 7. VISUALIZATION
# ==============================
def plot_class_distribution(dist):
    plt.figure(figsize=(8, 4))
    plt.bar(dist.keys(), dist.values())
    plt.xlabel("Class ID")
    plt.ylabel("Pixel Percentage")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.show()


def plot_heatmap(matrix):
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix)
    plt.colorbar(label="Co-occurrence Count")
    plt.xlabel("Class ID")
    plt.ylabel("Class ID")
    plt.title("Class Co-occurrence Heatmap")
    plt.xticks(range(NUM_CLASSES))
    plt.yticks(range(NUM_CLASSES))
    plt.tight_layout()
    plt.show()


# ==============================
# 8. MAIN
# ==============================
if __name__ == "__main__":

    print("🔍 Running Dataset Analysis...\n")

    dist = calculate_class_distribution(MASK_FOLDER)
    print("Class Distribution:")
    for k, v in dist.items():
        print(f"Class {k}: {v:.2f}%")

    print("\nClass Imbalance Ratio:", find_class_imbalance_ratio(MASK_FOLDER))

    print("\nMean Object Size:")
    for c in range(NUM_CLASSES):
        print(f"Class {c}: {calculate_mean_object_size(MASK_FOLDER, c):.2f} pixels")

    small = detect_small_objects(MASK_FOLDER, SMALL_OBJECT_THRESHOLD)
    print(f"\nMasks with small objects (<{SMALL_OBJECT_THRESHOLD}px):")
    print(small)

    co_matrix = create_class_cooccurrence_matrix(MASK_FOLDER)
    print("\nCo-occurrence Matrix:\n", co_matrix)

    # PLOTS
    plot_class_distribution(dist)
    plot_heatmap(co_matrix)

    print("\n✅ DONE — Ready for submission!")
