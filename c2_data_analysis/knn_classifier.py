import os
import cv2
import numpy as np
from collections import Counter


class ImageKNNClassifier:
    def __init__(self, k=5):
        """Initialize with k neighbors"""
        self.k = k

    def fit(self, X_train, y_train):
        """Store training data"""
        self.X_train = X_train
        self.y_train = y_train

    def euclidean_distance(self, img1, img2):
        """Calculate Euclidean distance"""
        return np.sqrt(np.sum((img1 - img2) ** 2))

    def predict_single(self, image):
        distances = []

        for i in range(len(self.X_train)):
            dist = self.euclidean_distance(image, self.X_train[i])
            distances.append((dist, self.y_train[i]))

        distances.sort(key=lambda x: x[0])
        k_nearest = distances[:self.k]

        labels = [label for _, label in k_nearest]
        return Counter(labels).most_common(1)[0][0]

    def predict(self, X_test):
        return np.array([self.predict_single(img) for img in X_test])

    def calculate_accuracy(self, X_test, y_test):
        preds = self.predict(X_test)
        return np.mean(preds == y_test)


# ---------- DATASET LOADER ----------

def load_dataset(dataset_path, img_size=(32, 32)):
    X, y = [], []

    class_names = sorted(os.listdir(dataset_path))
    label_map = {name: idx for idx, name in enumerate(class_names)}

    for class_name in class_names:
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_path):
            continue

        for file in os.listdir(class_path):
            img_path = os.path.join(class_path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, img_size)
            img = img / 255.0
            img = img.flatten()

            X.append(img)
            y.append(label_map[class_name])

    return np.array(X), np.array(y), label_map


# ---------- RUN ----------

if __name__ == "__main__":
    print("📥 Loading images...")
    X, y, label_map = load_dataset(r"D:\Desktop\New folder\C2\cifar_subset")

    # 🔑 SHUFFLE DATA
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]

    print("Classes:", label_map)
    print("Total images:", len(X))

    # Train-test split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    knn = ImageKNNClassifier(k=5)
    knn.fit(X_train, y_train)

    accuracy = knn.calculate_accuracy(X_test, y_test)
    print("🎯 Accuracy:", round(accuracy * 100, 2), "%")

# Challenge 2.2 k-NN classifier here
