import os
import cv2
import numpy as np
from tensorflow.keras.datasets import cifar10

# Classes we want
SELECTED_CLASSES = {
    0: "airplane",
    1: "automobile",
    2: "bird",
    3: "cat",
    5: "dog"
}

IMAGES_PER_CLASS = 20
OUTPUT_DIR = "cifar_subset"


def create_cifar_subset():
    print("📥 Downloading CIFAR-10 dataset...")
    (X_train, y_train), _ = cifar10.load_data()

    y_train = y_train.flatten()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    class_count = {cls: 0 for cls in SELECTED_CLASSES.values()}

    print("📁 Creating dataset folders...")

    for img, label in zip(X_train, y_train):
        if label in SELECTED_CLASSES:
            class_name = SELECTED_CLASSES[label]

            if class_count[class_name] < IMAGES_PER_CLASS:
                class_dir = os.path.join(OUTPUT_DIR, class_name)
                os.makedirs(class_dir, exist_ok=True)

                img_path = os.path.join(
                    class_dir, f"img_{class_count[class_name]}.jpg"
                )

                cv2.imwrite(img_path, img)
                class_count[class_name] += 1

        # Stop when all classes are filled
        if all(count == IMAGES_PER_CLASS for count in class_count.values()):
            break

    print("✅ Dataset created successfully!\n")
    for cls, count in class_count.items():
        print(f"{cls}: {count} images")


if __name__ == "__main__":
    create_cifar_subset()
