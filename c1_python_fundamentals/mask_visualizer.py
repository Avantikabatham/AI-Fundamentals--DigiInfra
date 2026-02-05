import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Update these absolute paths
# -----------------------------
images_folder = r"D:\Desktop\New folder\c1\images"
masks_folder = r"D:\Desktop\New folder\c1\masks"
output_folder = r"D:\Desktop\New folder\c1\overlay_masks"
num_classes = 10
alpha = 0.5
# -----------------------------

# Folder checks
if not os.path.exists(images_folder):
    raise FileNotFoundError(f"Images folder not found: {images_folder}")
if not os.path.exists(masks_folder):
    raise FileNotFoundError(f"Masks folder not found: {masks_folder}")
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# -----------------------------
# Function to colorize mask
# -----------------------------
def visualize_segmentation_mask(mask, num_classes):
    colors = np.array([
        [0, 0, 0],
        [128, 64, 128],
        [244, 35, 232],
        [70, 70, 70],
        [102, 102, 156],
        [190, 153, 153],
        [153, 153, 153],
        [250, 170, 30],
        [220, 220, 0],
        [107, 142, 35],
    ], dtype=np.uint8)
    if num_classes > len(colors):
        extra_colors = np.random.randint(0, 255, size=(num_classes - len(colors), 3), dtype=np.uint8)
        colors = np.vstack([colors, extra_colors])

    h, w = mask.shape
    rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(num_classes):
        rgb_image[mask == c] = colors[c]
    return rgb_image

# -----------------------------
# Overlay function
# -----------------------------
def overlay_mask(image, color_mask, alpha=0.5):
    # Resize mask to match image
    if (image.shape[0] != color_mask.shape[0]) or (image.shape[1] != color_mask.shape[1]):
        color_mask = cv2.resize(color_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    # Ensure image is 3-channel RGB
    if len(image.shape) != 3 or image.shape[2] != 3:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(image, 1-alpha, color_mask, alpha, 0)
    return overlay

# -----------------------------
# Get image & mask files
# -----------------------------
image_files = sorted([f for f in os.listdir(images_folder) if f.lower().endswith((".jpg", ".png"))])
mask_files = sorted([f for f in os.listdir(masks_folder) if f.lower().endswith((".jpg", ".png"))])

if not image_files:
    raise FileNotFoundError(f"No images found in folder: {images_folder}")
if not mask_files:
    raise FileNotFoundError(f"No masks found in folder: {masks_folder}")

# -----------------------------
# Process images
# -----------------------------
for img_file, mask_file in zip(image_files, mask_files):
    # Load image
    img_path = os.path.join(images_folder, img_file)
    image = cv2.imread(img_path)
    if image is None:
        print(f"Cannot read image {img_file}, skipping...")
        continue
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Load mask
    mask_path = os.path.join(masks_folder, mask_file)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Cannot read mask {mask_file}, skipping...")
        continue

    # Colorize mask
    color_mask = visualize_segmentation_mask(mask, num_classes)

    # Overlay
    overlay_image = overlay_mask(image, color_mask, alpha=alpha)

    # Show side by side
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.title("Original Image")
    plt.imshow(image)
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.title("Overlay Mask")
    plt.imshow(overlay_image)
    plt.axis("off")
    plt.show()

    # Save overlay
    save_path = os.path.join(output_folder, img_file)
    overlay_bgr = cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, overlay_bgr)
    print(f"Saved overlay: {save_path}")

print("✅ All done! Overlay images saved in:", output_folder)
