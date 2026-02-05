# Challenge 1.2 functions here
"""
Challenge 1.2: Image Processing Basics
Using OpenCV and NumPy
"""

import os
import cv2
import numpy as np


def manual_rgb_to_grayscale(image):
    """
    Convert RGB to grayscale using the weighted formula:
    Gray = 0.299*R + 0.587*G + 0.114*B

    Do NOT use cv2.cvtColor()
    """

    # Ensure image is in RGB format
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Input must be an RGB image")

    # Separate channels
    R = image[:, :, 0]
    G = image[:, :, 1]
    B = image[:, :, 2]

    # Apply formula
    gray = 0.299 * R + 0.587 * G + 0.114 * B

    # Convert to uint8
    gray = gray.astype(np.uint8)

    return gray


def apply_custom_kernel(image, kernel):
    """
    Apply a custom convolution kernel to an image manually.
    """

    image = image.astype(np.float32)
    kernel = np.array(kernel, dtype=np.float32)

    kernel_height, kernel_width = kernel.shape
    pad_h = kernel_height // 2
    pad_w = kernel_width // 2

    # Pad image with zeros
    padded_image = np.pad(
        image,
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode='constant'
    )

    output = np.zeros_like(image)

    # Convolution operation
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i+kernel_height, j:j+kernel_width]
            output[i, j] = np.sum(region * kernel)

    # Clip values to valid range
    output = np.clip(output, 0, 255)

    return output.astype(np.uint8)


def create_image_pyramid(image, levels=4):
    """
    Create an image pyramid (multi-scale representation).
    Each level is half the size of the previous.
    """

    pyramid = [image]
    current_image = image

    for _ in range(1, levels):
        height = current_image.shape[0] // 2
        width = current_image.shape[1] // 2

        if height == 0 or width == 0:
            break

        current_image = cv2.resize(
            current_image,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        pyramid.append(current_image)

    return pyramid


# ---------- rest of your functions stay SAME ----------


if __name__ == "__main__":

    # Absolute path (THIS IS THE KEY FIX)
    img_path = r"D:\Desktop\New folder\c1\sample.jpg"

    print("Trying to read:", img_path)

    img = cv2.imread(img_path)

    if img is None:
        print("❌ Image not loaded. Check path or file format.")
        exit()

    print("✅ Image loaded successfully:", img.shape)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gray = manual_rgb_to_grayscale(img)
    cv2.imwrite("gray.jpg", gray)

    edge_kernel = [[-1,-1,-1], [-1,8,-1], [-1,-1,-1]]
    edges = apply_custom_kernel(gray, edge_kernel)
    cv2.imwrite("edges.jpg", edges)

    pyramid = create_image_pyramid(img, levels=4)
    for i, p in enumerate(pyramid):
        cv2.imwrite(f"pyramid_{i}.jpg", cv2.cvtColor(p, cv2.COLOR_RGB2BGR))

    print("🎉 All outputs generated successfully")