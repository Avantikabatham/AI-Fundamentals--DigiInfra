"""
run_augmentations.py
Test script to run SegmentationAugmenter on dataset images and masks
"""
import os
# Use non-interactive backend so scripts run without GUI blocking
import matplotlib
matplotlib.use('Agg')
from seg_augmentation import SegmentationAugmenter, class_distribution
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), 'dataset')
IM_DIR = os.path.join(DATA_DIR, 'images')
MASK_DIR = os.path.join(DATA_DIR, 'masks_png')
OUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# find pairs
image_files = sorted([f for f in os.listdir(IM_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
mask_files = sorted([f for f in os.listdir(MASK_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

pairs = []
for im in image_files:
    base = os.path.splitext(im)[0]
    mname = base + '.png'
    if mname in mask_files:
        pairs.append((os.path.join(IM_DIR, im), os.path.join(MASK_DIR, mname)))

# require at least 5
pairs = pairs[:5]
if len(pairs) < 5:
    raise RuntimeError('Need at least 5 image-mask pairs in dataset/masks_png and dataset/images')

# aggregate distributions
orig_dist = {}
aug_dist = {}

for idx, (im_path, mask_path) in enumerate(pairs, start=1):
    print(f"Processing pair {idx}: {os.path.basename(im_path)}")
    img = Image.open(im_path).convert('RGB')
    mask = Image.open(mask_path)
    aug = SegmentationAugmenter(img, mask)

    # compute original distribution
    d = class_distribution(aug.mask)
    for k, v in d.items():
        orig_dist[k] = orig_dist.get(k, 0) + v

    # generate augmentations
    augmented = aug.augment_batch(n_augmentations=4, crop_size=(aug.h, aug.w))

    # compute augmented distributions
    for a_img, a_mask in augmented:
        d2 = class_distribution(a_mask)
        for k, v in d2.items():
            aug_dist[k] = aug_dist.get(k, 0) + v

    # visualize and save
    save_path = os.path.join(OUT_DIR, f'pair_{idx}_augmentations.png')
    aug.visualize_augmentations(augmented_list=augmented, save_path=save_path)
    print(f"Saved visualization to {save_path}")

# compare distributions
print('\nClass distribution summary (original across 5 pairs):')
for k in sorted(orig_dist.keys()):
    print(f"Class {int(k)}: {orig_dist[k]}")

print('\nClass distribution summary (augmented x4 each):')
for k in sorted(aug_dist.keys()):
    print(f"Class {int(k)}: {aug_dist[k]}")

# simple ratio check
print('\nRelative change (augmented / original):')
for k in sorted(set(list(orig_dist.keys()) + list(aug_dist.keys()))):
    o = orig_dist.get(k, 0)
    a = aug_dist.get(k, 0)
    ratio = (a / o) if (o > 0) else float('inf')
    print(f"Class {int(k)}: ratio {ratio:.2f}")

print('\nDone.')
