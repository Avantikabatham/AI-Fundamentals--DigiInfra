# Augmentation Report

This report summarizes the augmentation checks for 5 image-mask pairs. Augmentations used: flips, rotations, crops, color jitter, gaussian noise, elastic deformation.

## Jensen–Shannon distance

- Jensen–Shannon distance between original and augmented class distributions: **0.176806**

A small JSD indicates distributions remain similar after augmentation. 

## Top-20 class counts (see figure)

![orig_vs_aug_top20](orig_vs_aug_top20.png)

## Observations and notes

- Visual checks (saved in outputs/) show masks align with images for geometric transforms.
- Most class counts scaled approximately by the number of augmentations (ratio ~3.7–4.0 for many classes).
- Small classes vary more due to cropping and stochastic transforms.

## Files generated

- Comparison plot: outputs\report\orig_vs_aug_top20.png
- Pair augmentation grids: outputs/pair_1_augmentations.png ... pair_5_augmentations.png
- Notebook: augmentation_analysis.ipynb

---
