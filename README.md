# AI Fundamentals Challenge – DigiInfra Internship

## Name and Details
- **Name:** Avantika 
- **Internship:** DigiInfra  
- **Project Title:** Semantic Segmentation Pipeline & Annotation Quality Analysis  
- **Tech Stack:** Python, NumPy, OpenCV, Matplotlib, SciPy  

---

## Summary
This repository contains my end-of-internship challenge for DigiInfra.  
The project focuses on understanding what happens **after semantic segmentation annotations** are created.

I built a complete pipeline that includes:
- Core Python problem-solving
- Image processing fundamentals
- Dataset analysis and ML evaluation metrics
- A semantic segmentation augmentation pipeline
- An annotation quality analysis system with an HTML report

The goal was to connect **annotation work** with **model readiness and quality assurance**.

---

## Task Progress

### Challenge 1: Python Fundamentals & Image Processing
**What I built**
- Matrix multiplication, spiral traversal, and image rotation without NumPy
- Manual RGB → Grayscale conversion
- Custom convolution kernels (edge detection, blur, sharpen)
- Image pyramids for multi-scale analysis

**Key learnings**
- How low-level operations work behind high-level libraries
- How convolution forms the foundation of CNNs

**Challenges faced**
- Handling indexing and boundary conditions
- Writing efficient logic without NumPy shortcuts

**Interesting discoveries**
- Image transformations are just mathematical operations on arrays

---

### Challenge 2: Data Processing & ML Fundamentals
**What I built**
- Dataset statistics: class distribution, object sizes, imbalance detection
- k-Nearest Neighbors (k-NN) image classifier from scratch
- Evaluation metrics: Confusion Matrix, IoU, Dice, Precision, Recall, F1
- Visualizations using bar charts and heatmaps

**Key learnings**
- Why dataset balance is critical
- How evaluation metrics actually calculate performance

**Challenges faced**
- Handling multi-class segmentation metrics correctly

**Interesting discoveries**
- Even simple classifiers depend heavily on data quality

---

### Challenge 3: Segmentation Data Augmentation
**What I built**
- A `SegmentationAugmenter` class supporting:
  - Flip, rotation, crop
  - Color jitter and Gaussian noise
  - Elastic deformation
- Ensured **image and mask are always augmented identically**
- Visualization of original vs augmented samples

**Key learnings**
- Augmentation is essential for robust segmentation models
- Masks must always use nearest-neighbor interpolation

**Challenges faced**
- Preventing mask distortion during rotation and deformation

**Interesting discoveries**
- Small misalignment in masks can completely break training

---

### Challenge 4: Annotation Quality Analyzer
**What I built**
- Detection of:
  - Jagged or inconsistent boundaries
  - Small isolated annotation regions
  - Class confidence heatmaps
- Dataset-level quality statistics
- Auto-generated HTML quality report

**Key learnings**
- Annotation quality directly impacts model performance
- Visual QA is as important as numerical metrics

**Challenges faced**
- Designing rules that detect errors without false positives

**Interesting discoveries**
- Confidence maps quickly reveal annotation mistakes

---

## Key Takeaways

### 1. Python Programming
- Writing clean, modular, and reusable code
- Handling files, folders, and data pipelines

### 2. Image Processing
- Convolutions, transformations, edge detection
- Multi-scale representations and distortions

### 3. Machine Learning Fundamentals
- Dataset analysis before training
- Importance of evaluation metrics
- Role of augmentation in generalization

### 4. Annotation Quality
- How annotation errors affect models
- Why QA tools are necessary in real projects

---

## Questions & Reflections
- **Hardest part:** Elastic deformation while preserving mask correctness  
- **Most surprising:** Small annotation errors have a huge impact  
- **Relation to annotation work:**  
  This project shows how my annotations directly affect training quality  
- **What I want to learn next:**  
  Deep learning segmentation models (U-Net, DeepLab) and active learning

---

## Code Highlights

### 1. Segmentation Augmentation

def elastic_deformation(self, alpha=20, sigma=3):
    # Applies realistic distortions to image and mask



2. Annotation Confidence Map

def calculate_annotation_confidence_map(mask):
    # Generates per-pixel confidence heatmap


Highlights unreliable annotation regions visually.



3. Evaluation Metrics

 def calculate_mean_iou(mask_true, mask_pred, num_classes):


Implements the industry-standard segmentation metric from scratch.

Final Note

This challenge helped me bridge the gap between annotation work and
machine learning model readiness, giving me a deeper understanding of
real-world AI pipelines.

