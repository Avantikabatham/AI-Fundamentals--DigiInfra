# Annotation Quality Checker

This repository implements a lightweight segmentation annotation QA tool.

Files:
- `annotation_quality_checker.py`: core analysis functions and `AnnotationQualityReport` class
- `sample_run.py`: creates a small synthetic dataset (with intentional errors), runs analysis, and generates `annotation_report.html` and `summary.md`

Requirements:
- Python 3.8+
- numpy, opencv-python, scikit-image, scipy, matplotlib

Quick start:
1. Create a virtualenv and install requirements: `pip install -r requirements.txt`
2. Run: `python sample_run.py`
3. Open `annotation_report.html` in a browser and read `summary.md` for a 1-page summary.
