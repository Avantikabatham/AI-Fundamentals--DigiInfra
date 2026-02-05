"""
sample_run.py

Creates a small synthetic dataset with intentional annotation mistakes and runs the AnnotationQualityReport
"""
import os
import cv2
import numpy as np
from annotation_quality_checker import AnnotationQualityReport

OUT_DIR = os.path.join(os.path.dirname(__file__), 'sample_dataset')
IM_DIR = os.path.join(OUT_DIR, 'images')
MSK_DIR = os.path.join(OUT_DIR, 'masks')
os.makedirs(IM_DIR, exist_ok=True)
os.makedirs(MSK_DIR, exist_ok=True)

# Create a few synthetic images
H, W = 256, 256

def draw_scene(i):
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    mask = np.zeros((H, W), dtype=np.uint8)

    # add a big colored circle (class 1)
    cv2.circle(img, (80, 120), 60, (200, 180, 40), -1)
    cv2.circle(mask, (80, 120), 60, 1, -1)

    # add rectangle (class 2) with jagged border for some samples
    if i % 2 == 0:
        # jagged rectangle
        pts = np.array([[140, 40], [220, 50], [210, 110], [150, 130], [145, 95]])
        cv2.fillPoly(img, [pts], (40, 180, 120))
        cv2.fillPoly(mask, [pts], 2)
    else:
        cv2.rectangle(img, (140, 40), (220, 130), (40, 180, 120), -1)
        cv2.rectangle(mask, (140, 40), (220, 130), 2, -1)

    # tiny isolated speckles: add small islands
    if i % 3 == 0:
        for x in range(3):
            cx = np.random.randint(0, W)
            cy = np.random.randint(0, H)
            cv2.circle(mask, (cx, cy), 2, 2, -1)

    # color bleed: extend class 1 slightly into background
    if i % 4 == 0:
        cv2.circle(mask, (80, 190), 10, 1, -1)

    # add texture
    noise = (np.random.randn(H, W, 3) * 8).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return noisy, mask

for i in range(6):
    img, mask = draw_scene(i)
    cv2.imwrite(os.path.join(IM_DIR, f'{i:03d}.png'), img)
    # Save mask as PNG single-channel
    cv2.imwrite(os.path.join(MSK_DIR, f'{i:03d}.png'), mask)

# Run analysis
report = AnnotationQualityReport(IM_DIR, MSK_DIR)
stats = report.analyze_dataset()
print('Dataset stats:', stats)
html_path = os.path.join(os.path.dirname(__file__), 'annotation_report.html')
report.generate_html_report(html_path)
print('HTML report saved to', html_path)

# Write a simple one-page summary
summary = []
summary.append('# One-page summary: Annotation QA on synthetic dataset')
summary.append('\n')
summary.append('Findings:')
summary.append('* Average boundary confidence: %.3f' % stats['avg_boundary_confidence'])
summary.append('* Average small regions per image: %.2f' % stats['avg_small_regions'])
summary.append('* Average color-bleed confidence: %.3f' % stats['avg_bleed_confidence'])
summary.append('\nRecommendations:')
summary.append('* Re-annotate images with low boundary confidence (look for jagged boundaries and misaligned masks).')
summary.append('* Remove tiny islands or mark them as ignored if they are annotation artifacts.')
summary.append('* Check mask boundaries against image gradients to reduce color bleed errors.')
with open(os.path.join(os.path.dirname(__file__), 'summary.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(summary))

print('Summary written to summary.md')
