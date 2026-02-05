"""
run_on_repo_images.py

Generate coarse masks for images named img1.jpg..img5.jpg (or all .jpg files in the repo root),
then run the AnnotationQualityReport to create an HTML report and a one-page summary.
"""
import os
import cv2
import numpy as np
from annotation_quality_checker import AnnotationQualityReport

ROOT = os.path.dirname(__file__)
IM_NAMES = [f'img{i}.jpg' for i in range(1, 6)]
IM_DIR = os.path.join(ROOT, 'repo_images')
MSK_DIR = os.path.join(ROOT, 'repo_masks')
os.makedirs(IM_DIR, exist_ok=True)
os.makedirs(MSK_DIR, exist_ok=True)

K = 3  # number of color clusters for coarse segmentation

def generate_coarse_mask(img, k=3):
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    Z = lab.reshape((-1, 3)).astype(np.float32)

    # criteria and run kmeans
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape((h, w)).astype(np.uint8)

    # Fast smoothing to reduce speckles
    labels = cv2.medianBlur(labels, 5)

    # Cleanup small components per-label by replacing them with the majority neighbor label
    for c in range(k):
        comp = (labels == c).astype(np.uint8)
        nb = cv2.connectedComponentsWithStats(comp, connectivity=8)
        num = nb[0]
        stats = nb[2]
        labels_cc = nb[1]
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 100:
                left = int(stats[i, cv2.CC_STAT_LEFT])
                top = int(stats[i, cv2.CC_STAT_TOP])
                width = int(stats[i, cv2.CC_STAT_WIDTH])
                height = int(stats[i, cv2.CC_STAT_HEIGHT])
                x0 = max(0, left - 2)
                y0 = max(0, top - 2)
                x1 = min(w, left + width + 2)
                y1 = min(h, top + height + 2)
                region = labels[y0:y1, x0:x1].ravel()
                mask_cc = (labels_cc[y0:y1, x0:x1].ravel() == i)
                if mask_cc.sum() == region.size:
                    continue
                region = region[~mask_cc]
                if region.size == 0:
                    continue
                majority = int(np.bincount(region).argmax())
                labels[labels_cc == i] = majority

    # Final smoothing
    labels = cv2.medianBlur(labels, 3)
    return labels


def collect_images_and_generate_masks():
    found = []
    for name in IM_NAMES:
        p = os.path.join(ROOT, name)
        if os.path.exists(p):
            found.append(p)
    # fallback: include all jpgs in ROOT if IMG names not found
    if not found:
        for f in os.listdir(ROOT):
            if f.lower().endswith('.jpg'):
                found.append(os.path.join(ROOT, f))

    if not found:
        print('No images found in repository root.')
        return []

    pairs = []
    for ipath in found:
        img = cv2.imread(ipath)
        if img is None:
            continue
        base = os.path.splitext(os.path.basename(ipath))[0]
        # copy image to IM_DIR for analysis
        dst_img = os.path.join(IM_DIR, base + '.png')
        cv2.imwrite(dst_img, img)
        m = generate_coarse_mask(img, k=K)
        dst_m = os.path.join(MSK_DIR, base + '.png')
        # Save label mask as single-channel PNG
        cv2.imwrite(dst_m, m)
        pairs.append((dst_img, dst_m))
        print('Generated mask for', ipath, '->', dst_m)

    return pairs


if __name__ == '__main__':
    pairs = collect_images_and_generate_masks()
    if not pairs:
        print('No pairs to analyze. Exiting.')
        raise SystemExit(1)

    report = AnnotationQualityReport(IM_DIR, MSK_DIR)
    stats = report.analyze_dataset()
    print('Dataset stats:', stats)
    html_path = os.path.join(ROOT, 'annotation_report_repo_images.html')
    report.generate_html_report(html_path)
    print('HTML report saved to', html_path)

    # Write a short summary
    summary = []
    summary.append('# One-page summary: QA on repo images')
    summary.append('')
    summary.append('* Average boundary confidence: %.3f' % stats['avg_boundary_confidence'])
    summary.append('* Average small regions per image: %.2f' % stats['avg_small_regions'])
    summary.append('* Average color-bleed confidence: %.3f' % stats['avg_bleed_confidence'])
    summary.append('')
    summary.append('Recommendations:')
    summary.append('* Inspect low-confidence boundary cases and re-annotate if needed.')
    summary.append('* Remove tiny islands or mark them as ignored when appropriate.')
    with open(os.path.join(ROOT, 'summary_repo_images.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary))
    print('Summary written to summary_repo_images.md')
