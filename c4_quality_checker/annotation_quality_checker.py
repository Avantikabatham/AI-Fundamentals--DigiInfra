"""
annotation_quality_checker.py

Tools for analyzing semantic segmentation annotation quality.
"""
from typing import List, Tuple, Dict
import os
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import measure, filters, morphology, color
import matplotlib.pyplot as plt
import base64
from io import BytesIO


def _to_uint8(img):
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img
    img = (255 * (img - img.min()) / (img.max() - img.min() + 1e-12)).astype(np.uint8)
    return img


def detect_inconsistent_boundaries(mask: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Find regions where class boundaries are suspiciously jagged.
    Returns (confidence_score, visualization) where higher score = more consistent (0-1).
    Visualization is an RGB image highlighting suspect boundaries in red.
    """
    # Expect mask of shape (H,W) integer labels
    H, W = mask.shape[:2]
    edges = np.zeros((H, W), dtype=np.uint8)

    # Compute boundaries per class using binary edges and Canny
    for lbl in np.unique(mask):
        if lbl == 0:
            # treat 0 as background optionally; still consider
            pass
        binm = (mask == lbl).astype(np.uint8) * 255
        if binm.sum() == 0:
            continue
        # Use Canny on smoothed mask to get boundary
        blurred = cv2.GaussianBlur(binm, (5, 5), 0)
        c = cv2.Canny(blurred, 50, 150)
        edges = np.maximum(edges, c)

    # Find contours of the mask boundaries
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    jaggy_scores = []
    vis = cv2.cvtColor(_to_uint8(mask % 255), cv2.COLOR_GRAY2BGR)
    vis[:] = (200, 200, 200)  # neutral background

    for cnt in contours:
        if len(cnt) < 20:
            continue
        cnt = cnt[:, 0, :].astype(np.float32)
        # Polygonal approx: compute simplified length vs original length
        peri = cv2.arcLength(cnt.reshape(-1, 1, 2), True)
        approx = cv2.approxPolyDP(cnt.reshape(-1, 1, 2), epsilon=0.02 * peri, closed=True)
        approx = approx[:, 0, :]
        approx_peri = cv2.arcLength(approx.reshape(-1, 1, 2), True)
        # jaggedness ratio: larger when original much longer than approx
        ratio = 1.0 - (approx_peri / (peri + 1e-8))
        jaggy_scores.append(ratio)

        # Mark suspect if ratio is large
        if ratio > 0.12:
            cv2.drawContours(vis, [cnt.reshape(-1, 1, 2).astype(int)], -1, (0, 0, 255), 2)

    if len(jaggy_scores) == 0:
        score = 1.0
    else:
        mean_jag = float(np.mean(jaggy_scores))
        # map to confidence: smaller jag => higher confidence
        score = float(np.clip(1.0 - (mean_jag / 0.5), 0.0, 1.0))

    return score, vis


def find_small_isolated_regions(mask: np.ndarray, min_size: int = 10) -> List[Dict]:
    """
    Find tiny isolated regions by connected components smaller than min_size.
    Returns a list of dicts: {'label':label, 'area':area, 'bbox':(minr,minc,maxr,maxc), 'centroid':(r,c)}
    """
    results = []
    labels = measure.label(mask, connectivity=1)
    props = measure.regionprops(labels)

    for p in props:
        if p.area <= min_size:
            results.append({
                'label_region': int(labels[p.coords[0][0], p.coords[0][1]]),
                'area': int(p.area),
                'bbox': tuple(map(int, p.bbox)),
                'centroid': tuple(map(float, p.centroid))
            })
    return results


def detect_color_bleeding(image: np.ndarray, mask: np.ndarray, class_id: int) -> Tuple[float, np.ndarray]:
    """
    Check if a class mask extends beyond obvious image object boundaries.
    Approach: Compare boundary alignment with image gradient magnitude. If mask boundaries don't align with strong gradients -> suspect bleeding.
    Returns (confidence, visualization) where higher confidence = less bleeding.
    """
    img = _to_uint8(image)
    if img.ndim == 2:
        img_gray = img
    else:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    grad = np.sqrt(filters.sobel(img_gray.astype(float))**2)
    grad = grad / (grad.max() + 1e-12)

    binm = (mask == class_id).astype(np.uint8)
    if binm.sum() == 0:
        return 1.0, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # boundary pixels
    eroded = morphology.binary_erosion(binm)
    boundary = binm.astype(np.uint8) - eroded.astype(np.uint8)
    boundary = boundary > 0

    # Fraction of boundary coinciding with strong image gradients
    b_vals = grad[boundary]
    if b_vals.size == 0:
        frac = 0.0
    else:
        strong = b_vals > 0.2
        frac = strong.sum() / (b_vals.size + 1e-12)

    # Confidence: the more boundary aligns with image edges, the higher
    confidence = float(np.clip(frac, 0.0, 1.0))

    # Visualization: overlay boundary; red for weak-aligned, green for strong-aligned
    vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.uint8).copy()
    ys, xs = np.where(boundary)
    for y, x in zip(ys, xs):
        if grad[y, x] > 0.2:
            vis[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = (0, 255, 0)
        else:
            vis[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = (255, 0, 0)

    return confidence, vis


def calculate_annotation_confidence_map(mask: np.ndarray) -> np.ndarray:
    """
    Produce a per-pixel confidence map in [0,1].
    Heuristics:
    - Regions near jagged boundaries lower confidence
    - Tiny isolated regions lower confidence
    - Distance to region centroid (very far/outlier regions lower confidence)
    """
    H, W = mask.shape[:2]
    conf = np.ones((H, W), dtype=float)

    # 1) Boundary smoothness effect: compute distance to boundary and reduce near jagged boundaries
    _, vis = detect_inconsistent_boundaries(mask)
    gray_vis = cv2.cvtColor(_to_uint8(vis), cv2.COLOR_BGR2GRAY)
    bmask = gray_vis == 255
    # Distance transform; closer to boundary -> lower
    dist = ndi.distance_transform_edt(~bmask)
    distn = dist / (dist.max() + 1e-12)
    conf *= distn

    # 2) Small isolated regions: label and penalize small areas
    labels = measure.label(mask, connectivity=1)
    props = measure.regionprops(labels)
    for p in props:
        if p.area < 50:
            r0, c0, r1, c1 = p.bbox
            conf[r0:r1, c0:c1][labels[r0:r1, c0:c1] == p.label] *= 0.3

    # 3) Normalize to [0,1]
    conf = np.clip(conf, 0.0, 1.0)
    return conf


def compare_two_annotations(mask1: np.ndarray, mask2: np.ndarray) -> Dict:
    """
    Compare two annotations of same image. Return per-class IoU and overall agreement map.
    """
    classes = np.union1d(np.unique(mask1), np.unique(mask2))
    iou_per_class = {}
    for c in classes:
        m1 = (mask1 == c)
        m2 = (mask2 == c)
        inter = np.logical_and(m1, m2).sum()
        union = np.logical_or(m1, m2).sum()
        iou = float(inter / (union + 1e-12))
        iou_per_class[int(c)] = iou

    agreement = (mask1 == mask2).astype(np.uint8)
    overall = float(agreement.mean())

    return {'iou_per_class': iou_per_class, 'overall_agreement': overall, 'agreement_map': agreement}


class AnnotationQualityReport:
    """
    Analyze a dataset of images + masks and generate statistics and a simple HTML report.
    """

    def __init__(self, image_folder: str, mask_folder: str):
        self.image_folder = image_folder
        self.mask_folder = mask_folder
        self.samples = []  # list of (image_path, mask_path)
        self.results = []

        # find pairs by filename
        imgs = sorted([f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        for im in imgs:
            base = os.path.splitext(im)[0]
            # try mask with same base
            mpng = base + '.png'
            mpath = os.path.join(mask_folder, mpng)
            ipath = os.path.join(image_folder, im)
            if os.path.exists(mpath):
                self.samples.append((ipath, mpath))

    def analyze_dataset(self):
        stats = {'boundary_smoothness': [], 'small_regions_count': [], 'color_bleed_conf': []}
        for ipath, mpath in self.samples:
            img = cv2.imread(ipath)
            mask = cv2.imread(mpath, cv2.IMREAD_UNCHANGED)
            if mask is None:
                print('Skipping', mpath)
                continue

            if mask.ndim == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

            bconf, _ = detect_inconsistent_boundaries(mask)
            smalls = find_small_isolated_regions(mask, min_size=20)
            # Evaluate color bleed for each class present
            bleed_scores = []
            for c in np.unique(mask):
                if c == 0:
                    continue
                bc, _ = detect_color_bleeding(img, mask, int(c))
                bleed_scores.append(bc)
            bleed_mean = float(np.mean(bleed_scores)) if bleed_scores else 1.0

            self.results.append({'image': ipath, 'mask': mpath, 'boundary_confidence': bconf, 'small_regions': smalls, 'bleed_confidence': bleed_mean})
            stats['boundary_smoothness'].append(bconf)
            stats['small_regions_count'].append(len(smalls))
            stats['color_bleed_conf'].append(bleed_mean)

        # dataset stats
        self.dataset_stats = {
            'avg_boundary_confidence': float(np.mean(stats['boundary_smoothness'])) if stats['boundary_smoothness'] else 1.0,
            'avg_small_regions': float(np.mean(stats['small_regions_count'])) if stats['small_regions_count'] else 0.0,
            'avg_bleed_confidence': float(np.mean(stats['color_bleed_conf'])) if stats['color_bleed_conf'] else 1.0,
            'num_samples': len(self.results)
        }
        return self.dataset_stats

    def _img_to_base64(self, arr: np.ndarray, fmt='png') -> str:
        buf = BytesIO()
        plt.imsave(buf, arr, format=fmt)
        buf.seek(0)
        data = base64.b64encode(buf.read()).decode('utf-8')
        return 'data:image/%s;base64,%s' % (fmt, data)

    def generate_html_report(self, output_path: str):
        # build a simple HTML file
        stats = getattr(self, 'dataset_stats', None)
        if stats is None:
            self.analyze_dataset()
            stats = self.dataset_stats

        rows = []
        for r in self.results:
            img = cv2.imread(r['image'])
            mask = cv2.imread(r['mask'], cv2.IMREAD_UNCHANGED)
            if mask.ndim == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

            _, bvis = detect_inconsistent_boundaries(mask)
            cbvis = None
            # produce color bleed image for first class
            classes = [int(c) for c in np.unique(mask) if c != 0]
            if len(classes) > 0:
                _, cbvis = detect_color_bleeding(img, mask, classes[0])
            else:
                cbvis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            conf_map = calculate_annotation_confidence_map(mask)

            rows.append({
                'image_b64': self._img_to_base64(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                'mask_b64': self._img_to_base64(mask, fmt='png'),
                'boundary_b64': self._img_to_base64(bvis),
                'bleed_b64': self._img_to_base64(cbvis),
                'conf_b64': self._img_to_base64(conf_map, fmt='png'),
                'summary': r
            })

        # write HTML
        html = ["<html><head><title>Annotation QA Report</title><style>img{max-width:240px}</style></head><body>"]
        html.append(f"<h1>Annotation QA Report</h1>")
        html.append(f"<p>Samples analyzed: {stats['num_samples']}</p>")
        html.append("<h2>Dataset statistics</h2>")
        html.append("<ul>")
        html.append(f"<li>Average boundary confidence: {stats['avg_boundary_confidence']:.3f}</li>")
        html.append(f"<li>Average small regions per image: {stats['avg_small_regions']:.2f}</li>")
        html.append(f"<li>Average color-bleed confidence: {stats['avg_bleed_confidence']:.3f}</li>")
        html.append("</ul>")

        html.append('<h2>Per-sample visualizations</h2>')
        for row in rows:
            html.append('<div style="display:flex;gap:8px;border:1px solid #ddd;margin:12px;padding:8px">')
            html.append(f"<div><img src='{row['image_b64']}'/><p>Image</p></div>")
            html.append(f"<div><img src='{row['mask_b64']}'/><p>Mask</p></div>")
            html.append(f"<div><img src='{row['boundary_b64']}'/><p>Boundary issues (red)</p></div>")
            html.append(f"<div><img src='{row['bleed_b64']}'/><p>Color bleed (red weak, green strong)</p></div>")
            html.append(f"<div><img src='{row['conf_b64']}'/><p>Confidence map</p></div>")
            html.append('</div>')

        html.append('</body></html>')

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(html))

        return output_path
