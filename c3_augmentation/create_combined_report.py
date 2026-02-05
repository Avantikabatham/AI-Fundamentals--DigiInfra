"""create_combined_report.py
Create a single combined PNG report containing:
- Title + Jensen-Shannon distance (read from REPORT.md)
- The orig_vs_aug_top20 plot
- The 5 per-pair augmentation grids
Saves combined_report.png in outputs/report/
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import textwrap

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / 'outputs' / 'report'
OUT_DIR.mkdir(parents=True, exist_ok=True)

report_md = OUT_DIR / 'REPORT.md'
plot_img = OUT_DIR / 'orig_vs_aug_top20.png'
# pair grids are in outputs/ root
pair_imgs = [ROOT / 'outputs' / f'pair_{i}_augmentations.png' for i in range(1,6)]

# read jsd from REPORT.md
jsd_text = 'Jensen–Shannon distance: N/A'
if report_md.exists():
    text = report_md.read_text(encoding='utf-8')
    for line in text.splitlines():
        if 'Jensen' in line:
            # extract number from line
            import re
            m = re.search(r"([0-9]+\.[0-9]+)", line)
            if m:
                jsd_text = f'Jensen–Shannon distance: {m.group(1)}'
            break

# load images (if present) and resize
imgs = []
if plot_img.exists():
    imgs.append(Image.open(plot_img).convert('RGB'))
else:
    print('Warning: plot image not found at', plot_img)

for p in pair_imgs:
    if p.exists():
        imgs.append(Image.open(p).convert('RGB'))
    else:
        print('Warning: pair image missing', p)

# Layout parameters
canvas_width = 1600
padding = 20
header_h = 140

def resize_to_width(im, w):
    if im.width == w:
        return im
    ratio = w / im.width
    return im.resize((w, int(im.height * ratio)), Image.LANCZOS)

# Prepare header
header = Image.new('RGB', (canvas_width, header_h), color='white')
d = ImageDraw.Draw(header)
# use default font
title = 'Segmentation Augmentation Report'
d.text((padding, 12), title, fill='black')
d.text((padding, 56), jsd_text, fill='black')

y = header_h + padding

# create canvas height dynamically:
# include plot (full width), then pair images in 2 rows (3,2) thumbnails
plot_h = 0
plot_img_obj = None
if plot_img.exists():
    plot_obj = Image.open(plot_img).convert('RGB')
    plot_obj = resize_to_width(plot_obj, canvas_width - 2 * padding)
    plot_w, plot_h = plot_obj.size
    plot_img_obj = plot_obj

thumbs = [Image.open(p).convert('RGB') for p in pair_imgs if p.exists()]
# resize thumbs to fit 3 columns width
thumb_w = (canvas_width - padding * 4) // 3
thumb_h = int(thumb_w * 0.6)
resized_thumbs = [t.resize((thumb_w, thumb_h), Image.LANCZOS) for t in thumbs]

rows_of_thumbs = []
if len(resized_thumbs) > 0:
    # first row: up to 3
    rows_of_thumbs.append(resized_thumbs[:3])
    if len(resized_thumbs) > 3:
        rows_of_thumbs.append(resized_thumbs[3:6])

thumbs_h_total = sum(len(r) > 0 and thumb_h + padding or 0 for r in rows_of_thumbs)

canvas_h = y + (plot_h + padding if plot_img_obj else 0) + thumbs_h_total + padding
canvas = Image.new('RGB', (canvas_width, max(canvas_h, header_h + 300)), color='white')
# paste header
canvas.paste(header, (0,0))
current_y = y
# paste plot
if plot_img_obj:
    canvas.paste(plot_img_obj, (padding, current_y))
    current_y += plot_h + padding

# paste thumb rows centered
for row in rows_of_thumbs:
    total_row_w = len(row) * thumb_w + (len(row)-1) * padding
    start_x = (canvas_width - total_row_w) // 2
    x = start_x
    for t in row:
        canvas.paste(t, (x, current_y))
        x += thumb_w + padding
    current_y += thumb_h + padding

out_path = OUT_DIR / 'combined_report.png'
canvas.save(out_path)
print('Saved combined report to', out_path)
