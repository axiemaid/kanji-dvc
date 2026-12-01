"""
Blob detection module — color thresholding + connected components for halftone dots.

Standalone module. Takes an RGB image and optional kanji/region info, returns
blobs with absolute pixel positions. Works on any image (aligned or not).

Usage:
    from blobs import detect_blobs, grid_fingerprint
    blobs, center = detect_blobs(img_rgb, region=None)
    fingerprint = grid_fingerprint(blobs, grid_n=20, range_val=1.5, center=(cx, cy, kw, kh))
"""

import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_dilation, label, center_of_mass


def detect_blobs(img_rgb, region=None):
    """
    Detect colored halftone blobs in an image region.

    Args:
        img_rgb: Image as numpy array (H, W, 3), float64, RGB
        region: (x1, y1, x2, y2). If None, uses entire image.

    Returns:
        blobs: {'yellow': [...], 'magenta': [...], 'cyan': [...]}
            each blob: {x, y, size}
        center: (cx, cy, w, h) of the analyzed region
    """
    h, w = img_rgb.shape[:2]

    if region:
        x1, y1, x2, y2 = region
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(w, int(x2))
        y2 = min(h, int(y2))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    region_img = img_rgb[y1:y2, x1:x2]
    R = region_img[:, :, 0]
    G = region_img[:, :, 1]
    B = region_img[:, :, 2]
    gray = region_img.mean(axis=2)

    # Exclude dark kanji ink
    not_ink = gray > 70

    # Color masks
    yellow_mask = (R > 130) & (G > 110) & (B < 130) & ((R - B) > 30) & ((G - B) > 20) & not_ink
    magenta_mask = (R > 110) & (G < 110) & (B < 130) & ((R - G) > 30) & not_ink
    cyan_mask = (R < 110) & (G > 110) & (B > 110) & ((G - R) > 20) & not_ink

    blobs = {'yellow': [], 'magenta': [], 'cyan': []}

    for color_name, mask in [('yellow', yellow_mask), ('magenta', magenta_mask), ('cyan', cyan_mask)]:
        dilated = binary_dilation(mask, iterations=2)
        labeled, num = label(dilated)

        if num == 0:
            continue

        sizes = ndimage.sum(mask, labeled, range(1, num + 1))
        coms = center_of_mass(mask, labeled, range(1, num + 1))

        for i in range(num):
            sz = int(sizes[i])
            if sz < 15 or sz > 5000:
                continue
            cy_local, cx_local = coms[i]
            cx_abs = int(cx_local + x1)
            cy_abs = int(cy_local + y1)

            blobs[color_name].append({
                'x': cx_abs,
                'y': cy_abs,
                'size': sz
            })

    return blobs, (x1 + x2, y1 + y2, x2 - x1, y2 - y1)  # (cx, cy, w, h)


def grid_fingerprint(blobs, grid_n=20, range_val=1.5, center=None):
    """
    Create a grid fingerprint from detected blobs.

    Maps blobs to cells in a grid_n × grid_n grid. Positions are relative
    to `center` (kanji center). If center is None, uses image center.

    Args:
        blobs: Output from detect_blobs()
        grid_n: Grid dimension (default 20 → 400 cells)
        range_val: Normalized position range (±1.5 covers 3× kanji size)
        center: (cx, cy, kw, kh) — kanji center, width, height

    Returns:
        Dict: {"gx,gy": {"yellow": N, "magenta": N, "cyan": N}}
    """
    if center:
        kcx, kcy, kw, kh = center
        kw = max(kw, 1)
        kh = max(kh, 1)
    else:
        # Fallback: use mean blob position as center, average size as scale
        all_blobs = []
        for cb in blobs.values():
            all_blobs.extend(cb)
        if not all_blobs:
            return {}
        kcx = np.mean([b['x'] for b in all_blobs])
        kcy = np.mean([b['y'] for b in all_blobs])
        kw = kh = np.mean([np.sqrt(b['size']) * 4 for b in all_blobs])

    fp = {}
    for color_name, color_blobs in blobs.items():
        for b in color_blobs:
            rel_x = (b['x'] - kcx) / kw
            rel_y = (b['y'] - kcy) / kh
            gx = int((rel_x + range_val) / (2 * range_val) * grid_n)
            gy = int((rel_y + range_val) / (2 * range_val) * grid_n)
            gx = max(0, min(grid_n - 1, gx))
            gy = max(0, min(grid_n - 1, gy))
            cell = f"{gx},{gy}"
            if cell not in fp:
                fp[cell] = {'yellow': 0, 'magenta': 0, 'cyan': 0}
            fp[cell][color_name] += b['size']
    return fp


def blobs_to_normalized(blobs, center):
    """
    Convert blobs to normalized positions relative to kanji center.

    Returns list of {color, x, y, rel_x, rel_y, size} with rel positions
    suitable for direct comparison between aligned images.
    """
    kcx, kcy, kw, kh = center
    kw = max(kw, 1)
    kh = max(kh, 1)

    out = []
    for color, cb in blobs.items():
        for b in cb:
            out.append({
                'color': color,
                'x': b['x'],
                'y': b['y'],
                'rel_x': round((b['x'] - kcx) / kw, 4),
                'rel_y': round((b['y'] - kcy) / kh, 4),
                'size': b['size']
            })
    return out
