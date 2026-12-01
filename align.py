"""
Alignment module — find kanji 郎 (translation + scale only), align to canonical frame.

Rotation is NOT corrected here. It's handled at comparison time using all
the dot patterns as alignment reference — hundreds of dots voting on the
best angle is far more precise than one fuzzy template match.

Usage:
    from align import find_kanji, align_to_reference
    bbox, scale, conf, method = find_kanji(img_bgr, templates_dir)
    aligned = align_to_reference(img_bgr, bbox)
"""

import os
import numpy as np
import cv2


def find_kanji(img_bgr, templates_dir,
               scales=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0),
               max_dim=1920):
    """
    Find kanji 郎 using multi-scale template matching (no rotation search).

    Fast: 10 scales × N templates, no angle brute force.
    Returns position and scale only. Rotation is left for comparison time.

    Args:
        img_bgr: Image as BGR numpy array (cv2 format)
        templates_dir: Directory with reference kanji crops (upright)
        scales: Tuple of scale factors to try
        max_dim: Max image dimension before downscaling (for speed)

    Returns:
        bbox: (x1, y1, x2, y2) kanji bounding box in original image
        scale: float — scale factor of matched template
        confidence: float — match confidence (0–1)
        method: str — description of what matched
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    h, w = gray.shape

    # Downscale large images to keep template matching fast
    scale_down = 1.0
    if max(h, w) > max_dim:
        scale_down = max_dim / max(h, w)
        gray = cv2.resize(gray, None, fx=scale_down, fy=scale_down,
                           interpolation=cv2.INTER_AREA)
        h, w = gray.shape

    best = None  # (score, bbox, scale, method)

    if not os.path.exists(templates_dir):
        return None, 0.0, 0.0, 'no_templates'

    for tmpl_file in sorted(os.listdir(templates_dir)):
        if not tmpl_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        tmpl = cv2.imread(os.path.join(templates_dir, tmpl_file), cv2.IMREAD_GRAYSCALE)
        if tmpl is None:
            continue

        for s in scales:
            scaled = cv2.resize(tmpl, None, fx=s, fy=s)
            sh, sw = scaled.shape[:2]
            if h < sh or w < sw:
                continue

            result = cv2.matchTemplate(gray, scaled, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            if best is None or max_val > best[0]:
                rh, rw = scaled.shape[:2]
                bbox = (max_loc[0], max_loc[1],
                        max_loc[0] + rw, max_loc[1] + rh)
                best = (max_val, bbox, s, f'{tmpl_file}@{s:.1f}x')

    if not best:
        return None, 0.0, 0.0, 'no_match'

    score, bbox, scale, method = best

    # Scale bbox back to original image coordinates if we downscaled
    if scale_down != 1.0:
        x1, y1, x2, y2 = bbox
        bbox = (int(x1 / scale_down), int(y1 / scale_down),
                int(x2 / scale_down), int(y2 / scale_down))

    if score < 0.4:
        return None, scale, score, method

    # Add 5% margin to bbox (in original coordinates)
    x1, y1, x2, y2 = bbox
    oh, ow = img_bgr.shape[:2] if img_bgr.ndim == 3 else img_bgr.shape
    mx = int((x2 - x1) * 0.05)
    my = int((y2 - y1) * 0.05)
    bbox = (max(0, x1 - mx), max(0, y1 - my),
            min(ow, x2 + mx), min(oh, y2 + my))

    return bbox, float(scale), float(score), method


def align_to_reference(img_bgr, bbox,
                       target_kanji_w=400, crop_size=1200):
    """
    Transform image so kanji is centered and normalized in size.

    Corrects translation and scale ONLY. Rotation is left uncorrected —
    it will be handled at comparison time by searching for the best
    rotation between pattern pairs.

    Produces a crop_size × crop_size image where:
    - Kanji center is at (crop_size/2, crop_size/2)
    - Kanji width is target_kanji_w pixels
    - Image rotation is preserved (whatever angle the card was captured at)

    Args:
        img_bgr: Source image (BGR, cv2 format)
        bbox: (x1, y1, x2, y2) from find_kanji()
        target_kanji_w: Target kanji width in pixels (default 400)
        crop_size: Output crop dimension in pixels (default 1200)

    Returns:
        aligned: crop_size × crop_size BGR image
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    kw = float(x2 - x1)
    if kw < 1:
        kw = 1.0

    # Scale factor to normalize kanji to target width
    sf = target_kanji_w / kw

    # Build affine transform: scale + translate only (no rotation)
    M = np.array([[sf, 0, crop_size / 2.0 - cx * sf],
                  [0, sf, crop_size / 2.0 - cy * sf]], dtype=np.float64)

    aligned = cv2.warpAffine(img_bgr, M, (crop_size, crop_size),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
    return aligned
