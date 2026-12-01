"""
Alignment module — find kanji 郎 and align to canonical frame.

Two-stage search:
  1. Fast pass: multi-scale template matching at 0° (no rotation)
  2. Fallback: multi-scale + multi-rotation if fast pass fails

Rotation is NOT corrected during alignment. It's handled at comparison
time using all the dot patterns as alignment reference — hundreds of
dots voting on the best angle is far more precise than one fuzzy
template match.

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
               max_dim=1920,
               fallback_angles=(-20, -16, -12, -8, -4, -2, 2, 4, 8, 12, 16, 20)):
    """
    Find kanji 郎 using multi-scale template matching.

    Stage 1: Fast — 10 scales × N templates at 0° only.
    Stage 2: Fallback — if stage 1 confidence < 0.4, retry with rotation
             search across fallback_angles.

    Args:
        img_bgr: Image as BGR numpy array (cv2 format)
        templates_dir: Directory with reference kanji crops (upright)
        scales: Tuple of scale factors to try
        max_dim: Max image dimension before downscaling (for speed)
        fallback_angles: Rotation angles to try if 0° fails (degrees)

    Returns:
        bbox: (x1, y1, x2, y2) kanji bounding box in original image
        scale: float — scale factor of matched template
        confidence: float — match confidence (0–1)
        method: str — description of what matched
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    h, w = gray.shape

    # For large images, try both downscaled (fast) and full resolution
    # The kanji can be too small to match after aggressive downscaling
    images_to_search = [(gray, 1.0)]
    if max(h, w) > max_dim:
        scale_down = max_dim / max(h, w)
        gray_small = cv2.resize(gray, None, fx=scale_down, fy=scale_down,
                                interpolation=cv2.INTER_AREA)
        images_to_search = [(gray_small, scale_down), (gray, 1.0)]

    if not os.path.exists(templates_dir):
        return None, 0.0, 0.0, 'no_templates'

    # Load templates once
    templates = []
    for tmpl_file in sorted(os.listdir(templates_dir)):
        if not tmpl_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        tmpl = cv2.imread(os.path.join(templates_dir, tmpl_file), cv2.IMREAD_GRAYSCALE)
        if tmpl is not None:
            templates.append((tmpl_file, tmpl))

    if not templates:
        return None, 0.0, 0.0, 'no_templates'

    def search(angles, target_img, sd):
        best = None
        ih, iw = target_img.shape[:2]
        for tmpl_file, tmpl in templates:
            for s in scales:
                scaled = cv2.resize(tmpl, None, fx=s, fy=s)
                sh, sw = scaled.shape[:2]
                if ih < sh or iw < sw:
                    continue

                for angle in angles:
                    if angle == 0:
                        rotated = scaled
                    else:
                        M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
                        rotated = cv2.warpAffine(scaled, M, (sw, sh),
                                                 borderMode=cv2.BORDER_REPLICATE)

                    result = cv2.matchTemplate(target_img, rotated, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(result)

                    if best is None or max_val > best[0]:
                        rh, rw = rotated.shape[:2]
                        bbox = (max_loc[0], max_loc[1],
                                max_loc[0] + rw, max_loc[1] + rh)
                        tag = f'{tmpl_file}@{s:.1f}x'
                        if angle != 0:
                            tag += f'@{angle}deg'
                        best = (max_val, bbox, s, tag, sd)
        return best

    # Stage 1: fast — 0° only, on downscaled image first
    best = None
    for target_img, sd in images_to_search:
        best = search([0], target_img, sd)
        if best and best[0] >= 0.4:
            break  # Good enough, stop

    # Stage 2: fallback — search angles if fast pass failed
    if best is None or best[0] < 0.4:
        for target_img, sd in images_to_search:
            best_fb = search(list(fallback_angles), target_img, sd)
            if best_fb and (best is None or best_fb[0] > best[0]):
                best = best_fb
            if best and best[0] >= 0.4:
                break

    if not best:
        return None, 0.0, 0.0, 'no_match'

    score, bbox, scale, method, sd = best

    # Scale bbox back to original image coordinates if we searched on a downscaled image
    if sd != 1.0:
        x1, y1, x2, y2 = bbox
        bbox = (int(x1 / sd), int(y1 / sd),
                int(x2 / sd), int(y2 / sd))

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
