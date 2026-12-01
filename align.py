"""
Alignment module — find kanji 郎 with rotation/scale, align to canonical frame.

Corrects translation, scale, AND rotation so blob positions are directly
comparable across images. This is the missing piece from the original
kanji-finder pipeline.

Usage:
    from align import find_kanji, align_to_reference
    bbox, angle, scale, conf, method = find_kanji(img_bgr, templates_dir)
    aligned = align_to_reference(img_bgr, bbox, angle, scale)
"""

import os
import numpy as np
import cv2


def find_kanji(img_bgr, templates_dir,
               angle_range=(-20, 20), angle_step=2,
               scales=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0),
               max_dim=1920):
    """
    Find kanji 郎 using multi-scale, multi-rotation template matching.

    Searches the templates at multiple scales AND rotation angles to find
    the best match. This gives us position, scale, AND rotation of the
    kanji in the image — everything needed for full alignment.

    Args:
        img_bgr: Image as BGR numpy array (cv2 format)
        templates_dir: Directory with reference kanji crops (upright)
        angle_range: (min, max) rotation angles to search (degrees, CCW positive)
        angle_step: Step size for angle search (degrees)
        scales: Tuple of scale factors to try

    Returns:
        bbox: (x1, y1, x2, y2) kanji bounding box in original image
        angle: float — rotation angle of kanji (degrees, positive = CCW)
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

    best = None  # (score, bbox, angle, scale, method)

    if not os.path.exists(templates_dir):
        return None, 0.0, 1.0, 0.0, 'no_templates'

    angles = list(range(angle_range[0], angle_range[1] + 1, angle_step))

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

            for angle in angles:
                if angle == 0:
                    rotated = scaled
                else:
                    M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
                    rotated = cv2.warpAffine(scaled, M, (sw, sh),
                                             borderMode=cv2.BORDER_REPLICATE)

                result = cv2.matchTemplate(gray, rotated, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)

                if best is None or max_val > best[0]:
                    rh, rw = rotated.shape[:2]
                    bbox = (max_loc[0], max_loc[1],
                            max_loc[0] + rw, max_loc[1] + rh)
                    best = (max_val, bbox, angle, s,
                            f'{tmpl_file}@{s:.1f}x@{angle}deg')

    if not best:
        return None, 0.0, 1.0, 0.0, 'no_match'

    score, bbox, angle, scale, method = best

    # Scale bbox back to original image coordinates if we downscaled
    if scale_down != 1.0:
        x1, y1, x2, y2 = bbox
        bbox = (int(x1 / scale_down), int(y1 / scale_down),
                int(x2 / scale_down), int(y2 / scale_down))

    if score < 0.4:
        return None, angle, scale, score, method

    # Add 5% margin to bbox (in original coordinates)
    x1, y1, x2, y2 = bbox
    oh, ow = img_bgr.shape[:2] if img_bgr.ndim == 3 else img_bgr.shape
    mx = int((x2 - x1) * 0.05)
    my = int((y2 - y1) * 0.05)
    bbox = (max(0, x1 - mx), max(0, y1 - my),
            min(ow, x2 + mx), min(oh, y2 + my))

    return bbox, float(angle), float(scale), float(score), method


def align_to_reference(img_bgr, bbox, angle,
                       target_kanji_w=400, crop_size=1200):
    """
    Transform image so kanji is centered, upright, and normalized in size.

    Produces a crop_size × crop_size image where:
    - Kanji center is at (crop_size/2, crop_size/2)
    - Kanji is upright (rotation corrected to 0°)
    - Kanji width is target_kanji_w pixels

    All aligned crops share the same coordinate frame, so blob positions
    are directly comparable without any per-image normalization.

    Args:
        img_bgr: Source image (BGR, cv2 format)
        bbox: (x1, y1, x2, y2) from find_kanji()
        angle: Rotation angle from find_kanji() (degrees, positive = CCW)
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

    # Build affine transform:
    # 1. Rotate by -angle (correct detected rotation) centered on kanji
    # 2. Scale by sf (normalize kanji size)
    # 3. Translate kanji center to crop center
    M = cv2.getRotationMatrix2D((cx, cy), -angle, sf)
    M[0, 2] += crop_size / 2.0 - cx
    M[1, 2] += crop_size / 2.0 - cy

    aligned = cv2.warpAffine(img_bgr, M, (crop_size, crop_size),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
    return aligned
