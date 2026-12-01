"""
Alignment module — find kanji 郎 with rotation, align to canonical frame.

Rotation IS corrected during alignment. The kanji template matching gives
an initial angle estimate. This angle is applied in the affine transform
so every aligned image comes out upright. Plate registration offsets are
then measured in a consistent frame and can be compared directly across
captures.

Usage:
    from align import find_kanji, align_to_reference
    bbox, angle, scale, conf, method = find_kanji(img_bgr, templates_dir)
    aligned = align_to_reference(img_bgr, bbox, angle)
"""

import os
import numpy as np
import cv2


def find_kanji(img_bgr, templates_dir,
               scales=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0),
               max_dim=1920,
               coarse_angles=(-20, -16, -12, -8, -4, -2, 0, 2, 4, 8, 12, 16, 20),
               fine_step=0.5, fine_range=2.0):
    """
    Find kanji 郎 using multi-scale, multi-rotation template matching.

    Three-stage search:
      1. Fast pass: 0° only on downscaled image. If confidence ≥ 0.4, done.
      2. Coarse fallback: all coarse_angles if stage 1 fails.
      3. Fine refinement: if best angle from stage 2, search ±fine_range
         at fine_step resolution around it for sub-degree precision.

    Always returns the detected rotation angle (0.0 if matched at 0°).
    The angle is used by align_to_reference() to straighten the image.

    Args:
        img_bgr: Image as BGR numpy array (cv2 format)
        templates_dir: Directory with reference kanji crops (upright)
        scales: Tuple of scale factors to try
        max_dim: Max image dimension before downscaling (for speed)
        coarse_angles: Rotation angles for fallback search (degrees)
        fine_step: Step size for fine angle refinement (degrees)
        fine_range: Search ±this many degrees around coarse best (degrees)

    Returns:
        bbox: (x1, y1, x2, y2) kanji bounding box in original image
        angle: float — rotation angle of kanji (degrees, positive = CCW)
        scale: float — scale factor of matched template
        confidence: float — match confidence (0–1)
        method: str — description of what matched
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    h, w = gray.shape

    # For large images, try both downscaled (fast) and full resolution
    images_to_search = [(gray, 1.0)]
    if max(h, w) > max_dim:
        scale_down = max_dim / max(h, w)
        gray_small = cv2.resize(gray, None, fx=scale_down, fy=scale_down,
                                interpolation=cv2.INTER_AREA)
        images_to_search = [(gray_small, scale_down), (gray, 1.0)]

    if not os.path.exists(templates_dir):
        return None, 0.0, 0.0, 0.0, 'no_templates'

    # Load templates once
    templates = []
    for tmpl_file in sorted(os.listdir(templates_dir)):
        if not tmpl_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        tmpl = cv2.imread(os.path.join(templates_dir, tmpl_file), cv2.IMREAD_GRAYSCALE)
        if tmpl is not None:
            templates.append((tmpl_file, tmpl))

    if not templates:
        return None, 0.0, 0.0, 0.0, 'no_templates'

    def search(angles, target_img, sd):
        best = None  # (score, bbox, scale, method, sd, angle)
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
                        best = (max_val, bbox, s, tag, sd, float(angle))
        return best

    # Stage 1: fast — 0° only, on downscaled image first
    best = None
    for target_img, sd in images_to_search:
        best = search([0], target_img, sd)
        if best and best[0] >= 0.4:
            break

    # Stage 2: always search coarse angles — template at 0° can pass
    # threshold but still be wrong if the card is tilted. The real best
    # angle gives higher confidence and corrects the rotation.
    for target_img, sd in images_to_search:
        best_fb = search(list(coarse_angles), target_img, sd)
        if best_fb and (best is None or best_fb[0] > best[0] + 0.01):
            best = best_fb
        if best and best[0] >= 0.4:
            break

    # Stage 3: fine refinement — search ±fine_range around best angle
    if best and best[0] >= 0.4 and best[5] != 0:
        coarse_angle = best[5]
        fine_angles = [round(coarse_angle + offset, 2)
                       for offset in np.arange(-fine_range, fine_range + fine_step, fine_step)
                       if abs(coarse_angle + offset) <= max(abs(a) for a in coarse_angles)]
        for target_img, sd in images_to_search:
            best_fine = search(fine_angles, target_img, sd)
            if best_fine and best_fine[0] > best[0]:
                best = best_fine
            break  # fine search only on first available resolution

    if not best:
        return None, 0.0, 0.0, 0.0, 'no_match'

    score, bbox, scale, method, sd, angle = best

    # Scale bbox back to original image coordinates if we searched on a downscaled image
    if sd != 1.0:
        x1, y1, x2, y2 = bbox
        bbox = (int(x1 / sd), int(y1 / sd),
                int(x2 / sd), int(y2 / sd))

    if score < 0.4:
        return None, float(angle), float(scale), float(score), method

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

    Corrects translation, scale, AND rotation. The detected rotation angle
    is undone so every aligned image is upright in the canonical frame.
    This ensures plate registration offsets are measured in a consistent
    coordinate system across captures.

    Produces a crop_size × crop_size image where:
    - Kanji center is at (crop_size/2, crop_size/2)
    - Kanji is upright (rotation corrected to 0°)
    - Kanji width is target_kanji_w pixels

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
