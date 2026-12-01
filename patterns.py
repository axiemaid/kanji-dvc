"""
Patterns module — extract, store, and compare per-color 2D halftone patterns.

Each card's halftone pattern is stored as a set of grayscale images (one per
color plate). Comparison is direct image correlation — no blobs, no grid,
no statistics. The pattern IS the fingerprint.

Usage:
    from patterns import extract_patterns, save_patterns, load_patterns, correlate
    patterns = extract_patterns(aligned_rgb)  # {yellow: ndarray, ...}
    save_patterns(patterns, output_dir, basename)
    score = correlate(patterns_a, patterns_b)
"""

import os
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw

from filters import full_pipeline


def extract_patterns(aligned_rgb):
    """
    Extract per-color halftone pattern images from an aligned RGB image.

    Applies the full filter chain (level → bilateral → contrast → sharpen →
    color separation) and returns clean 2D pattern images.

    Also computes a validity mask — True where the aligned image has real
    content (not black border fill from the warp transform).

    Args:
        aligned_rgb: (H, W, 3) float64, RGB, 0–255 — must be pre-aligned

    Returns:
        patterns: {color: (H, W) uint8}
        mask: (H, W) bool — True where image has real content
    """
    # Validity mask: real image content is not pure black (0,0,0)
    # Border fill from BORDER_CONSTANT is exactly (0,0,0)
    img_sum = aligned_rgb.sum(axis=2)
    mask = img_sum > 10  # any pixel with any color content

    # Erode mask slightly to avoid edge bleed
    import cv2 as _cv2
    kernel = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5))
    mask = _cv2.erode(mask.astype(np.uint8), kernel).astype(bool)

    channels, _ = full_pipeline(aligned_rgb)

    # Zero out non-valid regions in each channel
    result = {}
    for name, ch in channels.items():
        ch = ch.copy()
        ch[~mask] = 0
        result[name] = ch.astype(np.uint8)

    return result, mask


def save_patterns(patterns, mask, output_dir, basename):
    """
    Save pattern images, validity mask, and metadata.

    Writes:
        <basename>-pattern-yellow.png
        <basename>-pattern-magenta.png
        <basename>-pattern-cyan.png
        <basename>-pattern-black.png
        <basename>-mask.png
        <basename>-patterns.json  (stats + paths)
    """
    paths = {}
    stats = {}

    for name, img in patterns.items():
        fname = f'{basename}-pattern-{name}.png'
        fpath = os.path.join(output_dir, fname)
        Image.fromarray(img).save(fpath)
        paths[name] = fname

        # Stats for quick inspection
        stats[name] = {
            'mean': round(float(img.mean()), 2),
            'std': round(float(img.std()), 2),
            'min': int(img.min()),
            'max': int(img.max()),
            'nonzero_pct': round(float((img > 10).sum() / img.size * 100), 1),
        }

    # Save mask
    mask_fname = f'{basename}-mask.png'
    Image.fromarray((mask * 255).astype(np.uint8)).save(
        os.path.join(output_dir, mask_fname))
    paths['mask'] = mask_fname

    meta = {'basename': basename, 'patterns': paths, 'stats': stats}
    with open(os.path.join(output_dir, f'{basename}-patterns.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    return meta


def load_patterns(output_dir, basename):
    """
    Load pattern images and validity mask from disk.

    Returns:
        (patterns, mask)
        patterns: {color: (H,W) uint8}
        mask: (H,W) bool or None
        or (None, None) if not found.
    """
    patterns = {}
    mask = None
    for color in ['yellow', 'magenta', 'cyan', 'black']:
        fpath = os.path.join(output_dir, f'{basename}-pattern-{color}.png')
        if not os.path.exists(fpath):
            return None, None
        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            patterns[color] = img

    mask_path = os.path.join(output_dir, f'{basename}-mask.png')
    if os.path.exists(mask_path):
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is not None:
            mask = mask_img > 127

    return patterns, mask


def _ncc_masked(a, b, mask):
    """NCC on masked pixels only."""
    if mask is not None:
        if mask.shape != a.shape:
            mask = cv2.resize(mask.astype(np.uint8), (a.shape[1], a.shape[0])).astype(bool)
        a_vals = a[mask]
        b_vals = b[mask]
    else:
        a_vals = a.ravel()
        b_vals = b.ravel()
    a_norm = a_vals - a_vals.mean()
    b_norm = b_vals - b_vals.mean()
    denom = np.sqrt(np.sum(a_norm ** 2) * np.sum(b_norm ** 2))
    if denom > 0:
        return float(np.sum(a_norm * b_norm) / denom)
    return 0.0


def _find_best_rotation(a, b, mask, angle_range=(-10, 10), angle_step=0.5):
    """
    Find the rotation angle that maximizes NCC between a and b.

    Uses phase correlation for coarse estimate, then refines with
    brute-force rotation at fine steps.

    Args:
        a, b: (H, W) float64 grayscale images
        mask: (H, W) bool validity mask
        angle_range: (min, max) degrees to search
        angle_step: step size in degrees

    Returns:
        (best_angle, best_ncc)
    """
    h, w = a.shape
    cx, cy = w / 2.0, h / 2.0

    # Coarse: phase correlation to estimate rotation
    # Use log-polar FFT for rotation estimation
    # (simplified: just brute force at the given resolution)

    angles = np.arange(angle_range[0], angle_range[1] + angle_step, angle_step)
    best_angle = 0.0
    best_ncc = _ncc_masked(a, b, mask)

    for angle in angles:
        if angle == 0:
            continue
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        b_rot = cv2.warpAffine(b, M, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)
        # Also rotate mask b
        if mask is not None:
            mask_rot = cv2.warpAffine(mask.astype(np.uint8), M, (w, h),
                                      flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=0).astype(bool)
            combined_mask = mask & mask_rot
        else:
            combined_mask = None

        ncc = _ncc_masked(a, b_rot, combined_mask)
        if ncc > best_ncc:
            best_ncc = ncc
            best_angle = angle

    return best_angle, best_ncc


def correlate(pattern_a, pattern_b, mask_a=None, mask_b=None, color=None,
              search_rotation=True, angle_range=(-10, 10), angle_step=0.5):
    """
    Direct image correlation between two pattern sets with rotation search.

    For each color channel, searches for the rotation angle that maximizes
    NCC between the two patterns. This corrects for capture angle differences
    at comparison time using ALL the dot data — far more precise than
    guessing rotation from the kanji shape during preprocessing.

    Args:
        pattern_a/b: {color: (H,W) uint8} from extract_patterns/load_patterns
        mask_a/b: (H,W) bool — if provided, only correlate where BOTH masks are True
        color: If None, correlate all colors. Otherwise just that color.
        search_rotation: If True, search for best rotation angle per color
        angle_range: (min, max) degrees to search
        angle_step: step size in degrees (0.5 = 41 angles over ±10°)

    Returns:
        {
            'per_color': {color: {ncc, mse, ssim, best_angle}},
            'overall_ncc': float — mean NCC across colors,
            'overall_mse': float — mean MSE,
            'overall_angle': float — mean best rotation angle,
            'verdict': 'same_card' | 'probable' | 'different' | 'unknown',
        }
    """
    colors = [color] if color else ['yellow', 'magenta', 'cyan', 'black']

    # Combined validity mask
    if mask_a is not None and mask_b is not None:
        valid_mask = mask_a & mask_b
    elif mask_a is not None:
        valid_mask = mask_a
    elif mask_b is not None:
        valid_mask = mask_b
    else:
        valid_mask = None

    per_color = {}
    ncc_values = []
    mse_values = []
    angle_values = []

    for c in colors:
        if c not in pattern_a or c not in pattern_b:
            continue

        a = pattern_a[c].astype(np.float64)
        b = pattern_b[c].astype(np.float64)

        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)

        # Search for best rotation
        if search_rotation:
            best_angle, best_ncc = _find_best_rotation(
                a, b, valid_mask, angle_range, angle_step)

            # Rotate b by best_angle for MSE/SSIM
            h, w = a.shape
            cx, cy = w / 2.0, h / 2.0
            if best_angle != 0:
                M = cv2.getRotationMatrix2D((cx, cy), best_angle, 1.0)
                b = cv2.warpAffine(b, M, (w, h),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0)
                if valid_mask is not None:
                    mask_rot = cv2.warpAffine(valid_mask.astype(np.uint8), M, (w, h),
                                              flags=cv2.INTER_NEAREST,
                                              borderMode=cv2.BORDER_CONSTANT,
                                              borderValue=0).astype(bool)
                    # Shrink mask slightly after rotation
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    valid_mask = cv2.erode(mask_rot.astype(np.uint8), kernel).astype(bool)

            ncc = best_ncc
        else:
            ncc = _ncc_masked(a, b, valid_mask)
            best_angle = 0.0

        # MSE on masked pixels
        if valid_mask is not None:
            a_vals = a[valid_mask]
            b_vals = b[valid_mask]
        else:
            a_vals = a.ravel()
            b_vals = b.ravel()
        mse = float(np.mean((a_vals - b_vals) ** 2))

        # SSIM on full images (masked to 0 outside valid region)
        if valid_mask is not None:
            a_masked = a.copy(); a_masked[~valid_mask] = 0
            b_masked = b.copy(); b_masked[~valid_mask] = 0
            ssim_val = _ssim(a_masked, b_masked)
        else:
            ssim_val = _ssim(a, b)

        per_color[c] = {
            'ncc': round(ncc, 4),
            'mse': round(mse, 2),
            'ssim': round(ssim_val, 4),
            'best_angle': round(best_angle, 2),
        }
        ncc_values.append(ncc)
        mse_values.append(mse)
        angle_values.append(best_angle)

    if not ncc_values:
        return {'per_color': {}, 'overall_ncc': 0, 'overall_mse': 0,
                'overall_angle': 0, 'verdict': 'unknown'}

    overall_ncc = float(np.mean(ncc_values))
    overall_mse = float(np.mean(mse_values))
    overall_angle = float(np.mean(angle_values))

    # Verdict based on NCC
    if overall_ncc >= 0.85:
        verdict = 'same_card'
    elif overall_ncc >= 0.65:
        verdict = 'probable'
    elif overall_ncc >= 0.40:
        verdict = 'uncertain'
    else:
        verdict = 'different'

    return {
        'per_color': per_color,
        'overall_ncc': round(overall_ncc, 4),
        'overall_mse': round(overall_mse, 2),
        'overall_angle': round(overall_angle, 2),
        'verdict': verdict,
    }


def _ssim(a, b, C1=6.5025, C2=58.5225):
    """
    Simplified SSIM (Structural Similarity Index) for grayscale images.

    SSIM captures perceptual similarity better than MSE — it's sensitive
    to structure (dot patterns) rather than just pixel differences.
    Range: -1 to 1 (1 = identical structure).
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)

    mu_a_sq = mu_a ** 2
    mu_b_sq = mu_b ** 2
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    ssim_map = ((2 * mu_ab + C1) * (2 * sigma_ab + C2)) / \
               ((mu_a_sq + mu_b_sq + C1) * (sigma_a_sq + sigma_b_sq + C2))

    return float(ssim_map.mean())


def cross_color_offset(patterns_a, patterns_b):
    """
    Measure plate registration offset between two pattern sets.

    For each pair of colors (e.g., yellow vs magenta), compute the
    spatial offset that maximizes their cross-correlation. The offset
    between plates IS the registration signal — it's what makes each
    physical print unique.

    Same card rescans → same offsets.
    Different cards → different offsets (if plate registration differs).

    Args:
        patterns_a/b: {color: (H,W) uint8}

    Returns:
        {
            'per_pair': {(color1, color2): {offset_x, offset_y, peak_ncc}},
            'comparison': offset differences between a and b per pair,
        }
    """
    color_list = ['yellow', 'magenta', 'cyan', 'black']

    def find_offset(img_a, img_b):
        """Find (dx, dy) that maximizes correlation between two images."""
        a = img_a.astype(np.float32)
        b = img_b.astype(np.float32)

        # Phase correlation — gives sub-pixel offset
        # Pad to same size (should already match)
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))

        (dx, dy), response = cv2.phaseCorrelate(a, b)
        return round(float(dx), 2), round(float(dy), 2), round(float(response), 4)

    offsets_a = {}
    offsets_b = {}

    for i, c1 in enumerate(color_list):
        for c2 in color_list[i+1:]:
            if c1 not in patterns_a or c2 not in patterns_a:
                continue
            key = f'{c1}_vs_{c2}'
            dx, dy, peak = find_offset(patterns_a[c1], patterns_a[c2])
            offsets_a[key] = {'dx': dx, 'dy': dy, 'peak_ncc': peak}

            if c1 in patterns_b and c2 in patterns_b:
                dx, dy, peak = find_offset(patterns_b[c1], patterns_b[c2])
                offsets_b[key] = {'dx': dx, 'dy': dy, 'peak_ncc': peak}

    # Compare offsets between a and b
    comparison = {}
    for key in offsets_a:
        if key in offsets_b:
            oa = offsets_a[key]
            ob = offsets_b[key]
            comparison[key] = {
                'a_offset': [oa['dx'], oa['dy']],
                'b_offset': [ob['dx'], ob['dy']],
                'offset_diff': [round(ob['dx'] - oa['dx'], 2),
                                round(ob['dy'] - oa['dy'], 2)],
                'offset_distance': round(
                    float(np.sqrt((ob['dx'] - oa['dx'])**2 +
                                   (ob['dy'] - oa['dy'])**2)), 2),
            }

    return {
        'per_pair': {'a': offsets_a, 'b': offsets_b},
        'comparison': comparison,
    }


def compare_all_patterns(output_dir):
    """
    Compare all pattern sets in a directory.

    Returns correlation matrix + cross-color offset comparison.
    """
    # Find all processed patterns
    names = []
    for f in os.listdir(output_dir):
        if f.endswith('-patterns.json'):
            names.append(f.replace('-patterns.json', ''))
    names = sorted(names)

    if len(names) < 2:
        return {'names': names, 'note': 'Need ≥2 pattern sets to compare'}

    # Load all
    all_patterns = {}
    all_masks = {}
    for n in names:
        p, m = load_patterns(output_dir, n)
        if p:
            all_patterns[n] = p
            all_masks[n] = m

    # Correlation matrix
    corr = {a: {} for a in names}
    offsets = {a: {} for a in names}

    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                corr[a][b] = {'overall_ncc': 1.0, 'verdict': 'same_card'}
            elif j > i and a in all_patterns and b in all_patterns:
                ma = all_masks.get(a)
                mb = all_masks.get(b)
                result = correlate(all_patterns[a], all_patterns[b], ma, mb)
                corr[a][b] = {
                    'overall_ncc': result['overall_ncc'],
                    'overall_mse': result['overall_mse'],
                    'overall_angle': result.get('overall_angle', 0),
                    'verdict': result['verdict'],
                    'per_color': result['per_color'],
                }
                corr[b][a] = corr[a][b]

                off = cross_color_offset(all_patterns[a], all_patterns[b])
                offsets[a][b] = off.get('comparison', {})
                offsets[b][a] = off.get('comparison', {})

    # Collect all pairs sorted by NCC
    pairs = []
    for i, a in enumerate(names):
        for b in names[i+1:]:
            if a in corr and b in corr[a]:
                r = corr[a][b]
                pairs.append({
                    'a': a,
                    'b': b,
                    'ncc': r.get('overall_ncc', 0),
                    'mse': r.get('overall_mse', 0),
                    'angle': r.get('overall_angle', 0),
                    'verdict': r.get('verdict', '?'),
                    'yellow_ncc': r.get('per_color', {}).get('yellow', {}).get('ncc', 0),
                    'magenta_ncc': r.get('per_color', {}).get('magenta', {}).get('ncc', 0),
                    'cyan_ncc': r.get('per_color', {}).get('cyan', {}).get('ncc', 0),
                    'black_ncc': r.get('per_color', {}).get('black', {}).get('ncc', 0),
                    'yellow_angle': r.get('per_color', {}).get('yellow', {}).get('best_angle', 0),
                    'magenta_angle': r.get('per_color', {}).get('magenta', {}).get('best_angle', 0),
                    'black_angle': r.get('per_color', {}).get('black', {}).get('best_angle', 0),
                })
    pairs.sort(key=lambda x: -x['ncc'])

    return {
        'names': names,
        'correlations': corr,
        'cross_color_offsets': offsets,
        'pairs_sorted': pairs,
        'summary': {
            'count': len(names),
            'highest_ncc': pairs[0]['ncc'] if pairs else 0,
            'lowest_ncc': pairs[-1]['ncc'] if pairs else 0,
            'highest_pair': f"{pairs[0]['a']} vs {pairs[0]['b']}" if pairs else None,
            'lowest_pair': f"{pairs[-1]['a']} vs {pairs[-1]['b']}" if pairs else None,
        }
    }


def create_pattern_map(patterns, mask, outpath):
    """
    Create a 2×2 grid visualization of all color patterns.

    Dark background, each color's dots rendered in their actual color.
    Like the old blob-map but using the pattern images instead of blobs.
    """
    color_map = {
        'yellow': (255, 255, 0),
        'magenta': (255, 0, 255),
        'cyan': (0, 255, 255),
        'black': (200, 200, 200),
    }

    tiles = []
    labels = []
    for name in ['yellow', 'magenta', 'cyan', 'black']:
        if name not in patterns:
            continue
        pat = patterns[name]
        color = color_map[name]

        h, w = pat.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = 15

        if mask is not None and mask.shape == pat.shape:
            valid = mask
        else:
            valid = pat > 0

        intensity = pat.astype(np.float64) / 255.0
        for c in range(3):
            canvas[:, :, c] = np.where(
                valid,
                np.clip(15 + intensity * color[c], 0, 255).astype(np.uint8),
                15
            )

        nz = pat[valid].size
        nz_pct = (pat[valid] > 10).sum() / max(nz, 1) * 100
        tiles.append(canvas)
        labels.append(f'{name} (mean={pat[valid].mean():.1f}, nz={nz_pct:.1f}%)')

    if not tiles:
        return

    th, tw = tiles[0].shape[:2]
    margin = 30
    label_h = 25
    grid_w = tw * 2 + margin * 3
    grid_h = (th + label_h) * 2 + margin * 3

    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    grid[:] = 10

    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for tile, label, (row, col) in zip(tiles, labels, positions):
        y = margin + row * (th + label_h + margin)
        x = margin + col * (tw + margin)
        grid[y:y+th, x:x+tw] = tile

    vis = Image.fromarray(grid)
    draw = ImageDraw.Draw(vis)
    for label, (row, col) in zip(labels, positions):
        y = margin + row * (th + label_h + margin) + th + 5
        x = margin + col * (tw + margin)
        draw.text((x, y), label, fill=(255, 255, 255))

    vis.save(outpath)


def create_overlay_map(patterns, mask, outpath):
    """
    Create a single composite image with all colors overlaid.

    All color patterns rendered on one dark canvas in their respective colors.
    Shows the full halftone structure as it would appear on the card.
    """
    if mask is None or 'yellow' not in patterns:
        return

    h, w = patterns['yellow'].shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = 10

    color_map = {
        'black': (220, 220, 220),
        'yellow': (255, 255, 0),
        'magenta': (255, 0, 255),
        'cyan': (0, 255, 255),
    }

    for name in ['black', 'yellow', 'magenta', 'cyan']:
        if name not in patterns:
            continue
        pat = patterns[name].astype(np.float64) / 255.0
        color = color_map[name]

        for c in range(3):
            channel = canvas[:, :, c].astype(np.float64)
            channel = np.where(mask, np.maximum(channel, pat * color[c]), channel)
            canvas[:, :, c] = channel.astype(np.uint8)

    Image.fromarray(canvas).save(outpath)


# ============================================================
# FINGERPRINT: 4-number identity vector per image
# ============================================================

def extract_fingerprint(patterns, mask=None):
    """
    Extract the identity fingerprint: registration offsets of yellow and
    magenta against black (K).

    Black is the anchor — same on every copy of a card code, so we don't
    use black-only features. The identity is HOW the color plates are
    registered against black, which is physically unique per print.

    Returns 4 numbers:
        yellow_vs_k: (dx, dy) — yellow plate offset from black
        magenta_vs_k: (dx, dy) — magenta plate offset from black

    Cyan is dropped (near-empty on these cards).
    """
    if 'black' not in patterns or ('yellow' not in patterns and 'magenta' not in patterns):
        return None

    black = patterns['black'].astype(np.float32)

    def phase_offset(color_img):
        """Sub-pixel offset via phase correlation."""
        if color_img.shape != black.shape:
            color_img = cv2.resize(color_img, (black.shape[1], black.shape[0]))
        c = color_img.astype(np.float32)
        (dx, dy), response = cv2.phaseCorrelate(c, black)
        return round(float(dx), 3), round(float(dy), 3), round(float(response), 4)

    fp = {}
    if 'yellow' in patterns:
        ydx, ydy, ypeak = phase_offset(patterns['yellow'])
        fp['yellow_vs_k'] = {'dx': ydx, 'dy': ydy, 'peak': ypeak}
    if 'magenta' in patterns:
        mdx, mdy, mpeak = phase_offset(patterns['magenta'])
        fp['magenta_vs_k'] = {'dx': mdx, 'dy': mdy, 'peak': mpeak}

    return fp


def fingerprint_vector(fp):
    """Extract the 4-number vector from a fingerprint dict."""
    if not fp:
        return None
    y = fp.get('yellow_vs_k', {})
    m = fp.get('magenta_vs_k', {})
    return [
        y.get('dx', 0), y.get('dy', 0),
        m.get('dx', 0), m.get('dy', 0),
    ]


def fingerprint_distance(fp_a, fp_b):
    """
    Euclidean distance between two 4-number fingerprint vectors.
    """
    va = fingerprint_vector(fp_a)
    vb = fingerprint_vector(fp_b)
    if not va or not vb:
        return None
    return round(float(np.sqrt(sum((a - b) ** 2 for a, b in zip(va, vb)))), 4)


def compare_fingerprints(output_dir, same_card_groups=None):
    """
    Compare all fingerprints in a directory.

    Outputs:
        - Table of 4 numbers per image
        - All pairwise Euclidean distances
        - If same_card_groups provided, label each pair same/different copy

    Args:
        output_dir: Directory containing pattern images + JSON
        same_card_groups: dict mapping group name to list of basenames
            e.g. {'card_A': ['scan1', 'scan2', 'scan3'], ...}
            If provided, pairs within the same group are labeled 'same copy',
            cross-group pairs are 'different copy'.

    Returns:
        {
            'fingerprints': {basename: {yellow_vs_k, magenta_vs_k, vector}},
            'pairs': [{a, b, distance, label}],
            'summary': {same_copy_range, different_copy_range, overlap}
        }
    """
    # Load all fingerprints
    names = []
    for f in os.listdir(output_dir):
        if f.endswith('-patterns.json'):
            names.append(f.replace('-patterns.json', ''))
    names = sorted(names)

    fingerprints = {}
    for n in names:
        patterns, mask = load_patterns(output_dir, n)
        if patterns:
            fp = extract_fingerprint(patterns, mask)
            if fp:
                vec = fingerprint_vector(fp)
                fingerprints[n] = {**fp, 'vector': vec}

    # Build pairwise distances
    pairs = []
    name_list = sorted(fingerprints.keys())

    # Build group lookup if provided
    group_of = {}
    if same_card_groups:
        for group_name, members in same_card_groups.items():
            for m in members:
                group_of[m] = group_name

    for i, a in enumerate(name_list):
        for b in name_list[i+1:]:
            dist = fingerprint_distance(
                {'yellow_vs_k': fingerprints[a].get('yellow_vs_k'),
                 'magenta_vs_k': fingerprints[a].get('magenta_vs_k')},
                {'yellow_vs_k': fingerprints[b].get('yellow_vs_k'),
                 'magenta_vs_k': fingerprints[b].get('magenta_vs_k')})
            if dist is None:
                continue

            label = 'unknown'
            if same_card_groups:
                ga = group_of.get(a)
                gb = group_of.get(b)
                if ga and gb:
                    label = 'same copy' if ga == gb else 'different copy'

            pairs.append({
                'a': a,
                'b': b,
                'distance': dist,
                'label': label,
                'a_vector': fingerprints[a]['vector'],
                'b_vector': fingerprints[b]['vector'],
            })

    pairs.sort(key=lambda x: x['distance'])

    # Summary
    same_dists = [p['distance'] for p in pairs if p['label'] == 'same copy']
    diff_dists = [p['distance'] for p in pairs if p['label'] == 'different copy']

    summary = {
        'image_count': len(fingerprints),
        'pair_count': len(pairs),
        'same_copy_count': len(same_dists),
        'different_copy_count': len(diff_dists),
    }
    if same_dists:
        summary['same_copy_min'] = round(min(same_dists), 4)
        summary['same_copy_max'] = round(max(same_dists), 4)
        summary['same_copy_mean'] = round(float(np.mean(same_dists)), 4)
    if diff_dists:
        summary['different_copy_min'] = round(min(diff_dists), 4)
        summary['different_copy_max'] = round(max(diff_dists), 4)
        summary['different_copy_mean'] = round(float(np.mean(diff_dists)), 4)
    if same_dists and diff_dists:
        gap = min(diff_dists) - max(same_dists)
        summary['gap'] = round(gap, 4)
        summary['overlap'] = gap < 0
        if gap > 0:
            summary['suggested_threshold'] = round(
                max(same_dists) + gap / 2, 4)

    return {
        'fingerprints': {n: {k: v for k, v in fp.items() if k != 'vector'}
                         for n, fp in fingerprints.items()},
        'vectors': {n: fp['vector'] for n, fp in fingerprints.items()},
        'pairs': pairs,
        'summary': summary,
    }
