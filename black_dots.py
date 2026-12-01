"""
Black dot detection — extract halftone dot centroids from the black (K) layer.

The black layer is immune to chromatic aberration — black ink has no color,
so the lens can't shift it relative to itself. This makes black dot positions
a lens-invariant fingerprint.

Approach:
1. Take the black pattern image (already extracted, aligned, masked)
2. Threshold to isolate dots
3. Find connected components (each dot = one component)
4. Extract sub-pixel centroid for each dot
5. Return as a point set: [(x1,y1), (x2,y2), ...]

Two images of the same card → same dot positions (to within capture noise).
Different physical cards → slightly different dot positions (plate wear,
pressure, ink spread).
"""

import numpy as np
import cv2
from scipy import ndimage


def extract_dot_centers(black_pattern, mask=None, min_area=5, max_area=500,
                          threshold=128, erode_iters=2):
    """
    Extract halftone dot centroids from the black channel pattern.

    Args:
        black_pattern: (H, W) uint8 — black channel from patterns.extract_patterns
        mask: (H, W) bool — validity mask, only detect dots where True
        min_area: Minimum connected component size (filter noise)
        max_area: Maximum connected component size (filter large solid regions)
        threshold: Binary threshold (dots = pixels above this)
        erode_iters: Erosion iterations to separate touching dots

    Returns:
        dots: list of (x, y, area) — sub-pixel centroid positions
        grid_shape: (H, W) of the input
    """
    # Threshold
    _, binary = cv2.threshold(black_pattern, threshold, 255, cv2.THRESH_BINARY)

    # Apply mask
    if mask is not None:
        if mask.shape != binary.shape:
            mask = cv2.resize(mask.astype(np.uint8), (binary.shape[1], binary.shape[0])).astype(bool)
        binary[~mask] = 0

    # Erode to separate touching dots
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.erode(binary, kernel, iterations=erode_iters)

    # Connected components with stats
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    dots = []
    for i in range(1, num_labels):  # skip background (0)
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue
        cx, cy = centroids[i]  # sub-pixel centroid from cv2
        dots.append((float(cx), float(cy), int(area)))

    return dots, black_pattern.shape


def extract_dot_centers_highprecision(black_pattern, mask=None, min_area=5, max_area=500,
                                       threshold=128, erode_iters=2):
    """
    Extract dot centroids with sub-pixel refinement.

    Uses cv2 connected components for initial estimate, then refines
    each centroid using intensity-weighted center of mass within a
    local window around the initial estimate.

    Args:
        black_pattern: (H, W) uint8
        mask: (H, W) bool
        min_area: minimum dot size
        max_area: maximum dot size

    Returns:
        dots: list of (x, y, area) — refined sub-pixel centroids
    """
    # Initial detection
    dots_init, shape = extract_dot_centers(black_pattern, mask, min_area, max_area)

    if not dots_init:
        return dots_init, shape

    # Refine each centroid using intensity-weighted COM in a local window
    pat = black_pattern.astype(np.float64)
    h, w = shape
    window = 7  # half-window size
    refined = []

    for cx, cy, area in dots_init:
        x0 = max(0, int(cx) - window)
        x1 = min(w, int(cx) + window + 1)
        y0 = max(0, int(cy) - window)
        y1 = min(h, int(cy) + window + 1)

        patch = pat[y0:y1, x0:x1]
        total = patch.sum()

        if total > 0:
            ys, xs = np.indices(patch.shape)
            new_cx = float((xs * patch).sum() / total + x0)
            new_cy = float((ys * patch).sum() / total + y0)
        else:
            new_cx, new_cy = cx, cy

        refined.append((new_cx, new_cy, area))

    return refined, shape


def match_dots(dots_a, dots_b, max_distance=3.0):
    """
    Match dots between two point sets by nearest neighbor.

    For each dot in set A, find the closest dot in set B.
    Pairs with distance < max_distance are considered matches.

    Args:
        dots_a: list of (x, y, area)
        dots_b: list of (x, y, area)
        max_distance: maximum distance for a valid match (pixels)

    Returns:
        matches: list of (idx_a, idx_b, distance)
        unmatched_a: indices in A with no match
        unmatched_b: indices in B with no match
    """
    if not dots_a or not dots_b:
        return [], list(range(len(dots_a))), list(range(len(dots_b)))

    pts_a = np.array([(d[0], d[1]) for d in dots_a])
    pts_b = np.array([(d[0], d[1]) for d in dots_b])

    # Build KD-tree for B
    from scipy.spatial import cKDTree
    tree_b = cKDTree(pts_b)

    # Query nearest neighbor in B for each point in A
    distances, indices = tree_b.query(pts_a, k=1)

    matches = []
    matched_b = set()
    unmatched_a = []

    for i, (dist, j) in enumerate(zip(distances, indices)):
        if dist <= max_distance and j not in matched_b:
            matches.append((i, int(j), float(dist)))
            matched_b.add(j)
        else:
            unmatched_a.append(i)

    unmatched_b = [i for i in range(len(pts_b)) if i not in matched_b]

    return matches, unmatched_a, unmatched_b


def compare_dot_sets(dots_a, dots_b, max_distance=3.0):
    """
    Compare two dot sets and return displacement statistics.

    Args:
        dots_a, dots_b: list of (x, y, area)
        max_distance: max distance for valid match

    Returns:
        {
            'matched': N,
            'unmatched_a': N,
            'unmatched_b': N,
            'mean_displacement': float (mean distance between matched pairs),
            'std_displacement': float,
            'mean_dx': float,
            'mean_dy': float,
            'displacements': [(dx, dy, dist), ...]
        }
    """
    matches, unmatched_a, unmatched_b = match_dots(dots_a, dots_b, max_distance)

    if not matches:
        return {
            'matched': 0,
            'unmatched_a': len(unmatched_a),
            'unmatched_b': len(unmatched_b),
            'mean_displacement': None,
            'std_displacement': None,
            'mean_dx': None,
            'mean_dy': None,
            'displacements': [],
        }

    displacements = []
    dxs = []
    dys = []
    dists = []

    for ia, ib, dist in matches:
        ax, ay, _ = dots_a[ia]
        bx, by, _ = dots_b[ib]
        dx = bx - ax
        dy = by - ay
        displacements.append((dx, dy, dist))
        dxs.append(dx)
        dys.append(dy)
        dists.append(dist)

    return {
        'matched': len(matches),
        'unmatched_a': len(unmatched_a),
        'unmatched_b': len(unmatched_b),
        'mean_displacement': float(np.mean(dists)),
        'std_displacement': float(np.std(dists)),
        'mean_dx': float(np.mean(dxs)),
        'mean_dy': float(np.mean(dys)),
        'displacements': displacements,
    }


def dot_fingerprint(dots, grid_size=None):
    """
    Convert dot list to a fingerprint representation.

    If grid_size is provided, maps dots to grid cells and returns
    a sparse grid (like a bitmap fingerprint).

    If grid_size is None, returns raw normalized coordinates
    relative to the centroid of all dots.

    Args:
        dots: list of (x, y, area)
        grid_size: optional grid dimension for bitmap fingerprint

    Returns:
        fingerprint dict
    """
    if not dots:
        return {'count': 0}

    pts = np.array([(d[0], d[1]) for d in dots])
    areas = np.array([d[2] for d in dots])

    cx = pts[:, 0].mean()
    cy = pts[:, 1].mean()

    # Normalize positions relative to centroid
    rel = pts - np.array([cx, cy])

    if grid_size:
        # Map to grid cells
        extent = max(abs(rel.min()), abs(rel.max())) * 1.1
        if extent < 1:
            extent = 1
        normalized = (rel / extent + 1) / 2  # to [0, 1]
        gx = np.clip((normalized[:, 0] * grid_size).astype(int), 0, grid_size - 1)
        gy = np.clip((normalized[:, 1] * grid_size).astype(int), 0, grid_size - 1)

        grid = {}
        for i in range(len(dots)):
            key = f'{gx[i]},{gy[i]}'
            grid[key] = grid.get(key, 0) + 1

        return {
            'count': len(dots),
            'center': (float(cx), float(cy)),
            'grid': grid,
            'grid_size': grid_size,
        }

    return {
        'count': len(dots),
        'center': (float(cx), float(cy)),
        'mean_area': float(areas.mean()),
        'std_area': float(areas.std()),
        'positions': rel.tolist(),
    }
