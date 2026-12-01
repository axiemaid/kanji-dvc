"""
Comparison module — similarity metrics between fingerprints and blob sets.

Multiple comparison strategies:
- Grid-based: Jaccard on cell presence + weighted mass overlap (fast, coarse)
- Blob-matching: Nearest-neighbor matching of individual dots (precise, alignment-dependent)

Usage:
    from compare import grid_compare, blob_match_score, compare_all
"""

import os
import json
import numpy as np
from collections import defaultdict


def load_fingerprints(processed_dir):
    """Load all result.json files from a directory."""
    fps = {}
    for f in os.listdir(processed_dir):
        if not f.endswith('-result.json'):
            continue
        data = json.load(open(os.path.join(processed_dir, f)))
        if data.get('success') and data.get('fingerprint'):
            name = f.replace('-result.json', '')
            fps[name] = data
    return fps


def jaccard_cells(fp_a, fp_b):
    """Grid cell presence overlap (0–1)."""
    ca = set(fp_a.keys())
    cb = set(fp_b.keys())
    if not ca and not cb:
        return 1.0
    return len(ca & cb) / len(ca | cb)


def weighted_jaccard(fp_a, fp_b, color=None):
    """Weighted overlap of color mass in shared cells (0–1)."""
    cells = set(fp_a.keys()) | set(fp_b.keys())
    if not cells:
        return 1.0
    mn = mx = 0
    for c in cells:
        if color:
            av = fp_a.get(c, {}).get(color, 0)
            bv = fp_b.get(c, {}).get(color, 0)
        else:
            av = sum(fp_a.get(c, {}).values())
            bv = sum(fp_b.get(c, {}).values())
        mn += min(av, bv)
        mx += max(av, bv)
    return mn / mx if mx > 0 else 0.0


def grid_compare(fp_a, fp_b):
    """Full grid-based comparison suite."""
    return {
        'overall_jaccard': round(jaccard_cells(fp_a, fp_b), 4),
        'weighted_jaccard': round(weighted_jaccard(fp_a, fp_b), 4),
        'magenta_jaccard': round(weighted_jaccard(fp_a, fp_b, 'magenta'), 4),
        'yellow_jaccard': round(weighted_jaccard(fp_a, fp_b, 'yellow'), 4),
    }


def blob_match_score(blobs_a, blobs_b, match_radius=0.15):
    """
    Nearest-neighbor blob matching between two blob sets.

    For each blob in A, find the nearest blob of the same color in B.
    If within match_radius (normalized units), it's a match. Measures:
    - Match rate: fraction of A blobs matched to B
    - Position error: mean distance of matched pairs
    - Size ratio: mean size ratio of matched pairs

    This is the precise comparison — requires aligned images to be meaningful.

    Args:
        blobs_a/b: List of {color, rel_x, rel_y, size} (normalized positions)
        match_radius: Max normalized distance to count as a match

    Returns:
        {
            'match_rate': 0–1,
            'mean_pos_error': float (normalized distance),
            'mean_size_ratio': float,
            'per_color': {color: {match_rate, mean_pos_error, ...}},
            'unmatched_a': count,
            'unmatched_b': count,
        }
    """
    results = {}
    total_matches = 0
    total_a = 0
    total_b = 0
    all_pos_errors = []
    all_size_ratios = []

    for color in ['yellow', 'magenta', 'cyan']:
        a_list = [b for b in blobs_a if b['color'] == color]
        b_list = [b for b in blobs_b if b['color'] == color]
        total_a += len(a_list)
        total_b += len(b_list)

        if not a_list or not b_list:
            results[color] = {
                'match_rate': 0.0,
                'mean_pos_error': None,
                'mean_size_ratio': None,
                'count_a': len(a_list),
                'count_b': len(b_list),
            }
            continue

        # Build KD-tree-like structure (simple — N is small)
        b_arr = np.array([[b['rel_x'], b['rel_y']] for b in b_list])
        b_sizes = np.array([b['size'] for b in b_list])
        b_used = np.zeros(len(b_list), dtype=bool)

        color_matches = 0
        color_errors = []
        color_ratios = []

        for a in a_list:
            ax, ay = a['rel_x'], a['rel_y']
            dists = np.sqrt((b_arr[:, 0] - ax) ** 2 + (b_arr[:, 1] - ay) ** 2)
            # Find nearest unused B blob
            for _ in range(len(b_list)):
                idx = np.argmin(dists)
                if b_used[idx]:
                    dists[idx] = np.inf
                    continue
                if dists[idx] <= match_radius:
                    b_used[idx] = True
                    color_matches += 1
                    color_errors.append(dists[idx])
                    sz_ratio = a['size'] / max(b_sizes[idx], 1)
                    color_ratios.append(min(sz_ratio, 1 / max(sz_ratio, 0.001)))
                break

        mr = color_matches / max(len(a_list), 1)
        mpe = float(np.mean(color_errors)) if color_errors else None
        msr = float(np.mean(color_ratios)) if color_ratios else None

        results[color] = {
            'match_rate': round(mr, 4),
            'mean_pos_error': round(mpe, 4) if mpe is not None else None,
            'mean_size_ratio': round(msr, 4) if msr is not None else None,
            'count_a': len(a_list),
            'count_b': len(b_list),
        }

        total_matches += color_matches
        all_pos_errors.extend(color_errors)
        all_size_ratios.extend(color_ratios)

    overall_rate = total_matches / max(total_a, 1)

    return {
        'match_rate': round(overall_rate, 4),
        'mean_pos_error': round(float(np.mean(all_pos_errors)), 4) if all_pos_errors else None,
        'mean_size_ratio': round(float(np.mean(all_size_ratios)), 4) if all_size_ratios else None,
        'per_color': results,
        'unmatched_a': total_a - total_matches,
        'unmatched_b': total_b - total_matches,
    }


def compare_all(processed_dir):
    """
    Compare all fingerprints in a directory (grid-based).

    Returns similarity matrices for all pairs.
    """
    fps = load_fingerprints(processed_dir)
    names = sorted(fps.keys())

    if len(names) < 2:
        return {'names': names, 'summary': {'note': 'Need ≥2 fingerprints'}}

    matrices = {m: {a: {} for a in names} for m in
                ['overall', 'weighted', 'magenta', 'yellow']}

    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                for m in matrices:
                    matrices[m][a][b] = 1.0
            elif j > i:
                fa, fb = fps[a]['fingerprint'], fps[b]['fingerprint']
                matrices['overall'][a][b] = round(jaccard_cells(fa, fb), 3)
                matrices['weighted'][a][b] = round(weighted_jaccard(fa, fb), 3)
                matrices['magenta'][a][b] = round(weighted_jaccard(fa, fb, 'magenta'), 3)
                matrices['yellow'][a][b] = round(weighted_jaccard(fa, fb, 'yellow'), 3)
                for m in matrices:
                    matrices[m][b][a] = matrices[m][a][b]

    # Summary
    all_o, all_m = [], []
    for a in names:
        for b in names:
            if a != b:
                all_o.append(matrices['overall'][a][b])
                all_m.append(matrices['magenta'][a][b])

    return {
        'names': names,
        'overall_jaccard': matrices['overall'],
        'weighted_jaccard': matrices['weighted'],
        'magenta_jaccard': matrices['magenta'],
        'yellow_jaccard': matrices['yellow'],
        'summary': {
            'lowest_jaccard': round(min(all_o), 3) if all_o else 0,
            'highest_jaccard': round(max(all_o), 3) if all_o else 0,
            'lowest_magenta': round(min(all_m), 3) if all_m else 0,
            'highest_magenta': round(max(all_m), 3) if all_m else 0,
            'count': len(names),
        }
    }
