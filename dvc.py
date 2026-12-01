#!/usr/bin/env python3
"""
DVC Analysis Script — Pattern-based halftone fingerprinting.

Full pipeline:
1. Find kanji 郎 with rotation/scale detection (align.find_kanji)
2. Align every image to canonical frame (align.align_to_reference)
3. Apply filters: level → bilateral → contrast → sharpen (filters.full_pipeline)
4. Extract per-color 2D halftone patterns (patterns.extract_patterns)
5. Compare via direct image correlation + cross-color plate offset (patterns.correlate)
6. Report: rescan noise vs cross-card differences

The pattern IS the fingerprint — no blobs, no grid, no statistics.
Each color plate is stored as a grayscale image and compared directly.

Usage:
    python3 dvc.py                    # process inbox + compare
    python3 dvc.py --compare-only     # just compare existing output
    python3 dvc.py --verbose          # print per-pattern stats
"""

import sys
import os
import json
import argparse
import numpy as np
import cv2

# Local modules
from align import find_kanji, align_to_reference
from patterns import (extract_patterns, save_patterns, load_patterns,
                        correlate, cross_color_offset, compare_all_patterns,
                        create_pattern_map, create_overlay_map,
                        extract_fingerprint, fingerprint_vector, fingerprint_distance,
                        compare_fingerprints)
from black_dots import (extract_dot_centers_highprecision, compare_dot_sets,
                          dot_fingerprint)

# Defaults
ROOT = os.path.dirname(os.path.abspath(__file__))
INBOX = os.path.join(ROOT, 'inbox')
OUTPUT = os.path.join(ROOT, 'output')
TEMPLATES = os.path.join(ROOT, 'templates')

TARGET_KANJI_W = 400
CROP_SIZE = 1200


def process_image(img_path, basename, templates_dir, verbose=False):
    """
    Process a single image: find kanji → align → filter → extract patterns.

    Returns result dict.
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return {'basename': basename, 'success': False, 'error': 'Could not read image'}

    h, w = img_bgr.shape[:2]
    print(f"  Processing {basename} ({w}x{h})...")

    # Step 1: Find kanji with rotation
    bbox, angle, scale, conf, method = find_kanji(img_bgr, templates_dir)

    if bbox is None:
        print(f"    FAILED: no kanji (conf={conf:.3f}, method={method})")
        return {
            'basename': basename,
            'success': False,
            'error': f'No kanji found (conf={conf:.3f})',
            'image_size': [w, h],
        }

    x1, y1, x2, y2 = bbox
    kw, kh = x2 - x1, y2 - y1
    print(f"    Kanji: bbox=[{x1},{y1},{x2},{y2}] ({kw}x{kh}) "
          f"angle={angle:.1f}° scale={scale:.1f}x conf={conf:.3f}")

    # Step 2: Align to canonical frame (rotation + scale + translation)
    aligned = align_to_reference(img_bgr, bbox, angle,
                                 target_kanji_w=TARGET_KANJI_W,
                                 crop_size=CROP_SIZE)
    ah, aw = aligned.shape[:2]
    print(f"    Aligned: {aw}x{ah}")

    # Step 3+4: Filter + extract per-color patterns
    aligned_rgb = np.array(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB), dtype=np.float64)
    patterns, mask = extract_patterns(aligned_rgb)

    # Print pattern stats
    for name, pat in patterns.items():
        nz = (pat > 10).sum() / pat.size * 100
        print(f"    Pattern {name:>8}: mean={pat.mean():.1f} std={pat.std():.1f} "
              f"nonzero={nz:.1f}% range=[{pat.min()},{pat.max()}]")

    # Step 5: Save pattern images + visual maps
    meta = save_patterns(patterns, mask, OUTPUT, basename)
    cv2.imwrite(os.path.join(OUTPUT, f'{basename}-aligned.png'), aligned)

    # Visual maps
    create_pattern_map(patterns, mask, os.path.join(OUTPUT, f'{basename}-patternmap.png'))
    create_overlay_map(patterns, mask, os.path.join(OUTPUT, f'{basename}-overlay.png'))

    # Extract fingerprint: Y-vs-K and M-vs-K offsets
    fp = extract_fingerprint(patterns, mask)
    fp_vec = fingerprint_vector(fp) if fp else None

    # Extract black dot centroids (lens-invariant fingerprint)
    black_dots, grid_shape = extract_dot_centers_highprecision(
        patterns['black'], mask)
    print(f"    Black dots: {len(black_dots)} detected")

    result = {
        'basename': basename,
        'success': True,
        'image_size': [w, h],
        'aligned_size': [aw, ah],
        'kanji_bbox': [x1, y1, x2, y2],
        'kanji_size': [kw, kh],
        'angle': round(angle, 2),
        'scale': scale,
        'confidence': round(conf, 4),
        'method': method,
        'pattern_stats': meta['stats'],
        'fingerprint': {
            'yellow_vs_k': fp.get('yellow_vs_k') if fp else None,
            'magenta_vs_k': fp.get('magenta_vs_k') if fp else None,
            'vector': fp_vec,
        } if fp else None,
        'black_dot_count': len(black_dots),
    }

    if verbose:
        # Detailed per-color analysis
        from filters import full_pipeline
        channels, processed = full_pipeline(aligned_rgb)
        cv2.imwrite(os.path.join(OUTPUT, f'{basename}-processed.png'),
                    cv2.cvtColor(processed.astype(np.uint8), cv2.COLOR_RGB2BGR))

    return result


def run_comparison(results):
    """
    Compare all processed pattern sets.
    """
    names = sorted(results.keys())
    if len(names) < 2:
        return {'note': 'Need ≥2 images to compare'}

    report = compare_all_patterns(OUTPUT)

    return report


def main():
    parser = argparse.ArgumentParser(
        description='DVC: pattern-based halftone fingerprinting')
    parser.add_argument('--compare-only', action='store_true',
                        help='Skip processing, just compare existing output')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Save processed (pre-separation) image too')
    parser.add_argument('--inbox', default=INBOX, help='Input directory')
    parser.add_argument('--output', default=OUTPUT, help='Output directory')
    parser.add_argument('--templates', default=TEMPLATES, help='Templates directory')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load existing results
    results = {}
    for f in os.listdir(args.output):
        if f.endswith('-result.json'):
            data = json.load(open(os.path.join(args.output, f)))
            if data.get('success'):
                results[data['basename']] = data

    if not args.compare_only:
        # Process new images from inbox
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.heic', '.HEIC',
                      '.JPG', '.JPEG', '.PNG', '.WEBP')
        inbox_files = [f for f in os.listdir(args.inbox)
                       if f.endswith(extensions) and not f.startswith('.')]

        if not inbox_files:
            print("No images in inbox/. Drop images and re-run.")
        else:
            print(f"Found {len(inbox_files)} image(s) in inbox/")
            seen_basenames = set()
            for fname in sorted(inbox_files):
                # Convert HEIC if needed
                fpath = os.path.join(args.inbox, fname)
                if fname.lower().endswith('.heic'):
                    converted = os.path.join(args.inbox, fname.rsplit('.', 1)[0] + '.jpg')
                    os.system(f'/usr/bin/sips -s format jpeg "{fpath}" --out "{converted}" 2>/dev/null')
                    fpath = converted
                    fname = os.path.basename(converted)

                basename = os.path.splitext(fname)[0]
                # Skip if already processed (e.g. both .HEIC and .jpg exist)
                if basename in seen_basenames:
                    continue
                seen_basenames.add(basename)

                result = process_image(fpath, basename, args.templates, args.verbose)

                # Save result
                with open(os.path.join(args.output, f'{basename}-result.json'), 'w') as f:
                    json.dump(result, f, indent=2)

                if result['success']:
                    results[basename] = result

            # Refresh from output
            for f in os.listdir(args.output):
                if f.endswith('-result.json'):
                    data = json.load(open(os.path.join(args.output, f)))
                    if data.get('success'):
                        results[data['basename']] = data

    # Run fingerprint comparison
    print(f"\n{'='*70}")
    print(f"FINGERPRINT COMPARISON — {len(results)} images")
    print(f"{'='*70}\n")

    # Determine same-card groups from the data we have
    # microscope-straight-1, microscope-straight-2, microscope-angle-1 = same physical card
    # IMG_004 = different physical card, same card code
    # phone-camera = same physical card as microscope ones, different capture device
    same_card_groups = {
        'card_1': ['1a', '1b', '1c'],
        'card_2': ['2a', '2b', '2c'],
        'card_3': [n for n in results if n.startswith('microscope-') or n == 'phone-camera'],
        'card_4': [n for n in results if n.startswith('IMG_004')],
    }
    # Remove empty groups
    same_card_groups = {k: v for k, v in same_card_groups.items() if v}

    fp_report = compare_fingerprints(args.output, same_card_groups)

    # Build group lookup for dot comparison labels
    group_of = {}
    for group_name, members in same_card_groups.items():
        for m in members:
            group_of[m] = group_name

    # Print fingerprint table
    print("FINGERPRINT TABLE (Y-vs-K dx, dy | M-vs-K dx, dy):")
    print(f"  {'Image':<40} {'Ydx':>8} {'Ydy':>8} {'Mdx':>8} {'Mdy':>8}")
    print("  " + "-" * 78)
    for name in sorted(fp_report['vectors'].keys()):
        vec = fp_report['vectors'][name]
        print(f"  {name:<40} {vec[0]:>8.3f} {vec[1]:>8.3f} {vec[2]:>8.3f} {vec[3]:>8.3f}")

    # Print pairwise distances
    pairs = fp_report.get('pairs', [])
    if pairs:
        print(f"\nPAIRWISE DISTANCES (sorted by Euclidean distance):")
        print(f"  {'Pair':<55} {'Distance':>10} {'Label':>15}")
        print("  " + "-" * 85)
        for p in pairs:
            pair_str = f"{p['a']} vs {p['b']}"
            if len(pair_str) > 53:
                pair_str = pair_str[:50] + "..."
            print(f"  {pair_str:<55} {p['distance']:>10.4f} {p['label']:>15}")

        # Summary
        s = fp_report.get('summary', {})
        print(f"\nSUMMARY:")
        print(f"  Images: {s.get('image_count', 0)}")
        print(f"  Same-copy pairs:     {s.get('same_copy_count', 0)}  "
              f"range [{s.get('same_copy_min', '?')}, {s.get('same_copy_max', '?')}]  "
              f"mean {s.get('same_copy_mean', '?')}")
        print(f"  Different-copy pairs: {s.get('different_copy_count', 0)}  "
              f"range [{s.get('different_copy_min', '?')}, {s.get('different_copy_max', '?')}]  "
              f"mean {s.get('different_copy_mean', '?')}")
        if 'gap' in s:
            gap_status = "OVERLAP" if s.get('overlap') else f"gap={s['gap']}"
            print(f"  Separation: {gap_status}")
            if 'suggested_threshold' in s:
                print(f"  Suggested threshold: {s['suggested_threshold']}")
    else:
        print("Not enough images to compare.")

    # Save dot sets for comparison
    # Save black dot positions alongside patterns
    import pickle
    all_dots = {}
    for n in sorted(results.keys()):
        if results[n].get('black_dot_count', 0) > 0:
            patterns_n, mask_n = load_patterns(args.output, n)
            if patterns_n and 'black' in patterns_n:
                dots, _ = extract_dot_centers_highprecision(patterns_n['black'], mask_n)
                all_dots[n] = dots

    # Black dot comparison
    if len(all_dots) >= 2:
        print(f"\n{'='*70}")
        print(f"BLACK DOT COMPARISON — {len(all_dots)} images")
        print(f"{'='*70}\n")

        print(f"{'Pair':<55} {'Matched':>8} {'UnmA':>6} {'UnmB':>6} {'MeanDisp':>10} {'StdDisp':>10}")
        print("-" * 100)

        dot_names = sorted(all_dots.keys())
        dot_pairs = []
        for i, a in enumerate(dot_names):
            for b in dot_names[i+1:]:
                cmp = compare_dot_sets(all_dots[a], all_dots[b], max_distance=3.0)

                # Determine label
                ga = group_of.get(a, '')
                gb = group_of.get(b, '')
                label = 'same copy' if (ga and ga == gb) else ('different copy' if (ga and gb) else 'unknown')

                dot_pairs.append({
                    'a': a, 'b': b,
                    'matched': cmp['matched'],
                    'unmatched_a': cmp['unmatched_a'],
                    'unmatched_b': cmp['unmatched_b'],
                    'mean_displacement': cmp['mean_displacement'],
                    'std_displacement': cmp['std_displacement'],
                    'label': label,
                })

                pair_str = f"{a} vs {b}"
                if len(pair_str) > 53: pair_str = pair_str[:50] + "..."
                md = f"{cmp['mean_displacement']:.4f}" if cmp['mean_displacement'] is not None else "?"
                sd = f"{cmp['std_displacement']:.4f}" if cmp['std_displacement'] is not None else "?"
                print(f"{pair_str:<55} {cmp['matched']:>8} {cmp['unmatched_a']:>6} {cmp['unmatched_b']:>6} {md:>10} {sd:>10}")

        # Sort by mean displacement
        dot_pairs_sorted = sorted([p for p in dot_pairs if p['mean_displacement'] is not None],
                                   key=lambda x: x['mean_displacement'])
        print(f"\nSorted by mean displacement:")
        for p in dot_pairs_sorted:
            pair_str = f"{p['a']} vs {p['b']}"
            if len(pair_str) > 53: pair_str = pair_str[:50] + "..."
            print(f"  {pair_str:<55} disp={p['mean_displacement']:.4f}  matched={p['matched']}  [{p['label']}]")

    # Save full report
    report_path = os.path.join(args.output, 'comparison-report.json')
    with open(report_path, 'w') as f:
        json.dump(fp_report, f, indent=2, default=str)
    print(f"\nFull report saved to: {report_path}")


if __name__ == '__main__':
    main()
