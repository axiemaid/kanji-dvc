# 🔬 Kanji DVC — Halftone Pattern Fingerprinting

Unique physical card identification via halftone printing pattern analysis.

## Goal

Answer: **"Is this the same physical card I scanned before?"**

Determine whether halftone dot patterns can serve as a unique fingerprint for individual physical trading cards — distinguishing one physical print from another, even when they share the same artwork/card ID.

## How It Works

```
Image → Find kanji 郎 (multi-scale, multi-rotation template matching)
      → Align to canonical frame (rotation + scale + translation corrected)
      → Filter: background leveling → bilateral → contrast stretch → sharpen
      → Separate colors via LAB space (yellow, magenta, cyan, black channels)
      → Extract per-color 2D pattern images
      → Fingerprint: phase correlation of yellow-vs-K and magenta-vs-K → 4 numbers
      → Compare: Euclidean distance between 4-number vectors
```

## The Fingerprint

The identity of a physical card is captured in **4 numbers**: the registration offsets of the yellow and magenta color plates against the black (K) plate.

```
fingerprint = [Y_dx, Y_dy, M_dx, M_dy]
```

- **Black is the anchor** — same on every copy of a card code, so it's the reference, not the identity
- **Yellow-vs-K (dx, dy)** — where the yellow plate sits relative to black
- **Magenta-vs-K (dx, dy)** — where the magenta plate sits relative to black
- **Cyan dropped** — near-empty on these cards (~1% coverage)
- Measured by phase correlation within each image (sub-pixel)

Two images are compared by the **Euclidean distance** between their 4-number vectors.

## Results

### Fingerprint Table

| Image | Y dx | Y dy | M dx | M dy |
|---|---|---|---|---|
| IMG_004 (different card) | -1.346 | -1.752 | -0.010 | -0.022 |
| microscope-angle-1 | 0.690 | 0.778 | -0.121 | 0.015 |
| microscope-straight-1 | 0.923 | 1.322 | -0.087 | 0.018 |
| microscope-straight-2 | 0.655 | 0.599 | -0.120 | 0.011 |
| phone-camera | 0.054 | -0.271 | -0.201 | 0.243 |

### Pairwise Distances

| Pair | Distance | Label |
|---|---|---|
| angle-1 vs straight-2 | 0.18 | same copy |
| angle-1 vs straight-1 | 0.59 | same copy |
| straight-1 vs straight-2 | 0.77 | same copy |
| straight-2 vs phone-camera | 1.09 | same copy |
| angle-1 vs phone-camera | 1.25 | same copy |
| straight-1 vs phone-camera | 1.83 | same copy |
| IMG_004 vs phone-camera | 2.06 | different copy |
| IMG_004 vs straight-2 | 3.09 | different copy |
| IMG_004 vs angle-1 | 3.25 | different copy |
| IMG_004 vs straight-1 | 3.82 | different copy |

### Separation

- **Same-copy range:** 0.18–1.83 (mean 0.95)
- **Different-copy range:** 2.06–3.82 (mean 3.06)
- **Gap:** 0.23 — groups don't overlap
- **Suggested threshold:** 1.95

The same-card pairs (including the tilted angle shot and phone camera capture) all cluster below 1.83. The different-card pair (IMG_004, same artwork but different physical print) starts at 2.06. Clear separation.

## Architecture

```
kanji-dvc/
├── server.cjs          # Express server (port 3061), API endpoints
├── dvc.py              # Orchestrator: process inbox + fingerprint comparison
├── align.py            # Kanji finding (multi-rotation) + canonical frame alignment
├── filters.py          # Preprocessing: level → bilateral → contrast → sharpen → LAB separation
├── patterns.py         # Pattern extraction, fingerprint, comparison, visual maps
├── compare.py          # Legacy grid/blob comparison (from kanji-finder)
├── blobs.py            # Legacy blob detection (from kanji-finder)
├── templates/          # Kanji reference templates (microscope + phone)
├── static/
│   └── index.html      # Dashboard UI (layer viewer)
├── inbox/              # Drop images here
├── output/             # All results land here
└── README.md           # This file
```

### Module Usage

```python
# align.py — find kanji with rotation + align
from align import find_kanji, align_to_reference
bbox, angle, scale, conf, method = find_kanji(img_bgr, templates_dir)
aligned = align_to_reference(img_bgr, bbox, angle)  # rotation corrected

# filters.py — preprocessing chain
from filters import full_pipeline
channels, processed_rgb = full_pipeline(aligned_rgb)

# patterns.py — extract patterns + fingerprint
from patterns import extract_patterns, extract_fingerprint, fingerprint_distance
patterns, mask = extract_patterns(aligned_rgb)
fp = extract_fingerprint(patterns, mask)  # {yellow_vs_k: {dx, dy}, magenta_vs_k: {dx, dy}}
dist = fingerprint_distance(fp_a, fp_b)   # Euclidean distance between 4-number vectors
```

### Key Design Decisions

- **Rotation corrected during alignment** — detected angle applied in the affine transform. Plate registration offsets are directional vectors; if a photo is tilted, every offset vector rotates with it. Correcting rotation upstream ensures all offsets are measured in a consistent upright frame.
- **Three-stage angle search** — 0° fast pass → coarse ±20° in 2° steps → fine ±2° refinement at 0.5° steps. Always runs coarse search (not just fallback) because 0° can pass threshold but still be wrong.
- **Black as anchor, not identity** — black layer is the same on every copy of a card code. Identity is HOW the color plates are registered against black, not black itself.
- **4-number fingerprint** — Y-vs-K (dx,dy) + M-vs-K (dx,dy). Minimal, physically meaningful, directly measurable.
- **Phase correlation** — sub-pixel offset measurement between color plates within a single image.
- **Euclidean distance comparison** — simple, no weighting, no ML. The 4 numbers have similar scales.
- **Canonical 1200×1200 frame** — kanji centered at (600,600), width normalized to 400px.
- **LAB color separation** — L→black (inverted), A→magenta, B→yellow. Cleaner than RGB thresholding.
- **Validity mask** — BORDER_CONSTANT + mask excludes non-image regions from all calculations.

## Dashboard

**URL:** http://localhost:3061

| Tab | Description |
|---|---|
| Sidebar | Processed images with angle/confidence |
| Detail | Aligned → pattern map (2×2) → overlay → 4 color channels → mask |
| Drag-drop | Drop images anywhere to upload to inbox and auto-process |

## Output Files (per image)

| File | Description |
|---|---|
| `<name>-aligned.png` | Image aligned to canonical 1200×1200 frame (rotation corrected) |
| `<name>-patternmap.png` | 2×2 grid: each color channel as colored dots on dark background |
| `<name>-overlay.png` | All colors combined on one image |
| `<name>-pattern-yellow.png` | Yellow channel pattern (grayscale) |
| `<name>-pattern-magenta.png` | Magenta channel pattern |
| `<name>-pattern-cyan.png` | Cyan channel pattern |
| `<name>-pattern-black.png` | Black channel pattern |
| `<name>-mask.png` | Validity mask (white = real content) |
| `<name>-result.json` | Alignment info, pattern stats, fingerprint vector, confidence |
| `comparison-report.json` | Full fingerprint table + pairwise distances + summary |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/files` | List inbox + processed |
| GET | `/api/image/:filename` | Serve inbox image |
| POST | `/api/process-all` | Process all inbox images |
| GET | `/api/compare` | Get fingerprint comparison report |
| POST | `/api/upload` | Upload file (drag-drop) |

## Dependencies

**Node.js:** express

**Python:** numpy, opencv-python, Pillow, scipy

## Status

- [x] Alignment module (rotation + scale + translation)
- [x] Filter pipeline (level → bilateral → contrast → sharpen → separate)
- [x] Per-color pattern extraction + storage
- [x] Fingerprint extraction (Y-vs-K, M-vs-K via phase correlation)
- [x] Euclidean distance comparison
- [x] Same-copy vs different-copy separation (gap = 0.23, no overlap)
- [x] Visual pattern maps (2×2 grid + overlay)
- [x] Dashboard (layer viewer)
- [x] New kanji templates from microscope captures
- [ ] Calibration set: 3 physical cards × 4 photos each (12 images)
- [ ] Threshold setting from calibration data
- [ ] Sanity check: 0.5px artificial shift test
- [ ] Sanity check: lens chromatic aberration test (kanji center vs corner)
- [ ] Histogram visualization of same-copy vs different-copy distributions

## Calibration Protocol

To set a production threshold:

1. **Collect**: 3 physical copies of the same card code, 4 photos each with small variations in tilt, position, and lighting (12 images total)
2. **Process**: run all through the pipeline
3. **Output**: table of 4 numbers per image, table of all pairwise distances labeled same-copy (18 pairs) or different-copy (48 pairs), histogram of both groups
4. **Threshold**: if groups don't overlap, set threshold in the gap. If they overlap, add more measuring spots or a second feature.

## Sanity Checks

Before trusting results:

1. **Shift test**: artificially shift the yellow channel of one image by 0.5px — confirm measured offset changes by 0.5px
2. **Lens aberration test**: photograph one card with kanji at center of frame, then near corner — if offset changes, chromatic aberration is contributing and needs correction

## Context

Follow-up to the kanji-finder project (`~/.openclaw/kanji-finder/`), which built initial halftone dot detection + grid fingerprinting. That project showed promising blob detection but grid-based comparison couldn't distinguish same-card rescans from different cards. This project uses plate registration offsets as a 4-number fingerprint with clear same-copy/different-copy separation.

---

*Built 2026-12-01.*
