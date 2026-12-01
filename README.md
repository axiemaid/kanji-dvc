# 🔬 Kanji DVC — Halftone Pattern Fingerprinting

Unique physical card identification via halftone printing pattern analysis.

## Goal

Answer: **"Is this the same physical card I scanned before?"**

Determine whether halftone dot patterns can serve as a unique fingerprint for individual physical trading cards — distinguishing one physical print from another, even when they share the same artwork/card ID.

## How It Works

```
Image → Find kanji 郎 (multi-scale, multi-rotation template matching)
      → Align to canonical frame (rotation, scale, translation corrected)
      → Filter: background leveling → bilateral → contrast stretch → sharpen
      → Separate colors via LAB space (yellow, magenta, cyan, black channels)
      → Extract per-color 2D pattern images (the fingerprint)
      → Compare: NCC correlation + plate registration offsets
```

Each color plate is extracted as a standalone 2D grayscale image. The pattern IS the fingerprint — no blob detection, no grid statistics, no dimensionality reduction. Direct image correlation between aligned patterns.

## What We Found

### Black channel is the strongest signal
- 70% coverage, sharp dot edges, clear structure
- Black halftone pattern visible beyond the kanji text itself
- Best candidate for primary fingerprint

### Yellow and magenta have real data
- 28–35% nonzero coverage
- Softer than black but usable
- Plate registration offsets (yellow↔magenta, magenta↔black) show separation between same-card rescans and cross-card comparisons

### Cyan is nearly dead on these cards
- ~2.5% nonzero — barely any cyan ink
- Cross-color offsets involving cyan are garbage
- Should be dropped from analysis for this card type

### Plate registration offsets are the promising signal
Same-card rescans show sub-pixel offset stability; cross-card shows larger shifts:

| Metric | Same-card rescans | Cross-card |
|---|---|---|
| yellow↔magenta offset diff | 0.22px | 0.42px |
| magenta↔black offset diff | 0.01px | 0.14px |

Full-image NCC is still weak (0.05–0.46) — individual dots don't align pixel-perfectly between captures even after alignment. Plate registration offset approach is more promising.

## Architecture — Modular & Composable

```
kanji-dvc/
├── server.cjs          # Express server (port 3061), API endpoints
├── dvc.py              # Orchestrator: process inbox + compare
├── align.py            # Kanji finding (multi-rotation) + canonical frame alignment
├── filters.py          # Preprocessing: level → bilateral → contrast → sharpen → LAB separation
├── patterns.py         # Pattern extraction, storage, correlation, visual maps
├── compare.py          # Legacy grid/blob comparison (from kanji-finder)
├── blobs.py            # Legacy blob detection (from kanji-finder)
├── static/
│   └── index.html      # Dashboard UI
├── inbox/              # Drop images here
├── output/             # All results land here
└── README.md           # This file
```

### Module Usage

```python
# align.py — find kanji with rotation + align
from align import find_kanji, align_to_reference
bbox, angle, scale, conf, method = find_kanji(img_bgr, templates_dir)
aligned = align_to_reference(img_bgr, bbox, angle)

# filters.py — preprocessing chain
from filters import full_pipeline
channels, processed_rgb = full_pipeline(aligned_rgb)

# patterns.py — extract + compare
from patterns import extract_patterns, correlate, create_pattern_map
patterns, mask = extract_patterns(aligned_rgb)
score = correlate(patterns_a, patterns_b, mask_a, mask_b)
create_pattern_map(patterns, mask, 'map.png')
```

## Dashboard

**URL:** http://localhost:3061

| Tab | Description |
|---|---|
| Gallery | Grid of processed cards with aligned image + pattern stats |
| Detail | Aligned image → pattern map (2×2) → overlay → individual color patterns |
| Compare | All pairs sorted by NCC, per-color scores, plate registration offset table |
| Sidebar | Inbox (pending), Processed (with angle/confidence) |
| Drag-drop | Drop images anywhere to upload |

## Output Files (per image)

| File | Description |
|---|---|
| `<name>-aligned.png` | Image aligned to canonical 1200×1200 frame (kanji centered, upright, normalized) |
| `<name>-patternmap.png` | 2×2 grid: each color channel as colored dots on dark background |
| `<name>-overlay.png` | All colors combined on one image |
| `<name>-pattern-yellow.png` | Yellow channel pattern (grayscale) |
| `<name>-pattern-magenta.png` | Magenta channel pattern |
| `<name>-pattern-cyan.png` | Cyan channel pattern |
| `<name>-pattern-black.png` | Black channel pattern |
| `<name>-mask.png` | Validity mask (white = real image content, black = border fill) |
| `<name>-result.json` | Alignment info, pattern stats, confidence |
| `comparison-report.json` | Full correlation matrix + plate offsets |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/files` | List inbox + processed |
| GET | `/api/image/:filename` | Serve inbox image |
| POST | `/api/process-all` | Process all inbox images |
| GET | `/api/compare` | Get comparison report |
| POST | `/api/upload` | Upload file (drag-drop) |

## Dependencies

**Node.js:** express

**Python:** numpy, opencv-python, Pillow, scipy

**Templates:** Uses kanji-finder's templates (`~/.openclaw/kanji-finder/templates/`)

## Key Design Decisions

- **Multi-rotation template matching** — searches ±20° in 2° steps at 10 scales. Finds kanji even when card is tilted.
- **Canonical 1200×1200 frame** — all images aligned to same coordinate space. Kanji centered at (600,600), width normalized to 400px.
- **LAB color separation** — cleaner than RGB thresholding. Yellow = high B, magenta = high A, black = inverse L.
- **Validity mask** — BORDER_CONSTANT (black fill) + mask excludes non-image regions from correlation. No border replication artifacts.
- **Plate registration offsets** — phase correlation between color channels measures sub-pixel plate misregistration. This is physically what makes each print unique.

## Status

- [x] Alignment module (rotation + scale + translation)
- [x] Filter pipeline (level → bilateral → contrast → sharpen → separate)
- [x] Per-color pattern extraction + storage
- [x] Pattern correlation (NCC + MSE + SSIM)
- [x] Plate registration offset measurement
- [x] Visual pattern maps (2×2 grid + overlay)
- [x] Dashboard
- [ ] Focus on black channel as primary fingerprint
- [ ] Drop cyan from analysis (negligible on these cards)
- [ ] Collect multiple physical cards for real DVC test
- [ ] Tune plate registration offset as primary comparison metric

## Context

Follow-up to the kanji-finder project (`~/.openclaw/kanji-finder/`), which built initial halftone dot detection + grid fingerprinting. That project showed promising blob detection but grid-based comparison couldn't distinguish same-card rescans from different cards. This project pivots to direct pattern image correlation and plate registration offsets.

---

*Built 2026-12-01.*
