# 🔬 Kanji DVC — Halftone Pattern Fingerprinting

Unique physical card identification via halftone printing pattern analysis.

## Goal

Answer: **"Is this the same physical card I scanned before?"**

Determine whether halftone dot patterns can serve as a unique fingerprint for individual physical trading cards — distinguishing one physical print from another, even when they share the same artwork/card ID.

## How It Works

```
Image → Find kanji 郎 (translation + scale only — fast, no rotation search)
      → Align to canonical frame (translation + scale corrected, rotation preserved)
      → Filter: background leveling → bilateral → contrast stretch → sharpen
      → Separate colors via LAB space (yellow, magenta, cyan, black channels)
      → Extract per-color 2D pattern images (the fingerprint)
      → Compare: rotation search + NCC correlation + plate registration offsets
```

Each color plate is extracted as a standalone 2D grayscale image. The pattern IS the fingerprint — no blob detection, no grid statistics, no dimensionality reduction.

**Rotation is handled at comparison time**, not preprocessing. For each color pair, we search ±10° in 0.5° steps to find the angle that maximizes NCC. This uses ALL the dot data as alignment reference — hundreds of dots voting on the best angle is far more precise than guessing rotation from the kanji shape during template matching.

## What We Found

### Black channel is the strongest signal
- 70% coverage, sharp dot edges, clear structure
- Black halftone pattern visible beyond the kanji text itself
- Best candidate for primary fingerprint
- Consistently highest NCC in pairwise comparisons (0.24–0.69)

### Yellow and magenta have real data
- 11–14% nonzero coverage
- Softer than black but usable
- Plate registration offsets (yellow↔magenta, magenta↔black) show separation between same-card rescans and cross-card comparisons

### Cyan is nearly dead on these cards
- ~1% nonzero — barely any cyan ink
- Cross-color offsets involving cyan are garbage
- Should be dropped from analysis for this card type

### Rotation search works
- angle-1 vs straight-2 needed **6.0° rotation correction** → NCC jumped to 0.48 (black: 0.69)
- straight-1 vs straight-2 needed only 1.5° — small angle, but pixel NCC still low
- Confirms capture angles were genuinely different across scans
- Per-color independent rotation search is more precise than single upfront guess

### Pixel-level NCC remains weak
Even with perfect rotation correction, same-card rescans score 0.12–0.48 NCC. Individual halftone dots don't line up pixel-for-pixel between captures — sub-pixel position and size variations break direct correlation.

### Plate registration offsets are the promising signal
Same-card rescans show sub-pixel offset stability; cross-card shows larger shifts:

| Metric | Same-card rescans | Cross-card |
|---|---|---|
| yellow↔magenta offset diff | 0.22px | 0.42–0.78px |
| magenta↔black offset diff | 0.01–0.03px | 0.14–0.16px |

This is physically what makes each print unique — the color plates are registered slightly differently on each physical print.

## Architecture — Modular & Composable

```
kanji-dvc/
├── server.cjs          # Express server (port 3061), API endpoints
├── dvc.py              # Orchestrator: process inbox + compare
├── align.py            # Kanji finding (translation + scale) + canonical frame alignment
├── filters.py          # Preprocessing: level → bilateral → contrast → sharpen → LAB separation
├── patterns.py         # Pattern extraction, storage, rotation search, correlation, visual maps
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
# align.py — find kanji (fast, no rotation search) + align
from align import find_kanji, align_to_reference
bbox, scale, conf, method = find_kanji(img_bgr, templates_dir)
aligned = align_to_reference(img_bgr, bbox)  # translation + scale only

# filters.py — preprocessing chain
from filters import full_pipeline
channels, processed_rgb = full_pipeline(aligned_rgb)

# patterns.py — extract + compare with rotation search
from patterns import extract_patterns, correlate, create_pattern_map
patterns, mask = extract_patterns(aligned_rgb)
# correlate() searches ±10° at 0.5° steps per color channel
score = correlate(patterns_a, patterns_b, mask_a, mask_b)
create_pattern_map(patterns, mask, 'map.png')
```

### Key Design Decisions

- **No rotation search during preprocessing** — just translation + scale. 10× faster than brute-force multi-rotation template matching. Rotation is handled at comparison time using all the dot data.
- **Per-color independent rotation search** — each color pair gets its own optimal rotation angle. More precise than committing to one upfront guess from the kanji shape.
- **Canonical 1200×1200 frame** — all images aligned to same coordinate space. Kanji centered at (600,600), width normalized to 400px.
- **LAB color separation** — cleaner than RGB thresholding. Yellow = high B, magenta = high A, black = inverse L.
- **Validity mask** — BORDER_CONSTANT (black fill) + mask excludes non-image regions from correlation. No border replication artifacts.
- **Plate registration offsets** — phase correlation between color channels measures sub-pixel plate misregistration. This is physically what makes each print unique.

## Dashboard

**URL:** http://localhost:3061

| Tab | Description |
|---|---|
| Gallery | Grid of processed cards with aligned image + pattern stats |
| Detail | Aligned image → pattern map (2×2) → overlay → individual color patterns |
| Compare | All pairs sorted by NCC, per-color scores, best rotation angle, plate registration offset table |
| Sidebar | Inbox (pending), Processed (with scale/confidence) |
| Drag-drop | Drop images anywhere to upload |

## Output Files (per image)

| File | Description |
|---|---|
| `<name>-aligned.png` | Image aligned to canonical 1200×1200 frame (kanji centered, normalized, rotation preserved) |
| `<name>-patternmap.png` | 2×2 grid: each color channel as colored dots on dark background |
| `<name>-overlay.png` | All colors combined on one image showing full halftone structure |
| `<name>-pattern-yellow.png` | Yellow channel pattern (grayscale) |
| `<name>-pattern-magenta.png` | Magenta channel pattern |
| `<name>-pattern-cyan.png` | Cyan channel pattern |
| `<name>-pattern-black.png` | Black channel pattern |
| `<name>-mask.png` | Validity mask (white = real image content, black = border fill) |
| `<name>-result.json` | Alignment info, pattern stats, confidence |
| `comparison-report.json` | Full correlation matrix (with best angles) + plate offsets |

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

## Status

- [x] Alignment module (translation + scale — no rotation search)
- [x] Filter pipeline (level → bilateral → contrast → sharpen → separate)
- [x] Per-color pattern extraction + storage
- [x] Pattern correlation with per-color rotation search (±10° at 0.5° steps)
- [x] Plate registration offset measurement
- [x] Visual pattern maps (2×2 grid + overlay)
- [x] Dashboard
- [ ] Focus on black channel as primary fingerprint
- [ ] Drop cyan from analysis (negligible on these cards)
- [ ] Collect multiple physical cards for real DVC test
- [ ] Tune plate registration offset as primary comparison metric
- [ ] Explore sub-pixel registration or frequency-domain correlation (pixel NCC too weak)

## Context

Follow-up to the kanji-finder project (`~/.openclaw/kanji-finder/`), which built initial halftone dot detection + grid fingerprinting. That project showed promising blob detection but grid-based comparison couldn't distinguish same-card rescans from different cards. This project pivots to direct pattern image correlation with comparison-time rotation search and plate registration offsets.

---

*Built 2026-12-01.*
