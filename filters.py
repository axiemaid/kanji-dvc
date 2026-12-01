"""
Filters module — preprocessing pipeline for clean halftone pattern extraction.

Each filter is standalone and composable. Chain them in order:
    align → level → bilateral → contrast → separate colors → extract patterns

Usage:
    from filters import level_background, bilateral_clean, contrast_stretch, separate_colors
    leveled = level_background(img_rgb)
    cleaned = bilateral_clean(leveled)
    stretched = contrast_stretch(cleaned)
    channels = separate_colors(stretched)  # {yellow, magenta, cyan, black}
"""

import numpy as np
import cv2
from scipy.ndimage import uniform_filter


def level_background(img_rgb, window=201):
    """
    Flat-field correction — divide out uneven lighting.

    Microscope images have glare hotspots and brightness gradients.
    Dividing each pixel by the local mean flattens the field so
    color thresholding isn't fooled by brightness variation.

    Args:
        img_rgb: (H, W, 3) float64, RGB, 0–255
        window: Local averaging window size in pixels (odd, default 201)
            Large enough to smooth lighting but not erase dot structure.

    Returns:
        (H, W, 3) float64, RGB — background-leveled, ~0–255 range
    """
    img = img_rgb.astype(np.float64) + 1.0  # avoid division by zero

    # Per-channel local mean (background illumination estimate)
    leveled = np.zeros_like(img)
    for c in range(3):
        local_mean = uniform_filter(img[:, :, c], size=window, mode='reflect')
        # Normalize: center each pixel around its local average
        # ratio ~1.0 where pixel matches background, higher where brighter
        ratio = img[:, :, c] / local_mean
        # Rescale to ~0–255: ratio 1.0 → 128 (mid-gray), scaled up
        leveled[:, :, c] = np.clip((ratio - 0.5) * 255.0, 0, 255)

    return leveled


def bilateral_clean(img_rgb, d=9, sigma_color=75, sigma_space=75):
    """
    Bilateral filter — smooth sensor noise while preserving dot edges.

    Unlike Gaussian blur (which blurs edges), bilateral filtering
    averages only pixels with similar intensity. Dots stay sharp,
    grainy noise between dots gets smoothed away.

    Args:
        img_rgb: (H, W, 3) float64 or uint8, RGB
        d: Filter neighborhood diameter (default 9 — covers ~2 dot radii)
        sigma_color: Color similarity threshold (default 75)
        sigma_space: Spatial similarity threshold (default 75)

    Returns:
        (H, W, 3) float64, RGB — denoised with edges intact
    """
    img_uint8 = np.clip(img_rgb, 0, 255).astype(np.uint8)
    cleaned = cv2.bilateralFilter(img_uint8, d, sigma_color, sigma_space)
    return cleaned.astype(np.float64)


def contrast_stretch(img_rgb, percentile_low=2, percentile_high=98):
    """
    Per-channel contrast stretch — normalize each channel to full range.

    Faint dots become visible, blown-out regions recover detail.
    Each color channel stretched independently to its own low/high
    percentile, so weak yellow doesn't get crushed by dominant red.

    Args:
        img_rgb: (H, W, 3) float64, RGB, 0–255
        percentile_low: Low percentile to map to 0 (default 2)
        percentile_high: High percentile to map to 255 (default 98)

    Returns:
        (H, W, 3) float64, RGB — full-range contrast per channel
    """
    stretched = np.zeros_like(img_rgb)
    for c in range(3):
        ch = img_rgb[:, :, c]
        lo = np.percentile(ch, percentile_low)
        hi = np.percentile(ch, percentile_high)
        if hi - lo < 1:
            stretched[:, :, c] = ch
        else:
            stretched[:, :, c] = np.clip((ch - lo) / (hi - lo) * 255.0, 0, 255)
    return stretched


def unsharp_mask(img_rgb, sigma=1.5, strength=1.5):
    """
    Unsharp mask — sharpen dot edges for better correlation.

    Subtracts a blurred version from the original, amplifying edges.
    Critical for correlation: fuzzy edges are the main source of
    position ambiguity between images.

    Args:
        img_rgb: (H, W, 3) float64, RGB
        sigma: Gaussian blur sigma (default 1.5 — small, dot-scale)
        strength: Enhancement factor (default 1.5 — moderate)

    Returns:
        (H, W, 3) float64, RGB — sharpened
    """
    blurred = cv2.GaussianBlur(img_rgb.astype(np.float32), (0, 0), sigma)
    sharpened = img_rgb + strength * (img_rgb - blurred)
    return np.clip(sharpened, 0, 255)


def separate_colors(img_rgb):
    """
    Convert to LAB color space and extract per-color plate signals.

    LAB separates colors along perceptual axes:
    - L = lightness (black ink lives here — dark = high ink)
    - A = green↔red (magenta ink = high positive A)
    - B = blue↔yellow (yellow ink = high positive B)

    Each output is a grayscale image where bright = more of that color.
    Much cleaner separation than RGB thresholding.

    Args:
        img_rgb: (H, W, 3) float64, RGB, 0–255

    Returns:
        {
            'yellow': (H, W) float64 — yellow ink density (0=no ink, 255=max)
            'magenta': (H, W) float64 — magenta ink density
            'cyan': (H, W) float64 — cyan ink density
            'black': (H, W) float64 — black ink density
        }
    """
    img_uint8 = np.clip(img_rgb, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB).astype(np.float64)

    L = lab[:, :, 0]
    A = lab[:, :, 1]
    B = lab[:, :, 2]

    # Black key plate: inverse lightness (dark = high ink)
    black = 255.0 - L

    # Yellow: high positive B (B ranges 0–255 in uint8, ~128 = neutral)
    yellow = np.clip(B - 128.0, 0, 127) * 2.0  # scale to 0–255

    # Magenta: high positive A
    magenta = np.clip(A - 128.0, 0, 127) * 2.0

    # Cyan: negative A and negative B (A < 128, B < 128)
    cyan_a = np.clip(128.0 - A, 0, 128)
    cyan_b = np.clip(128.0 - B, 0, 128)
    cyan = np.minimum(cyan_a, cyan_b) * 2.0

    # Normalize each to 0–255
    for name, ch in [('yellow', yellow), ('magenta', magenta),
                     ('cyan', cyan), ('black', black)]:
        lo, hi = np.percentile(ch, [1, 99])
        if hi - lo > 1:
            ch = np.clip((ch - lo) / (hi - lo) * 255.0, 0, 255)
        locals()[name] = ch

    return {
        'yellow': yellow,
        'magenta': magenta,
        'cyan': cyan,
        'black': black,
    }


def full_pipeline(img_rgb):
    """
    Apply the complete filter chain: level → bilateral → contrast → sharpen → separate.

    Args:
        img_rgb: (H, W, 3) float64, RGB, 0–255 — aligned image

    Returns:
        (channels, processed_rgb)
        channels: dict from separate_colors()
        processed_rgb: the preprocessed RGB image (before color separation)
    """
    leveled = level_background(img_rgb)
    cleaned = bilateral_clean(leveled)
    stretched = contrast_stretch(cleaned)
    sharpened = unsharp_mask(stretched)
    channels = separate_colors(sharpened)
    return channels, sharpened
