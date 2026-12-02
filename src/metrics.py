"""Quantitative image quality metrics for 8-bit grayscale images.

* ``mean_brightness``  - average pixel value (0-255).
* ``contrast_std``     - standard deviation of pixel values (global contrast).
* ``histogram_entropy`` - Shannon entropy of the 256-bin histogram, in bits
  (0 for a constant image, at most 8 for a uniform histogram).
* ``noise_std``        - high-frequency noise level, optionally in a region
  (Week 4; meaningful in flat regions such as a night sky).

For color images, pass the luminance (Y) channel.
"""
import math
import numbers
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

Region = Tuple[slice, slice]


def _validate(img: np.ndarray) -> None:
    """Accept only non-empty 2-D uint8 arrays, like ``equalize_histogram`` does."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected a numpy.ndarray, got {type(img).__name__}")
    if img.size == 0:
        raise ValueError("Cannot compute metrics of an empty image")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit (uint8) image, got dtype {img.dtype}")
    if img.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {img.shape}")


def mean_brightness(img: np.ndarray) -> float:
    """Average pixel value of a grayscale image."""
    _validate(img)
    return float(img.mean())


def contrast_std(img: np.ndarray) -> float:
    """Population standard deviation of the pixel values (global contrast)."""
    _validate(img)
    return float(img.std())


def histogram_entropy(img: np.ndarray) -> float:
    """Shannon entropy of the 256-bin intensity histogram, in bits.

    Empty bins are skipped because ``p * log2(p) -> 0`` as ``p -> 0``.
    """
    _validate(img)
    counts = np.bincount(img.ravel(), minlength=256)
    p = counts[counts > 0] / img.size
    # log2(1 / p) instead of -log2(p) so a constant image gives 0.0, not -0.0.
    return float(np.sum(p * np.log2(1.0 / p)))


def compute_metrics(img: np.ndarray) -> Dict[str, float]:
    """All metrics of one image: ``{"mean": ..., "std": ..., "entropy": ...}``."""
    return {
        "mean": mean_brightness(img),
        "std": contrast_std(img),
        "entropy": histogram_entropy(img),
    }


def noise_std(img: np.ndarray, region: Optional[Region] = None, sigma: float = 3.0) -> float:
    """High-frequency noise: std of the image minus a Gaussian-blurred copy.

    The blur (standard deviation ``sigma`` pixels, computed in float on the
    whole image) removes slow brightness changes, so in a flat region only
    the pixel-to-pixel noise is left. Edges and texture also count as
    "noise" here, so choose a flat ``region``.

    Args:
        img: 2-D uint8 image.
        region: optional ``(row_slice, column_slice)`` measured after the
            blur, e.g. ``(slice(0, h // 5), slice(None))`` for the top fifth.
        sigma: Gaussian blur standard deviation in pixels, > 0.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: invalid image, ``sigma`` or ``region``.
    """
    _validate(img)
    if not (isinstance(sigma, numbers.Real) and not isinstance(sigma, bool)
            and math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a finite number > 0, got {sigma!r}")
    if region is not None and not (isinstance(region, tuple) and len(region) == 2
                                   and all(isinstance(s, slice) for s in region)):
        raise ValueError(f"region must be a (row slice, column slice) tuple, got {region!r}")

    pixels = img.astype(np.float32)
    residual = pixels - cv2.GaussianBlur(pixels, (0, 0), float(sigma))
    if region is not None:
        residual = residual[region]
        if residual.size == 0:
            raise ValueError(f"region selects no pixels: {region!r}")
    return float(residual.std())
