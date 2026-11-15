"""Quantitative image quality metrics for 8-bit grayscale images.

Week 2 scope: measure the effect of histogram equalization with numbers.

* ``mean_brightness``  - average pixel value (0-255).
* ``contrast_std``     - standard deviation of pixel values (global contrast).
* ``histogram_entropy`` - Shannon entropy of the 256-bin histogram, in bits
  (0 for a constant image, at most 8 for a uniform histogram).
"""
from typing import Dict

import numpy as np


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
