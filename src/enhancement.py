"""Core enhancement functions for dark camera trap images.

Week 3 scope: load an image as 8-bit grayscale and enhance it with

* global histogram equalization (``equalize_histogram``),
* contrast limited adaptive histogram equalization (``apply_clahe``),
* gamma correction through a lookup table (``gamma_correction``).
"""
import math
import numbers
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def load_grayscale(path: PathLike) -> np.ndarray:
    """Read an image from disk as a single-channel uint8 array.

    ``cv2.imread`` silently returns ``None`` on failure, so the two failure
    modes are turned into explicit exceptions here.

    Raises:
        FileNotFoundError: the path does not point to an existing file.
        ValueError: the file exists but OpenCV cannot decode it as an image.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not decode image (unsupported or corrupted file): {path}")
    return img


def _as_grayscale_uint8(img: np.ndarray, operation: str) -> np.ndarray:
    """Validate an 8-bit image and return it as a contiguous 2-D array.

    * 3-channel (BGR) and 4-channel (BGRA) images are converted to grayscale,
      single-channel 3-D arrays are squeezed to 2-D.
    * Non-uint8 images are rejected instead of being silently rescaled.

    ``operation`` is used in the error message for empty images.
    The returned array may share memory with ``img``; callers must not
    modify it in place.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: empty image, unsupported dtype or channel layout.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected a numpy.ndarray, got {type(img).__name__}")
    if img.size == 0:
        raise ValueError(f"Cannot {operation} an empty image")
    if img.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit (uint8) image, got dtype {img.dtype}")

    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            img = img[:, :, 0]
        elif channels == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported number of channels: {channels}")
    elif img.ndim != 2:
        raise ValueError(f"Expected a 2-D or 3-D image array, got {img.ndim} dimensions")

    return np.ascontiguousarray(img)


def _is_finite_positive_number(value: object) -> bool:
    """True for real, finite numbers > 0; ``bool`` is not accepted as a number."""
    return (isinstance(value, numbers.Real) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def equalize_histogram(img: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to an 8-bit image.

    ``cv2.equalizeHist`` only accepts 8-bit single-channel input, so color
    images are converted to grayscale first (the result is then a 2-D array
    with the same height and width) and non-uint8 images are rejected.

    Returns:
        A new uint8 array; the input is not modified.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: empty image, unsupported dtype or channel layout.
    """
    gray = _as_grayscale_uint8(img, "equalize")
    return cv2.equalizeHist(gray)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0,
                tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE (contrast limited adaptive histogram equalization).

    The image is split into ``tile_grid`` tiles (OpenCV order: tiles across,
    tiles down). Each tile is equalized on its own histogram after clipping
    the histogram at ``clip_limit`` (relative to a flat histogram), and the
    tiles are blended with bilinear interpolation. A small ``clip_limit``
    gives a mild change; a large one approaches per-tile equalization.
    Input handling is the same as in ``equalize_histogram``.

    Returns:
        A new uint8 array; the input is not modified.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: invalid image, ``clip_limit`` is not a finite number > 0,
            or ``tile_grid`` is not a tuple of two positive integers.
    """
    # OpenCV treats clipLimit <= 0 as "no clipping" (plain AHE), which is a
    # different method, so it is rejected instead of being passed through.
    if not _is_finite_positive_number(clip_limit):
        raise ValueError(f"clip_limit must be a finite number > 0, got {clip_limit!r}")
    # A zero-sized tile grid crashes the process inside OpenCV (division by zero).
    if not (isinstance(tile_grid, tuple) and len(tile_grid) == 2 and all(
            isinstance(n, numbers.Integral) and not isinstance(n, bool) and n > 0
            for n in tile_grid)):
        raise ValueError(f"tile_grid must be a tuple of two positive integers, got {tile_grid!r}")
    gray = _as_grayscale_uint8(img, "apply CLAHE to")

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                            tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
    return clahe.apply(gray)


def gamma_correction(img: np.ndarray, gamma: float) -> np.ndarray:
    """Apply power-law (gamma) correction through a 256-entry lookup table.

    Each level ``i`` is mapped to ``round(255 * (i / 255) ** gamma)``.
    ``gamma < 1`` brightens dark images, ``gamma > 1`` darkens them and
    ``gamma == 1`` returns an identical copy. Input handling is the same as
    in ``equalize_histogram``.

    Returns:
        A new uint8 array; the input is not modified.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: invalid image, or ``gamma`` is not a finite number > 0.
    """
    if not _is_finite_positive_number(gamma):
        raise ValueError(f"gamma must be a finite number > 0, got {gamma!r}")
    gray = _as_grayscale_uint8(img, "gamma-correct")

    levels = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.round(255.0 * levels ** float(gamma)), 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)
