"""Core enhancement functions for dark camera trap images.

Week 4 scope: load an image (8-bit grayscale or BGR color) and enhance it with

* global histogram equalization (``equalize_histogram``),
* contrast limited adaptive histogram equalization (``apply_clahe``),
* gamma correction through a lookup table (``gamma_correction``),

either on a grayscale image or, for color images, on the luminance channel
only (``enhance_color``). Noise can be reduced before enhancement with a
Gaussian, median or bilateral filter (``denoise``).
"""
import math
import numbers
from pathlib import Path
from typing import Any, Callable, Dict, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def _read_image(path: PathLike, flags: int) -> np.ndarray:
    """``cv2.imread`` with explicit errors instead of a silent ``None``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path), flags)
    if img is None:
        raise ValueError(f"Could not decode image (unsupported or corrupted file): {path}")
    return img


def load_grayscale(path: PathLike) -> np.ndarray:
    """Read an image from disk as a single-channel uint8 array.

    ``cv2.imread`` silently returns ``None`` on failure, so the two failure
    modes are turned into explicit exceptions here.

    Raises:
        FileNotFoundError: the path does not point to an existing file.
        ValueError: the file exists but OpenCV cannot decode it as an image.
    """
    return _read_image(path, cv2.IMREAD_GRAYSCALE)


def load_color(path: PathLike) -> np.ndarray:
    """Read an image from disk as a 3-channel BGR uint8 array.

    Grayscale files are returned with three identical channels; an alpha
    channel in the file is dropped.

    Raises:
        FileNotFoundError: the path does not point to an existing file.
        ValueError: the file exists but OpenCV cannot decode it as an image.
    """
    return _read_image(path, cv2.IMREAD_COLOR)


def _check_uint8_image(img: np.ndarray, operation: str) -> None:
    """Accept non-empty uint8 arrays: 2-D, or 3-D with 1, 3 or 4 channels.

    ``operation`` is used in the error message for empty images.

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
        if img.shape[2] not in (1, 3, 4):
            raise ValueError(f"Unsupported number of channels: {img.shape[2]}")
    elif img.ndim != 2:
        raise ValueError(f"Expected a 2-D or 3-D image array, got {img.ndim} dimensions")


def _as_grayscale_uint8(img: np.ndarray, operation: str) -> np.ndarray:
    """Validate an 8-bit image and return it as a contiguous 2-D array.

    * 3-channel (BGR) and 4-channel (BGRA) images are converted to grayscale,
      single-channel 3-D arrays are squeezed to 2-D.
    * Non-uint8 images are rejected instead of being silently rescaled.

    The returned array may share memory with ``img``; callers must not
    modify it in place.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: empty image, unsupported dtype or channel layout.
    """
    _check_uint8_image(img, operation)
    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            img = img[:, :, 0]
        elif channels == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return np.ascontiguousarray(img)


def _is_positive_integer(value: object) -> bool:
    """True for integers > 0 (including NumPy integers); ``bool`` is rejected."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value > 0


def _select_method(kind: str, method: object, table: Dict[str, Any], params: Dict[str, Any],
                   allowed: Dict[str, Tuple[str, ...]]) -> Any:
    """Look up ``method`` in ``table`` and reject parameters it does not take."""
    if not isinstance(method, str) or method not in table:
        choices = ", ".join(repr(name) for name in sorted(table))
        raise ValueError(f"{kind} method must be one of {choices}, got {method!r}")
    unexpected = sorted(set(params) - set(allowed[method]))
    if unexpected:
        raise ValueError(f"Unexpected parameter(s) for {kind} method {method!r}: {', '.join(unexpected)}")
    return table[method]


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


def _check_clip_limit(clip_limit: object) -> None:
    # OpenCV treats clipLimit <= 0 as "no clipping" (plain AHE), which is a
    # different method, so it is rejected instead of being passed through.
    if not _is_finite_positive_number(clip_limit):
        raise ValueError(f"clip_limit must be a finite number > 0, got {clip_limit!r}")


def _check_tile_grid(tile_grid: object) -> None:
    # A zero-sized tile grid crashes the process inside OpenCV (division by zero).
    if not (isinstance(tile_grid, tuple) and len(tile_grid) == 2
            and all(_is_positive_integer(n) for n in tile_grid)):
        raise ValueError(f"tile_grid must be a tuple of two positive integers, got {tile_grid!r}")


def _check_gamma(gamma: object) -> None:
    if not _is_finite_positive_number(gamma):
        raise ValueError(f"gamma must be a finite number > 0, got {gamma!r}")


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
    _check_clip_limit(clip_limit)
    _check_tile_grid(tile_grid)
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
    _check_gamma(gamma)
    gray = _as_grayscale_uint8(img, "gamma-correct")

    levels = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.round(255.0 * levels ** float(gamma)), 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


# Grayscale enhancement functions that ``enhance_color`` applies to luminance,
# with the keyword parameters each one accepts.
_ENHANCERS: Dict[str, Callable[..., np.ndarray]] = {
    "he": equalize_histogram,
    "clahe": apply_clahe,
    "gamma": gamma_correction,
}
_ENHANCER_PARAMS: Dict[str, Tuple[str, ...]] = {
    "he": (),
    "clahe": ("clip_limit", "tile_grid"),
    "gamma": ("gamma",),
}
_PARAM_CHECKS: Dict[str, Callable[[object], None]] = {
    "clip_limit": _check_clip_limit,
    "tile_grid": _check_tile_grid,
    "gamma": _check_gamma,
}


def check_enhancement_params(method: str, **params: Any) -> None:
    """Validate an ``enhance_color`` method and its parameters without an image.

    Lets batch tools reject a bad parameter once, before the first file,
    instead of failing on every image.

    Raises:
        ValueError: unknown ``method``, a parameter the method does not take,
            a missing ``gamma``, or an invalid parameter value.
    """
    _select_method("enhancement", method, _ENHANCERS, params, _ENHANCER_PARAMS)
    if method == "gamma" and "gamma" not in params:
        raise ValueError("enhancement method 'gamma' requires the parameter gamma")
    for name, value in params.items():
        _PARAM_CHECKS[name](value)


def enhance_color(img: np.ndarray, method: str = "he", **params: Any) -> np.ndarray:
    """Enhance the luminance of an image and keep its colors.

    ``method`` is ``"he"`` (``equalize_histogram``), ``"clahe"``
    (``apply_clahe``; optional ``clip_limit``, ``tile_grid``) or ``"gamma"``
    (``gamma_correction``; ``gamma`` is required).

    * BGR input is converted to YCrCb, the method is applied to the Y channel
      only, Cr and Cb are left untouched, and the result is converted back.
    * BGRA input is handled the same way; the alpha channel is copied
      unchanged and a 4-channel image is returned.
    * 2-D and single-channel ``(H, W, 1)`` input has no color, so the
      grayscale function is applied directly and a 2-D image is returned.

    Conversion back to BGR clips to 0-255. A saturated color whose new
    luminance is very high (or very low) does not fit in that range, so for
    those pixels R, G or B is clipped and Cr/Cb measured on the output
    differ slightly from the input. All other pixels keep Cr and Cb exactly.

    Returns:
        A new uint8 array; the input is not modified.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: invalid image, unknown ``method``, a parameter the method
            does not take, a missing ``gamma``, or an invalid parameter value.
    """
    check_enhancement_params(method, **params)
    enhance = _ENHANCERS[method]
    _check_uint8_image(img, "enhance")

    if img.ndim == 2 or img.shape[2] == 1:
        return enhance(img, **params)

    ycrcb = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = enhance(ycrcb[:, :, 0], **params)
    result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    if img.shape[2] == 4:
        result = np.dstack([result, img[:, :, 3]])
    return result


def luminance(img: np.ndarray) -> np.ndarray:
    """The channel that ``enhance_color`` enhances, as a 2-D uint8 array.

    2-D input is returned as it is (not copied), ``(H, W, 1)`` input is
    squeezed, and BGR/BGRA input gives its Y channel (YCrCb). Use it to
    compute ``src.metrics`` values of color images.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: empty image, unsupported dtype or channel layout.
    """
    _check_uint8_image(img, "compute the luminance of")
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return np.ascontiguousarray(img[:, :, 0])
    ycrcb = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_BGR2YCrCb)
    return np.ascontiguousarray(ycrcb[:, :, 0])


# Default parameters of each pre-filter; they also define which keyword
# parameters ``denoise`` accepts for that filter.
_DENOISE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "gaussian": {"ksize": 5, "sigma": 0.0},
    "median": {"ksize": 5},
    "bilateral": {"d": 9, "sigma_color": 75.0, "sigma_space": 75.0},
}


def _check_denoise_params(method: str, p: Dict[str, Any]) -> None:
    """Validate filter parameters before they reach OpenCV.

    OpenCV does not reject all bad values: ``bilateralFilter`` with a NaN
    sigma silently returns an all-black image, ``GaussianBlur`` accepts a NaN
    sigma, and even kernel sizes only fail deep inside OpenCV.
    """
    if "ksize" in p:
        minimum = 3 if method == "median" else 1
        ksize = p["ksize"]
        if not (_is_positive_integer(ksize) and ksize % 2 == 1 and ksize >= minimum):
            raise ValueError(f"ksize must be an odd integer >= {minimum}, got {ksize!r}")
    if "sigma" in p:
        sigma = p["sigma"]
        is_zero = isinstance(sigma, numbers.Real) and not isinstance(sigma, bool) and sigma == 0
        if not (is_zero or _is_finite_positive_number(sigma)):
            raise ValueError(f"sigma must be a finite number >= 0 (0 = derived from ksize), got {sigma!r}")
    if "d" in p and not _is_positive_integer(p["d"]):
        raise ValueError(f"d must be a positive integer, got {p['d']!r}")
    for name in ("sigma_color", "sigma_space"):
        if name in p and not _is_finite_positive_number(p[name]):
            raise ValueError(f"{name} must be a finite number > 0, got {p[name]!r}")


def denoise(img: np.ndarray, method: str, **params: Any) -> np.ndarray:
    """Reduce noise with a Gaussian, median or bilateral filter.

    Methods and parameters (defaults in brackets):

    * ``"gaussian"``: ``ksize`` odd kernel size [5], ``sigma`` [0, i.e.
      derived from ``ksize`` by OpenCV]. Smooths noise and edges alike.
    * ``"median"``: ``ksize`` odd kernel size >= 3 [5]. Removes isolated
      outliers (salt-and-pepper noise) and keeps straight edges.
    * ``"bilateral"``: ``d`` neighbourhood diameter [9], ``sigma_color`` [75],
      ``sigma_space`` [75]. Averages only pixels of similar value, so edges
      are kept while flat regions are smoothed.

    Works on 2-D, ``(H, W, 1)``, BGR and BGRA uint8 images and keeps the
    shape; for BGRA the alpha channel is copied unchanged.

    Returns:
        A new uint8 array; the input is not modified.

    Raises:
        TypeError: ``img`` is not a NumPy array.
        ValueError: invalid image, unknown ``method``, a parameter the filter
            does not take, or an invalid parameter value.
    """
    allowed = {name: tuple(defaults) for name, defaults in _DENOISE_DEFAULTS.items()}
    _select_method("denoise", method, _DENOISE_DEFAULTS, params, allowed)
    p = {**_DENOISE_DEFAULTS[method], **params}
    _check_denoise_params(method, p)
    _check_uint8_image(img, "denoise")

    if img.ndim == 3 and img.shape[2] in (1, 4):
        channels = np.ascontiguousarray(img[:, :, 0] if img.shape[2] == 1 else img[:, :, :3])
    else:
        channels = img

    if method == "gaussian":
        k = int(p["ksize"])
        result = cv2.GaussianBlur(channels, (k, k), float(p["sigma"]))
    elif method == "median":
        result = cv2.medianBlur(channels, int(p["ksize"]))
    else:
        result = cv2.bilateralFilter(channels, int(p["d"]), float(p["sigma_color"]),
                                     float(p["sigma_space"]))

    if img.ndim == 3 and img.shape[2] == 1:
        return result[:, :, None]
    if img.ndim == 3 and img.shape[2] == 4:
        return np.dstack([result, img[:, :, 3]])
    return result
