"""Image-processing helpers for the Streamlit app (app.py).

Plain functions, no Streamlit import, so they can be tested with pytest. They
only connect the app to the existing code: decoding uploaded bytes, the
pipeline of ``demo.py`` (optional ``denoise``, then ``enhance_color``), the
metrics of ``src.metrics`` on the luminance channel, histograms and PNG
encoding. No image-processing algorithm is implemented here.
"""
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from matplotlib.figure import Figure

from scripts.download_dataset import NIGHT_IMAGES
from src.batch import DEFAULT_CLIP_LIMIT, DEFAULT_GAMMA, DEFAULT_TILE_GRID, METHODS
from src.enhancement import _DENOISE_DEFAULTS, denoise, enhance_color, luminance
from src.metrics import compute_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
# Folders offered as "sample images"; read at call time so tests can replace it.
SAMPLE_DIRS: Sequence[Path] = (REPO_ROOT / "data" / "sample", REPO_ROOT / "data" / "night")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
# Caltech Camera Traps file name -> rights holder, from the download list.
RIGHTS_HOLDERS = {file_name: holder for file_name, _, _, _, holder in NIGHT_IMAGES}

METHOD_LABELS = {"he": "Global HE", "clahe": "CLAHE", "gamma": "Gamma"}
DENOISE_METHODS = ("none", "gaussian", "median", "bilateral")
DENOISE_LABELS = {"none": "None", "gaussian": "Gaussian", "median": "Median", "bilateral": "Bilateral"}
DENOISE_DEFAULTS: Mapping[str, Dict[str, Any]] = _DENOISE_DEFAULTS
DEFAULTS = {"clip_limit": DEFAULT_CLIP_LIMIT, "tile_grid": DEFAULT_TILE_GRID, "gamma": DEFAULT_GAMMA}

# Same palette as demo.py.
ORIGINAL_COLOR = "#6aa56a"
METHOD_COLORS = {"he": "#e0a040", "clahe": "#4a8fc4", "gamma": "#a46cc0"}

METRIC_LABELS = {"mean": "Brightness", "std": "Contrast", "entropy": "Entropy"}


def decode_image(data: bytes) -> np.ndarray:
    """Decode image file bytes into a 3-channel BGR uint8 array.

    Behaves like ``load_color``: grayscale files get three identical
    channels and an alpha channel is dropped.

    Raises:
        ValueError: empty input, or bytes that OpenCV cannot decode.
    """
    if not data:
        raise ValueError("The file is empty")
    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError(f"Could not decode image (unsupported or corrupted file): {exc}") from exc
    if img is None:
        raise ValueError("Could not decode image (unsupported or corrupted file)")
    return img


def run_pipeline(img: np.ndarray, method: str, params: Mapping[str, Any],
                 denoise_method: str = "none", denoise_params: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """``denoise`` (unless ``denoise_method`` is ``"none"``), then ``enhance_color``.

    Raises:
        ValueError, TypeError: from ``denoise`` or ``enhance_color``.
    """
    if denoise_method not in DENOISE_METHODS:
        raise ValueError(f"denoise method must be one of {', '.join(DENOISE_METHODS)}, got {denoise_method!r}")
    source = img if denoise_method == "none" else denoise(img, denoise_method, **(denoise_params or {}))
    return enhance_color(source, method, **params)


def image_metrics(img: np.ndarray) -> Dict[str, float]:
    """``compute_metrics`` of the luminance (Y) channel: mean, std, entropy."""
    return compute_metrics(luminance(img))


def metric_changes(before: Mapping[str, float], after: Mapping[str, float]) -> Dict[str, float]:
    """``after - before`` for every metric."""
    return {key: after[key] - before[key] for key in before}


def luminance_histogram(img: np.ndarray) -> np.ndarray:
    """256-bin histogram of the luminance channel (as in ``demo.plot_histogram``)."""
    return np.bincount(luminance(img).ravel(), minlength=256)


def histogram_figure(original: np.ndarray, enhanced: np.ndarray, method: str) -> Figure:
    """Side-by-side luminance histograms of the original and the enhanced image."""
    fig = Figure(figsize=(10, 2.8), dpi=110)
    axes = fig.subplots(1, 2, sharey=False)
    for ax, img, title, color in ((axes[0], original, "Original", ORIGINAL_COLOR),
                                  (axes[1], enhanced, METHOD_LABELS[method], METHOD_COLORS[method])):
        ax.bar(np.arange(256), luminance_histogram(img), width=1.0, color=color)
        ax.set_xlim(0, 255)
        ax.set_xticks([0, 50, 100, 150, 200, 250])
        ax.set_yticks([])
        ax.set_xlabel("Luminance (0 = black, 255 = white)")
        ax.set_title(title, color=color, fontweight="bold")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def encode_png(img: np.ndarray) -> bytes:
    """Lossless PNG bytes of a BGR (or grayscale) uint8 image.

    Raises:
        ValueError: OpenCV could not encode the image.
    """
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode the image as PNG")
    return buffer.tobytes()


def output_filename(source_name: str, method: str) -> str:
    """``<name>_<method>.png``, like ``enhance.py``."""
    stem = Path(source_name).stem or "image"
    return f"{stem}_{method}.png"


def image_info(img: np.ndarray) -> Tuple[int, int, int]:
    """(width, height, channels)."""
    channels = 1 if img.ndim == 2 else img.shape[2]
    return img.shape[1], img.shape[0], channels


def list_sample_images(dirs: Optional[Sequence[Path]] = None) -> List[Path]:
    """Image files in the sample folders (default ``SAMPLE_DIRS``), sorted per folder."""
    found = []
    for folder in (SAMPLE_DIRS if dirs is None else dirs):
        if Path(folder).is_dir():
            found.extend(sorted(p for p in Path(folder).iterdir()
                                if p.is_file() and not p.name.startswith(".")
                                and p.suffix.lower() in IMAGE_SUFFIXES))
    return found


def dataset_credit(file_name: str) -> Optional[str]:
    """CDLA-Permissive-1.0 credit line for a downloaded Caltech Camera Traps image, else None."""
    holder = RIGHTS_HOLDERS.get(Path(file_name).name)
    if holder is None:
        return None
    return (f"Photo: Caltech Camera Traps, rights holder {holder}, via LILA BC, license "
            "CDLA-Permissive-1.0. The enhanced image is a modified version.")
