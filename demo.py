"""Compare global HE, CLAHE and gamma correction on a dark camera trap image.

Produces a 2x4 figure: original / global HE / CLAHE / gamma images on top,
their 0-255 histograms below. The histogram titles show mean brightness,
standard deviation and histogram entropy (see src/metrics.py), which are also
printed. Runs headless (matplotlib Agg backend), no display needed.

With ``--color`` the image is read in color and only its luminance (Y in
YCrCb) is enhanced; histograms and metrics are then computed on Y. With
``--denoise`` a Gaussian, median or bilateral filter is applied before the
three enhancement methods (the "Original" column stays unfiltered).

Usage:
    python scripts/make_sample.py      # creates the default synthetic input
    python demo.py

    python scripts/download_dataset.py # real night images in data/night/
    python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg --denoise median

    python scripts/make_sample.py --color
    python demo.py --color --input data/sample/night_deer_color.png

    python demo.py --clip-limit 4 --tile-grid 16 16 --gamma 0.4
"""
import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.enhancement import denoise, enhance_color, load_color, load_grayscale  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = REPO_ROOT / "data" / "sample" / "night_deer.png"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "week4_comparison.png"
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = (8, 8)
DEFAULT_GAMMA = 0.5

ORIGINAL_COLOR = "#6aa56a"
HE_COLOR = "#e0a040"
CLAHE_COLOR = "#4a8fc4"
GAMMA_COLOR = "#a46cc0"

DENOISE_CHOICES = ("none", "gaussian", "median", "bilateral")
# command-line option -> denoise() parameter
FILTER_OPTIONS = {"ksize": "ksize", "sigma": "sigma", "diameter": "d",
                  "sigma_color": "sigma_color", "sigma_space": "sigma_space"}

# (title, image, color) for one column of the comparison figure.
Panel = Tuple[str, np.ndarray, str]


def luminance(img: np.ndarray) -> np.ndarray:
    """The image itself if grayscale, else its Y channel (the one that is enhanced)."""
    if img.ndim == 2:
        return img
    return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0])


def describe(img: np.ndarray) -> str:
    y = luminance(img)
    m = compute_metrics(y)
    return (f"min={y.min():3d}  max={y.max():3d}  mean={m['mean']:6.1f}  "
            f"std={m['std']:5.1f}  entropy={m['entropy']:4.2f} bits")


def metrics_caption(img: np.ndarray) -> str:
    m = compute_metrics(luminance(img))
    return f"mean {m['mean']:.1f} | std {m['std']:.1f} | entropy {m['entropy']:.2f} bits"


def plot_histogram(ax: plt.Axes, img: np.ndarray, color: str, title: str) -> None:
    counts = np.bincount(luminance(img).ravel(), minlength=256)
    ax.bar(np.arange(256), counts, width=1.0, color=color)
    ax.set_xlim(0, 255)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_yticks([])
    ax.set_xlabel("Pixel intensity" if img.ndim == 2 else "Luminance (Y)")
    ax.set_title(title, color=color, fontweight="bold")


def save_comparison(panels: Sequence[Panel], output: Path, title: str) -> None:
    """Save images (top row) and their histograms with metrics (bottom row)."""
    fig, axes = plt.subplots(2, len(panels), figsize=(4.5 * len(panels), 7),
                             gridspec_kw={"height_ratios": [3, 1.6]}, squeeze=False)
    for column, (panel_title, img, color) in enumerate(panels):
        ax = axes[0, column]
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(panel_title, color=color, fontweight="bold")
        ax.axis("off")
        plot_histogram(axes[1, column], img, color, f"Histogram\n{metrics_caption(img)}")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare global HE, CLAHE and gamma correction on a dark camera trap image.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help=f"input image (default: {DEFAULT_INPUT.relative_to(REPO_ROOT)})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"comparison figure (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)})")
    parser.add_argument("--color", action="store_true",
                        help="read the image in color and enhance only its luminance (YCrCb Y)")
    parser.add_argument("--clip-limit", type=float, default=DEFAULT_CLIP_LIMIT,
                        help=f"CLAHE clip limit, > 0 (default: {DEFAULT_CLIP_LIMIT})")
    parser.add_argument("--tile-grid", type=int, nargs=2, default=DEFAULT_TILE_GRID,
                        metavar=("COLS", "ROWS"),
                        help="CLAHE tile grid: tiles across and down (default: 8 8)")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                        help=f"gamma for gamma correction, > 0; < 1 brightens (default: {DEFAULT_GAMMA})")
    filters = parser.add_argument_group("pre-filter (applied before HE, CLAHE and gamma)")
    filters.add_argument("--denoise", choices=DENOISE_CHOICES, default="none",
                         help="noise filter (default: none)")
    filters.add_argument("--ksize", type=int,
                         help="gaussian/median: odd kernel size (default: 5)")
    filters.add_argument("--sigma", type=float,
                         help="gaussian: sigma in pixels, 0 = derived from ksize (default: 0)")
    filters.add_argument("--diameter", type=int,
                         help="bilateral: neighbourhood diameter d (default: 9)")
    filters.add_argument("--sigma-color", type=float,
                         help="bilateral: range sigma (default: 75)")
    filters.add_argument("--sigma-space", type=float,
                         help="bilateral: spatial sigma (default: 75)")
    args = parser.parse_args(argv)
    tile_grid = tuple(args.tile_grid)
    filter_params = {param: getattr(args, option) for option, param in FILTER_OPTIONS.items()
                     if getattr(args, option) is not None}
    if args.denoise == "none" and filter_params:
        print("Error: filter options (--ksize, --sigma, --diameter, --sigma-color, --sigma-space) "
              "need --denoise gaussian, median or bilateral", file=sys.stderr)
        return 1

    try:
        before = load_color(args.input) if args.color else load_grayscale(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.input == DEFAULT_INPUT:
            print("Hint: run 'python scripts/make_sample.py' first, or pass --input <image>.", file=sys.stderr)
        return 1

    try:
        source = before if args.denoise == "none" else denoise(before, args.denoise, **filter_params)
        he = enhance_color(source, "he")
        clahe = enhance_color(source, "clahe", clip_limit=args.clip_limit, tile_grid=tile_grid)
        gamma = enhance_color(source, "gamma", gamma=args.gamma)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    tiles = f"{tile_grid[0]}x{tile_grid[1]}"
    prefix = "" if args.denoise == "none" else f"{args.denoise.capitalize()} + "
    mode = "color, luminance only" if args.color else "grayscale"
    save_comparison([
        ("Original", before, ORIGINAL_COLOR),
        (f"{prefix}Global HE", he, HE_COLOR),
        (f"{prefix}CLAHE (clip {args.clip_limit:g}, tiles {tiles})", clahe, CLAHE_COLOR),
        (f"{prefix}Gamma ({args.gamma:g})", gamma, GAMMA_COLOR),
    ], args.output, f"Camera Trap Image Enhancement - Global HE vs. CLAHE vs. Gamma ({mode})")

    print(f"Input    : {args.input} ({mode})")
    if args.denoise != "none":
        settings = ", ".join(f"{k}={v:g}" for k, v in filter_params.items()) or "default parameters"
        print(f"Denoise  : {args.denoise} ({settings})")
    print(f"Original : {describe(before)}")
    print(f"Global HE: {describe(he)}")
    print(f"CLAHE    : {describe(clahe)}  (clip_limit={args.clip_limit:g}, tile_grid={tiles})")
    print(f"Gamma    : {describe(gamma)}  (gamma={args.gamma:g})")
    print(f"Saved comparison figure to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
