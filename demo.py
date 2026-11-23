"""Compare global HE, CLAHE and gamma correction on a dark camera trap image.

Produces a 2x4 figure: original / global HE / CLAHE / gamma images on top,
their 0-255 histograms below. The histogram titles show mean brightness,
standard deviation and histogram entropy (see src/metrics.py), which are also
printed. Runs headless (matplotlib Agg backend), no display needed.

Usage:
    python scripts/make_sample.py      # creates the default synthetic input
    python demo.py

    python scripts/download_dataset.py # real night images in data/night/
    python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg

    python demo.py --clip-limit 4 --tile-grid 16 16 --gamma 0.4
"""
import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np  # noqa: E402

from src.enhancement import apply_clahe, equalize_histogram, gamma_correction, load_grayscale  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = REPO_ROOT / "data" / "sample" / "night_deer.png"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "week3_comparison.png"
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = (8, 8)
DEFAULT_GAMMA = 0.5

ORIGINAL_COLOR = "#6aa56a"
HE_COLOR = "#e0a040"
CLAHE_COLOR = "#4a8fc4"
GAMMA_COLOR = "#a46cc0"

# (title, image, color) for one column of the comparison figure.
Panel = Tuple[str, np.ndarray, str]


def describe(img: np.ndarray) -> str:
    m = compute_metrics(img)
    return (f"min={img.min():3d}  max={img.max():3d}  mean={m['mean']:6.1f}  "
            f"std={m['std']:5.1f}  entropy={m['entropy']:4.2f} bits")


def metrics_caption(img: np.ndarray) -> str:
    m = compute_metrics(img)
    return f"mean {m['mean']:.1f} | std {m['std']:.1f} | entropy {m['entropy']:.2f} bits"


def plot_histogram(ax: plt.Axes, img: np.ndarray, color: str, title: str) -> None:
    counts = np.bincount(img.ravel(), minlength=256)
    ax.bar(np.arange(256), counts, width=1.0, color=color)
    ax.set_xlim(0, 255)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_yticks([])
    ax.set_xlabel("Pixel intensity")
    ax.set_title(title, color=color, fontweight="bold")


def save_comparison(panels: Sequence[Panel], output: Path) -> None:
    """Save images (top row) and their histograms with metrics (bottom row)."""
    fig, axes = plt.subplots(2, len(panels), figsize=(4.5 * len(panels), 7),
                             gridspec_kw={"height_ratios": [3, 1.6]}, squeeze=False)
    for column, (title, img, color) in enumerate(panels):
        ax = axes[0, column]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, color=color, fontweight="bold")
        ax.axis("off")
        plot_histogram(axes[1, column], img, color, f"Histogram\n{metrics_caption(img)}")

    fig.suptitle("Camera Trap Image Enhancement - Global HE vs. CLAHE vs. Gamma", fontsize=14)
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
    parser.add_argument("--clip-limit", type=float, default=DEFAULT_CLIP_LIMIT,
                        help=f"CLAHE clip limit, > 0 (default: {DEFAULT_CLIP_LIMIT})")
    parser.add_argument("--tile-grid", type=int, nargs=2, default=DEFAULT_TILE_GRID,
                        metavar=("COLS", "ROWS"),
                        help="CLAHE tile grid: tiles across and down (default: 8 8)")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                        help=f"gamma for gamma correction, > 0; < 1 brightens (default: {DEFAULT_GAMMA})")
    args = parser.parse_args(argv)
    tile_grid = tuple(args.tile_grid)

    try:
        before = load_grayscale(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.input == DEFAULT_INPUT:
            print("Hint: run 'python scripts/make_sample.py' first, or pass --input <image>.", file=sys.stderr)
        return 1

    try:
        he = equalize_histogram(before)
        clahe = apply_clahe(before, clip_limit=args.clip_limit, tile_grid=tile_grid)
        gamma = gamma_correction(before, args.gamma)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    tiles = f"{tile_grid[0]}x{tile_grid[1]}"
    save_comparison([
        ("Original", before, ORIGINAL_COLOR),
        ("Global HE", he, HE_COLOR),
        (f"CLAHE (clip {args.clip_limit:g}, tiles {tiles})", clahe, CLAHE_COLOR),
        (f"Gamma ({args.gamma:g})", gamma, GAMMA_COLOR),
    ], args.output)

    print(f"Input    : {args.input}")
    print(f"Original : {describe(before)}")
    print(f"Global HE: {describe(he)}")
    print(f"CLAHE    : {describe(clahe)}  (clip_limit={args.clip_limit:g}, tile_grid={tiles})")
    print(f"Gamma    : {describe(gamma)}  (gamma={args.gamma:g})")
    print(f"Saved comparison figure to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
