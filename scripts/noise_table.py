"""Print the noise level of every pre-filter + enhancement combination.

Reproduces the "Discussion" tables of the README. For each pre-filter
(none, Gaussian, median, bilateral; default parameters) it reports
``noise_std`` (see src/metrics.py) in a flat region (default: the top fifth,
the night sky of the coyote image), after the filter alone and after global
HE, CLAHE and gamma correction. A second table shows how much of the
high-frequency content of a textured region (default: rows 60-90 %, the
ground) survives the filter alone: the price of the noise reduction.

Usage:
    python scripts/download_dataset.py
    python scripts/noise_table.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg
"""
import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.enhancement import apply_clahe, denoise, equalize_histogram, gamma_correction, load_grayscale  # noqa: E402
from src.metrics import Region, noise_std  # noqa: E402

DEFAULT_INPUT = REPO_ROOT / "data" / "night" / "5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg"
FILTERS = ("none", "gaussian", "median", "bilateral")
GAMMA = 0.5


def row_region(height: int, fractions: Tuple[float, float]) -> Region:
    start, stop = fractions
    if not 0 <= start < stop <= 1:
        raise ValueError(f"row fractions must satisfy 0 <= START < STOP <= 1, got {start} {stop}")
    return slice(int(start * height), int(stop * height)), slice(None)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Noise level of pre-filter + enhancement combinations.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help=f"grayscale or color image (default: {DEFAULT_INPUT.relative_to(REPO_ROOT)})")
    parser.add_argument("--flat-rows", type=float, nargs=2, default=(0.0, 0.2), metavar=("START", "STOP"),
                        help="flat region as fractions of the image height (default: 0 0.2)")
    parser.add_argument("--detail-rows", type=float, nargs=2, default=(0.6, 0.9), metavar=("START", "STOP"),
                        help="textured region as fractions of the image height (default: 0.6 0.9)")
    args = parser.parse_args(argv)

    try:
        img = load_grayscale(args.input)
        flat = row_region(img.shape[0], args.flat_rows)
        detail = row_region(img.shape[0], args.detail_rows)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.input == DEFAULT_INPUT:
            print("Hint: run 'python scripts/download_dataset.py' first, or pass --input <image>.",
                  file=sys.stderr)
        return 1

    print(f"Input: {args.input}")
    print(f"Flat region rows {flat[0].start}-{flat[0].stop}, textured region rows "
          f"{detail[0].start}-{detail[0].stop} of {img.shape[0]}\n")
    print(f"| Pre-filter | Filter only | + Global HE | + CLAHE | + Gamma {GAMMA:g} |")
    print("|------------|------------:|------------:|--------:|----------:|")
    filtered = {}
    for name in FILTERS:
        source = img if name == "none" else denoise(img, name)
        filtered[name] = source
        values = [noise_std(source, flat),
                  noise_std(equalize_histogram(source), flat),
                  noise_std(apply_clahe(source), flat),
                  noise_std(gamma_correction(source, GAMMA), flat)]
        print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |")

    print("\n| Pre-filter | Flat region noise kept | Texture kept |")
    print("|------------|-----------------------:|-------------:|")
    flat_before = noise_std(img, flat)
    detail_before = noise_std(img, detail)
    for name in FILTERS:
        flat_kept = noise_std(filtered[name], flat) / flat_before
        detail_kept = noise_std(filtered[name], detail) / detail_before
        print(f"| {name} | {flat_kept:.0%} | {detail_kept:.0%} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
