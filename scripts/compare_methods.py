"""Compare original, global HE, CLAHE and gamma on every image in a folder.

Writes a CSV and a Markdown report with mean, std and entropy for each
image and method (one row each) and, separately, the average per method.
Metrics are computed on the luminance channel (with ``--color``, the Y
channel of YCrCb). Files that cannot be read are skipped with a warning.

Exit code 0 if at least one image was compared, 1 on invalid options or
folders, or if no file could be read.

Usage:
    python scripts/download_dataset.py
    python scripts/compare_methods.py --input-dir data/night
    python scripts/compare_methods.py --input-dir data/sample --csv results/sample.csv \
        --markdown results/sample.md --color
"""
import argparse
import shlex
import sys
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.batch import add_method_options, list_input_files, load_image, method_params  # noqa: E402
from src.comparison import compare_images, method_averages, write_csv, write_markdown  # noqa: E402

DEFAULT_CSV = REPO_ROOT / "results" / "week5_comparison.csv"
DEFAULT_MARKDOWN = REPO_ROOT / "results" / "week5_comparison.md"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare original, global HE, CLAHE and gamma on every image in a folder.")
    parser.add_argument("--input-dir", type=Path, required=True, help="folder with the input images")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help=f"CSV report (default: {DEFAULT_CSV.relative_to(REPO_ROOT)})")
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN,
                        help=f"Markdown report (default: {DEFAULT_MARKDOWN.relative_to(REPO_ROOT)})")
    add_method_options(parser)
    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(argv)

    try:
        params = method_params(args)
        files = list_input_files(args.input_dir)
    except (ValueError, NotADirectoryError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    skipped: List[str] = []

    def readable_images() -> Iterator[Tuple[str, np.ndarray]]:
        for path in files:
            try:
                img = load_image(path, args.color)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Warning: skipping {path.name}: {exc}", file=sys.stderr)
                skipped.append(path.name)
                continue
            yield path.name, img

    rows = compare_images(readable_images(), params)
    image_count = len({row.image for row in rows})
    print(f"Compared {image_count} image(s), skipped {len(skipped)} file(s)")
    if not rows:
        print(f"Error: no readable images in {args.input_dir}", file=sys.stderr)
        return 1

    averages = method_averages(rows)
    tiles = "x".join(str(n) for n in params["clahe"]["tile_grid"])
    description = [
        f"Input: `{args.input_dir}`, {image_count} images "
        f"({'color, metrics on the Y channel' if args.color else 'grayscale'}); "
        f"{len(skipped)} unreadable files skipped.",
        f"Parameters: CLAHE clip limit {params['clahe']['clip_limit']:g}, tile grid {tiles}; "
        f"gamma {params['gamma']['gamma']:g}. Global HE has no parameters; "
        "`original` is the unenhanced image.",
        "Values are rounded to 3 decimals. Generated with:",
        "",
        "```bash",
        "python scripts/compare_methods.py " + " ".join(shlex.quote(arg) for arg in argv),
        "```",
    ]
    write_csv(rows, averages, args.csv)
    write_markdown(rows, averages, args.markdown, description)

    print(f"{'method':<9} {'mean':>8} {'std':>8} {'entropy':>8}")
    for row in averages:
        print(f"{row.method:<9} {row.mean:8.3f} {row.std:8.3f} {row.entropy:8.3f}")
    print(f"Saved {args.csv} and {args.markdown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
