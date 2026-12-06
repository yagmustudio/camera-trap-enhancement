"""Shared helpers for the folder-based tools (enhance.py, scripts/compare_methods.py).

The option names, types and defaults are the same as in demo.py.
"""
import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.enhancement import check_enhancement_params, load_color, load_grayscale

METHODS = ("he", "clahe", "gamma")
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = (8, 8)
DEFAULT_GAMMA = 0.5


def add_method_options(parser: argparse.ArgumentParser) -> None:
    """Add ``--color``, ``--clip-limit``, ``--tile-grid`` and ``--gamma``."""
    parser.add_argument("--color", action="store_true",
                        help="read images in color and enhance only their luminance (YCrCb Y)")
    parser.add_argument("--clip-limit", type=float, default=DEFAULT_CLIP_LIMIT,
                        help=f"CLAHE clip limit, > 0 (default: {DEFAULT_CLIP_LIMIT})")
    parser.add_argument("--tile-grid", type=int, nargs=2, default=DEFAULT_TILE_GRID,
                        metavar=("COLS", "ROWS"),
                        help="CLAHE tile grid: tiles across and down (default: 8 8)")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                        help=f"gamma for gamma correction, > 0; < 1 brightens (default: {DEFAULT_GAMMA})")


def method_params(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    """``enhance_color`` keyword parameters of every method, validated.

    All three methods are checked, so a bad value is reported even when it
    belongs to a method that is not used in this run.

    Raises:
        ValueError: an invalid parameter value.
    """
    params = {
        "he": {},
        "clahe": {"clip_limit": args.clip_limit, "tile_grid": tuple(args.tile_grid)},
        "gamma": {"gamma": args.gamma},
    }
    for method in METHODS:
        check_enhancement_params(method, **params[method])
    return params


def list_input_files(directory: Path) -> List[Path]:
    """Regular files directly inside ``directory``, sorted by name.

    Subdirectories are not searched, and hidden files (name starting with a
    dot, e.g. ``.DS_Store``) are ignored.

    Raises:
        NotADirectoryError: ``directory`` does not exist or is not a directory.
    """
    if not directory.is_dir():
        raise NotADirectoryError(f"Input directory not found or not a directory: {directory}")
    files = [p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")]
    return sorted(files, key=lambda p: p.name)


def load_image(path: Path, color: bool) -> np.ndarray:
    """``load_color`` or ``load_grayscale``; same exceptions."""
    return load_color(path) if color else load_grayscale(path)
