"""Compare the enhancement methods on a set of images with numbers.

For every image, the original and each method (global HE, CLAHE, gamma) are
measured with ``compute_metrics`` (mean, std, entropy) on the luminance
channel. The result is one row per image and method, plus one average row
per method over all images, written as CSV and as Markdown.
"""
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from src.enhancement import enhance_color, luminance
from src.metrics import compute_metrics

# "original" is the unenhanced image; the others are enhance_color methods.
COMPARED_METHODS = ("original", "he", "clahe", "gamma")
METRICS = ("mean", "std", "entropy")
CSV_FIELDS = ("row_type", "image", "method", "images", *METRICS)


@dataclass(frozen=True)
class MetricRow:
    """Metrics of one image and method (``image_count`` 1) or of a method's average."""
    image: str
    method: str
    mean: float
    std: float
    entropy: float
    image_count: int = 1


def compare_image(name: str, img: np.ndarray,
                  params: Dict[str, Dict[str, Any]]) -> List[MetricRow]:
    """One row per entry of ``COMPARED_METHODS`` for a single image.

    ``params`` maps each enhancement method to its ``enhance_color``
    keyword parameters (see ``src.batch.method_params``).
    """
    rows = []
    for method in COMPARED_METHODS:
        result = img if method == "original" else enhance_color(img, method, **params[method])
        m = compute_metrics(luminance(result))
        rows.append(MetricRow(name, method, m["mean"], m["std"], m["entropy"]))
    return rows


def compare_images(images: Iterable[Tuple[str, np.ndarray]],
                   params: Dict[str, Dict[str, Any]]) -> List[MetricRow]:
    """Rows of all images, sorted by image name, methods in ``COMPARED_METHODS`` order.

    ``images`` is consumed one at a time, so it can be a generator that
    reads each file only when needed.
    """
    rows = []
    for name, img in images:
        rows.extend(compare_image(name, img, params))
    order = {method: index for index, method in enumerate(COMPARED_METHODS)}
    return sorted(rows, key=lambda row: (row.image, order[row.method]))


def method_averages(rows: Sequence[MetricRow]) -> List[MetricRow]:
    """Average of every metric per method over all images (image name ``"all"``).

    Raises:
        ValueError: ``rows`` is empty.
    """
    if not rows:
        raise ValueError("Cannot average an empty comparison")
    averages = []
    for method in COMPARED_METHODS:
        selected = [row for row in rows if row.method == method]
        averages.append(MetricRow(
            "all", method,
            mean=fmean(row.mean for row in selected),
            std=fmean(row.std for row in selected),
            entropy=fmean(row.entropy for row in selected),
            image_count=len(selected),
        ))
    return averages


def write_csv(rows: Sequence[MetricRow], averages: Sequence[MetricRow], path: Path) -> None:
    """Per-image rows (``row_type`` "image") followed by average rows ("average")."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        for row_type, group in (("image", rows), ("average", averages)):
            for row in group:
                writer.writerow([row_type, row.image, row.method, row.image_count,
                                 *(f"{getattr(row, metric):.3f}" for metric in METRICS)])


def _markdown_table(header: Sequence[str], body: Iterable[Sequence[str]],
                    text_columns: int) -> List[str]:
    """Left-aligned text columns first, then right-aligned number columns."""
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" if i < text_columns else "---:" for i in range(len(header))) + "|"]
    lines.extend("| " + " | ".join(cells) + " |" for cells in body)
    return lines


def write_markdown(rows: Sequence[MetricRow], averages: Sequence[MetricRow], path: Path,
                   description: Sequence[str] = ()) -> None:
    """A Markdown report: optional description lines, the averages, then all rows."""
    def numbers(row: MetricRow) -> List[str]:
        return [f"{getattr(row, metric):.3f}" for metric in METRICS]

    lines = ["# Method comparison", ""]
    lines.extend(description)
    if description:
        lines.append("")
    lines += ["## Average per method", ""]
    lines += _markdown_table(["Method", "Images", "Mean", "Std", "Entropy (bits)"],
                             ([row.method, str(row.image_count), *numbers(row)] for row in averages),
                             text_columns=1)
    lines += ["", "## Per image", ""]
    lines += _markdown_table(["Image", "Method", "Mean", "Std", "Entropy (bits)"],
                             ([f"`{row.image}`", row.method, *numbers(row)] for row in rows),
                             text_columns=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
