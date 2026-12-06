"""Enhance every image in a folder with global HE, CLAHE or gamma correction.

Each readable image ``<name>.<ext>`` in ``--input-dir`` is written to
``--output-dir`` as ``<name>_<method>.png`` (PNG, so the result is stored
without further compression loss). Files that cannot be read are skipped
with a warning; at the end the numbers of processed and skipped files are
printed. Subfolders are not searched and hidden files are ignored.

Exit code 0 if at least one image was processed, 1 on invalid options or
folders, or if no file could be read.

Usage:
    python enhance.py --input-dir data/night --output-dir results/night_clahe --method clahe
    python enhance.py --input-dir photos --output-dir out --method gamma --gamma 0.4 --color
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from src.batch import METHODS, add_method_options, list_input_files, load_image, method_params
from src.enhancement import enhance_color


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enhance every image in a folder with global HE, CLAHE or gamma correction.")
    parser.add_argument("--input-dir", type=Path, required=True, help="folder with the input images")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="folder for the results (created if missing; must differ from --input-dir)")
    parser.add_argument("--method", choices=METHODS, default="he",
                        help="enhancement method (default: he)")
    add_method_options(parser)
    args = parser.parse_args(argv)

    try:
        params = method_params(args)[args.method]
        files = list_input_files(args.input_dir)
    except (ValueError, NotADirectoryError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.output_dir.resolve() == args.input_dir.resolve():
        print("Error: --output-dir must differ from --input-dir (inputs would be overwritten)",
              file=sys.stderr)
        return 1
    if args.output_dir.exists() and not args.output_dir.is_dir():
        print(f"Error: output path exists and is not a directory: {args.output_dir}", file=sys.stderr)
        return 1

    processed = skipped = 0
    output_owner: Dict[str, str] = {}  # output file name -> input file name
    for path in files:
        output = args.output_dir / f"{path.stem}_{args.method}.png"
        if output.name in output_owner:
            print(f"Warning: skipping {path.name}: output {output.name} is already used by "
                  f"{output_owner[output.name]}", file=sys.stderr)
            skipped += 1
            continue
        try:
            img = load_image(path, args.color)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Warning: skipping {path.name}: {exc}", file=sys.stderr)
            skipped += 1
            continue

        result = enhance_color(img, args.method, **params)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), result):
            print(f"Error: could not write {output}", file=sys.stderr)
            return 1
        output_owner[output.name] = path.name
        processed += 1
        print(f"{path.name} -> {output.name}")

    print(f"Processed {processed} image(s), skipped {skipped} file(s); method {args.method}, "
          f"output folder {args.output_dir}")
    if processed == 0:
        print(f"Error: no readable images in {args.input_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
