"""Download a small subset of night-time Caltech Camera Traps images.

The 15 images listed in ``NIGHT_IMAGES`` are dark infrared night shots from
the Caltech Camera Traps dataset (LILA BC, CDLA-Permissive-1.0). They are not
committed to the repository; this script fetches them into ``data/night/``.
See ``data/README.md`` for the source, license and selection method.

Files that already exist in the output folder are skipped, so the script can
be re-run after an interrupted download.

Usage:
    python scripts/download_dataset.py [--output DIR] [--base-url URL]
"""
import argparse
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "data" / "night"
DEFAULT_BASE_URL = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/"
TIMEOUT_SECONDS = 60

# (file name, camera location, label, date captured, rights holder),
# copied from the dataset metadata file caltech_images_20210113.json.
NIGHT_IMAGES = (
    ("59180948-23d2-11e8-a6a3-ec086b02610b.jpg", "89", "dog", "2012-04-27 03:21:02", "Justin Brown"),
    ("5a1cb0e8-23d2-11e8-a6a3-ec086b02610b.jpg", "18", "raccoon", "2012-02-08 03:55:09", "Justin Brown"),
    ("5a2964bd-23d2-11e8-a6a3-ec086b02610b.jpg", "38", "opossum", "2011-11-23 02:19:29", "Justin Brown"),
    ("5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg", "0", "coyote", "2012-10-17 01:05:32", "Erin Boydston"),
    ("59cf47f3-23d2-11e8-a6a3-ec086b02610b.jpg", "16", "bobcat", "2013-08-16 03:50:30", "Justin Brown"),
    ("5930ff02-23d2-11e8-a6a3-ec086b02610b.jpg", "125", "opossum", "2011-06-25 01:25:57", "Justin Brown"),
    ("586ae15d-23d2-11e8-a6a3-ec086b02610b.jpg", "112", "raccoon", "2011-12-05 23:06:49", "Justin Brown"),
    ("5a17de84-23d2-11e8-a6a3-ec086b02610b.jpg", "7", "coyote", "2012-03-15 03:26:31", "Justin Brown"),
    ("58f29432-23d2-11e8-a6a3-ec086b02610b.jpg", "131", "rabbit", "2014-10-14 23:22:51", "Justin Brown"),
    ("587b7faa-23d2-11e8-a6a3-ec086b02610b.jpg", "103", "raccoon", "2011-09-16 23:13:08", "Justin Brown"),
    ("59cf46f6-23d2-11e8-a6a3-ec086b02610b.jpg", "24", "opossum", "2012-04-27 01:53:59", "Justin Brown"),
    ("58718437-23d2-11e8-a6a3-ec086b02610b.jpg", "133", "coyote", "2014-04-24 01:40:36", "Justin Brown"),
    ("58c7f29c-23d2-11e8-a6a3-ec086b02610b.jpg", "105", "opossum", "2011-12-16 22:30:51", "Justin Brown"),
    ("5a2c8504-23d2-11e8-a6a3-ec086b02610b.jpg", "37", "bobcat", "2014-05-13 22:55:08", "Justin Brown"),
    ("597cd62e-23d2-11e8-a6a3-ec086b02610b.jpg", "22", "coyote", "2015-05-21 01:51:50", "Justin Brown"),
)


def download_file(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination`` via a temporary ``.part`` file.

    Writing to a temporary file first means an interrupted download never
    leaves a truncated image behind that would be skipped on the next run.
    """
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download night-time Caltech Camera Traps images.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"destination folder (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)})")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help="folder URL that contains the cct_images files "
                             "(default: LILA BC Google Cloud mirror)")
    args = parser.parse_args(argv)

    base_url = args.base_url if args.base_url.endswith("/") else args.base_url + "/"
    args.output.mkdir(parents=True, exist_ok=True)

    downloaded = skipped = 0
    for file_name, location, label, _, _ in NIGHT_IMAGES:
        destination = args.output / file_name
        if destination.is_file():
            skipped += 1
            continue
        url = base_url + file_name
        try:
            download_file(url, destination)
        except OSError as exc:  # URLError, HTTPError and socket timeouts are all OSErrors
            print(f"Error: download failed for {url}: {exc}", file=sys.stderr)
            print("Check your internet connection and re-run; files already downloaded are kept.",
                  file=sys.stderr)
            return 1
        downloaded += 1
        print(f"Downloaded {file_name} (location {location}, {label})")

    print(f"Done: {downloaded} downloaded, {skipped} already present, "
          f"{len(NIGHT_IMAGES)} images in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
