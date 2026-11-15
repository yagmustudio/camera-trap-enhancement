"""Offline tests for scripts/download_dataset.py using a local file:// mirror."""
from scripts import download_dataset
from scripts.download_dataset import NIGHT_IMAGES


def make_mirror(folder):
    folder.mkdir()
    for file_name, *_ in NIGHT_IMAGES:
        (folder / file_name).write_bytes(b"image:" + file_name.encode())
    return folder.as_uri()


def test_downloads_missing_files_and_skips_existing_ones(tmp_path):
    base_url = make_mirror(tmp_path / "mirror")
    output = tmp_path / "night"
    output.mkdir()
    existing = output / NIGHT_IMAGES[0][0]
    existing.write_bytes(b"kept")

    assert download_dataset.main(["--output", str(output), "--base-url", base_url]) == 0

    assert sorted(p.name for p in output.iterdir()) == sorted(name for name, *_ in NIGHT_IMAGES)
    assert existing.read_bytes() == b"kept"
    name = NIGHT_IMAGES[1][0]
    assert (output / name).read_bytes() == b"image:" + name.encode()


def test_failed_download_exits_nonzero_without_partial_files(tmp_path, capsys):
    empty_mirror = tmp_path / "empty"
    empty_mirror.mkdir()
    output = tmp_path / "night"

    assert download_dataset.main(["--output", str(output), "--base-url", empty_mirror.as_uri()]) == 1

    assert "download failed" in capsys.readouterr().err
    assert list(output.iterdir()) == []
