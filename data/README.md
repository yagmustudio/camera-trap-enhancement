# Data

## `data/night/` — real night-time camera trap images

**Dataset:** [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps/)
(CCT), hosted by LILA BC. 243,100 images from 140 camera locations in the
Southwestern United States, collected from the NPS and the USGS.

**License:** the dataset page states: *"This data set is released under the
[Community Data License Agreement (permissive variant)](https://cdla.io/permissive-1-0/)."*
(SPDX: `CDLA-Permissive-1.0`).

**Citation:** Sara Beery, Grant Van Horn, Pietro Perona. *Recognition in Terra
Incognita.* Proceedings of the 15th European Conference on Computer Vision
(ECCV 2018).

**Rights holders** (from the image metadata): Justin Brown (14 images) and
Erin Boydston (1 image, `5995af6f-…`).

### Download

Only one image is stored in this repository: the coyote photo
`5995af6f-…`, unmodified, so the online version of the app has a sample image.
The other 14 are not stored (`data/night/` is in `.gitignore`). Fetch them with:

```bash
python scripts/download_dataset.py
```

This downloads 15 JPEG files (about 4.3 MB in total, mostly 2048×1494 pixels)
from the LILA BC Google Cloud mirror. Files that are already present are
skipped. The same files are also available from the other mirrors listed on
the dataset page, e.g.:

```bash
python scripts/download_dataset.py \
    --base-url https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images
```

The file list, with the camera location, label, capture time and rights
holder of each image, is `NIGHT_IMAGES` in
[`scripts/download_dataset.py`](../scripts/download_dataset.py).

### How the night images were selected

The selection was made once from the image-level metadata file
(`caltech_camera_traps.json.zip`, version `20210113`) and then fixed in the
download script:

1. **Night by timestamp:** `date_captured` between 22:00 and 03:59.
2. **One animal:** exactly one label, and that label is an animal (empty
   frames, cars, birds, insects and lizards excluded).
3. **Variety:** one randomly chosen image per camera location
   (Python `random.seed(376)`), shuffled, first 60 kept as candidates.
4. **Darkness:** the 15 candidates with the lowest mean grayscale brightness
   were kept (means 13.5–45.6 out of 255).

Step 4 uses brightness on purpose: many CCT night photos are already well lit
by the infrared flash, and this project is about the dark ones.

### Figures in this repository

These figures show image `5995af6f-…` (rights holder: Erin Boydston):

- `docs/images/week2_comparison.png`: before and after global histogram
  equalization.
- `docs/images/week3_comparison.png`: the original next to global HE, CLAHE
  and gamma correction.
- `docs/images/week4_denoise.png`: the original next to a bilateral filter
  followed by global HE, CLAHE and gamma correction.
- `docs/images/ui_app.png`: a screenshot of the Streamlit app (`app.py`) with
  the original and the CLAHE-enhanced version side by side.

The enhanced panels are modified versions of the original. They are published
under CDLA-Permissive-1.0, with the attribution above.

`docs/images/week4_color.png` uses only the synthetic color image (see below).

### Color content

The images are stored as 3-channel JPEGs but are infrared and contain no
scene color: every pixel has B = G = R, except the colored symbols in the
bottom 23 rows of the camera's info strip (about 0.14 % of the pixels) in 14
of the 15 images. The coyote image `5995af6f-…` has no color at all.

## `data/sample/` — synthetic images

`python scripts/make_sample.py` generates `data/sample/night_deer.png`, and
`python scripts/make_sample.py --color` a tinted color version,
`data/sample/night_deer_color.png` (neither is committed). The offline demo
uses them; the tests generate their own images.
