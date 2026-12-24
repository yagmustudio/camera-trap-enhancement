# Camera Trap Image Enhancement — Final Report

**Course:** CENG376 – Image Processing (term project)
**Repository:** <https://github.com/yagmustudio/camera-trap-enhancement>

This report sums up six weeks of work (Git tags `week-1` … `week-6`, plan in
[`ROADMAP.md`](ROADMAP.md)). All numbers below come from the code in this
repository with the default parameters and can be reproduced with the
commands in [Reproducing the results](#9-reproducing-the-results).

## 1. Problem

Camera traps photograph animals at night with a weak infrared flash. Most
pixels end up in a narrow dark band. The 15 real night photos used here have
a mean brightness of only 13.5–45.6 out of 255, so the animal, the
vegetation and the ground are hard or impossible to see.

The goal is to make these images visible by redistributing their brightness,
and to compare the methods with numbers instead of only by eye.

## 2. Dataset

- **Source:** [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps/)
  (CCT), hosted by LILA BC. It has 243,100 images from 140 camera locations
  in the Southwestern United States.
- **License:** [Community Data License Agreement – Permissive 1.0](https://cdla.io/permissive-1-0/)
  (`CDLA-Permissive-1.0`).
- **Citation:** Sara Beery, Grant Van Horn, Pietro Perona. *Recognition in
  Terra Incognita.* ECCV 2018.
- **Rights holders** (from the image metadata): Justin Brown (14 images) and
  Erin Boydston (1 image, the coyote photo `5995af6f-…` used in the figures).

**Selection.** 15 images were selected once from the metadata file
(`caltech_camera_traps.json.zip`, version `20210113`) with these rules:

1. Captured between 22:00 and 03:59.
2. Exactly one label, and the label is an animal.
3. One random image per camera location, then 60 candidates.
4. The 15 darkest candidates by mean grayscale brightness.

Only the coyote photo is stored in the repository (for the online app);
`python scripts/download_dataset.py` fetches them (about 4.3 MB). Details:
[`data/README.md`](../data/README.md).

**Two properties of the data matter for the results:**

- **No color.** The photos are 3-channel JPEGs, but they are infrared: every
  scene pixel has B = G = R. The only chroma is in colored symbols in the
  camera's info strip (about 0.14 % of the pixels, in 14 images).
- **Info bar.** Every photo has a light-gray info bar with date, time and
  temperature at the bottom. On the coyote photo it is 84 rows (4.4 % of the
  pixels).

For offline demos and tests, `scripts/make_sample.py` generates a synthetic
night scene (trees, grass, a deer; pixel values 0–40), and with `--color` a
tinted color version of the same scene.

## 3. Methods

### 3.1 Pipeline

```
image ──► color?  yes: BGR → YCrCb, take Y (Cr, Cb kept aside)
              │    no: use the grayscale image
              ▼
        optional noise filter (--denoise gaussian | median | bilateral)
              ▼
        enhancement: global HE | CLAHE | gamma
              ▼
        color? put Y back, YCrCb → BGR
              ▼
        metrics on the luminance: mean, std, entropy (+ noise in a region)
```

All functions are in `src/enhancement.py` and `src/metrics.py`. They accept
8-bit images only. Every parameter is checked before it reaches OpenCV,
because OpenCV fails silently or crashes on some bad values:
`createCLAHE(tileGridSize=(0, 8))` kills the process with SIGFPE, and
`bilateralFilter` with a NaN sigma returns an all-black image.

### 3.2 Enhancement methods

| Method | Function | Idea | Parameters (default) |
|--------|----------|------|----------------------|
| Global histogram equalization | `equalize_histogram` | maps every level through the cumulative histogram of the whole image, so the levels spread over 0–255 | — |
| CLAHE | `apply_clahe` | equalizes each tile of a grid on its own histogram, clipped at `clip_limit`, and blends the tiles bilinearly | `clip_limit` 2.0, `tile_grid` 8×8 |
| Gamma correction | `gamma_correction` | power law `out = round(255 · (in/255)^γ)` through a 256-entry lookup table | `gamma` 0.5 (< 1 brightens) |

**Color images** (`enhance_color`) are converted to YCrCb. Only the luminance
channel Y is enhanced, Cr and Cb are kept, and the image is converted back.
Equalizing B, G and R separately would shift the colors.

**Noise filters** (`denoise`) can run before enhancement:

- Gaussian (`ksize` 5)
- median (`ksize` 5)
- bilateral (`d` 9, `sigma_color` 75, `sigma_space` 75)

### 3.3 Metrics

| Metric | Meaning |
|--------|---------|
| Mean | average brightness (0–255) |
| Std | standard deviation, i.e. global contrast |
| Entropy | Shannon entropy of the 256-bin histogram, in bits (0 for a constant image, 8 at most) |
| Noise (`noise_std`) | std of the image minus a Gaussian-blurred copy (σ = 3 px), in a chosen flat region |

For color images, all metrics are computed on the Y channel.

### 3.4 Tools

| Command | Output |
|---------|--------|
| `python demo.py [--input …] [--color] [--denoise …]` | one figure: original / HE / CLAHE / gamma, with histograms and metrics |
| `python enhance.py --input-dir … --output-dir … --method {he,clahe,gamma}` | every image in a folder enhanced, as `<name>_<method>.png` |
| `python scripts/compare_methods.py --input-dir …` | CSV and Markdown table: one row per image and method, averages per method |
| `python scripts/noise_table.py` | noise of every pre-filter + method combination |

### 3.5 User interface

`streamlit run app.py` opens a browser app that runs the same pipeline
interactively. It is also online at
<https://camera-trap-enhancement.streamlit.app/> (Streamlit Community Cloud):

- **Image:** upload a JPG/PNG or pick a sample image.
- **Controls:** choose the method and its parameters, and an optional noise
  filter.
- **Result:** the original and enhanced image side by side, brightness /
  contrast / entropy with their changes, the luminance histograms, and a PNG
  download.

The app has no image processing of its own. `src/ui_helpers.py` decodes the
upload and calls `denoise`, `enhance_color`, `luminance` and
`compute_metrics`, so its numbers are the same as in section 4. For the coyote
photo with CLAHE, the app shows brightness 40.5 (+14.5), contrast 42.6 and
entropy 6.10.

## 4. Results

### 4.1 Method comparison on the 15 night images

Averages per method from
[`results/week5_comparison.md`](../results/week5_comparison.md) (grayscale,
default parameters):

| Method | Mean | Std | Entropy (bits) |
|--------|-----:|----:|---------------:|
| Original | 32.878 | 27.395 | 5.763 |
| Global HE | 125.539 | 73.790 | 5.654 |
| CLAHE | 55.164 | 36.014 | 6.502 |
| Gamma 0.5 | 82.752 | 33.881 | 5.728 |

The same pattern holds for **every one** of the 15 images (checked on the 60
per-image rows of the CSV):

- All three methods raise the mean and the standard deviation.
- Global HE gives the highest mean and std on every image. Its mean is
  76.4–134.6, against 13.5–45.6 for the originals.
- CLAHE gives the highest entropy on every image, +0.43 to +1.10 bits over the
  original.
- Global HE (−0.05 to −0.35 bits) and gamma (−0.001 to −0.13 bits) never raise
  entropy.

The entropy result follows from how the methods work. Global HE and gamma map
each input level to exactly one output level, so histogram bins can only be
kept or merged. CLAHE gives the same input level different outputs in
different tiles.

### 4.2 Visual example

![Original, global HE, CLAHE and gamma correction of the coyote photo, with histograms and metrics](images/week3_comparison.png)

*Coyote at night, Caltech Camera Traps image `5995af6f-…` (rights holder:
Erin Boydston; [LILA BC](https://lila.science/datasets/caltech-camera-traps/),
[CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)). The three right
columns are modified versions of the original.*

| Coyote `5995af6f-…` | Mean | Std | Entropy (bits) |
|---------------------|-----:|----:|---------------:|
| Original | 25.9 | 39.7 | 5.29 |
| Global HE | 134.6 | 68.3 | 5.20 |
| CLAHE | 40.5 | 42.6 | 6.10 |
| Gamma 0.5 | 67.7 | 45.0 | 5.26 |

- **Global HE** makes the coyote visible at once. But it turns the night
  into a daytime-bright image and the empty sky into grainy mid-gray. The
  comb-shaped histogram shows that no new levels are created.
- **CLAHE** keeps the scene looking like night and brings out the animal and
  the ground texture.
- **Gamma** brightens evenly but adds little contrast.

### 4.3 Noise amplification and pre-filtering

Sky noise (`noise_std`, top fifth of the coyote photo, rows 0–384), from
`python scripts/noise_table.py`:

| Pre-filter | Filter only | + Global HE | + CLAHE | + Gamma 0.5 |
|------------|------------:|------------:|--------:|------------:|
| none | 0.97 | 25.56 | 2.84 | 3.32 |
| Gaussian 5×5 | 0.74 | 22.02 | 2.18 | 2.50 |
| median 5 | 0.64 | 20.23 | 1.87 | 2.17 |
| bilateral (9, 75, 75) | 0.45 | 16.71 | 1.33 | 1.52 |

![Bilateral filter before global HE, CLAHE and gamma on the coyote photo](images/week4_denoise.png)

*Same source image and license as above; the three right columns are
modified (bilateral filter, then global HE, CLAHE or gamma).*

Global HE amplifies the sky noise about 26 times. The slope of the HE mapping
is proportional to the histogram height, and the dark sky falls in the
tallest bins. CLAHE's clip limit caps that slope, so its noise grows only
about 3 times.

Every filter lowers the noise, but HE then stretches the narrower sky
histogram even more steeply: amplification goes from 26× to 30×, 32× and 37×.
Even after the bilateral filter, HE (16.71) is far noisier than CLAHE without
any filter (2.84).

The filters also remove detail. On the ground (rows 60–90 %), they keep about
the same share of texture as of sky noise:

| Pre-filter | Sky noise kept | Ground texture kept |
|------------|---------------:|--------------------:|
| Gaussian 5×5 | 76 % | 74 % |
| median 5 | 66 % | 65 % |
| bilateral (9, 75, 75) | 46 % | 44 % |

### 4.4 Color images (synthetic scene)

Because the real photos have no color, the color path is shown on the
synthetic color scene (`make_sample.py --color`):

![Synthetic color night scene enhanced on the luminance channel only](images/week4_color.png)

| Synthetic color scene (Y channel) | Mean | Std | Entropy (bits) |
|-----------------------------------|-----:|----:|---------------:|
| Original | 13.9 | 7.6 | 4.69 |
| Global HE | 133.4 | 72.3 | 4.74 |
| CLAHE | 30.4 | 12.7 | 5.33 |
| Gamma 0.5 | 57.3 | 16.6 | 4.69 |

The colors survive: the deer stays brown and the grass green. Two side effects
come from converting back to 8-bit BGR:

- **Clipping.** With global HE, 5.7 % of the pixels (bright, saturated ones)
  cannot keep their exact color. One of their R, G or B values is clipped, so
  their chroma moves by up to 11 levels. All other pixels keep Cr and Cb
  exactly.
- **Entropy.** Rounding creates a few new levels, so the measured entropy
  rises slightly (4.69 → 4.74).

## 5. Discussion

- **Visibility vs. noise.** Global HE is the strongest way to make a hidden
  animal visible, which was the goal on the original project slide. The cost
  is over-brightening and heavy noise amplification.
- **CLAHE is the best compromise.** It is clearly brighter and more contrasted
  than the original, looks natural, and amplifies noise least.
- **Gamma** is simple and predictable, but it raises brightness more than
  contrast.
- **Method matters more than filtering.** For these infrared photos, the
  choice of enhancement method matters more than pre-filtering, because the
  ground texture is only about twice as strong as the sky noise (`noise_std`
  1.95 vs. 0.97), so no filter can separate them.
- **Entropy is not a measure of detail.** CLAHE has the highest entropy, but
  part of it is amplified noise.

## 6. Engineering and testing

- **Tests:** 299 `pytest` tests in 9 test files cover:
  - every enhancement method, color handling and filter, plus the metrics;
  - the demo, the batch CLI and the comparison report;
  - the Streamlit app and its helper module;
  - invalid inputs and parameters, unreadable files, and the color tests on a
    synthetic image whose B, G and R values differ.
- **Offline:** the tests need neither internet access nor the downloaded
  images; they pass on a fresh clone after `pip install -r requirements.txt`.
- **Dependencies:** OpenCV, NumPy, Matplotlib, pytest and Streamlit (user
  interface), all with pinned versions.
- **Git history:** progress is visible as small commits per week, each week
  ending with a `week-N` tag.

## 7. Limitations

- **No real color data.** The Caltech night photos are infrared and contain no
  color. The color pipeline is only demonstrated and tested on a synthetic
  scene.
- **The info bar inflates the metrics.** It is part of every measured image.
  On the coyote photo, the std of the original is 39.7 with the bar and 22.4
  without it, and the mean is 25.9 vs. 19.8. The bar also takes the top of
  the HE mapping. Above the bar, the HE mean is 130.1 with the bar and 135.4
  when the bar is cropped off first.
- **Entropy never improved with global HE or gamma.** On all 15 images,
  global HE and gamma lowered entropy. Entropy cannot show their benefit;
  only mean and std do.
- **Global metrics only.** Mean, std and entropy describe the whole image. They
  do not measure whether the animal is easier to find, and the comparison
  table has no noise column.
- **Noise was measured on one image.** The noise table uses one photo and a
  fixed sky region (top fifth).
- **Small, fixed setup.** There are 15 images from one dataset, all methods
  use their default parameters (no tuning per image), and the color round
  trip clips saturated pixels.

## 8. Future work

- **Exclude the camera info bar from the metrics:** detect or crop the bottom
  strip before measuring, and optionally before global HE so it does not
  squeeze the scene's range.
- **Add a noise column to the comparison table:** find a flat region
  automatically instead of the fixed sky region.
- **Tune the parameters:** CLAHE `clip_limit` and `tile_grid` and gamma, per
  dataset or per image, and report how the metrics change.
- **Measure what matters for the user:** whether animals are easier to find,
  e.g. with an animal detector or a small user study, instead of global
  statistics only.
- **Test the color path on real data:** use real color camera trap photos
  (dusk or daylight) and compare YCrCb with LAB.
- **Try stronger denoisers:** e.g. non-local means, before CLAHE.

## 9. Reproducing the results

```bash
git clone https://github.com/yagmustudio/camera-trap-enhancement.git
cd camera-trap-enhancement
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                              # 299 tests, offline
streamlit run app.py                                # user interface (section 3.5)

python scripts/download_dataset.py                  # 15 night images -> data/night/
python scripts/compare_methods.py --input-dir data/night   # section 4.1
python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg   # section 4.2
python scripts/noise_table.py                       # section 4.3
python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg --denoise bilateral
python scripts/make_sample.py --color
python demo.py --color --input data/sample/night_deer_color.png              # section 4.4
python enhance.py --input-dir data/night --output-dir results/night_clahe --method clahe
```
