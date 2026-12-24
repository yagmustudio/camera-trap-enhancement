# Camera Trap Image Enhancement

**Course:** CENG376 – Image Processing (term project)

Making night-time wildlife photos visible with **histogram equalization**,
**CLAHE** and **gamma correction**, for grayscale and color images, with
optional **noise filtering** before enhancement.

**Live app:** <https://camera-trap-enhancement.streamlit.app/>

![Week 3 result: original, global HE, CLAHE and gamma correction of a real night photo, with histograms and metrics](docs/images/week3_comparison.png)

*Coyote at night, Caltech Camera Traps image `5995af6f-…` (rights holder:
Erin Boydston; [LILA BC](https://lila.science/datasets/caltech-camera-traps/),
[CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)). The three right
columns are modified versions of the original (global HE, CLAHE, gamma).*

## Final results

The full write-up is the **[final report](docs/report.md)**: problem, dataset,
methods, results, limitations and future work. The **[presentation](docs/presentation.pdf)**
(5 slides, PDF) sums it up. In short, on 15 dark Caltech
Camera Traps night photos with the default parameters
([details](#results-method-comparison-on-15-night-images-week-5)):

- **CLAHE gives the best balance.**
  - The mean brightness goes from 32.9 to 55.2, and entropy is the highest on
    every image.
  - Sky noise grows only about 3×, against about 26× with global HE.
- **Global HE makes the animal visible at once.** But the scene becomes
  daytime-bright (mean 125.5) and grainy.
- **Gamma 0.5 is simple and smooth.** It brightens (mean 82.8) but adds little
  contrast.
- **Pre-filtering helps less than choosing the method.** Even after a
  bilateral filter, global HE stays far noisier than CLAHE without any filter.
- **Limitations:**
  - The real infrared photos contain no color, so the color path is shown on a
    synthetic scene.
  - The camera's info bar inflates the global metrics.

## Problem

Camera traps photograph animals at night with weak infrared flash. Most pixels
end up in a narrow dark band (roughly 0–40 out of 255), so the animal, the
trees and the grass are hard or impossible to see.

## Method

All methods live in `src/enhancement.py` and work on 8-bit images. They
share one input check: `cv2.imread` returns `None` instead of raising, and the
OpenCV functions accept only 8-bit images, so missing files, empty images and
non-uint8 data raise clear errors. The three grayscale methods below convert
color input to grayscale; `enhance_color` keeps the colors instead.

**Global histogram equalization** (`equalize_histogram`) remaps every pixel
through the cumulative histogram of the whole image, so the levels spread over
the full 0–255 range. The core is two OpenCV calls:

```python
img = cv2.imread("deer.jpg", 0)
result = cv2.equalizeHist(img)
```

**CLAHE**, contrast limited adaptive histogram equalization
(`apply_clahe(img, clip_limit=2.0, tile_grid=(8, 8))`), equalizes each tile
of an 8×8 grid on its own histogram and blends neighbouring tiles bilinearly.
Before equalizing, every histogram bin is clipped at `clip_limit` (relative to
a flat histogram) and the excess is spread over all bins. This caps how steep
the mapping can get, which limits how much noise is amplified.

**Gamma correction** (`gamma_correction(img, gamma)`) applies the power law
`out = round(255 * (in / 255) ** gamma)` through a 256-entry lookup table
(`cv2.LUT`). `gamma < 1` brightens dark images, `gamma > 1` darkens them, and
`gamma = 1` leaves the image unchanged.

**Color images** (`enhance_color(img, method, **params)`, `method` is `"he"`,
`"clahe"` or `"gamma"`) convert BGR to YCrCb, apply the grayscale method to
the luminance channel Y only, keep the chroma channels Cr and Cb, and convert
back. Equalizing B, G and R separately would shift the colors. BGRA input keeps
its alpha channel; grayscale input is passed to the grayscale method. LAB
(equalizing L) would work the same way; YCrCb was chosen because OpenCV converts
8-bit images to it directly. Converting back clips R, G and B to 0–255, so a
saturated pixel whose luminance is pushed very high cannot keep its exact
color; see the discussion below.

**Noise filtering** (`denoise(img, method, **params)`) runs before
enhancement, since HE strongly amplifies noise in dark flat regions:

| Filter | Parameters (default) | Behaviour |
|--------|----------------------|-----------|
| `gaussian` | `ksize` odd (5), `sigma` ≥ 0 (0 = from `ksize`) | weighted average; blurs noise and edges alike |
| `median` | `ksize` odd ≥ 3 (5) | removes outliers, keeps straight edges |
| `bilateral` | `d` (9), `sigma_color` (75), `sigma_space` (75) | averages only similar values; edge-preserving |

All parameters are checked before they reach OpenCV, because OpenCV does not
reject everything: `cv2.bilateralFilter` with a NaN sigma silently returns an
all-black image.

The effect is measured with metrics from `src/metrics.py` (for color images,
on the Y channel):

| Metric | Meaning | Expected change after global HE |
|--------|---------|---------------------------------|
| Mean brightness | average pixel value (0–255) | goes up for dark images |
| Standard deviation | global contrast | goes up for dark images |
| Histogram entropy | Shannon entropy of the 256-bin histogram, in bits | never goes up (bins are only remapped or merged) |
| Noise (`noise_std`) | std of image minus a Gaussian-blurred copy (σ = 3 px), in a chosen region | goes up strongly in dark flat regions |

## Project structure

```
camera-trap-enhancement/
├── app.py                        # Streamlit user interface: streamlit run app.py
├── .streamlit/config.toml        # app theme (light, neutral)
├── demo.py                       # original / HE / CLAHE / gamma figure with metrics (headless)
├── enhance.py                    # batch CLI: enhance every image in a folder
├── src/
│   ├── enhancement.py            # load_grayscale(), load_color(), equalize_histogram(), apply_clahe(),
│   │                             # gamma_correction(), enhance_color(), denoise(), luminance()
│   ├── metrics.py                # mean, std, histogram entropy, noise_std()
│   ├── batch.py                  # shared options and folder listing of the batch tools
│   ├── comparison.py             # per-image / per-method metric table, CSV and Markdown
│   └── ui_helpers.py             # app helpers: decode uploads, denoise → enhance, metrics, PNG
├── scripts/
│   ├── make_sample.py            # synthetic dark night scene (grayscale or --color)
│   ├── download_dataset.py       # 15 real night images -> data/night/
│   ├── noise_table.py            # noise of every pre-filter + method combination
│   └── compare_methods.py        # method comparison report of a folder
├── results/week5_comparison.*    # comparison report of the 15 night images (CSV, Markdown)
├── data/README.md                # dataset source, license, selection method
├── tests/                        # pytest unit tests (offline)
└── docs/
    ├── report.md                 # final report
    ├── presentation.pdf          # final presentation, 5 slides
    ├── slides.md                 # slide-by-slide outline of the presentation
    ├── ROADMAP.md                # weekly plan
    └── images/                   # figures used in this README and the report
```

## Setup

Requires Python 3.9+.

```bash
git clone https://github.com/yagmustudio/camera-trap-enhancement.git
cd camera-trap-enhancement
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### User interface

```bash
streamlit run app.py               # opens http://localhost:8501
```

![Streamlit app: controls in the sidebar; original and CLAHE-enhanced coyote photo side by side, metrics, histograms and download button](docs/images/ui_app.png)

*Coyote photo: Caltech Camera Traps image `5995af6f-…` (rights holder:
Erin Boydston; [LILA BC](https://lila.science/datasets/caltech-camera-traps/),
[CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)); the enhanced image is
modified.*

1. **Image:** upload a JPG, JPEG or PNG, or pick a sample image from
   `data/sample/` (created by `scripts/make_sample.py`) or `data/night/`
   (the coyote photo is in the repository; `scripts/download_dataset.py`
   adds the other 14). The app shows the file's width, height and number of
   channels.
2. **Enhancement:** Global HE, CLAHE (clip limit 0.1–10, 1–32 patches across
   and down) or Gamma (0.1–3.0). Defaults are the same as in `demo.py`: clip
   limit 2.0, 8 × 8 patches, gamma 0.5.
3. **Noise filter:** None, Gaussian, Median or Bilateral. It is applied before
   the enhancement and uses the defaults of `denoise()`.
4. **Result:**
   - original and enhanced image side by side;
   - brightness, contrast and entropy of the luminance channel for both
     images, with the change;
   - luminance histograms of both images;
   - a **Download enhanced image (PNG)** button (`<name>_<method>.png`,
     lossless).

The result updates on every change. An unreadable file (empty, not an image,
or a corrupted PNG) shows an error message instead of a result. The app only
calls the existing functions (`enhance_color`, `denoise`, `luminance`,
`compute_metrics`) through `src/ui_helpers.py`.

**Online.** The app runs on Streamlit Community Cloud at
<https://camera-trap-enhancement.streamlit.app/>. It updates automatically
on every push to `main`. After 12 hours without visitors it goes to sleep; the
first visitor then clicks **"Yes, get this app back up!"** and waits about a
minute. To deploy your own copy from this repository:

1. Sign in with GitHub and choose **Create app → Deploy a public app from GitHub**.
2. Set the repository to `yagmustudio/camera-trap-enhancement`, the branch to
   `main` and the main file to `app.py`.
3. Click **Deploy**. Any Python from 3.9 to 3.14 works: on 3.13 and newer,
   `requirements.txt` installs newer NumPy and Matplotlib versions, because
   the older pinned ones have no ready-made packages for those Pythons.

OpenCV is installed as `opencv-python-headless`, which needs no extra Linux
system packages. The coyote photo is the default sample image.

### Command line

```bash
# Synthetic sample (offline)
python scripts/make_sample.py      # -> data/sample/night_deer.png
python demo.py                     # -> results/week4_comparison.png

# Synthetic color sample, luminance-only enhancement
python scripts/make_sample.py --color   # -> data/sample/night_deer_color.png
python demo.py --color --input data/sample/night_deer_color.png --output results/color_comparison.png

# Real night photos from Caltech Camera Traps (about 4.3 MB, see data/README.md)
python scripts/download_dataset.py # -> data/night/*.jpg
python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg \
               --output results/coyote_comparison.png

# The same photo with a bilateral filter before enhancement, and the noise table
python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg \
               --denoise bilateral --output results/coyote_bilateral.png
python scripts/noise_table.py      # sky noise for every filter + method

# Your own photo and other parameters
python demo.py --input deer.jpg --output results/deer_comparison.png --color \
               --clip-limit 4 --tile-grid 16 16 --gamma 0.4 --denoise median --ksize 3
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--color` | off | read in color, enhance only the luminance (Y); metrics and histograms on Y |
| `--clip-limit` | `2.0` | CLAHE clip limit, must be > 0 |
| `--tile-grid COLS ROWS` | `8 8` | CLAHE tiles across and down, positive integers |
| `--gamma` | `0.5` | gamma exponent, must be > 0 (< 1 brightens) |
| `--denoise` | `none` | `none`, `gaussian`, `median` or `bilateral`, applied before HE, CLAHE and gamma |
| `--ksize` | `5` | gaussian/median kernel size, odd (median: ≥ 3) |
| `--sigma` | `0` | gaussian sigma, ≥ 0 (0 = derived from `--ksize`) |
| `--diameter` | `9` | bilateral neighbourhood diameter, > 0 |
| `--sigma-color`, `--sigma-space` | `75` | bilateral sigmas, > 0 |

An invalid value, such as `--gamma 0` or `--denoise median --ksize 4`, prints
`Error: ...`, writes no figure and exits with code 1. Filter options without
`--denoise` are an error too. An unknown `--denoise` name is rejected by
argparse (exit code 2).

The demo uses matplotlib's `Agg` backend, so no display is needed. It prints
the metrics of every method, e.g. for the synthetic sample:

```
Original : min=  0  max= 40  mean=  14.3  std=  7.6  entropy=4.84 bits
Global HE: min=  0  max=255  mean= 131.9  std= 73.3  entropy=4.83 bits
CLAHE    : min=  1  max= 91  mean=  33.8  std= 14.4  entropy=5.62 bits  (clip_limit=2, tile_grid=8x8)
Gamma    : min=  0  max=101  mean=  57.9  std= 17.0  entropy=4.84 bits  (gamma=0.5)
```

and for the coyote image above:

```
Original : min=  0  max=255  mean=  25.9  std= 39.7  entropy=5.29 bits
Global HE: min=  0  max=255  mean= 134.6  std= 68.3  entropy=5.20 bits
CLAHE    : min=  1  max=255  mean=  40.5  std= 42.6  entropy=6.10 bits  (clip_limit=2, tile_grid=8x8)
Gamma    : min=  0  max=255  mean=  67.7  std= 45.0  entropy=5.26 bits  (gamma=0.5)
```

In Week 2, global HE alone was run on all 15 downloaded night images (figure:
[`docs/images/week2_comparison.png`](docs/images/week2_comparison.png)).
On every image, the mean and standard deviation went up and the entropy went
slightly down.

### Batch processing a folder

`enhance.py` applies one method to every image in a folder:

```bash
python enhance.py --input-dir data/night --output-dir results/night_clahe --method clahe
python enhance.py --input-dir data/sample --output-dir results/sample_gamma --method gamma --gamma 0.4 --color
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--input-dir` | required | folder with the input images (not searched recursively) |
| `--output-dir` | required | result folder, created if missing; must differ from `--input-dir` |
| `--method` | `he` | `he`, `clahe` or `gamma` |
| `--color`, `--clip-limit`, `--tile-grid`, `--gamma` | as in `demo.py` | see the table above |

- **Output names:** `<name>.<ext>` is written as `<name>_<method>.png`. PNG is
  lossless, so the stored result is exactly the computed one.
- **Same name twice:** if two inputs share a name (`a.jpg` and `a.png`), the
  second one is skipped with a warning instead of overwriting the first.
- **Unreadable files:** a broken or non-image file gets a `Warning: skipping
  <file>: ...` on stderr and processing continues. Hidden files such as
  `.DS_Store` are ignored silently.
- **Summary:** the run ends with `Processed N image(s), skipped M file(s)`.
- **Errors (exit code 1, nothing written):**
  - an invalid parameter, checked once before the first file, for all three
    methods,
  - a missing input folder,
  - an output folder equal to the input folder,
  - a folder with no readable image.

### Comparing the methods

`scripts/compare_methods.py` measures every image in a folder as original and
after global HE, CLAHE and gamma (the same options as above):

```bash
python scripts/compare_methods.py --input-dir data/night
# -> results/week5_comparison.csv and results/week5_comparison.md
python scripts/compare_methods.py --input-dir data/sample --color \
    --csv results/sample.csv --markdown results/sample.md
```

The per-image table has exactly one row per image and method, sorted by file
name, with methods in the order original, he, clahe, gamma. Averages per
method over all images are kept apart from it: a separate table in Markdown,
and rows with `row_type` `average` (image `all`) after the `image` rows in the
CSV. Metrics are computed on the luminance (Y) channel and rounded to 3
decimals. Unreadable files are skipped with a warning, as in `enhance.py`.

## Discussion: global HE vs. CLAHE

Numbers below are from `demo.py` with the default parameters (CLAHE clip
limit 2.0 and an 8×8 tile grid, gamma 0.5).

| Image | Method | Mean | Std | Entropy (bits) |
|-------|--------|-----:|----:|---------------:|
| Synthetic `night_deer.png` | Original | 14.3 | 7.6 | 4.84 |
| | Global HE | 131.9 | 73.3 | 4.83 |
| | CLAHE | 33.8 | 14.4 | 5.62 |
| | Gamma 0.5 | 57.9 | 17.0 | 4.84 |
| Coyote `5995af6f-…` | Original | 25.9 | 39.7 | 5.29 |
| | Global HE | 134.6 | 68.3 | 5.20 |
| | CLAHE | 40.5 | 42.6 | 6.10 |
| | Gamma 0.5 | 67.7 | 45.0 | 5.26 |

**Over-enhancement.** Global HE pushes the histogram towards a flat one,
whatever the scene contains. Both night images end up with a mean of about
130, the brightness of a daytime photo, and the empty dark sky of the coyote
image turns mid-gray. HE also creates no new information. The 41 input levels
of the synthetic image become only 37 output levels (some bins merge), spread
over 0–255 with gaps in between (the comb-shaped histogram), and entropy stays
the same or drops.
CLAHE is far milder (mean 33.8 and 40.5). The scene still looks like night,
but the coyote and the ground texture stand out.

**Noise amplification.** The slope of the HE mapping is proportional to the
histogram height, and the dark sky falls in the tallest bins. So HE stretches
exactly the levels where the sensor noise lives. In the top fifth of the
coyote image (sky only), the high-frequency noise was measured with
`noise_std`: the standard deviation of the image minus a Gaussian-blurred copy
(σ = 3 px). `python scripts/noise_table.py` prints these numbers:

| Original | Global HE | CLAHE | Gamma 0.5 |
|---------:|----------:|------:|----------:|
| 1.0 | 25.6 | 2.8 | 3.3 |

(In Week 3 this was measured with a one-off script that blurred in 8-bit and
gave 2.9 for CLAHE. `noise_std` blurs in floating point.)

Global HE turns about ±1 level of sensor noise into about ±26 levels: the
grainy sky in the HE column of the figure. Because CLAHE clips each bin before
building the mapping, its slope is capped, and the noise grows only about
three times.

**Entropy.** Global HE and gamma map every input level to exactly one output
level, so entropy can only stay the same or drop (Week 2). CLAHE is the
exception: it is not one global mapping, because the same input level gets
different outputs in different tiles, and the bilinear blending creates
in-between levels. Its entropy therefore goes up (4.84 → 5.62 and
5.29 → 6.10). Higher entropy here does not prove more detail, since part of
it is amplified noise.

**The camera info bar.** The bottom 84 rows of the coyote photo (4.4 % of
the pixels) are the camera's light-gray info bar. It causes the isolated peak
around 220 in the original histogram and distorts the global metrics. Without
the bar, the original has mean 19.8 and std 22.4 instead of 25.9 and 39.7, so
the bar alone almost doubles the measured contrast. In global HE the bar takes
the top of the cumulative histogram, which squeezes the actual scene into a
slightly narrower range. Above the bar, the scene's mean is 130.1 when the
bar is equalized with it and 135.4 when the bar is cropped off first. CLAHE is
affected only locally: replacing the bar with ground pixels changes the CLAHE
output only from row 1560 down (the bottom tile row and its blending zone).
Metrics on real camera trap photos should therefore exclude the info bar.

**Conclusion.** Global HE makes the animal visible at a glance (the goal on
the project slide), but it over-brightens the scene and amplifies noise
strongly. CLAHE gives the most natural result with the least noise. Gamma
correction is the simplest option and is predictable, but it raises
brightness more than contrast. The next section tries to reduce the noise
before enhancement.

## Discussion: color images and noise filtering (Week 4)

### Do the real photos contain color?

No. All 15 downloaded Caltech night photos are stored as 3-channel JPEGs, but
they are infrared shots. In the scene, every pixel has B = G = R, i.e.
Cr = Cb = 128 exactly. In 14 of the 15 images, the only chroma is in the bottom
23 rows (rows 1471–1493), where the camera prints colored symbols in its info
strip: about 0.14 % of the pixels. The coyote image has no chroma at all, and
`demo.py --color` on it gives a result byte-identical to the grayscale path.
The color pipeline is therefore demonstrated on a synthetic scene:
`make_sample.py --color` tints the Week 1 night scene (bluish forest, green
grass, brown deer) and adds independent noise to each channel.

![Week 4 color result: synthetic color night scene, enhanced on the luminance channel only](docs/images/week4_color.png)

*Synthetic image generated by `scripts/make_sample.py --color`. Histograms and
metrics are computed on the Y channel.*

| Synthetic color scene (Y channel) | Mean | Std | Entropy (bits) |
|-----------------------------------|-----:|----:|---------------:|
| Original | 13.9 | 7.6 | 4.69 |
| Global HE | 133.4 | 72.3 | 4.74 |
| CLAHE | 30.4 | 12.7 | 5.33 |
| Gamma 0.5 | 57.3 | 16.6 | 4.69 |

The colors survive: the deer stays brown and the grass green. Two side effects
of going back from YCrCb to BGR are visible in the numbers:

- **Clipping.** With global HE, 5.7 % of the pixels (the brightest, most
  saturated ones, mainly the deer) need an R, G or B value outside 0–255 for
  their new luminance. That channel is clipped, so Cr/Cb measured on the
  output move by up to 11 levels for these pixels, and the highest output Y is
  253 instead of 255. For every other pixel, Cr and Cb are unchanged exactly
  (`tests/test_color.py` checks this). Because Cr/Cb are color *differences*,
  the same chroma on a much brighter pixel also looks paler: the equalized deer
  is almost white.
- **Entropy.** HE maps the 43 input Y levels to 35, but after the round trip
  through 8-bit BGR, rounding spreads them to 45 levels. So the entropy measured
  on the output Y can go up slightly (4.69 → 4.74), unlike in the grayscale
  case. On the Y channel *before* conversion back, it still never goes up.

### Does filtering before enhancement help?

Sky noise (`noise_std`, top fifth of the coyote image) with each filter at its
default parameters, from `python scripts/noise_table.py`:

| Pre-filter | Filter only | + Global HE | + CLAHE | + Gamma 0.5 |
|------------|------------:|------------:|--------:|------------:|
| none | 0.97 | 25.56 | 2.84 | 3.32 |
| Gaussian 5×5 | 0.74 | 22.02 | 2.18 | 2.50 |
| median 5 | 0.64 | 20.23 | 1.87 | 2.17 |
| bilateral (9, 75, 75) | 0.45 | 16.71 | 1.33 | 1.52 |

![Week 4 noise result: bilateral filter before global HE, CLAHE and gamma on the coyote photo](docs/images/week4_denoise.png)

*Coyote at night, Caltech Camera Traps image `5995af6f-…` (rights holder:
Erin Boydston; [LILA BC](https://lila.science/datasets/caltech-camera-traps/),
[CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)). The three right
columns are modified versions of the original (bilateral filter, then global
HE, CLAHE or gamma).*

Every filter lowers the noise, and the bilateral filter lowers it most (to
46 %). But the gain after global HE is smaller than the gain before it.
A filter narrows the histogram of the dark sky, so HE stretches those few
levels even more steeply: HE amplifies the sky noise 26× without a filter and
30×, 32× and 37× after the Gaussian, median and bilateral filters. Even with
the bilateral filter, the HE sky (16.7) is still far noisier than CLAHE
without any filter (2.8). The figure shows this: the HE sky is still grainy,
just with coarser grain.

**The price is detail.** On the ground (rows 60–90 %), the filters remove
almost the same share of high-frequency content as in the sky:

| Pre-filter | Sky noise kept | Ground texture kept |
|------------|---------------:|--------------------:|
| Gaussian 5×5 | 76 % | 74 % |
| median 5 | 66 % | 65 % |
| bilateral (9, 75, 75) | 46 % | 44 % |

The ground texture (`noise_std` 1.95) is only about twice the sky noise (0.97),
so no filter can tell them apart. The bilateral filter is edge-preserving only
for edges much larger than `sigma_color`. With the default of 75 it acts like a
plain blur on these 1–2 level details, and even `--sigma-color 5` keeps 54 %
of the ground texture against 49 % of the sky noise. The filters do keep strong
edges: the coyote's outline and the info bar text survive. On a synthetic
step edge, median and bilateral keep the edge sharper than a Gaussian
(`tests/test_denoise.py`).

**Conclusion.** For these infrared night photos, the choice of enhancement
method matters far more than pre-filtering: CLAHE without a filter is less
noisy than any filter + global HE. A filter is worth it before CLAHE or
gamma when a smoother look is preferred over fine ground texture.

## Results: method comparison on 15 night images (Week 5)

Averages from [`results/week5_comparison.md`](results/week5_comparison.md)
(`python scripts/compare_methods.py --input-dir data/night`, default
parameters: CLAHE clip limit 2.0 and 8×8 tiles, gamma 0.5):

| Method | Mean | Std | Entropy (bits) |
|--------|-----:|----:|---------------:|
| Original | 32.878 | 27.395 | 5.763 |
| Global HE | 125.539 | 73.790 | 5.654 |
| CLAHE | 55.164 | 36.014 | 6.502 |
| Gamma 0.5 | 82.752 | 33.881 | 5.728 |

The single-image findings of Weeks 2–4 hold for every one of the 15 images:

- All three methods raise the mean and the standard deviation.
- Global HE gives the highest mean and std on every image. Its mean ranges
  from 76.4 to 134.6.
- CLAHE gives the highest entropy on every image.
- Global HE and gamma never raise entropy.

These are global numbers: they do not include noise (see the Week 4 noise
table), and the camera's info bar is still part of every image.

## Tests

```bash
pytest
```

The tests need neither internet access nor the downloaded images. The batch
tools are tested on temporary folders with generated images and fake `.jpg`
files. The Streamlit app is tested with `streamlit.testing.v1.AppTest`, using
generated sample images, since AppTest cannot simulate a file upload.

## Roadmap

The project was developed in six weekly stages, all complete; see
[docs/ROADMAP.md](docs/ROADMAP.md). Each stage ends with a Git tag:

| Week | Stage | Tag |
|------|-------|-----|
| 1 | Setup and global histogram equalization demo ✅ | `week-1` |
| 2 | Real dataset and quantitative metrics ✅ | `week-2` |
| 3 | CLAHE and gamma correction ✅ | `week-3` |
| 4 | Color images and noise handling ✅ | `week-4` |
| 5 | Batch processing CLI and method comparison ✅ | `week-5` |
| 6 | Final report and presentation ✅ | `week-6` |
