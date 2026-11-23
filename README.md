# Camera Trap Image Enhancement

**Course:** CENG376 – Image Processing (term project)

Making night-time wildlife photos visible with **histogram equalization**,
**CLAHE** and **gamma correction**.

![Week 3 result: original, global HE, CLAHE and gamma correction of a real night photo, with histograms and metrics](docs/images/week3_comparison.png)

*Coyote at night, Caltech Camera Traps image `5995af6f-…` (rights holder:
Erin Boydston; [LILA BC](https://lila.science/datasets/caltech-camera-traps/),
[CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)). The three right
columns are modified versions of the original (global HE, CLAHE, gamma).*

## Problem

Camera traps photograph animals at night with weak infrared flash. Most pixels
end up in a narrow dark band (roughly 0–40 out of 255), so the animal, the
trees and the grass are hard or impossible to see.

## Method

All methods work on 8-bit grayscale images and live in `src/enhancement.py`.
They share one input check: `cv2.imread` returns `None` instead of raising,
and the OpenCV functions accept only 8-bit images, so missing files, empty
images and non-uint8 data raise clear errors, and color images are converted
to grayscale.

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

The effect is measured with three metrics from `src/metrics.py`:

| Metric | Meaning | Expected change after global HE |
|--------|---------|---------------------------------|
| Mean brightness | average pixel value (0–255) | goes up for dark images |
| Standard deviation | global contrast | goes up for dark images |
| Histogram entropy | Shannon entropy of the 256-bin histogram, in bits | never goes up (bins are only remapped or merged) |

## Project structure

```
camera-trap-enhancement/
├── demo.py                       # original / HE / CLAHE / gamma figure with metrics (headless)
├── src/
│   ├── enhancement.py            # load_grayscale(), equalize_histogram(), apply_clahe(), gamma_correction()
│   └── metrics.py                # mean, std, histogram entropy
├── scripts/
│   ├── make_sample.py            # synthetic dark night scene for offline demos
│   └── download_dataset.py       # 15 real night images -> data/night/
├── data/README.md                # dataset source, license, selection method
├── tests/                        # pytest unit tests (offline)
└── docs/
    ├── ROADMAP.md                # weekly plan
    └── images/                   # figures used in this README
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

```bash
# Synthetic sample (offline)
python scripts/make_sample.py      # -> data/sample/night_deer.png
python demo.py                     # -> results/week3_comparison.png

# Real night photos from Caltech Camera Traps (about 4.3 MB, see data/README.md)
python scripts/download_dataset.py # -> data/night/*.jpg
python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg \
               --output results/coyote_comparison.png

# Your own photo and other parameters
python demo.py --input deer.jpg --output results/deer_comparison.png \
               --clip-limit 4 --tile-grid 16 16 --gamma 0.4
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--clip-limit` | `2.0` | CLAHE clip limit, must be > 0 |
| `--tile-grid COLS ROWS` | `8 8` | CLAHE tiles across and down, positive integers |
| `--gamma` | `0.5` | gamma exponent, must be > 0 (< 1 brightens) |

An invalid value, such as `--gamma 0`, prints `Error: ...` and exits with code 1.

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
coyote image (sky only), the high-frequency noise was measured as the standard
deviation of the image minus a Gaussian-blurred copy (σ = 3 px):

| Original | Global HE | CLAHE | Gamma 0.5 |
|---------:|----------:|------:|----------:|
| 1.0 | 25.6 | 2.9 | 3.3 |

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
brightness more than contrast. Week 4 handles noise directly with filtering
before enhancement.

## Tests

```bash
pytest
```

The tests need neither internet access nor the downloaded images.

## Roadmap

The project is developed in weekly stages; see [docs/ROADMAP.md](docs/ROADMAP.md).
Each completed week is marked with a Git tag (`week-1`, `week-2`, ...).
