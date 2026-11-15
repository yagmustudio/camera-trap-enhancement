# Camera Trap Image Enhancement

**Course:** CENG376 – Image Processing (term project)

Making night-time wildlife photos visible with **histogram equalization**.

![Week 2 result: real night photo before/after equalization, with histograms and metrics](docs/images/week2_comparison.png)

*Coyote at night, Caltech Camera Traps image `5995af6f-…` (rights holder:
Erin Boydston; [LILA BC](https://lila.science/datasets/caltech-camera-traps/),
[CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/)). The right half is
modified by histogram equalization.*

## Problem

Camera traps photograph animals at night with weak infrared flash. Most pixels
end up in a narrow dark band (roughly 0–40 out of 255), so the animal, the
trees and the grass are hard or impossible to see.

## Method

Global histogram equalization remaps pixel intensities through the cumulative
histogram so that they spread over the full 0–255 range. The core of the
method is two OpenCV calls:

```python
img = cv2.imread("deer.jpg", 0)
result = cv2.equalizeHist(img)
```

`src/enhancement.py` wraps these calls with input validation:
`cv2.imread` returns `None` instead of raising on failure, and
`cv2.equalizeHist` accepts only 8-bit single-channel images.

The effect is measured with three metrics from `src/metrics.py`:

| Metric | Meaning | Expected change after HE |
|--------|---------|--------------------------|
| Mean brightness | average pixel value (0–255) | goes up for dark images |
| Standard deviation | global contrast | goes up for dark images |
| Histogram entropy | Shannon entropy of the 256-bin histogram, in bits | never goes up (bins are only remapped or merged) |

## Project structure

```
camera-trap-enhancement/
├── demo.py                       # before/after figure with metrics (headless)
├── src/
│   ├── enhancement.py            # load_grayscale(), equalize_histogram()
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
python demo.py                     # -> results/week2_comparison.png

# Real night photos from Caltech Camera Traps (about 4.3 MB, see data/README.md)
python scripts/download_dataset.py # -> data/night/*.jpg
python demo.py --input data/night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg \
               --output results/coyote_comparison.png

# Your own photo
python demo.py --input deer.jpg --output results/deer_comparison.png
```

The demo uses matplotlib's `Agg` backend, so no display is needed. It prints
the metrics before and after equalization, e.g. for the synthetic sample:

```
Before: min=  0  max= 40  mean=  14.3  std=  7.6  entropy=4.84 bits
After : min=  0  max=255  mean= 131.9  std= 73.3  entropy=4.83 bits
```

and for the coyote image above:

```
Before: min=  0  max=255  mean=  25.9  std= 39.7  entropy=5.29 bits
After : min=  0  max=255  mean= 134.6  std= 68.3  entropy=5.20 bits
```

On all 15 downloaded night images, the mean and standard deviation went up and
the entropy went slightly down. The real photos already reach `max=255`
because of the white info bar that the camera prints at the bottom.

## Tests

```bash
pytest
```

The tests need neither internet access nor the downloaded images.

## Roadmap

The project is developed in weekly stages; see [docs/ROADMAP.md](docs/ROADMAP.md).
Each completed week is marked with a Git tag (`week-1`, `week-2`, ...).
