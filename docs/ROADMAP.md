# Project Roadmap — Camera Trap Image Enhancement

CENG376 Image Processing term project. Work is delivered in weekly stages so
that progress is visible in the Git history. Each stage ends with a Git tag
(`week-N`) on `main`.

| Week | Stage | Tag |
|------|-------|-----|
| 1 | Setup and global histogram equalization demo | `week-1` |
| 2 | Real camera trap dataset and quantitative metrics | `week-2` |
| 3 | CLAHE and gamma correction vs. global HE | `week-3` |
| 4 | Color images and noise-aware enhancement | `week-4` |
| 5 | Batch-processing CLI and method comparison table | `week-5` |
| 6 | Final report and presentation | `week-6` |

---

## Week 1 — Setup and global histogram equalization demo ✅

**Goal:** a working, reproducible first demo of the core idea:
`cv2.equalizeHist` on a dark night image.

**Deliverables**
- Project skeleton: `.gitignore`, pinned `requirements.txt`, `pytest.ini`.
- `src/enhancement.py`: `load_grayscale(path)` and `equalize_histogram(img)`
  with input validation (missing/undecodable file, color input, non-uint8,
  empty and constant images).
- `scripts/make_sample.py`: synthetic dark night scene (trees, grass, deer
  silhouette, sensor noise; pixel values 0–40), so the demo works offline.
- `demo.py`: headless 2×2 figure (before/after images + 0–255 histograms),
  `--input` / `--output` arguments.

**Tests:** shape/dtype preserved; dark input is stretched (mean rises, max
reaches 255); clear errors for invalid paths; constant images do not crash;
color input handled; demo writes the figure.

**Commits:** skeleton → roadmap → core function → sample generator → demo →
tests → README. **Tag:** `week-1`.

---

## Week 2 — Real dataset and quantitative metrics ✅

**Goal:** move from the synthetic image to real camera trap night photos and
measure the enhancement with numbers instead of only by eye.

**Deliverables**
- Dataset: **Caltech Camera Traps** (LILA BC, CDLA-Permissive-1.0).
  `scripts/download_dataset.py` fetches 15 dark night images (timestamp
  22:00–03:59, one animal, one per camera, darkest by mean brightness) into
  the git-ignored `data/night/`. Source, license and selection are documented
  in `data/README.md`.
- `src/metrics.py`: `mean_brightness`, `contrast_std`, `histogram_entropy`
  (256-bin Shannon entropy in bits) and `compute_metrics`.
- The demo prints the metrics and shows them in the histogram titles of the
  figure.

**Tests:** metrics on hand-computed arrays (constant image → std 0, entropy 0;
two equally frequent values → entropy 1 bit); on dark inputs global HE raises
mean and std but never raises histogram entropy (it only remaps/merges bins).

**Commits:** dataset notes/download script → metrics module → metric tests →
demo update → README. **Tag:** `week-2`.

---

## Week 3 — CLAHE and gamma correction ✅

**Goal:** compare global HE with two alternatives that are often better for
night images.

**Deliverables**
- `src/enhancement.py`: `apply_clahe(img, clip_limit=2.0, tile_grid=(8, 8))`
  and `gamma_correction(img, gamma)` (lookup-table based), sharing one input
  validation helper with `equalize_histogram`.
- `demo.py`: side-by-side figure original / global HE / CLAHE / gamma, with
  histograms and metrics; `--clip-limit`, `--tile-grid`, `--gamma` options.
- Written discussion of over-enhancement, noise amplification, entropy and the
  camera info bar in the README ("Discussion: global HE vs. CLAHE").

**Tests:** output shape/dtype; gamma = 1 is the identity; gamma < 1 brightens
a dark image; CLAHE with tiny clip limit changes the image less than global HE;
invalid parameters raise `ValueError`.

**Commits:** gamma → CLAHE → comparison figure → tests → README.
**Tag:** `week-3`.

---

## Week 4 — Color images and noise handling ✅

**Goal:** support color camera trap images and limit the noise that
equalization amplifies.

**Deliverables**
- `src/enhancement.py`: `load_color(path)` and `enhance_color(img, method,
  **params)`: HE, CLAHE or gamma on the Y channel of YCrCb only, Cr/Cb kept,
  alpha kept for BGRA. The grayscale functions keep their Week 1–3 behaviour.
- `denoise(img, method, **params)`: Gaussian, median and bilateral filters
  for grayscale and color images, with parameters validated before OpenCV.
- `src/metrics.py`: `noise_std(img, region)` (the Week 3 sky-noise
  measurement, now reproducible); `scripts/noise_table.py` prints it for every
  filter + method combination.
- `demo.py`: `--color` and `--denoise` with filter options; metrics and
  histograms on the Y channel for color images. `make_sample.py --color`
  creates a synthetic color scene, because the real infrared photos contain no
  color.
- README discussion of color clipping and of noise reduction vs. detail loss.

**Tests:** chroma channels unchanged by luminance-only HE wherever no clipping
is needed; gray-in-BGR matches the grayscale result; output stays 3-channel
uint8; input not modified; invalid methods and filter parameters raise
`ValueError`; every filter reduces the std of a noisy flat patch; the demo
writes a figure for color input and exits with 1 on invalid filter options.

**Commits:** color pipeline → pre-filters → tests → demo update → README.
**Tag:** `week-4`.

---

## Week 5 — Batch processing CLI and method comparison ✅

**Goal:** process a whole folder and compare all methods objectively.

**Deliverables**
- `enhance.py` CLI: `--input-dir`, `--output-dir`, `--method {he,clahe,gamma}`
  plus `--color`, `--clip-limit`, `--tile-grid`, `--gamma` (same as
  `demo.py`). Writes `<name>_<method>.png`. Unreadable files and name
  collisions are skipped with a warning and counted. Invalid parameters,
  folders, or a folder without readable images give `Error` and exit code 1.
- `src/comparison.py` and `scripts/compare_methods.py`: mean, std and entropy
  (on luminance) for original / HE / CLAHE / gamma, one row per image and
  method, averages per method kept separate. Written as CSV and Markdown.
  The report on the 15 night images is committed as
  `results/week5_comparison.{csv,md}`.
- Shared pieces: `check_enhancement_params()` validates parameters without an
  image. `luminance()` moved from `demo.py` to `src/enhancement.py`.
  `src/batch.py` holds the common options.

**Tests:** CLI on a temporary folder writes exactly one output per valid
input, warns about and skips broken files and duplicate names, and exits with
1 (no output) on invalid parameters, missing or identical folders. The
comparison has exactly images × methods rows, correct per-method averages,
and separate average rows in CSV and Markdown.

**Commits:** CLI → metrics table → tests → README usage. **Tag:** `week-5`.

---

## Week 6 — Final report and presentation ✅

**Goal:** wrap up and present the results.

**Deliverables**
- Final report [`docs/report.md`](report.md): problem, dataset with
  attribution and selection, methods and pipeline, results (comparison on 15
  night images, coyote example, noise table, color scene), discussion,
  limitations and future work, reproduction commands.
- Presentation: 5 slides (the course maximum), 16:9, in plain language, with
  a simple flow diagram and before/after images, published as
  [`docs/presentation.pdf`](presentation.pdf). Its content is listed in
  [`docs/slides.md`](slides.md).
- User interface: `app.py` (Streamlit, `streamlit run app.py`). Upload or
  pick an image, choose the method, parameters and noise filter, compare
  before/after with metrics and histograms, and download the result.
- README cleaned up: final results summary with a link to the report,
  updated project structure, completed roadmap.

**Tests:** the full test suite passes on a fresh clone with
`pip install -r requirements.txt`.

**Commits:** report → slides → README polish. **Tag:** `week-6`
(final submission).
