# Presentation outline

The final presentation is a 10-slide PowerPoint deck: 16:9, dark background,
body text 24 pt or larger, for a classroom smart board. The `.pptx` file is
not part of this repository. This page lists its content so the slides can be
reviewed and rebuilt from the repository.

**Image sources:**

- `docs/images/week3_comparison.png`, a `demo.py` figure.
- Outputs of `enhance.py --method he|clahe|gamma` on the coyote photo
  `5995af6f-…` and on the synthetic color scene (`make_sample.py --color`).

**Attribution.** Slides that show the coyote photo carry this credit line:
Caltech Camera Traps, rights holder Erin Boydston, via LILA BC, license
CDLA-Permissive-1.0. The line also says the enhanced versions are modified
(see [`data/README.md`](../data/README.md)).

| # | Slide | Content |
|---|-------|---------|
| 1 | Title | "Camera Trap Image Enhancement"; author Yağmur Gökaydınoğlu, student number 220218022; course name; original coyote photo → global HE result |
| 2 | Problem | weak infrared flash; the 15 night photos have a mean brightness of only 13–46 out of 255; goal: make them visible and compare with numbers; large original photo |
| 3 | How it works | flow diagram: image → color? use only Y (brightness) → optional noise filter → enhance (HE / CLAHE / gamma) → metrics (mean, std, entropy); which tool does what (`demo.py`, `enhance.py`, `compare_methods.py`) |
| 4 | Three methods | Global HE (whole-image histogram, full range, most noise), CLAHE (8×8 tiles, clip limit 2.0, natural look), Gamma 0.5 (power-law curve, lifts dark tones, little contrast) |
| 5 | Before / after | coyote photo: original (mean 25.9), global HE (134.6), CLAHE (40.5) |
| 6 | Histograms | `docs/images/week3_comparison.png`: HE spreads to 0–255 with gaps, CLAHE stays smooth, gamma shifts right |
| 7 | Color and noise | synthetic color scene, original vs. HE on Y only (colors stay; real infrared photos have no color); sky noise of the coyote photo: original 1.0, HE 25.6, CLAHE 2.8, bilateral + HE 16.7 |
| 8 | Results | average per method on the 15 night photos from [`results/week5_comparison.md`](../results/week5_comparison.md), with the pattern that holds on every image |
| 9 | Limitations and future work | no real color, info bar inflates the metrics (std 39.7 vs. 22.4), HE and gamma never raised entropy, 15 photos with default parameters; remove the info bar, noise column, parameter tuning, real color photos and a detector test |
| 10 | Takeaways | HE: visible but bright and noisy; CLAHE: best balance; gamma: simple, little contrast; repository link; thank-you line |

Numbers on the slides are rounded from [`report.md`](report.md), which has
the full tables.
