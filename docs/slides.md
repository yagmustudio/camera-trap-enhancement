# Presentation

**[View the presentation (PDF, 5 slides)](presentation.pdf)**

The final presentation has 5 slides, the maximum allowed by the course's
presentation rules. It is 16:9 with a dark background and body text of 24 pt
or larger, for a classroom smart board. The text uses plain language: every
number is explained on the slide and technical terms are kept to the method
names.

[`presentation.pdf`](presentation.pdf) is exported from the PowerPoint deck
with LibreOffice. The editable `.pptx` is kept outside the repository.

**Image sources:**

- outputs of `enhance.py --method he|clahe` on the coyote photo `5995af6f-…`,
  plus the original photo;
- on slide 5, a real screenshot of the Streamlit app (`streamlit run app.py`)
  showing the coyote photo with CLAHE. It was taken automatically in headless
  Chrome; the full-page version is
  [`images/ui_app.png`](images/ui_app.png).

**Attribution.** Slides 1, 3 and 5 show the coyote photo and carry this credit
line: Caltech Camera Traps, rights holder Erin Boydston, via LILA BC, license
CDLA-Permissive-1.0. The line also says the enhanced versions are modified
(see [`data/README.md`](../data/README.md)).

| # | Slide | Content |
|---|-------|---------|
| 1 | Title and problem | "Camera Trap Image Enhancement"; author Yağmur Gökaydınoğlu, student number 220218022; course name; camera traps take night photos that are too dark; the 15 night photos have an average brightness of only 13–46 (0 = black, 255 = white); goal: make the animal visible; coyote photo before → after global HE |
| 2 | How it works | flow: dark photo → remove grain (optional) → brighten with one of 3 methods → measure; color photos: only the brightness changes; one plain sentence per method: global HE stretches the brightness of the whole photo from black to white, CLAHE does the same in small patches with a limit, gamma lifts the dark tones |
| 3 | Before / after | coyote photo: original (brightness 25.9 / 255), global HE (134.6), CLAHE (40.5); HE shows the animal at once but is too bright and grainy, CLAHE is clearer and still looks like night |
| 4 | Results | averages of the 15 night photos from [`results/week5_comparison.md`](../results/week5_comparison.md): brightness and contrast for original, global HE, CLAHE and gamma; every method made all 15 photos brighter with more contrast; in the coyote photo's dark sky, HE makes the grain 26× stronger and CLAHE only 3× |
| 5 | Live demo and takeaways | screenshot of the Streamlit app (sidebar controls, original and CLAHE image side by side, brightness / contrast / entropy); how to use it: pick a photo, choose a method, remove grain (optional), compare and download; takeaways: CLAHE best balance, HE brightest but grainy, gamma simple but flat; thank-you line; repository link |

**Plain words used on the slides, and the measurements behind them:**

| On the slide | Measurement in the code and report |
|--------------|------------------------------------|
| brightness | mean pixel value, 0–255 (`mean_brightness`) |
| contrast | standard deviation of the pixel values (`contrast_std`) |
| grain | high-frequency noise in a flat region (`noise_std`), here the dark sky |
| remove grain | optional Gaussian, median or bilateral filter (`--denoise`) |
| only the brightness changes | the method is applied to the Y channel of YCrCb |

**From the earlier 10-slide version.** The deck was condensed from 10 slides
to 5:

- **Problem → slide 1.** The old title and problem slides were merged.
- **Pipeline and methods → slide 2.** The old pipeline and methods slides were
  merged. The CLAHE settings (8×8 tiles, clip limit 2.0) and the gamma value
  0.5 are in [`report.md`](report.md) §3.2.
- **Before / after → slide 3.**
- **Results → slide 4.** The old results slide and the noise part of the old
  color-and-noise slide were merged.
- **Histograms → report only.** The histogram figure is in
  [`report.md`](report.md) §4.2.
- **Color example and full noise table → report only.** The synthetic color
  example is in §4.4 and the full noise table with filters in §4.3.
- **Limitations and takeaways → slide 5.** The entropy finding and the info
  bar numbers (std 39.7 vs. 22.4) are in §7.

**Changes for the live demo.** Slide 5 now introduces the Streamlit app.
The "Limits and next steps" card was removed from it and is **report only**:
no real color photos and the info strip are in [`report.md`](report.md) §7,
per-photo tuning in §8.

Numbers on the slides are rounded from [`report.md`](report.md), which has the
full tables.
