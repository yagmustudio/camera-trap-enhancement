# Method comparison

Input: `data/night`, 15 images (grayscale); 0 unreadable files skipped.
Parameters: CLAHE clip limit 2, tile grid 8x8; gamma 0.5. Global HE has no parameters; `original` is the unenhanced image.
Values are rounded to 3 decimals. Generated with:

```bash
python scripts/compare_methods.py --input-dir data/night
```

## Average per method

| Method | Images | Mean | Std | Entropy (bits) |
|---|---:|---:|---:|---:|
| original | 15 | 32.878 | 27.395 | 5.763 |
| he | 15 | 125.539 | 73.790 | 5.654 |
| clahe | 15 | 55.164 | 36.014 | 6.502 |
| gamma | 15 | 82.752 | 33.881 | 5.728 |

## Per image

| Image | Method | Mean | Std | Entropy (bits) |
|---|---|---:|---:|---:|
| `586ae15d-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 31.907 | 22.821 | 6.069 |
| `586ae15d-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 127.702 | 73.989 | 6.006 |
| `586ae15d-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 58.419 | 33.604 | 6.859 |
| `586ae15d-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 85.208 | 29.554 | 6.051 |
| `58718437-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 41.533 | 19.473 | 5.798 |
| `58718437-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 128.452 | 74.189 | 5.699 |
| `58718437-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 67.455 | 27.330 | 6.618 |
| `58718437-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 100.140 | 23.462 | 5.778 |
| `587b7faa-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 38.644 | 19.736 | 5.951 |
| `587b7faa-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 127.760 | 74.383 | 5.877 |
| `587b7faa-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 64.269 | 29.460 | 6.754 |
| `587b7faa-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 96.080 | 24.813 | 5.940 |
| `58c7f29c-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 42.044 | 29.618 | 6.529 |
| `58c7f29c-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 127.003 | 74.115 | 6.448 |
| `58c7f29c-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 70.188 | 44.199 | 7.236 |
| `58c7f29c-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 97.188 | 35.668 | 6.470 |
| `58f29432-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 35.536 | 51.847 | 5.657 |
| `58f29432-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 130.361 | 71.813 | 5.309 |
| `58f29432-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 46.900 | 53.742 | 6.091 |
| `58f29432-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 77.802 | 54.819 | 5.549 |
| `59180948-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 13.453 | 23.103 | 4.377 |
| `59180948-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 76.396 | 84.158 | 4.321 |
| `59180948-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 29.864 | 38.486 | 4.892 |
| `59180948-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 38.917 | 43.769 | 4.370 |
| `5930ff02-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 29.252 | 17.552 | 5.654 |
| `5930ff02-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 128.263 | 74.173 | 5.590 |
| `5930ff02-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 52.115 | 24.495 | 6.410 |
| `5930ff02-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 83.135 | 23.277 | 5.652 |
| `597cd62e-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 45.618 | 41.347 | 6.772 |
| `597cd62e-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 126.903 | 73.984 | 6.535 |
| `597cd62e-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 73.613 | 54.242 | 7.432 |
| `597cd62e-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 98.595 | 43.677 | 6.685 |
| `5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 25.921 | 39.738 | 5.294 |
| `5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 134.633 | 68.330 | 5.198 |
| `5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 40.466 | 42.572 | 6.105 |
| `5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 67.689 | 45.032 | 5.264 |
| `59cf46f6-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 40.626 | 23.676 | 6.200 |
| `59cf46f6-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 127.313 | 74.244 | 6.142 |
| `59cf46f6-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 62.739 | 29.307 | 6.734 |
| `59cf46f6-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 97.419 | 29.453 | 6.168 |
| `59cf47f3-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 29.174 | 21.283 | 5.925 |
| `59cf47f3-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 127.995 | 73.947 | 5.828 |
| `59cf47f3-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 59.758 | 37.872 | 6.989 |
| `59cf47f3-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 81.631 | 27.801 | 5.914 |
| `5a17de84-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 32.349 | 19.755 | 5.914 |
| `5a17de84-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 127.760 | 74.226 | 5.854 |
| `5a17de84-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 55.503 | 26.986 | 6.563 |
| `5a17de84-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 86.977 | 26.080 | 5.909 |
| `5a1cb0e8-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 21.043 | 15.025 | 4.984 |
| `5a1cb0e8-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 130.285 | 73.973 | 4.937 |
| `5a1cb0e8-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 43.215 | 20.572 | 6.081 |
| `5a1cb0e8-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 70.743 | 19.016 | 4.983 |
| `5a2964bd-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 23.063 | 16.755 | 5.448 |
| `5a2964bd-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 128.898 | 73.871 | 5.370 |
| `5a2964bd-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 45.381 | 23.844 | 6.296 |
| `5a2964bd-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 73.187 | 22.854 | 5.446 |
| `5a2c8504-23d2-11e8-a6a3-ec086b02610b.jpg` | original | 43.007 | 49.189 | 5.880 |
| `5a2c8504-23d2-11e8-a6a3-ec086b02610b.jpg` | he | 133.355 | 67.451 | 5.690 |
| `5a2c8504-23d2-11e8-a6a3-ec086b02610b.jpg` | clahe | 57.574 | 53.500 | 6.469 |
| `5a2c8504-23d2-11e8-a6a3-ec086b02610b.jpg` | gamma | 86.568 | 58.935 | 5.746 |
