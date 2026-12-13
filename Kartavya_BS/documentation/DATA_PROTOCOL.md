# Data extraction and evaluation protocol

This package does **not** use the spatial (top half / bottom half) split of the earlier Kartavya toolkit.
It uses the protocol that band-selection papers use, so results can be put next to published numbers.
The settings are in `common/config.py`. The code is in `common/sampling.py` and `common/evaluation.py`.

## 1. What each step sees

| Step | Pixels used | Labels used |
|---|---|---|
| Unsupervised band selection (DRL two-stage; CHBS in `unsupervised` mode) | all pixels of the image (CHBS: a random sample of at most 60 000 on large scenes) | **no** |
| Supervised band selection (CHBS in `supervised` mode) | the **training** pixels of the current random split only | yes, training pixels only |
| Classifier training (to judge a band subset) | training pixels of the split | yes |
| Accuracy (OA, AA, Kappa) | **all other labelled pixels** (test set) | yes |

Unsupervised selection on the whole cube is standard practice: the method never sees a label. Every paper
we compare against selects bands without labels and only then measures accuracy.

## 2. Sampling the labelled pixels (random, class-stratified)

The ground-truth map gives each pixel a class id; 0 means unlabelled. For each repetition
`r = 0 … N_REPEATS−1` (seed `RANDOM_SEED + r`) the code does this for every class `c` that has `n(c)` labelled
pixels:

```
n_train(c) = max(MIN_TRAIN_PER_CLASS, round(TRAIN_RATIO * n(c)))   capped so at least 1 pixel is left for testing
training set  <- n_train(c) pixels of class c drawn at random (anywhere in the image)
test set      <- the remaining labelled pixels of class c
```

| Setting | Value | Source |
|---|---|---|
| `TRAIN_RATIO` | 10 % per class (Indian Pines, Botswana, Salinas, Sentinel-2 scenes) | Guo et al. 2025, Sec. 4 |
| `TRAIN_RATIO_BY_DATASET["paviau"]` | 1 % per class (Pavia University) | Guo et al. 2025, Sec. 4 |
| `MIN_TRAIN_PER_CLASS` | 5 (very small classes, e.g. Indian Pines "Oats" with 20 pixels) | common practice |
| `N_REPEATS` | 10, reported as mean ± std | Guo et al. 2025 |

The **same 10 splits** are drawn once and reused for every algorithm and for the all-bands reference, so every
method is compared on exactly the same training and test pixels. That pairing is what makes the paired t-tests
in `comparison/paired_tests.csv` valid.

## 3. Classifiers and metrics

| Classifier | Setting | Source |
|---|---|---|
| SVM | RBF kernel; C ∈ {1, 10, 100, 1000}, γ ∈ {0.01, 0.1, 1, 10} chosen by stratified 5-fold CV on the training pixels | Guo et al. 2025 (CV tuning); grid [ours] |
| KNN | k = 3 | Guo et al. 2025 |
| RF | 200 trees | Guo et al. 2025 |

Features are standardised with the mean and std of the training pixels only.

* **OA** (overall accuracy): correctly classified test pixels / all test pixels.
* **AA** (average accuracy): mean of the per-class accuracies, so small classes count equally.
* **Kappa** (Cohen's κ): agreement corrected for chance.

The numbers of bands are K = 5, 10, 15, 20, 25, 30, 40, 50, 60. The headline table uses K = 30, as Guo et al.
do. Values of K at or above the number of bands are dropped automatically, so a 12-band Sentinel-2 cube uses
K = 5, 10.

## 4. Pre-processing

* Each band is scaled to [0, 1] with its own minimum and maximum over the image. NaN/inf become 0.
* The DRL method's SNR filter (stage 1) uses the **original** band values, because SNR needs the true signal
  level. If the data contain values ≤ 0 it falls back to the scaled cube plus 0.001, and says so in the log.
* For Indian Pines and Salinas use the `_corrected` cubes (water-absorption bands already removed), as the
  papers do.

## 5. What data are valid

Band selection picks **original spectral bands**. The data must therefore be one of these:

* a hyperspectral benchmark cube with ground truth (`Indian_pines_corrected.mat` + `Indian_pines_gt.mat`,
  `PaviaU.mat` + `PaviaU_gt.mat`, `Salinas_corrected.mat` + `Salinas_gt.mat`, `Botswana.mat` + `Botswana_gt.mat`),
  available from the Grupo de Inteligencia Computacional (GIC), UPV/EHU:
  <https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes>
* a **Sentinel-2 Level-2A** scene given as a folder of single-band GeoTIFF/JP2 files (B01 … B12, B8A). Bands at
  20 m and 60 m are resampled bilinearly to the 10 m grid. It also needs a label raster on the same grid, for
  example ESA WorldCover classes reprojected to the scene. A file whose name contains `label`/`gt` in that
  folder is picked up automatically.

The RGB / False-Color / NDVI / NDWI **PNGs** of the original Raichur repository are refused. They are 8-bit
display renderings and colour-mapped indices, not bands, and they have no ground truth. Running on them (with
`--allow-rendered` and a label map) would be *channel* selection, not band selection.

With only 12 Sentinel-2 bands, both methods are designed for 100+ bands and have little room to differ. Report
a hyperspectral benchmark (Indian Pines at least) **and** the Sentinel-2 scene.

## 6. Known caveat of this protocol (state it in the report)

Random pixel sampling puts training and test pixels next to each other in the same fields. Neighbouring pixels
are strongly correlated, so accuracies are optimistic compared with a spatially disjoint split. The literature
discusses this, for example Liang et al. 2017 and the 2026 "spatially disjoint evaluation" paper in
`references/REFERENCES.md`. We still use the random protocol because the request was to follow what band-selection
papers generally do. It keeps the results comparable with published numbers. Both algorithms are affected in
the same way, so the comparison between them stays fair.
