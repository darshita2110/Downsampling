# Kartavya_BS: CHBS vs two-stage DRL band selection

This folder holds two recent band-selection algorithms, built in the same style as the earlier Kartavya
toolkit (one folder per algorithm with `config.py` / `implementation.py` / `pipeline.py` / `main.py`, shared
code in `common/`, one `run_all_algorithms.py`). Both are compared under **one** protocol: the one used in
band-selection papers.

| Algorithm | Folder | Family | Labels | Paper |
|---|---|---|---|---|
| CHBS family: Concrete / hard-concrete selector | `algorithms/chbs/` | deep learning, differentiable selection | none (default) or training pixels | Zimmer et al., arXiv:2401.11420; Abid et al., ICML 2019 |
| Two-stage DRL: SNR filter + Soft Actor-Critic | `algorithms/drl2s/` | reinforcement learning, sequential selection | none | Guo et al., Remote Sens. 2025, 17(4), 586 |

Both return **a subset of the original spectral bands** (band selection, not feature extraction), so the
bands keep their physical meaning.

## Folder structure

```
Kartavya_BS/
├── run_all_algorithms.py        both algorithms + all-bands reference + comparison, same splits
├── requirements.txt
├── algorithms/
│   ├── __init__.py              registry
│   ├── chbs/                    config.py · implementation.py · pipeline.py · main.py
│   └── drl2s/                   config.py · implementation.py · pipeline.py · main.py
├── common/
│   ├── config.py                protocol settings (train ratio, repeats, K values, classifiers)
│   ├── data_loader.py           .mat / .npy / .npz / GeoTIFF / ENVI / folder of single bands + ground truth
│   ├── sampling.py              random class-stratified splits of the labelled pixels
│   ├── evaluation.py            SVM (CV-tuned) / KNN / RF → OA, AA, Kappa
│   ├── pipeline.py              selection → evaluation → files and graphs, per algorithm
│   ├── comparison.py            side-by-side tables, paired t-tests, band overlap, final report
│   ├── visualization.py
│   └── utils.py
├── documentation/
│   ├── CHBS.md                  how the Concrete / hard-concrete selector works, settings, limits
│   ├── DRL_TWO_STAGE.md         how the SNR filter + SAC agent works, settings, limits
│   └── DATA_PROTOCOL.md         data extraction and evaluation protocol (random stratified, not spatial)
└── references/
    ├── REFERENCES.md            every paper used, what was taken from it, how far it was verified
    └── references.bib
```

## Output layout (`outputs/<dataset>/`)

```
dataset_and_protocol.json        dataset summary, class sizes, protocol, split sizes
all_bands/                       reference: every band, same splits and classifiers
chbs/  drl2s/                    selection/ · metrics/ · training/ · graphs/ · metrics_report.txt · metrics.json · run.log
comparison/                      comparison.csv · table_K30.csv · paired_tests.csv · band_overlap.csv ·
                                 graphs/ (OA/AA/Kappa vs K, band overlap, selection time) · final_report.txt
```

## Differences from the earlier Kartavya toolkit

* **Protocol.** It is classification-based (OA / AA / Kappa on labelled pixels, random stratified 10 % per class,
  10 repeats), not reconstruction PSNR / SSIM on a top/bottom spatial split. See `documentation/DATA_PROTOCOL.md`.
* **Data.** A ground-truth map is required, and rendered PNG products are refused because they are not
  spectral bands.
* **Scope.** Only these two algorithms; the eight earlier ones stay in the original toolkit.

## Tested

The package was run end to end on a synthetic labelled cube (60×60×50, 4 classes) and on a synthetic
Sentinel-2-style folder (12 single-band TIFFs at 10/20/60 m + label raster). Both algorithms, the all-bands
reference, the supervised CHBS mode and the comparison all ran without errors. No published benchmark numbers
are reproduced here. Run Indian Pines / Pavia University to compare against the papers.
