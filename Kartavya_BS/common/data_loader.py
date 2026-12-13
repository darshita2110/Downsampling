"""
Loading a spectral cube and its ground-truth label map.

Image input (path given with --dataset):
  * MATLAB .mat (v5 via scipy, v7.3 via h5py)   e.g. Indian_pines_corrected.mat, PaviaU.mat, Salinas_corrected.mat
  * NumPy .npy / .npz
  * GeoTIFF / TIFF (rasterio if installed, else tifffile) - one multi-band file
  * ENVI (.hdr + data file, via the `spectral` package)
  * a FOLDER of single-band rasters (e.g. Sentinel-2 B01.jp2 ... B12.jp2, or B02.tif ...): stacked as the bands
    of one image in sorted filename order; bands of different resolution (10 / 20 / 60 m) are resampled to the
    finest grid with bilinear interpolation.

Label input (--labels, or auto-detected next to the image by a *gt* / *label* file name):
  a 2-D integer class raster on the same grid, 0 = unlabelled (BACKGROUND_LABEL in config.py).

Band selection needs ORIGINAL spectral bands. RGB/false-colour PNGs or colour-mapped index images are rendered
products, not bands: they are refused unless --allow-rendered is given (see documentation/DATA_PROTOCOL.md).
"""
import re
from pathlib import Path

import numpy as np

from common import config as gcfg
from common.utils import safe_name

IMAGE_EXT = {".mat", ".npy", ".npz", ".tif", ".tiff", ".hdr", ".jp2", ".img"}
RENDERED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


class DatasetError(ValueError):
    """Human-readable problem with the input data."""


# ------------------------------------------------------------------------------------------- readers
def _numeric(a):
    return isinstance(a, np.ndarray) and a.dtype.kind in "biuf" and a.ndim >= 2 and a.size > 1


def _pick(d, want_labels):
    items = [(k, v) for k, v in d.items() if _numeric(v)]
    if want_labels:
        two = [(k, v) for k, v in items if np.squeeze(v).ndim == 2]
        ints = [(k, v) for k, v in two if v.dtype.kind in "biu" or np.all(np.mod(v, 1) == 0)]
        pool = ints or two
    else:
        pool = [(k, v) for k, v in items if np.squeeze(v).ndim == 3] or items
    if not pool:
        return None, None
    return max(pool, key=lambda kv: kv[1].size)


def _to_hwc(a, band_first=False):
    a = np.squeeze(np.asarray(a))
    if a.ndim == 2:
        return a[..., None]
    if a.ndim != 3:
        raise DatasetError(f"expected a 2-D or 3-D array, got shape {a.shape}")
    if band_first:
        return np.moveaxis(a, 0, -1)
    s = a.shape
    # .mat / .npy cubes are normally (H, W, bands): keep that whenever it is plausible
    if s[0] == s[1] or (s[2] <= s[0] and s[2] <= s[1]):
        return a                                   # e.g. (145, 145, 200) Indian Pines, (610, 340, 103) PaviaU
    if s[1] == s[2] or (s[0] < s[1] and s[0] < s[2]):
        return np.moveaxis(a, 0, -1)               # (bands, H, W)
    return np.moveaxis(a, 1, -1)                   # (H, bands, W)


def _read_mat(p, want_labels):
    try:
        from scipy.io import loadmat
        d = {k: v for k, v in loadmat(p).items() if not k.startswith("__")}
    except NotImplementedError:               # MATLAB v7.3 = HDF5, column-major
        import h5py
        d = {}
        with h5py.File(p, "r") as f:
            f.visititems(lambda n, o: d.__setitem__(n, np.asarray(o).T)
                         if isinstance(o, h5py.Dataset) and o.ndim >= 2 else None)
    key, arr = _pick(d, want_labels)
    if arr is None:
        raise DatasetError(f"{p.name}: no numeric 2-D/3-D variable (variables: {list(d)})")
    return arr, f"variable '{key}'"


def _read_numpy(p, want_labels):
    if p.suffix.lower() == ".npy":
        return np.load(p, allow_pickle=False), "npy"
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    key, arr = _pick(d, want_labels)
    if arr is None:
        raise DatasetError(f"{p.name}: no numeric array inside")
    return arr, f"key '{key}'"


def _read_raster(p):
    try:
        import rasterio
        with rasterio.open(p) as ds:
            arr = ds.read()
            names = [d for d in ds.descriptions] if any(ds.descriptions) else None
        return arr, True, names
    except ImportError:
        pass
    if p.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(p)
        return arr, False, None
    raise DatasetError(f"{p.name}: install 'rasterio' to read {p.suffix} files")


def _read_envi(p):
    import spectral.io.envi as envi
    hdr = p if p.suffix.lower() == ".hdr" else p.with_suffix(".hdr")
    img = envi.open(str(hdr))
    arr = np.asarray(img.load())
    meta = img.metadata
    names = meta.get("band names") or ([f"{w} {meta.get('wavelength units', '')}".strip()
                                        for w in meta["wavelength"]] if meta.get("wavelength") else None)
    return arr, names


def read_array(path, want_labels=False):
    """(array as (H, W, C), band names or None, description)."""
    p = Path(path)
    ext = p.suffix.lower()
    names = None
    if ext == ".mat":
        arr, how = _read_mat(p, want_labels)
        a = _to_hwc(arr)
    elif ext in (".npy", ".npz"):
        arr, how = _read_numpy(p, want_labels)
        a = _to_hwc(arr)
    elif ext == ".hdr" or p.with_suffix(".hdr").exists():
        arr, names = _read_envi(p)
        a, how = _to_hwc(arr), "ENVI"
    elif ext in (".tif", ".tiff", ".jp2", ".img"):
        arr, band_first, names = _read_raster(p)
        a, how = _to_hwc(arr, band_first=band_first and np.ndim(arr) == 3), "raster"
    elif ext in RENDERED_EXT:
        from PIL import Image
        with Image.open(p) as im:
            a = _to_hwc(np.asarray(im.convert("RGB")))
        how = "rendered image"
    else:
        raise DatasetError(f"unsupported file type '{ext}' ({p.name})")
    return a, names, how


# ------------------------------------------------------------------------------------------- dataset
def _is_label_file(p):
    tokens = re.split(r"[^a-z0-9]+", p.stem.lower())
    return any(w in tokens for w in gcfg.LABEL_KEYWORDS) or any(p.stem.lower().endswith(w) for w in ("_gt", "gt"))


def _band_sort_key(p):
    m = re.search(r"B(\d+)(A?)", p.stem, re.IGNORECASE)      # Sentinel-2 order: B01 ... B08, B8A, B09 ...
    if m:
        return (0, int(m.group(1)) + (0.5 if m.group(2) else 0), p.name)
    return (1, 0, p.name)


def _resize_bilinear(band, shape):
    from skimage.transform import resize
    return resize(band.astype(np.float64), shape, order=1, mode="edge", preserve_range=True,
                  anti_aliasing=False)


class Dataset:
    """
    A labelled spectral image.
      cube       : (H, W, C) float32, each band scaled to [0, 1] (min-max over the image)
      raw        : (H, W, C) original values (used by the SNR pre-filter of the DRL method)
      labels     : (H, W) int64, 0 = unlabelled
      X          : (H*W, C) pixels of the normalised cube
      labeled_idx: flat indices of labelled pixels, y: their class ids (1..n)
    """

    def __init__(self, path, label_path=None, allow_rendered=False, logger=None):
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise DatasetError(f"dataset path does not exist: {self.path}")
        self.log = logger
        self.name = safe_name(self.path.stem if self.path.is_file() else self.path.name)
        self.dataset_id = self.name
        raw, names, how = self._load_image(allow_rendered)
        self.raw = raw
        self.n_bands = raw.shape[2]
        self.band_names = names if names and len(names) == self.n_bands else \
            [f"band_{i + 1:03d}" for i in range(self.n_bands)]
        self.read_info = how
        if self.n_bands < 3:
            raise DatasetError(f"only {self.n_bands} band(s): band selection needs a multi-band cube")
        self.cube = self._normalise(raw)
        self.labels = self._load_labels(label_path)
        H, W, C = self.cube.shape
        self.X = self.cube.reshape(-1, C)
        flat = self.labels.reshape(-1)
        self.labeled_idx = np.flatnonzero(flat != gcfg.BACKGROUND_LABEL)
        self.y = flat[self.labeled_idx]
        self.classes = np.unique(self.y)
        if len(self.classes) < 2:
            raise DatasetError("the label map has fewer than 2 classes - nothing to evaluate")

    # ................................................................ image
    def _load_image(self, allow_rendered):
        p = self.path
        if p.is_dir():
            files = sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXT
                            and not _is_label_file(f)], key=_band_sort_key)
            if not files:
                raise DatasetError(f"no supported raster files in {p}")
            if len(files) == 1:
                return self._load_file(files[0], allow_rendered)
            bands, names = [], []
            for f in files:
                a, _, _ = read_array(f)
                if a.shape[2] != 1:
                    raise DatasetError(f"{f.name} has {a.shape[2]} bands; a folder must hold single-band files")
                bands.append(a[..., 0])
                names.append(f.stem)
            target = max({b.shape for b in bands}, key=lambda s: s[0] * s[1])
            if len({b.shape for b in bands}) > 1:
                self._info(f"bands have different sizes {sorted({b.shape for b in bands})}: "
                           f"bilinear resampling to the finest grid {target}")
            stack = np.stack([b if b.shape == target else _resize_bilinear(b, target) for b in bands], -1)
            return stack.astype(np.float64), names, f"{len(files)} single-band files stacked"
        return self._load_file(p, allow_rendered)

    def _load_file(self, f, allow_rendered):
        if f.suffix.lower() in RENDERED_EXT and not allow_rendered:
            raise DatasetError(
                f"{f.name} is a rendered 8-bit image (RGB / false colour / colour-mapped index), not a set of "
                "spectral bands. Band selection needs the original bands (e.g. Sentinel-2 L2A B01-B12 GeoTIFF/JP2 "
                "or a hyperspectral .mat cube). Pass --allow-rendered to run anyway (results are then CHANNEL "
                "selection, not band selection).")
        a, names, how = read_array(f)
        if gcfg.MAX_IMAGE_SIDE and max(a.shape[:2]) > gcfg.MAX_IMAGE_SIDE:
            from skimage.transform import resize
            s = gcfg.MAX_IMAGE_SIDE / max(a.shape[:2])
            new = (int(round(a.shape[0] * s)), int(round(a.shape[1] * s)), a.shape[2])
            self._info(f"downsampling {a.shape[:2]} -> {new[:2]} (MAX_IMAGE_SIDE)")
            a = resize(a.astype(np.float64), new, order=1, preserve_range=True, anti_aliasing=True)
        return a.astype(np.float64), names, f"{f.name}: {how}"

    def _normalise(self, raw):
        x = np.where(np.isfinite(raw), raw, np.nan)
        lo = np.nanmin(x, axis=(0, 1))
        hi = np.nanmax(x, axis=(0, 1))
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        cube = (np.nan_to_num(x, nan=0.0) - lo) / span
        self.norm_low, self.norm_high = lo, hi
        return cube.astype(np.float32)

    # ................................................................ labels
    def _load_labels(self, label_path):
        if label_path:
            lp = Path(label_path).expanduser().resolve()
        else:
            folder = self.path if self.path.is_dir() else self.path.parent
            stem = self.path.stem.lower().replace("_corrected", "")
            cands = [f for f in folder.iterdir() if f.is_file() and f != self.path and _is_label_file(f)
                     and f.suffix.lower() in IMAGE_EXT | {".png"}]
            match = [f for f in cands if f.stem.lower().startswith(stem)] or cands
            if not match:
                raise DatasetError(
                    f"no ground-truth file found next to {self.path.name}. Give one with --labels "
                    "(a 2-D integer class map, 0 = unlabelled). The evaluation protocol needs labelled pixels.")
            lp = min(match, key=lambda f: len(f.name))
            self._info(f"labels auto-detected: {lp.name}")
        a, _, _ = read_array(lp, want_labels=True)
        lab = np.squeeze(a)
        if lab.ndim != 2:
            raise DatasetError(f"{lp.name}: label map must be 2-D, got {lab.shape}")
        if lab.shape != self.cube.shape[:2]:
            raise DatasetError(f"{lp.name}: label map {lab.shape} does not match the image {self.cube.shape[:2]}")
        if lab.dtype.kind == "f" and np.any(np.mod(lab[np.isfinite(lab)], 1) != 0):
            raise DatasetError(f"{lp.name}: label values must be integer class ids")
        self.label_file = lp
        return np.nan_to_num(lab).astype(np.int64)

    def _info(self, msg):
        if self.log:
            self.log.info(msg)

    # ................................................................ helpers
    def train_ratio(self, override=None):
        if override is not None:
            return float(override)
        key = self.name.lower().replace("-", "_")
        for k, v in gcfg.TRAIN_RATIO_BY_DATASET.items():
            if key.startswith(k):
                return v
        return gcfg.TRAIN_RATIO

    def summary(self):
        counts = {int(c): int((self.y == c).sum()) for c in self.classes}
        return {"path": str(self.path), "read": self.read_info, "label_file": str(self.label_file),
                "shape_hwc": list(self.cube.shape), "n_bands": self.n_bands, "band_names": self.band_names,
                "n_labeled_pixels": int(len(self.y)), "n_classes": int(len(self.classes)),
                "pixels_per_class": counts, "normalisation": gcfg.NORMALIZATION}
