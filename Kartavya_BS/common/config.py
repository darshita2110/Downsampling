"""
Global settings shared by BOTH band-selection algorithms and by run_all_algorithms.py.

Evaluation protocol = the one used in the band-selection literature (see documentation/DATA_PROTOCOL.md):
  * band selection runs on the full image cube (unsupervised methods never see labels);
  * the selected bands are judged by classifiers trained on a RANDOM, CLASS-STRATIFIED sample of the
    labelled pixels (10 % per class; 1 % for Pavia University) and tested on all remaining labelled pixels;
  * every experiment is repeated N_REPEATS times with different random samples -> mean +- std;
  * metrics: Overall Accuracy (OA), Average Accuracy (AA), Cohen's Kappa.
This follows Guo et al., Remote Sensing 2025, 17(4), 586 (Section 4) and the papers it compares against.
"""
RANDOM_SEED = 42

# ---------------------------------------------------------------- labelled-pixel sampling (NOT spatial)
TRAIN_RATIO = 0.10                    # fraction of the labelled pixels of EACH class used for training
TRAIN_RATIO_BY_DATASET = {            # dataset-specific ratios used in the literature (matched on the file stem)
    "paviau": 0.01,
    "pavia_university": 0.01,
    "paviauniversity": 0.01,
}
MIN_TRAIN_PER_CLASS = 5               # small classes still get a few training pixels (common practice)
MIN_TEST_PER_CLASS = 1                # and keep at least one test pixel
BACKGROUND_LABEL = 0                  # 0 = unlabelled in Indian Pines / Pavia / Salinas / Botswana ground truth
N_REPEATS = 10                        # independent random samplings; results reported as mean +- std

# ---------------------------------------------------------------- numbers of bands to select
K_VALUES = [5, 10, 15, 20, 25, 30, 40, 50, 60]   # values >= number of bands are dropped automatically
MAIN_K = 30                                      # the band count used for the headline table (Guo et al. 2025)

# ---------------------------------------------------------------- classifiers used to judge a band subset
CLASSIFIERS = ["SVM", "KNN", "RF"]
KNN_NEIGHBORS = 3                     # Guo et al. 2025: KNN with k = 3
RF_TREES = 200                        # Guo et al. 2025: random forest with 200 trees
SVM_C_GRID = [1, 10, 100, 1000]       # Guo et al. 2025: RBF SVM, C and gamma tuned by 5-fold cross-validation
SVM_GAMMA_GRID = [0.01, 0.1, 1, 10]   # (features are standardised on the training pixels first)
SVM_CV_FOLDS = 5
N_JOBS = -1                           # parallel jobs for RF / grid search (-1 = all cores)

# ---------------------------------------------------------------- data
NORMALIZATION = "minmax_per_band"     # each band scaled to [0, 1] with its own min / max over the image
MAX_IMAGE_SIDE = None                 # e.g. 2000 to downsample very large rasters; None = keep full size
LABEL_KEYWORDS = ["gt", "label", "labels", "groundtruth", "ground_truth", "mask", "classes"]

# ---------------------------------------------------------------- outputs
OUTPUT_ROOT = None                    # None = <package>/outputs
DPI = 130
