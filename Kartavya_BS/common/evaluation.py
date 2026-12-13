"""
Classification-based evaluation of a band subset: OA, AA and Kappa with SVM / KNN / RF.

    SVM : RBF kernel, C and gamma chosen by stratified 5-fold cross-validation on the TRAINING pixels only
    KNN : k = 3
    RF  : 200 trees
Features are standardised with statistics of the training pixels (no test information is used).
"""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import config as gcfg


def scores(y_true, y_pred):
    labels = np.unique(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(len(labels)), where=cm.sum(1) > 0)
    return {"OA": float(accuracy_score(y_true, y_pred)),
            "AA": float(per_class.mean()),
            "Kappa": float(cohen_kappa_score(y_true, y_pred)),
            "per_class": {int(c): float(a) for c, a in zip(labels, per_class)}}


def _svm(y_train, seed):
    counts = np.bincount(np.searchsorted(np.unique(y_train), y_train))
    folds = int(min(gcfg.SVM_CV_FOLDS, counts.min()))
    base = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    if folds < 2:
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=100, gamma="scale")), None
    grid = {"svc__C": gcfg.SVM_C_GRID, "svc__gamma": gcfg.SVM_GAMMA_GRID}
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return GridSearchCV(base, grid, cv=cv, n_jobs=gcfg.N_JOBS), folds


def make_classifier(name, y_train, seed):
    if name == "SVM":
        return _svm(y_train, seed)[0]
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=gcfg.KNN_NEIGHBORS))
    if name == "RF":
        return RandomForestClassifier(n_estimators=gcfg.RF_TREES, n_jobs=gcfg.N_JOBS, random_state=seed)
    raise ValueError(f"unknown classifier {name}")


def evaluate_subset(X_lab, y, bands, split, classifiers=None, seed=0):
    """Train/test every classifier on the given bands of the labelled pixels. Returns {clf: scores}."""
    classifiers = classifiers or gcfg.CLASSIFIERS
    tr, te = split
    Xs = X_lab[:, list(bands)]
    out = {}
    for name in classifiers:
        clf = make_classifier(name, y[tr], seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(Xs[tr], y[tr])
        s = scores(y[te], clf.predict(Xs[te]))
        if hasattr(clf, "best_params_"):
            s["svm_params"] = {k.replace("svc__", ""): v for k, v in clf.best_params_.items()}
        out[name] = s
    return out
