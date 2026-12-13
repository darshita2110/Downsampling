"""
Kartavya_BS demo dashboard - compare CHBS (Concrete selector) and two-stage DRL band selection
on a hyperspectral cube chosen or uploaded by the user.

    streamlit run dashboard/app.py

Every number shown is read from outputs/<dataset>/ written by the same pipeline as run_all_algorithms.py,
so a live run and a precomputed full run are displayed identically.
"""
import io
import logging
import shutil
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms import discover  # noqa: E402
from common import comparison  # noqa: E402
from common import config as gcfg  # noqa: E402
from common.data_loader import IMAGE_EXT, Dataset, DatasetError, _is_label_file  # noqa: E402
from common.evaluation import make_classifier, scores  # noqa: E402
from common.pipeline import prepare_context, run_algorithm, run_baseline  # noqa: E402
from common.sampling import make_splits  # noqa: E402
from common.utils import get_logger  # noqa: E402

ALGOS = {"chbs": "CHBS (Concrete selector)", "drl2s": "Two-stage DRL (SNR + SAC)"}
COLORS = {"CHBS (Concrete selector)": "#2a6fdb", "Two-stage DRL (SNR + SAC)": "#e4572e", "All bands": "#555555"}
OUT_ROOT = ROOT / "outputs"
UPLOADS = ROOT / "dashboard" / "uploads"

st.set_page_config(page_title="Band selection demo", page_icon="🛰️", layout="wide")


# ======================================================================================== helpers
def find_cubes():
    """Image cubes under <package>/data, <parent>/data and <grandparent>/data (labels excluded)."""
    found = {}
    for base in (ROOT / "data", ROOT.parent / "data", ROOT.parent.parent / "data", UPLOADS):
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXT and not _is_label_file(p):
                    found[f"{p.parent.name}/{p.name}"] = p
    return found


def find_results():
    if not OUT_ROOT.is_dir():
        return {}
    return {d.name: d for d in sorted(OUT_ROOT.iterdir())
            if d.is_dir() and any((d / a / "metrics" / "metrics_summary.csv").exists() for a in ALGOS)}


@st.cache_resource(show_spinner="Loading the cube ...")
def load_dataset(path, labels):
    return Dataset(path, labels or None)


def false_colour(ds):
    """RGB preview: 3 bands spread over the spectrum (B08/B04/B03 for Sentinel-2 names), 2-98 % stretch."""
    names = [n.upper() for n in ds.band_names]
    if all(b in names for b in ("B08", "B04", "B03")):
        idx = [names.index("B08"), names.index("B04"), names.index("B03")]
    else:
        c = ds.n_bands
        idx = [int(c * 0.75), int(c * 0.45), int(c * 0.2)]
    rgb = ds.cube[..., idx].astype(np.float64)
    lo, hi = np.percentile(rgb, 2, axis=(0, 1)), np.percentile(rgb, 98, axis=(0, 1))
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1e-9), 0, 1), idx


def crisp(img, target=480):
    """Nearest-neighbour enlargement so small class maps stay sharp (browsers blur small images)."""
    f = max(1, target // max(img.shape[:2]))
    return np.repeat(np.repeat(img, f, 0), f, 1)


def palette(n):
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    return np.array([[0, 0, 0]] + [list(cmap(i % 20)[:3]) for i in range(n)])


def label_image(lab, n_classes):
    pal = palette(n_classes)
    return crisp(pal[np.clip(lab, 0, n_classes)])


def read_results(folder):
    folder = Path(folder)
    out = {"summary": [], "runs": [], "selection": {}, "extra": {}}
    for algo in list(ALGOS) + ["all_bands"]:
        d = folder / algo
        f = d / "metrics" / "metrics_summary.csv" if algo != "all_bands" else d / "metrics_summary.csv"
        if f.exists():
            out["summary"].append(pd.read_csv(f))
        r = d / "metrics" / "metrics_per_run.csv" if algo != "all_bands" else d / "metrics_per_run.csv"
        if r.exists():
            out["runs"].append(pd.read_csv(r))
        s = d / "selection" / "selected_bands.csv"
        if s.exists():
            out["selection"][algo] = pd.read_csv(s)
        snr = d / "selection" / "stage1_snr.csv"
        if snr.exists():
            out["extra"]["snr"] = pd.read_csv(snr)
        h = d / "training" / "training_history.csv"
        if h.exists():
            out["extra"][f"hist_{algo}"] = pd.read_csv(h)
    out["summary"] = pd.concat(out["summary"], ignore_index=True) if out["summary"] else pd.DataFrame()
    out["runs"] = pd.concat(out["runs"], ignore_index=True) if out["runs"] else pd.DataFrame()
    rep = folder / "comparison" / "final_report.txt"
    out["report"] = rep.read_text(encoding="utf-8") if rep.exists() else None
    proto = folder / "dataset_and_protocol.json"
    out["protocol"] = pd.read_json(proto, typ="series") if proto.exists() else None
    return out


def bands_of(sel_df, K):
    row = sel_df[sel_df["K"] == K]
    return [int(b) for b in str(row["bands"].iloc[0]).split()] if len(row) else None


class StreamlitLog(logging.Handler):
    """Shows the last log lines in the page and moves a progress bar on every finished K."""

    def __init__(self, box, bar, total):
        super().__init__(logging.INFO)
        self.box, self.bar, self.total, self.done, self.lines = box, bar, max(total, 1), 0, []

    def emit(self, record):
        msg = record.getMessage()
        self.lines = (self.lines + [msg])[-14:]
        self.box.code("\n".join(self.lines), language=None)
        if (" OA " in msg and msg.lstrip().startswith("K=")):
            self.done += 1
            self.bar.progress(min(self.done / self.total, 1.0), text=f"{self.done}/{self.total} evaluations done")


# ======================================================================================== sidebar
st.sidebar.title("🛰️ Band selection demo")
st.sidebar.caption("CHBS (Concrete selector) vs two-stage DRL (SNR + SAC)")
mode = st.sidebar.radio("Mode", ["Run on a dataset", "Open saved results"], horizontal=False)

if mode == "Open saved results":
    res = find_results()
    if not res:
        st.sidebar.warning("No saved results yet in outputs/. Run a dataset first.")
        st.stop()
    pick = st.sidebar.selectbox("Saved run", list(res))
    st.session_state["result_dir"] = str(res[pick])
    data_path, label_path = None, None
    proto = OUT_ROOT / pick / "dataset_and_protocol.json"
    if proto.exists():
        import json
        info = json.loads(proto.read_text())
        data_path, label_path = info["dataset"]["path"], info["dataset"]["label_file"]
else:
    src = st.sidebar.radio("Input", ["Upload files", "Choose from data folder", "Type a path"])
    data_path = label_path = None
    if src == "Upload files":
        up = st.sidebar.file_uploader("Hyperspectral cube (.mat, .npy, .npz, .tif)",
                                      type=["mat", "npy", "npz", "tif", "tiff"])
        upl = st.sidebar.file_uploader("Ground truth (2-D class map, 0 = unlabelled)",
                                       type=["mat", "npy", "npz", "tif", "tiff", "png"])
        if up and upl:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            data_path = UPLOADS / up.name
            label_path = UPLOADS / ("gt_" + upl.name if upl.name == up.name else upl.name)
            data_path.write_bytes(up.getbuffer())
            label_path.write_bytes(upl.getbuffer())
        elif up and not upl:
            st.sidebar.info("Upload the ground truth too: the comparison needs labelled pixels.")
    elif src == "Choose from data folder":
        cubes = find_cubes()
        if cubes:
            key = st.sidebar.selectbox("Cube", list(cubes))
            data_path = cubes[key]
        else:
            st.sidebar.warning("No cubes found in data/ folders. Upload one or type a path.")
    else:
        t = st.sidebar.text_input("Cube path", placeholder=r"D:\DIP\Project\Downsampling\data\Indian_pines_corrected.mat")
        lt = st.sidebar.text_input("Ground-truth path (empty = auto-detect)")
        data_path, label_path = (t.strip().strip('"') or None), (lt.strip().strip('"') or None)

# ======================================================================================== dataset
st.title("Hyperspectral band selection: CHBS vs two-stage DRL")
ds = None
if data_path:
    try:
        ds = load_dataset(str(data_path), str(label_path) if label_path else None)
    except (DatasetError, FileNotFoundError, ValueError) as e:
        st.error(f"Cannot use this dataset: {e}")

tabs = st.tabs(["📦 Dataset", "▶️ Run", "🏆 Leaderboard", "📈 Accuracy vs K", "🎯 Selected bands",
                "🗺️ Classification maps", "⏱️ Speed & training", "⬇️ Report"])

with tabs[0]:
    if ds is None:
        st.info("Choose or upload a hyperspectral cube with its ground truth in the sidebar.")
    else:
        H, W, C = ds.cube.shape
        m = st.columns(4)
        m[0].metric("Size", f"{H} × {W} px")
        m[1].metric("Spectral bands", C)
        m[2].metric("Labelled pixels", f"{len(ds.y):,}")
        m[3].metric("Classes", len(ds.classes))
        c1, c2 = st.columns(2)
        rgb, idx = false_colour(ds)
        c1.image(crisp(rgb), caption=f"False colour (bands {idx[0]}, {idx[1]}, {idx[2]})", width="stretch")
        c2.image(label_image(ds.labels, int(ds.classes.max())), caption="Ground truth (black = unlabelled)",
                 width="stretch")
        spec = pd.DataFrame({"band": np.arange(C), "mean": ds.X.mean(0), "std": ds.X.std(0)})
        base = alt.Chart(spec).encode(x=alt.X("band:Q", title="band index"))
        st.altair_chart((base.mark_area(opacity=0.2).encode(y=alt.Y("lo:Q", title="reflectance (scaled)"),
                                                            y2="hi:Q").transform_calculate(
            lo="datum.mean - datum.std", hi="datum.mean + datum.std") + base.mark_line().encode(y="mean:Q"))
                        .properties(height=220, title="Mean spectrum ± 1 std"), width="stretch")
        counts = pd.Series(ds.y).value_counts().sort_index()
        st.dataframe(pd.DataFrame({"class": counts.index, "labelled pixels": counts.values}).T,
                     width="stretch")

# ======================================================================================== run
with tabs[1]:
    if mode == "Open saved results":
        st.info("Showing saved results. Switch to 'Run on a dataset' in the sidebar to start a new run.")
    elif ds is None:
        st.info("Load a dataset first.")
    else:
        st.subheader("Settings")
        demo = st.toggle("Demo mode (3 repeats, shorter training — a few minutes)", value=True)
        c1, c2, c3 = st.columns(3)
        algos = c1.multiselect("Algorithms", list(ALGOS), default=list(ALGOS), format_func=ALGOS.get)
        k_opts = [k for k in gcfg.K_VALUES if k < ds.n_bands] or list(range(2, ds.n_bands))
        ks = c1.multiselect("Numbers of bands K", k_opts,
                            default=[k for k in ([10, 20, 30] if demo else k_opts) if k in k_opts] or k_opts[:2])
        clfs = c2.multiselect("Classifiers", gcfg.CLASSIFIERS, default=["SVM", "KNN"] if demo else gcfg.CLASSIFIERS)
        repeats = c2.slider("Random repetitions", 1, 10, 3 if demo else gcfg.N_REPEATS)
        ratio = c2.number_input("Training fraction per class", 0.005, 0.5, float(ds.train_ratio()), 0.005,
                                format="%.3f")
        chbs_mode = c3.selectbox("CHBS objective", ["unsupervised", "supervised"])
        chbs_sel = c3.selectbox("CHBS selector", ["concrete", "hard_concrete"])
        episodes = c3.number_input("DRL episodes per K", 20, 1000, 60 if demo else 300, 10)
        est = len(ks) * (0.4 if demo else 1.0) * (1 + sum(ks) / max(len(ks), 1) / 30)
        st.caption(f"Rough time on a laptop CPU for a 145×145×200 cube: ~{max(1, round(est))}–"
                   f"{max(2, round(3 * est))} min. The DRL agent is the slow part.")
        if st.button("▶ Run comparison", type="primary", disabled=not (algos and ks and clfs)):
            args = SimpleNamespace(dataset=str(data_path), labels=str(label_path) if label_path else None,
                                   output=str(OUT_ROOT), ks=",".join(map(str, sorted(ks))), repeats=repeats,
                                   train_ratio=ratio, classifiers=",".join(clfs), quick=demo,
                                   allow_rendered=False, device="auto")
            options = {"device": "auto", "quick": demo, "chbs_mode": chbs_mode, "chbs_selector": chbs_sel,
                       "drl_episodes": int(episodes)}
            bar = st.progress(0.0, text="starting ...")
            box = st.empty()
            n_eval = len(ks) * len(algos) if chbs_mode == "unsupervised" else len(ks) * len(algos)
            handler = StreamlitLog(box, bar, n_eval)
            loggers = [logging.getLogger(n) for n in ("kbs.dashboard", "kbs.chbs", "kbs.drl2s")]
            for lg in loggers:
                lg.addHandler(handler)
            t0 = time.perf_counter()
            try:
                log = get_logger("kbs.dashboard")
                ctx = prepare_context(args, log)
                cmp_dir = ctx.root / "comparison"
                if cmp_dir.exists():
                    shutil.rmtree(cmp_dir)
                for a in ALGOS:                       # algorithms not run now must not show stale results
                    if a not in algos and (ctx.root / a).exists():
                        shutil.rmtree(ctx.root / a)
                baseline = run_baseline(ctx, log)
                results = []
                for name, module, err in discover(algos, log):
                    if module is None:
                        st.error(f"{name} could not be loaded: {err}")
                        continue
                    results.append(run_algorithm(module, ctx, log, options, baseline))
                comparison.build(results, ctx, baseline, cmp_dir, log)
                st.session_state["result_dir"] = str(ctx.root)
                bar.progress(1.0, text="done")
                st.success(f"Finished in {time.perf_counter() - t0:.0f} s. Open the result tabs above.")
            except Exception as e:                    # noqa: BLE001
                st.exception(e)
            finally:
                for lg in loggers:
                    lg.removeHandler(handler)

# ======================================================================================== results
rdir = st.session_state.get("result_dir")
if rdir is None and ds is not None and (OUT_ROOT / ds.dataset_id).exists():
    rdir = str(OUT_ROOT / ds.dataset_id)              # earlier results for the chosen cube
R = read_results(rdir) if rdir and Path(rdir).exists() else None
no_res = "No results yet: run the comparison (▶️ Run) or open saved results."

with tabs[2]:
    if R is None or R["summary"].empty:
        st.info(no_res)
    else:
        S = R["summary"]
        algo_ks = sorted(S[S["algorithm"] != "all_bands"]["K"].unique())
        K = st.select_slider("K (number of selected bands)", algo_ks,
                             value=min(algo_ks, key=lambda k: abs(k - gcfg.MAIN_K)))
        clf = st.radio("Classifier", list(dict.fromkeys(S["classifier"])), horizontal=True)
        t = S[((S["K"] == K) | (S["algorithm"] == "all_bands")) & (S["classifier"] == clf)].copy()
        t = t.sort_values("OA_mean", ascending=False)
        algos_only = t[t["algorithm"] != "all_bands"]
        if len(algos_only):
            win = algos_only.iloc[0]
            base = t[t["algorithm"] == "all_bands"]
            cols = st.columns(3)
            cols[0].metric("🏆 Best at this K", win["display"].split(" (")[0])
            cols[1].metric("OA", f"{100 * win['OA_mean']:.2f} %",
                           f"{100 * (win['OA_mean'] - base['OA_mean'].iloc[0]):+.2f} vs all bands" if len(base) else None)
            cols[2].metric("Bands kept", f"{K} of {int(base['K'].iloc[0]) if len(base) else '?'}",
                           f"{100 * (1 - K / base['K'].iloc[0]):.0f}% data reduction" if len(base) else None,
                           delta_color="off")
        show = pd.DataFrame({"Method": t["display"], "K": t["K"].astype(int)})
        for m in ("OA", "AA", "Kappa"):
            show[m + " (%)"] = [f"{100 * a:.2f} ± {100 * b:.2f}" for a, b in zip(t[f"{m}_mean"], t[f"{m}_std"].fillna(0))]
        show["Selection time / K (s)"] = t["selection_seconds_mean"].round(1)
        st.dataframe(show, hide_index=True, width="stretch")
        runs = R["runs"]
        if not runs.empty and len(algos_only) == 2:
            from scipy import stats
            a, b = algos_only["algorithm"].tolist()
            xa = runs.query("algorithm == @a and K == @K and classifier == @clf").sort_values("repeat")["OA"].values
            xb = runs.query("algorithm == @b and K == @K and classifier == @clf").sort_values("repeat")["OA"].values
            if len(xa) == len(xb) > 1 and not np.allclose(xa, xb):
                p = stats.ttest_rel(xa, xb).pvalue
                st.caption(f"Paired t-test over the {len(xa)} identical random splits: p = {p:.3g} "
                           f"({'significant' if p < 0.05 else 'not significant'} at 0.05).")
        if R["protocol"] is not None:
            pr = R["protocol"]["protocol"]
            st.caption(f"Protocol: {100 * pr['train_ratio_per_class']:g}% of each class for training (random, "
                       f"stratified), rest for testing, {pr['repeats']} repetitions.")

with tabs[3]:
    if R is None or R["summary"].empty:
        st.info(no_res)
    else:
        S = R["summary"]
        metric = st.radio("Metric", ["OA", "AA", "Kappa"], horizontal=True, key="m_vs_k")
        d = S.copy()
        d["value"], d["lo"], d["hi"] = (100 * d[f"{metric}_mean"], 100 * (d[f"{metric}_mean"] - d[f"{metric}_std"].fillna(0)),
                                        100 * (d[f"{metric}_mean"] + d[f"{metric}_std"].fillna(0)))
        algo_d, base_d = d[d["algorithm"] != "all_bands"], d[d["algorithm"] == "all_bands"]
        color = alt.Color("display:N", title=None, scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())))
        charts = []
        for clf in dict.fromkeys(d["classifier"]):
            a = algo_d[algo_d["classifier"] == clf]
            y_enc = alt.Y("value:Q", title=f"{metric} (%)", scale=alt.Scale(zero=False), axis=alt.Axis(format=".1f"))
            ch = (alt.Chart(a).mark_line(point=True).encode(
                      x=alt.X("K:Q", title="bands selected (K)"), y=y_enc, color=color,
                      tooltip=["display", "K", alt.Tooltip("value:Q", format=".2f")])
                  + alt.Chart(a).mark_errorband(opacity=0.15).encode(x="K:Q", y=alt.Y("lo:Q", title=None),
                                                                      y2="hi:Q", color=color))
            b = base_d[base_d["classifier"] == clf]
            if len(b):
                ch += alt.Chart(b).mark_rule(strokeDash=[6, 4], color="#555").encode(y="value:Q")
            charts.append(ch.properties(title=clf, width=380, height=300))
        st.altair_chart(alt.hconcat(*charts), width="content")
        st.caption("Shaded band = ± 1 std over the random splits. Dashed line = all bands.")

with tabs[4]:
    if R is None or not R["selection"]:
        st.info(no_res)
    else:
        ks_avail = sorted(set.intersection(*[set(s["K"]) for s in R["selection"].values()]))
        K = st.select_slider("K", ks_avail, value=min(ks_avail, key=lambda k: abs(k - gcfg.MAIN_K)), key="kb")
        sets = {a: sorted(bands_of(s, K)) for a, s in R["selection"].items()}
        if ds is not None:
            spec = pd.DataFrame({"band": np.arange(ds.n_bands), "mean": ds.X.mean(0)})
            line = alt.Chart(spec).mark_line(color="black").encode(x=alt.X("band:Q", title="band index"),
                                                                    y=alt.Y("mean:Q", title="mean reflectance"))
            marks = pd.DataFrame([{"band": b, "method": ALGOS[a]} for a, bs in sets.items() for b in bs])
            rules = alt.Chart(marks).mark_rule(strokeWidth=2, opacity=0.7).encode(
                x="band:Q", color=alt.Color("method:N", scale=alt.Scale(domain=list(COLORS)[:2],
                                                                        range=list(COLORS.values())[:2])),
                tooltip=["method", "band"])
            st.altair_chart((rules + line).properties(height=280), width="stretch")
        cols = st.columns(len(sets))
        for col, (a, bs) in zip(cols, sets.items()):
            col.markdown(f"**{ALGOS[a]}**")
            col.write(", ".join(f"{b} ({ds.band_names[b]})" if ds is not None else str(b) for b in bs))
        if len(sets) == 2:
            a, b = (set(v) for v in sets.values())
            st.metric("Bands chosen by both methods", f"{len(a & b)} of {K}",
                      f"Jaccard overlap {len(a & b) / len(a | b):.2f}", delta_color="off")
        if "snr" in R["extra"]:
            with st.expander("DRL stage 1: SNR of every band (removed bands never reach the agent)"):
                snr = R["extra"]["snr"]
                snr["status"] = np.where(snr["kept"] == 1, "kept", "removed (noisy)")
                st.altair_chart(alt.Chart(snr).mark_bar().encode(
                    x="band:Q", y=alt.Y("snr_db:Q", title="SNR (dB)"),
                    color=alt.Color("status:N", scale=alt.Scale(range=["#2a9d8f", "#bbbbbb"]))).properties(height=220),
                    width="stretch")

with tabs[5]:
    if R is None or not R["selection"]:
        st.info(no_res)
    elif ds is None:
        st.info("Load the dataset of these results to draw classification maps.")
    else:
        c1, c2, c3 = st.columns(3)
        ks_avail = sorted(set.intersection(*[set(s["K"]) for s in R["selection"].values()]))
        K = c1.select_slider("K", ks_avail, value=min(ks_avail, key=lambda k: abs(k - gcfg.MAIN_K)), key="km")
        clf_name = c2.selectbox("Classifier", ["SVM", "RF", "KNN"])
        ratio = ds.train_ratio()
        if c3.button("Draw maps", type="primary"):
            tr, te = make_splits(ds.y, ratio, 1)[0]
            pal_n = int(ds.classes.max())
            entries = [("Ground truth", None)] + [(ALGOS[a], bands_of(s, K)) for a, s in R["selection"].items()] \
                + [(f"All {ds.n_bands} bands", list(range(ds.n_bands)))]
            cols = st.columns(len(entries))
            for col, (title, bands) in zip(cols, entries):
                if bands is None:
                    col.image(label_image(ds.labels, pal_n), caption=title, width="stretch")
                    continue
                with st.spinner(f"{title}: training {clf_name} ..."):
                    model = make_classifier(clf_name, ds.y[tr], 0)
                    Xl = ds.X[ds.labeled_idx][:, bands]
                    model.fit(Xl[tr], ds.y[tr])
                    s = scores(ds.y[te], model.predict(Xl[te]))
                    pred = np.zeros(ds.X.shape[0], int)
                    pred[ds.labeled_idx] = model.predict(Xl)   # labelled area only, as usual in papers
                col.image(label_image(pred.reshape(ds.labels.shape), pal_n),
                          caption=f"{title} — OA {100 * s['OA']:.1f}%", width="stretch")
            st.caption(f"One random split ({100 * ratio:g}% per class for training); the map shows the prediction "
                       "on every labelled pixel. The leaderboard averages over all repetitions.")

with tabs[6]:
    if R is None or R["summary"].empty:
        st.info(no_res)
    else:
        S = R["summary"]
        tm = S[S["algorithm"] != "all_bands"].drop_duplicates(["algorithm", "K"])
        st.altair_chart(alt.Chart(tm).mark_bar().encode(
            x=alt.X("K:O", title="K"), xOffset="display:N", y=alt.Y("selection_seconds_mean:Q", title="seconds"),
            color=alt.Color("display:N", scale=alt.Scale(domain=list(COLORS)[:2], range=list(COLORS.values())[:2])),
            tooltip=["display", "K", alt.Tooltip("selection_seconds_mean:Q", format=".1f")])
            .properties(height=260, title="Band-selection time per K"), width="stretch")
        c1, c2 = st.columns(2)
        h = R["extra"].get("hist_chbs")
        if h is not None:
            h = h[h["repeat"] == h["repeat"].min()]
            c1.altair_chart(alt.Chart(h).mark_line().encode(x="step:Q", y=alt.Y("mean_max_prob:Q",
                                                                                 title="mean max selection prob."),
                                                            color="K:N").properties(
                title="CHBS: selector converging to one band per neuron", height=240), width="stretch")
        h = R["extra"].get("hist_drl2s")
        if h is not None:
            c2.altair_chart(alt.Chart(h).mark_line(opacity=0.8).encode(x="episode:Q", y=alt.Y("OIF:Q"),
                                                                       color="K:N").properties(
                title="DRL: OIF of the subset chosen in each episode", height=240), width="stretch")

with tabs[7]:
    if R is None:
        st.info(no_res)
    else:
        if R["report"]:
            st.code(R["report"], language=None)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in Path(rdir).rglob("*"):
                if f.is_file() and f.suffix.lower() in (".csv", ".json", ".txt", ".png", ".log"):
                    z.write(f, f.relative_to(Path(rdir).parent))
        st.download_button("⬇ Download all results (CSV, graphs, report)", buf.getvalue(),
                           file_name=f"{Path(rdir).name}_results.zip", mime="application/zip")
