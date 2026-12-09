from pathlib import Path
import warnings
import matplotlib

# Force non-interactive backend before importing pyplot to prevent Windows thread crashes on rerun
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from scipy import signal
from scipy.special import logit
import streamlit as st

try:
    import wfdb
    HAS_WFDB = True
except ImportError:
    HAS_WFDB = False

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="SIGNALSENTRY AI — Multimodal Signal Quality Dashboard",
    page_icon="🩺",
    layout="wide",
)

# -------------------------------------------------------------------------
# 1. Path Resolution & Cached Loaders
# -------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent if APP_DIR.name == "dashboard" else Path.cwd().resolve()
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


@st.cache_data
def load_features_table() -> pd.DataFrame:
    path = PROCESSED_DIR / "features_5s.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["rec_id"] = df["rec_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    df["quality"] = pd.to_numeric(df["quality"], errors="coerce").fillna(0).astype(int)
    if "window_idx" in df.columns:
        df["window_idx"] = pd.to_numeric(df["window_idx"], errors="coerce").fillna(0).astype(int)
    else:
        df["window_idx"] = 0
    return df


@st.cache_data
def build_wfdb_lookup() -> dict[str, str]:
    if not RAW_DIR.exists():
        return {}
    return {p.stem.upper(): str(p.with_suffix("")) for p in RAW_DIR.rglob("*.hea")}


@st.cache_resource
def load_models() -> tuple[dict, list[str]]:
    loaded = {}
    errors = []
    model_files = {
        "uncertainty": MODELS_DIR / "calibrated_uncertainty_ensemble.joblib",
        "adaptive": MODELS_DIR / "adaptive_dropout_model.joblib",
        "autoencoder": MODELS_DIR / "anomaly_autoencoder_ppg_acc.joblib",
        "ppg_acc": MODELS_DIR / "multimodal_ppg_acc.joblib",
    }
    for key, path in model_files.items():
        if path.exists():
            try:
                loaded[key] = joblib.load(path)
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
    return loaded, errors


def get_primary_channel(sig: np.ndarray) -> np.ndarray:
    arr = np.asarray(sig, dtype=float)
    return arr[:, 0] if arr.ndim == 2 else arr.ravel()


def bandpass_filter(sig_1d: np.ndarray, fs: float, lowcut: float, highcut: float, order: int = 4) -> np.ndarray:
    arr = np.asarray(sig_1d, dtype=float).ravel()
    nyq = 0.5 * fs
    b, a = signal.butter(order, [max(lowcut / nyq, 1e-4), min(highcut / nyq, 0.99)], btype="band")
    padlen = min(len(arr) - 1, 3 * max(len(a), len(b)))
    if padlen <= 0:
        return arr - np.mean(arr)
    filt = signal.filtfilt(b, a, arr, padlen=padlen)
    std = float(np.std(filt))
    return (filt - np.mean(filt)) / (std + 1e-8)


# -------------------------------------------------------------------------
# 2. Load Data & Models
# -------------------------------------------------------------------------
df = load_features_table()
record_lookup = build_wfdb_lookup()
models, model_load_errors = load_models()

st.title("SIGNALSENTRY AI — Reliability-Aware Multimodal Signal Quality Monitor")
st.caption(
    "Participant-wise multimodal PPG + ACC + ECG signal quality assessment with Platt-calibrated ensemble uncertainty and selective abstention."
)

if df.empty:
    st.error(
        f"Missing `{PROCESSED_DIR / 'features_5s.csv'}`. Run Notebooks 04 and 05 first to generate the processed feature table."
    )
    st.stop()

if model_load_errors:
    st.warning("Some optional model artifacts could not be loaded: " + "; ".join(model_load_errors))

# -------------------------------------------------------------------------
# 3. Sidebar Controls (Works Across Test, Val, and Train)
# -------------------------------------------------------------------------
st.sidebar.header("1. Recording & Window Selection")
available_splits = [s for s in ["test", "val", "train"] if s in df["split"].unique()]
selected_split = st.sidebar.selectbox(
    "Participant Split",
    options=available_splits,
    index=0,
    help="'test' = unseen participants, 'val' = validation participants, 'train' = training participants.",
)

split_df = df[df["split"] == selected_split].copy()
split_rec_summary = split_df.groupby("rec_id", as_index=False).agg(
    quality=("quality", "first"),
    subject_id=("subject_id", "first"),
)
total_recs = len(split_rec_summary)
good_recs = int((split_rec_summary["quality"] == 1).sum())
poor_recs = int((split_rec_summary["quality"] == 0).sum())

st.sidebar.caption(f"Split `{selected_split}`: **{total_recs}** recordings (**{good_recs}** Good, **{poor_recs}** Poor)")

quality_filter = st.sidebar.radio(
    "Filter by Ground-Truth Quality",
    options=[
        "All Recordings",
        "Good Quality Only [Good] (1)",
        "Poor / Artifact Only [Poor] (0)",
    ],
    index=0,
)

if quality_filter.startswith("Good") and good_recs > 0:
    filtered_summary = split_rec_summary[split_rec_summary["quality"] == 1].copy()
elif quality_filter.startswith("Poor") and poor_recs > 0:
    filtered_summary = split_rec_summary[split_rec_summary["quality"] == 0].copy()
else:
    filtered_summary = split_rec_summary.copy()

filtered_summary = filtered_summary.sort_values("rec_id").reset_index(drop=True)
rec_ids = filtered_summary["rec_id"].tolist()
rec_meta = {
    row_m["rec_id"]: (int(row_m["quality"]), str(row_m["subject_id"]))
    for _, row_m in filtered_summary.iterrows()
}

selected_rec = st.sidebar.selectbox(
    "Recording ID (`rec_id`)",
    options=rec_ids,
    index=0,
    format_func=lambda r: f"{r} [{'Good' if rec_meta[r][0] == 1 else 'Poor'} | Subj {rec_meta[r][1]}]",
)

rec_windows = split_df[split_df["rec_id"] == selected_rec].sort_values("window_idx").reset_index(drop=True)
win_labels = {
    0: "Window 0 (0.0 – 5.0 s)",
    1: "Window 1 (2.5 – 7.5 s)",
    2: "Window 2 (5.0 – 10.0 s)",
}
selected_win_idx = int(
    st.sidebar.radio(
        "5-Second Analysis Window",
        options=rec_windows["window_idx"].tolist(),
        format_func=lambda w: win_labels.get(int(w), f"Window {w}"),
    )
)

st.sidebar.markdown("---")
st.sidebar.header("2. Sensor Availability & Abstention Gate")
acc_active = st.sidebar.checkbox("Accelerometer (ACC) Connected", value=True)
ecg_active = st.sidebar.checkbox("Reference ECG Connected", value=True)
abstention_cutoff = st.sidebar.slider(
    "Uncertainty Abstention Cutoff",
    min_value=0.20,
    max_value=0.95,
    value=0.55,
    step=0.05,
    help="Recordings with combined uncertainty above this threshold are flagged for abstention / sensor recheck.",
)

row = rec_windows[rec_windows["window_idx"] == selected_win_idx].iloc[0]
ground_truth = int(row["quality"])
subject_id = str(row["subject_id"])

# -------------------------------------------------------------------------
# 4. Main Application Tabs
# -------------------------------------------------------------------------
tab_live, tab_bench = st.tabs(["Live Signal & Uncertainty Inspector", "Research Benchmarks & Figures (Notebooks 06–10)"])

with tab_live:
    gt_badge = "GOOD QUALITY (1)" if ground_truth == 1 else "POOR / ARTIFACT QUALITY (0)"
    st.subheader(f"Recording `{selected_rec}` ({selected_split}) | Participant `{subject_id}` | Ground Truth: **{gt_badge}**")

    # A. Calibrated Uncertainty Ensemble Inference (PPG + ACC)
    prob_cal = np.nan
    unc_score = np.nan
    epistemic_std = np.nan
    decision_state = "missing"
    decision_text = "Calibrated uncertainty model not found (`models/calibrated_uncertainty_ensemble.joblib`). Run Notebook 10."

    if "uncertainty" in models:
        u_bundle = models["uncertainty"]
        u_cols = [c for c in u_bundle["feature_cols"] if c in row.index]
        if len(u_cols) == len(u_bundle["feature_cols"]):
            x_u = np.nan_to_num(row[u_cols].values.astype(float), nan=0.0).reshape(1, -1)
            member_probs = np.array([float(m.predict_proba(x_u)[0, 1]) for _, m in u_bundle["ensemble_members"]])
            raw_mean = float(np.mean(member_probs))
            epistemic_std = float(np.std(member_probs))

            p_cal = float(
                u_bundle["platt_calibrator"].predict_proba(
                    logit(np.clip(raw_mean, 1e-6, 1.0 - 1e-6)).reshape(1, 1)
                )[0, 1]
            )
            p_clip = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
            cal_entropy = float(-(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip)))
            unc_score = float(np.clip(0.7 * cal_entropy + 0.3 * min(epistemic_std / 0.25, 1.0), 0.0, 1.0))
            prob_cal = p_cal

            if unc_score >= abstention_cutoff:
                decision_state = "abstain"
                decision_text = f"ABSTAIN — High Predictive Uncertainty ({unc_score:.3f} ≥ {abstention_cutoff:.2f}). Recheck sensor contact or defer to secondary modality."
            elif prob_cal >= float(u_bundle["threshold"]):
                decision_state = "accept"
                decision_text = f"ACCEPT — Reliable PPG Signal (Calibrated P(Good) = {prob_cal:.3f} ≥ {float(u_bundle['threshold']):.2f})."
            else:
                decision_state = "reject"
                decision_text = f"REJECT — Unreliable / Artifact-Corrupted PPG (Calibrated P(Good) = {prob_cal:.3f} < {float(u_bundle['threshold']):.2f})."

    # B. Adaptive Missing-Modality Model Inference
    adap_prob = np.nan
    if "adaptive" in models:
        a_bundle = models["adaptive"]
        a_cols = [c for c in a_bundle["feature_cols"] if c not in ("has_acc", "has_ecg") and c in row.index]
        x_a = row[a_cols].copy()
        if not acc_active:
            for c in a_cols:
                if c.startswith("acc_") or c == "cross_ppg_acc_corr":
                    x_a[c] = 0.0
        if not ecg_active:
            for c in a_cols:
                if c.startswith("ecg_") or c == "cross_ppg_ecg_fdiff_hz":
                    x_a[c] = 0.0
        x_vec = np.nan_to_num(
            np.append(x_a.values.astype(float), [1.0 if acc_active else 0.0, 1.0 if ecg_active else 0.0]),
            nan=0.0,
        ).reshape(1, -1)
        if x_vec.shape[1] == len(a_bundle["feature_cols"]):
            adap_prob = float(a_bundle["estimator"].predict_proba(x_vec)[0, 1])

    # C. Unsupervised Autoencoder Anomaly Score
    ae_mse = np.nan
    ae_status = "N/A"
    if "autoencoder" in models:
        ae_b = models["autoencoder"]
        ae_cols = [c for c in ae_b["feature_cols"] if c in row.index]
        if len(ae_cols) == len(ae_b["feature_cols"]):
            x_ae_raw = np.nan_to_num(row[ae_cols].values.astype(float), nan=0.0).reshape(1, -1)
            x_ae = ae_b["scaler"].transform(x_ae_raw)
            ae_mse = float(np.mean((x_ae - ae_b["estimator"].predict(x_ae)) ** 2))
            ae_status = "Anomaly Flagged" if ae_mse >= float(ae_b["threshold"]) else "Normal Pattern"

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Calibrated Reliability P(Good)",
        f"{prob_cal:.3f}" if not np.isnan(prob_cal) else "N/A",
        delta=f"Ensemble Std: {epistemic_std:.3f}" if not np.isnan(epistemic_std) else None,
    )
    c2.metric(
        "Predictive Uncertainty",
        f"{unc_score:.3f}" if not np.isnan(unc_score) else "N/A",
        delta=f"Cutoff: {abstention_cutoff:.2f}",
        delta_color="inverse",
    )
    active_mode_str = "PPG" + ("+ACC" if acc_active else "") + ("+ECG" if ecg_active else "")
    c3.metric(
        f"Adaptive Model ({active_mode_str})",
        f"{adap_prob:.3f}" if not np.isnan(adap_prob) else "N/A",
        delta="Dropout-Resilient Inference",
    )
    c4.metric(
        "Autoencoder Anomaly MSE",
        f"{ae_mse:.3f}" if not np.isnan(ae_mse) else "N/A",
        delta=ae_status if not np.isnan(ae_mse) else None,
        delta_color="inverse" if ae_status == "Anomaly Flagged" else "normal",
    )

    # Full-width Triage Banner
    if decision_state == "accept":
        st.success(decision_text)
    elif decision_state == "abstain":
        st.warning(decision_text)
    elif decision_state == "reject":
        st.error(decision_text)
    else:
        st.info(decision_text)

    # Waveform Plot (if WFDB raw files exist locally)
    win_start = selected_win_idx * 2.5
    win_end = win_start + 5.0

    required_keys = [f"{selected_rec}_PPG", f"{selected_rec}_ECG", f"{selected_rec}_ACC"]
    if HAS_WFDB and all(k in record_lookup for k in required_keys):
        try:
            p_raw, p_m = wfdb.rdsamp(record_lookup[f"{selected_rec}_PPG"])
            e_raw, e_m = wfdb.rdsamp(record_lookup[f"{selected_rec}_ECG"])
            a_raw, a_m = wfdb.rdsamp(record_lookup[f"{selected_rec}_ACC"])

            p_filt = bandpass_filter(get_primary_channel(p_raw), float(p_m["fs"]), 0.5, 8.0)
            e_filt = bandpass_filter(get_primary_channel(e_raw), float(e_m["fs"]), 0.5, 40.0)
            a_mag = np.linalg.norm(np.asarray(a_raw, dtype=float), axis=1)
            a_filt = bandpass_filter(a_mag, float(a_m["fs"]), 0.5, 20.0)

            fig, axes = plt.subplots(3, 1, figsize=(13, 6.2), sharex=True)
            sigs = [
                ("PPG (30 Hz, Z-Norm)", np.arange(len(p_filt)) / float(p_m["fs"]), p_filt, "#1f77b4"),
                (
                    "ECG (1000 Hz, Z-Norm)" + ("" if ecg_active else " [SIMULATED DROPOUT]"),
                    np.arange(len(e_filt)) / float(e_m["fs"]),
                    e_filt,
                    "#2ca02c" if ecg_active else "#bbbbbb",
                ),
                (
                    "ACC Mag (100 Hz, Z-Norm)" + ("" if acc_active else " [SIMULATED DROPOUT]"),
                    np.arange(len(a_filt)) / float(a_m["fs"]),
                    a_filt,
                    "#ff7f0e" if acc_active else "#bbbbbb",
                ),
            ]

            for ax, (label, t_arr, y_arr, col) in zip(axes, sigs):
                ax.plot(t_arr, y_arr, color=col, linewidth=1.1)
                ax.axvspan(win_start, win_end, color="#ffd92f", alpha=0.28, label="Active 5s Window")
                ax.set_ylabel(label, fontsize=9.5)
                ax.grid(True, alpha=0.3)
            axes[0].legend(loc="upper right", fontsize=8.5)
            axes[-1].set_xlabel("Time (seconds)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as wave_exc:
            st.warning(f"Waveform preview skipped for `{selected_rec}` ({wave_exc}). Feature telemetry is shown below.")
    else:
        st.info("Cloud mode active: displaying engineered physiological & motion feature telemetry from `features_5s.csv`.")

    # Key Physiological & Motion Feature Snapshot
    st.markdown("#### Extracted Physiological & Motion Features (Active 5s Window)")
    key_feats = [
        "ppg_snr_db",
        "ppg_skewness",
        "ppg_kurtosis",
        "ppg_autocorr_peak",
        "ppg_ibi_cv",
        "ppg_est_hr_bpm",
        "acc_rms",
        "acc_jerk_rms",
        "cross_ppg_acc_corr",
        "ecg_snr_db",
        "cross_ppg_ecg_fdiff_hz",
    ]
    present_feats = [f for f in key_feats if f in row.index]
    feat_display = pd.DataFrame({
        "Feature": present_feats,
        "Window_Value": [round(float(row[f]), 4) for f in present_feats],
        "Dataset_Good_Median": [round(float(df.loc[df["quality"] == 1, f].median()), 4) for f in present_feats],
        "Dataset_Poor_Median": [round(float(df.loc[df["quality"] == 0, f].median()), 4) for f in present_feats],
    })
    st.dataframe(feat_display, hide_index=True)

with tab_bench:
    st.subheader("Saved Experimental Results (Notebooks 06 – 10)")
    csv_files = sorted(METRICS_DIR.glob("*.csv")) if METRICS_DIR.exists() else []
    if csv_files:
        chosen_csv = st.selectbox("Select Metrics Table", options=csv_files, format_func=lambda p: p.name)
        bench_df = pd.read_csv(chosen_csv)
        num_cols = bench_df.select_dtypes(include="number").columns
        bench_df[num_cols] = bench_df[num_cols].round(4)
        st.dataframe(bench_df, hide_index=True)
    else:
        st.warning("No CSV files found in `results/metrics/` yet.")

    st.markdown("---")
    st.subheader("Saved Research Figures (300 DPI)")
    png_files = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    if png_files:
        for img_path in png_files:
            st.markdown(f"**{img_path.name}**")
            st.image(str(img_path))
    else:
        st.warning("No PNG figures found in `results/figures/` yet.")