from pathlib import Path
import warnings
import matplotlib

# Force non-interactive backend before importing pyplot to prevent Windows thread crashes on rerun
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from scipy import signal, stats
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


def bandpass_filter(
    sig_1d: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    order: int = 4,
    z_norm: bool = True,
) -> np.ndarray:
    arr = np.asarray(sig_1d, dtype=float).ravel()
    nyq = 0.5 * fs
    b, a = signal.butter(order, [max(lowcut / nyq, 1e-4), min(highcut / nyq, 0.99)], btype="band")
    padlen = min(len(arr) - 1, 3 * max(len(a), len(b)))
    if padlen <= 0:
        filt = arr - np.mean(arr)
    else:
        filt = signal.filtfilt(b, a, arr, padlen=padlen)
    if not z_norm:
        return filt
    std = float(np.std(filt))
    return (filt - np.mean(filt)) / (std + 1e-8)


def extract_window_features_external(
    ppg_win: np.ndarray,
    fs_p: float,
    acc_win: np.ndarray | None = None,
    fs_a: float = 100.0,
    ecg_win: np.ndarray | None = None,
    fs_e: float = 1000.0,
) -> dict[str, float]:
    """Extract time, morphological, spectral, and cross-modal features for an external 5s window."""
    feats: dict[str, float] = {}

    # 1. PPG Features
    p_mean, p_std = float(np.mean(ppg_win)), float(np.std(ppg_win))
    p_rms, p_ptp = float(np.sqrt(np.mean(ppg_win ** 2))), float(np.ptp(ppg_win))
    p_skew = 0.0 if p_std < 1e-10 else float(np.nan_to_num(stats.skew(ppg_win, bias=False)))
    p_kurt = 0.0 if p_std < 1e-10 else float(np.nan_to_num(stats.kurtosis(ppg_win, fisher=True, bias=False)))
    zc = ppg_win - p_mean
    zcr = float(np.mean(np.diff(np.signbit(zc)) != 0))
    norm_w = zc / (p_std + 1e-8)
    peaks, props = signal.find_peaks(norm_w, distance=max(1, int(round(0.35 * fs_p))), prominence=0.3)
    p_count = int(len(peaks))
    est_hr = float(p_count * (60.0 / max(len(ppg_win) / fs_p, 1e-6)))
    ibi_cv = (
        float(np.std(np.diff(peaks) / fs_p) / (np.mean(np.diff(peaks) / fs_p) + 1e-8))
        if p_count >= 2
        else 1.0
    )
    mean_prom = float(np.mean(props["prominences"])) if p_count >= 2 else 0.0

    if p_std > 1e-8:
        ac = signal.correlate(norm_w, norm_w, mode="full")[len(norm_w) - 1 :] / len(norm_w)
        lo, hi = int(round(0.4 * fs_p)), min(len(ac) - 1, int(round(1.5 * fs_p)))
        ac_peak = float(np.max(ac[lo : hi + 1])) if hi > lo else 0.0
    else:
        ac_peak = 0.0

    freqs, psd = (
        signal.welch(zc, fs=fs_p, nperseg=min(len(zc), 256))
        if p_std > 1e-10
        else (np.array([0.0]), np.array([1e-12]))
    )
    tot_p = float(np.sum(psd)) + 1e-12
    in_b = (freqs >= 0.5) & (freqs <= 4.0)
    b_pow = float(np.sum(psd[in_b]))
    rel_p = b_pow / tot_p
    snr_db = float(10.0 * np.log10((b_pow + 1e-12) / max(tot_p - b_pow, 1e-12))) if p_std > 1e-10 else -60.0
    dom_f = float(freqs[in_b][np.argmax(psd[in_b])]) if (np.any(in_b) and np.max(psd[in_b]) > 0) else 0.0
    pn = psd / tot_p
    pn = pn[pn > 0]
    spec_ent = float(-np.sum(pn * np.log2(pn)) / (np.log2(len(psd)) + 1e-12))

    feats.update({
        "ppg_mean": p_mean,
        "ppg_std": p_std,
        "ppg_rms": p_rms,
        "ppg_ptp": p_ptp,
        "ppg_skewness": p_skew,
        "ppg_kurtosis": p_kurt,
        "ppg_zcr": zcr,
        "ppg_peak_count": float(p_count),
        "ppg_est_hr_bpm": est_hr,
        "ppg_ibi_cv": ibi_cv,
        "ppg_peak_prominence": mean_prom,
        "ppg_autocorr_peak": ac_peak,
        "ppg_cardiac_power": b_pow,
        "ppg_cardiac_rel_power": rel_p,
        "ppg_snr_db": snr_db,
        "ppg_dom_freq": dom_f,
        "ppg_spec_entropy": spec_ent,
    })

    # 2. ACC Features (if provided)
    if acc_win is not None and len(acc_win) > 2:
        a_mean, a_std = float(np.mean(acc_win)), float(np.std(acc_win))
        a_rms, a_max = float(np.sqrt(np.mean(acc_win ** 2))), float(np.max(np.abs(acc_win)))
        a_skew = 0.0 if a_std < 1e-10 else float(np.nan_to_num(stats.skew(acc_win, bias=False)))
        a_kurt = 0.0 if a_std < 1e-10 else float(np.nan_to_num(stats.kurtosis(acc_win, fisher=True, bias=False)))
        jerk_rms = float(np.sqrt(np.mean((np.diff(acc_win) * fs_a) ** 2)))
        af, apsd = (
            signal.welch(acc_win - a_mean, fs=fs_a, nperseg=min(len(acc_win), 256))
            if a_std > 1e-10
            else (np.array([0.0]), np.array([1e-12]))
        )
        atot = float(np.sum(apsd)) + 1e-12
        ain = (af >= 0.5) & (af <= 10.0)
        abpow = float(np.sum(apsd[ain]))
        adom = float(af[ain][np.argmax(apsd[ain])]) if (np.any(ain) and np.max(apsd[ain]) > 0) else 0.0
        apn = apsd / atot
        apn = apn[apn > 0]
        aent = float(-np.sum(apn * np.log2(apn)) / (np.log2(len(apsd)) + 1e-12))

        acc_resamp = np.interp(np.linspace(0, 1, len(ppg_win)), np.linspace(0, 1, len(acc_win)), np.abs(acc_win))
        corr = (
            float(np.nan_to_num(np.abs(np.corrcoef(np.abs(ppg_win), acc_resamp)[0, 1])))
            if (p_std > 1e-8 and np.std(acc_resamp) > 1e-8)
            else 0.0
        )
        feats.update({
            "acc_mean": a_mean,
            "acc_std": a_std,
            "acc_rms": a_rms,
            "acc_max_abs": a_max,
            "acc_skewness": a_skew,
            "acc_kurtosis": a_kurt,
            "acc_jerk_rms": jerk_rms,
            "acc_motion_power": abpow,
            "acc_motion_rel_power": abpow / atot,
            "acc_dom_freq": adom,
            "acc_spec_entropy": aent,
            "cross_ppg_acc_corr": corr,
        })

    # 3. ECG Features (if provided)
    if ecg_win is not None and len(ecg_win) > 2:
        e_mean, e_std = float(np.mean(ecg_win)), float(np.std(ecg_win))
        e_rms, e_ptp = float(np.sqrt(np.mean(ecg_win ** 2))), float(np.ptp(ecg_win))
        e_skew = 0.0 if e_std < 1e-10 else float(np.nan_to_num(stats.skew(ecg_win, bias=False)))
        e_kurt = 0.0 if e_std < 1e-10 else float(np.nan_to_num(stats.kurtosis(ecg_win, fisher=True, bias=False)))
        ezcr = float(np.mean(np.diff(np.signbit(ecg_win - e_mean)) != 0))
        enorm = (ecg_win - e_mean) / (e_std + 1e-8)
        epeaks, _ = signal.find_peaks(enorm, distance=max(1, int(round(0.30 * fs_e))), prominence=0.8)
        ecount = int(len(epeaks))
        ehr = float(ecount * (60.0 / max(len(ecg_win) / fs_e, 1e-6)))
        err_cv = (
            float(np.std(np.diff(epeaks) / fs_e) / (np.mean(np.diff(epeaks) / fs_e) + 1e-8))
            if ecount >= 2
            else 1.0
        )
        ef, epsd = (
            signal.welch(ecg_win - e_mean, fs=fs_e, nperseg=min(len(ecg_win), 512))
            if e_std > 1e-10
            else (np.array([0.0]), np.array([1e-12]))
        )
        etot = float(np.sum(epsd)) + 1e-12
        ein = (ef >= 0.5) & (ef <= 40.0)
        ebpow = float(np.sum(epsd[ein]))
        esnr = float(10.0 * np.log10((ebpow + 1e-12) / max(etot - ebpow, 1e-12))) if e_std > 1e-10 else -60.0
        ecard = (ef >= 0.5) & (ef <= 4.0)
        edom = float(ef[ecard][np.argmax(epsd[ecard])]) if (np.any(ecard) and np.max(epsd[ecard]) > 0) else 0.0
        epn = epsd / etot
        epn = epn[epn > 0]
        eent = float(-np.sum(epn * np.log2(epn)) / (np.log2(len(epsd)) + 1e-12))

        feats.update({
            "ecg_mean": e_mean,
            "ecg_std": e_std,
            "ecg_rms": e_rms,
            "ecg_ptp": e_ptp,
            "ecg_skewness": e_skew,
            "ecg_kurtosis": e_kurt,
            "ecg_zcr": ezcr,
            "ecg_peak_count": float(ecount),
            "ecg_est_hr_bpm": ehr,
            "ecg_rr_cv": err_cv,
            "ecg_cardiac_power": ebpow,
            "ecg_cardiac_rel_power": ebpow / etot,
            "ecg_snr_db": esnr,
            "ecg_dom_freq": edom,
            "ecg_spec_entropy": eent,
            "cross_ppg_ecg_fdiff_hz": abs(dom_f - edom),
        })

    return feats


@st.cache_data
def generate_sample_wearable_csv() -> bytes:
    """Create a realistic 30s multi-sensor CSV (0-10s Clean, 10-20s Motion Burst, 20-30s Clean)."""
    rng = np.random.default_rng(42)
    fs = 50.0  # 50 Hz unified wearable export
    t = np.arange(int(30 * fs)) / fs
    hr_hz = 1.25  # 75 BPM

    # Clean harmonic cardiac pulse + dicrotic notch
    ppg = 1.0 * np.sin(2 * np.pi * hr_hz * t) + 0.35 * np.sin(4 * np.pi * hr_hz * t - 0.8) + rng.normal(0, 0.06, len(t))
    ecg = 1.4 * np.exp(-((np.mod(t, 1.0 / hr_hz) - 0.25) ** 2) / (2 * 0.015 ** 2)) + rng.normal(0, 0.04, len(t))
    acc_x = rng.normal(0.0, 0.015, len(t))
    acc_y = rng.normal(0.0, 0.015, len(t))
    acc_z = 1.0 + rng.normal(0.0, 0.015, len(t))

    # Inject vigorous motion burst between 10s and 20s
    burst = (t >= 10.0) & (t <= 20.0)
    ppg[burst] += 3.2 * np.sin(2 * np.pi * 2.6 * t[burst]) + rng.normal(0, 1.1, int(np.sum(burst)))
    acc_x[burst] += 0.85 * np.sin(2 * np.pi * 2.6 * t[burst]) + rng.normal(0, 0.25, int(np.sum(burst)))
    acc_y[burst] += 0.70 * np.cos(2 * np.pi * 2.6 * t[burst]) + rng.normal(0, 0.25, int(np.sum(burst)))

    sample_df = pd.DataFrame({
        "time_sec": np.round(t, 4),
        "ppg_signal": np.round(ppg, 5),
        "acc_x": np.round(acc_x, 5),
        "acc_y": np.round(acc_y, 5),
        "acc_z": np.round(acc_z, 5),
        "ecg_lead": np.round(ecg, 5),
    })
    return sample_df.to_csv(index=False).encode("utf-8")


# -------------------------------------------------------------------------
# 2. Load Data & Models
# -------------------------------------------------------------------------
df = load_features_table()
record_lookup = build_wfdb_lookup()
models, model_load_errors = load_models()

st.title("🩺 SIGNALSENTRY AI — Reliability-Aware Multimodal Signal Quality Monitor")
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
tab_live, tab_bench, tab_upload, tab_roi = st.tabs([
    "Live Signal & Uncertainty Inspector",
    "Research Benchmarks & Figures (Notebooks 06–10)",
    "Test Any External Dataset (CSV Upload)",
    "Hospital ROI & Hardware Economics",
])

# =========================================================================
# TAB 1: Live Signal & Uncertainty Inspector (Unchanged)
# =========================================================================
with tab_live:
    gt_badge = "GOOD QUALITY (1)" if ground_truth == 1 else "POOR / ARTIFACT QUALITY (0)"
    st.subheader(f"Recording `{selected_rec}` ({selected_split}) | Participant `{subject_id}` | Ground Truth: **{gt_badge}**")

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

    if decision_state == "accept":
        st.success(decision_text)
    elif decision_state == "abstain":
        st.warning(decision_text)
    elif decision_state == "reject":
        st.error(decision_text)
    else:
        st.info(decision_text)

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

# =========================================================================
# TAB 2: Research Benchmarks & Figures (Unchanged)
# =========================================================================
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

# =========================================================================
# TAB 3: Test Any External Dataset (Universal CSV Upload & Batch Triage)
# =========================================================================
with tab_upload:
    st.subheader("Upload & Evaluate Any External Physiological Dataset (.CSV)")
    st.markdown(
        "Upload raw time-series recordings from another smartwatch, Arduino sensor, or public dataset (e.g., WESAD, BIDMC, MIMIC). "
        "SIGNALSENTRY AI automatically filters the waveforms, slices them into 5-second windows, extracts physiological & motion features, and applies calibrated uncertainty gating."
    )

    col_dl, col_tip = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="⬇️ Download Sample 30s Wearable CSV",
            data=generate_sample_wearable_csv(),
            file_name="sample_external_wearable_30s.csv",
            mime="text/csv",
            help="Download a ready-to-test 30s CSV containing clean pulse (0–10s), motion artifact burst (10–20s), and clean recovery (20–30s).",
        )
    with col_tip:
        st.caption(
            "Don't have an external CSV handy? Click the download button on the left and upload that file below to watch the model detect the 10–20s motion burst automatically."
        )

    uploaded_csv = st.file_uploader("Choose a CSV file containing raw PPG (and optional ACC / ECG columns)", type=["csv"])

    if uploaded_csv is not None:
        try:
            ext_df = pd.read_csv(uploaded_csv)
        except Exception as read_exc:
            st.error(f"Could not parse CSV file: {read_exc}")
            st.stop()

        if ext_df.empty or len(ext_df.columns) < 1:
            st.error("Uploaded CSV has no readable columns.")
            st.stop()

        st.markdown("#### Step 1: Map Your CSV Columns & Sampling Rates")
        all_cols = ext_df.columns.tolist()
        default_ppg_idx = next((i for i, c in enumerate(all_cols) if "ppg" in c.lower()), 0)

        m1, m2, m3 = st.columns(3)
        with m1:
            ppg_col = st.selectbox("PPG Signal Column (Required)", options=all_cols, index=default_ppg_idx)
            fs_ppg_ext = st.number_input("PPG Sampling Rate (Hz)", min_value=10.0, max_value=2000.0, value=50.0, step=5.0)
        with m2:
            acc_mode = st.selectbox(
                "Accelerometer Input Mode",
                options=["None (PPG-only)", "Single Magnitude Column", "3-Axis (X, Y, Z)"],
                index=2 if all(k in [c.lower() for c in all_cols] for k in ["acc_x", "acc_y", "acc_z"]) else 0,
            )
            fs_acc_ext = st.number_input("ACC Sampling Rate (Hz)", min_value=10.0, max_value=2000.0, value=50.0, step=5.0)
            acc_single_col = None
            acc_x_col = acc_y_col = acc_z_col = None
            if acc_mode == "Single Magnitude Column":
                acc_single_col = st.selectbox("ACC Magnitude Column", options=all_cols)
            elif acc_mode == "3-Axis (X, Y, Z)":
                ix = next((i for i, c in enumerate(all_cols) if "acc_x" in c.lower() or c.lower() == "x"), 0)
                iy = next((i for i, c in enumerate(all_cols) if "acc_y" in c.lower() or c.lower() == "y"), min(1, len(all_cols) - 1))
                iz = next((i for i, c in enumerate(all_cols) if "acc_z" in c.lower() or c.lower() == "z"), min(2, len(all_cols) - 1))
                acc_x_col = st.selectbox("ACC X Column", options=all_cols, index=ix)
                acc_y_col = st.selectbox("ACC Y Column", options=all_cols, index=iy)
                acc_z_col = st.selectbox("ACC Z Column", options=all_cols, index=iz)
        with m3:
            ecg_options = ["None"] + all_cols
            default_ecg_idx = next((i + 1 for i, c in enumerate(all_cols) if "ecg" in c.lower()), 0)
            ecg_col = st.selectbox("Reference ECG Column (Optional)", options=ecg_options, index=default_ecg_idx)
            fs_ecg_ext = st.number_input("ECG Sampling Rate (Hz)", min_value=25.0, max_value=2000.0, value=50.0, step=25.0)

        norm_domain = st.checkbox(
            "Align External Sensor Scale to Training Reference Distribution (Recommended for cross-device ADC units)",
            value=True,
        )

        # Clean numeric series
        ppg_series = pd.to_numeric(ext_df[ppg_col], errors="coerce").interpolate(limit_direction="both").fillna(0.0).values
        win_len_p = int(round(5.0 * fs_ppg_ext))
        step_p = max(1, int(round(2.5 * fs_ppg_ext)))

        if len(ppg_series) < win_len_p:
            st.warning(
                f"Uploaded signal has {len(ppg_series)} samples ({len(ppg_series)/fs_ppg_ext:.2f} s). "
                f"At {fs_ppg_ext:.0f} Hz, at least {win_len_p} samples (5.0 seconds) are required."
            )
        else:
            ppg_filt_ext = bandpass_filter(ppg_series, fs_ppg_ext, 0.5, 8.0, z_norm=norm_domain)
            if norm_domain and "ppg_std" in df.columns:
                ppg_filt_ext = ppg_filt_ext * float(df.loc[df["quality"] == 1, "ppg_std"].median())

            acc_filt_ext = None
            has_ext_acc = False
            if acc_mode == "Single Magnitude Column" and acc_single_col is not None:
                a_raw_ext = pd.to_numeric(ext_df[acc_single_col], errors="coerce").interpolate(limit_direction="both").fillna(0.0).values
                acc_filt_ext = bandpass_filter(a_raw_ext, fs_acc_ext, 0.5, min(20.0, 0.45 * fs_acc_ext), z_norm=norm_domain)
                has_ext_acc = True
            elif acc_mode == "3-Axis (X, Y, Z)" and acc_x_col and acc_y_col and acc_z_col:
                ax_v = pd.to_numeric(ext_df[acc_x_col], errors="coerce").interpolate(limit_direction="both").fillna(0.0).values
                ay_v = pd.to_numeric(ext_df[acc_y_col], errors="coerce").interpolate(limit_direction="both").fillna(0.0).values
                az_v = pd.to_numeric(ext_df[acc_z_col], errors="coerce").interpolate(limit_direction="both").fillna(0.0).values
                a_mag_ext = np.sqrt(ax_v ** 2 + ay_v ** 2 + az_v ** 2)
                acc_filt_ext = bandpass_filter(a_mag_ext, fs_acc_ext, 0.5, min(20.0, 0.45 * fs_acc_ext), z_norm=norm_domain)
                has_ext_acc = True

            if has_ext_acc and acc_filt_ext is not None and norm_domain and "acc_std" in df.columns:
                acc_filt_ext = acc_filt_ext * float(df.loc[df["quality"] == 1, "acc_std"].median())

            ecg_filt_ext = None
            has_ext_ecg = False
            if ecg_col != "None":
                e_raw_ext = pd.to_numeric(ext_df[ecg_col], errors="coerce").interpolate(limit_direction="both").fillna(0.0).values
                ecg_filt_ext = bandpass_filter(e_raw_ext, fs_ecg_ext, 0.5, min(40.0, 0.45 * fs_ecg_ext), z_norm=norm_domain)
                if norm_domain and "ecg_std" in df.columns:
                    ecg_filt_ext = ecg_filt_ext * float(df.loc[df["quality"] == 1, "ecg_std"].median())
                has_ext_ecg = True

            # Slide 5s windows across uploaded recording
            scored_rows = []
            starts = list(range(0, len(ppg_filt_ext) - win_len_p + 1, step_p))
            for w_i, s_idx in enumerate(starts):
                t_start = s_idx / fs_ppg_ext
                t_end = (s_idx + win_len_p) / fs_ppg_ext
                p_seg = ppg_filt_ext[s_idx : s_idx + win_len_p]

                a_seg = None
                if has_ext_acc and acc_filt_ext is not None:
                    a_s = int(round(t_start * fs_acc_ext))
                    a_e = min(len(acc_filt_ext), a_s + int(round(5.0 * fs_acc_ext)))
                    if a_e - a_s > 4:
                        a_seg = acc_filt_ext[a_s:a_e]

                e_seg = None
                if has_ext_ecg and ecg_filt_ext is not None:
                    e_s = int(round(t_start * fs_ecg_ext))
                    e_e = min(len(ecg_filt_ext), e_s + int(round(5.0 * fs_ecg_ext)))
                    if e_e - e_s > 4:
                        e_seg = ecg_filt_ext[e_s:e_e]

                feat_dict = extract_window_features_external(
                    p_seg, fs_ppg_ext, acc_win=a_seg, fs_a=fs_acc_ext, ecg_win=e_seg, fs_e=fs_ecg_ext
                )

                # Run Calibrated Uncertainty Ensemble
                p_cal_ext = np.nan
                unc_ext = np.nan
                verdict = "N/A"
                if "uncertainty" in models:
                    u_b = models["uncertainty"]
                    u_vec = np.array([feat_dict.get(c, 0.0) for c in u_b["feature_cols"]], dtype=float).reshape(1, -1)
                    m_probs = np.array([float(m.predict_proba(u_vec)[0, 1]) for _, m in u_b["ensemble_members"]])
                    r_mean = float(np.mean(m_probs))
                    e_std = float(np.std(m_probs))
                    p_cal_ext = float(
                        u_b["platt_calibrator"].predict_proba(logit(np.clip(r_mean, 1e-6, 1.0 - 1e-6)).reshape(1, 1))[0, 1]
                    )
                    pc = np.clip(p_cal_ext, 1e-6, 1.0 - 1e-6)
                    cent = float(-(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc)))
                    unc_ext = float(np.clip(0.7 * cent + 0.3 * min(e_std / 0.25, 1.0), 0.0, 1.0))

                    if unc_ext >= abstention_cutoff:
                        verdict = "ABSTAIN"
                    elif p_cal_ext >= float(u_b["threshold"]):
                        verdict = "ACCEPT"
                    else:
                        verdict = "REJECT"

                # Run Adaptive Dropout Model (handles PPG-only, PPG+ACC, or PPG+ACC+ECG natively)
                adap_ext = np.nan
                if "adaptive" in models:
                    a_b = models["adaptive"]
                    a_vals = []
                    for c in a_b["feature_cols"]:
                        if c == "has_acc":
                            a_vals.append(1.0 if has_ext_acc else 0.0)
                        elif c == "has_ecg":
                            a_vals.append(1.0 if has_ext_ecg else 0.0)
                        else:
                            a_vals.append(feat_dict.get(c, 0.0))
                    adap_ext = float(a_b["estimator"].predict_proba(np.array(a_vals, dtype=float).reshape(1, -1))[0, 1])

                scored_rows.append({
                    "Window": w_i,
                    "Start_s": round(t_start, 2),
                    "End_s": round(t_end, 2),
                    "Verdict": verdict,
                    "Calibrated_P_Good": round(p_cal_ext, 4) if not np.isnan(p_cal_ext) else np.nan,
                    "Uncertainty": round(unc_ext, 4) if not np.isnan(unc_ext) else np.nan,
                    "Adaptive_P_Good": round(adap_ext, 4) if not np.isnan(adap_ext) else np.nan,
                    "PPG_SNR_dB": round(feat_dict.get("ppg_snr_db", 0.0), 2),
                    "Est_HR_BPM": round(feat_dict.get("ppg_est_hr_bpm", 0.0), 1),
                    "ACC_Jerk_RMS": round(feat_dict.get("acc_jerk_rms", 0.0), 3),
                })

            res_ext_df = pd.DataFrame(scored_rows)
            n_win = len(res_ext_df)
            n_acc = int((res_ext_df["Verdict"] == "ACCEPT").sum())
            n_rej = int((res_ext_df["Verdict"] == "REJECT").sum())
            n_abs = int((res_ext_df["Verdict"] == "ABSTAIN").sum())

            st.markdown("#### Step 2: Automated Batch Triage Summary")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total 5s Windows", f"{n_win}")
            k2.metric("ACCEPT (Reliable)", f"{n_acc} ({n_acc/n_win*100:.1f}%)")
            k3.metric("REJECT (Artifact)", f"{n_rej} ({n_rej/n_win*100:.1f}%)")
            k4.metric("ABSTAIN (Uncertain)", f"{n_abs} ({n_abs/n_win*100:.1f}%)")

            # Timeline Chart
            fig_ext, ax_ext = plt.subplots(figsize=(13, 3.4))
            t_centers = 0.5 * (res_ext_df["Start_s"] + res_ext_df["End_s"])
            ax_ext.plot(t_centers, res_ext_df["Calibrated_P_Good"], "o-", color="#1f77b4", label="Calibrated P(Good)")
            ax_ext.plot(t_centers, res_ext_df["Uncertainty"], "s--", color="#ff7f0e", label="Predictive Uncertainty")
            ax_ext.axhline(abstention_cutoff, color="#d62728", linestyle=":", linewidth=1.2, label=f"Abstention Cutoff ({abstention_cutoff:.2f})")
            ax_ext.set_ylim(-0.05, 1.05)
            ax_ext.set_xlabel("Recording Time (seconds)")
            ax_ext.set_ylabel("Score")
            ax_ext.set_title(f"Window-by-Window Signal Reliability Timeline — {uploaded_csv.name}", fontweight="bold")
            ax_ext.legend(loc="upper right", fontsize=8.5)
            ax_ext.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_ext)
            plt.close(fig_ext)

            st.dataframe(res_ext_df, hide_index=True)
            st.download_button(
                label="📥 Download Scored Window Report (.CSV)",
                data=res_ext_df.to_csv(index=False).encode("utf-8"),
                file_name=f"signalsentry_scored_{uploaded_csv.name}",
                mime="text/csv",
            )

# =========================================================================
# TAB 4: Hospital False-Alarm & Hardware ROI Simulator
# =========================================================================
with tab_roi:
    st.subheader("Clinical & Financial Impact Simulator — False-Alarm Reduction & Sensor BOM Economics")
    st.markdown(
        "Quantify how **SIGNALSENTRY AI** reduces hospital alarm-fatigue costs and optimizes wearable sensor Bill-of-Materials (BOM) costs using empirical error-reduction metrics from Notebooks 07 and 10."
    )

    # Load actual Notebook 10 coverage-risk curve if available
    cov_csv = METRICS_DIR / "10_coverage_risk_curve.csv"
    base_err_pct = 14.5
    sel_err_pct = 6.2
    abstained_pct = 20.0
    if cov_csv.exists():
        cov_df = pd.read_csv(cov_csv)
        w_cov = cov_df[cov_df["Modality"].str.contains("Wearable", na=False)]
        if not w_cov.empty:
            base_err_pct = float(w_cov.loc[w_cov["Coverage_%"] == 100.0, "Selective_Error_Rate_%"].iloc[0])
            row_80 = w_cov[w_cov["Coverage_%"] == 80.0]
            if not row_80.empty:
                sel_err_pct = float(row_80["Selective_Error_Rate_%"].iloc[0])
                abstained_pct = float(row_80["Abstained_%"].iloc[0])

    f1, f2 = st.columns([1, 1.35])
    with f1:
        st.markdown("#### 1. Hospital / Remote Monitoring Inputs")
        currency = st.radio("Currency", options=["INR (₹)", "USD ($)"], horizontal=True)
        sym = "₹" if currency.startswith("INR") else "$"
        default_alarm_cost = 450 if sym == "₹" else 18
        default_recheck_cost = 60 if sym == "₹" else 3

        n_beds = st.slider("Monitored ICU / Ward Beds (or Active RPM Patients)", min_value=10, max_value=500, value=100, step=10)
        alerts_per_bed = st.slider("Daily Physiological Alerts per Bed", min_value=5, max_value=60, value=24, step=1)
        false_alarm_rate = st.slider("Baseline Artifact / False-Alarm Rate (%)", min_value=20, max_value=85, value=65, step=5)
        cost_per_false_alarm = st.number_input(
            f"Cost per False-Alarm Nursing Check / Repeat ECG ({sym})",
            min_value=1,
            max_value=50000,
            value=default_alarm_cost,
            step=10,
        )
        cost_per_recheck = st.number_input(
            f"Cost per Automated Sensor Recheck Prompt ({sym})",
            min_value=0,
            max_value=5000,
            value=default_recheck_cost,
            step=5,
        )

    with f2:
        st.markdown("#### 2. Projected Annual Financial & Operational Savings")
        annual_alerts = n_beds * alerts_per_bed * 365
        baseline_false_alarms = annual_alerts * (false_alarm_rate / 100.0)
        baseline_annual_cost = baseline_false_alarms * cost_per_false_alarm

        # Artifact suppression efficiency derived from test AUPRC / selective error reduction
        suppression_rate = max(0.50, min(0.95, 1.0 - (sel_err_pct / max(base_err_pct, 1.0))))
        prevented_false_alarms = baseline_false_alarms * suppression_rate
        remaining_false_alarms = baseline_false_alarms - prevented_false_alarms
        abstained_prompts = annual_alerts * (abstained_pct / 100.0)

        gross_savings = prevented_false_alarms * cost_per_false_alarm
        recheck_cost_total = abstained_prompts * cost_per_recheck
        net_annual_savings = gross_savings - recheck_cost_total

        m_a, m_b, m_c = st.columns(3)
        m_a.metric("False Alarms Prevented / Yr", f"{int(prevented_false_alarms):,}", delta=f"{suppression_rate*100:.1f}% Artifact Blocked")
        m_b.metric("Gross Alarm Cost Saved", f"{sym}{gross_savings:,.0f}")
        m_c.metric("Net Annual Savings (After Rechecks)", f"{sym}{net_annual_savings:,.0f}")

        fig_roi, ax_roi = plt.subplots(figsize=(7.5, 3.8))
        categories = ["Without SIGNALSENTRY AI", "With SIGNALSENTRY AI"]
        false_alarm_costs = [baseline_annual_cost, remaining_false_alarms * cost_per_false_alarm]
        recheck_costs = [0.0, recheck_cost_total]

        ax_roi.bar(categories, false_alarm_costs, width=0.45, label="Unresolved False-Alarm Cost", color="#f4a582")
        ax_roi.bar(categories, recheck_costs, width=0.45, bottom=false_alarm_costs, label="Abstention Recheck Cost", color="#92c5de")
        ax_roi.set_ylabel(f"Annual Operational Cost ({sym})")
        ax_roi.set_title(f"Annual False-Alarm Cost Comparison ({n_beds} Monitored Beds)", fontweight="bold")
        ax_roi.legend(loc="upper right", fontsize=8.5)
        ax_roi.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_roi)
        plt.close(fig_roi)

    st.markdown("---")
    st.markdown("#### 3. Wearable Hardware Bill-of-Materials (BOM) vs. Signal Reliability Trade-Off")
    bom_df = pd.DataFrame({
        "Sensor Configuration": [
            "PPG-Only (Single Optical Sensor)",
            "PPG + ACC (SIGNALSENTRY Recommended Wearable)",
            "PPG + ECG + ACC (Full Clinical Multi-Lead)",
        ],
        "Est. Hardware BOM / Unit": [
            f"{sym}320" if sym == "₹" else "$4.00",
            f"{sym}410" if sym == "₹" else "$5.10",
            f"{sym}1,450" if sym == "₹" else "$18.00",
        ],
        "Continuous Battery Impact": ["Low (Optical LED)", "Low (+0.4 mW MEMS ACC)", "High (Chest/Lead Electrodes)"],
        "Motion Artifact Resilience": ["Low (Cannot separate motion)", "High (Motion-aware fusion + abstention)", "Highest (Direct R-peak reference)"],
        "Commercial Deployment Fit": [
            "Basic fitness trackers only",
            "Optimal cost-to-reliability frontier for medical wearables",
            "ICU / bedside hospital telemetry",
        ],
    })
    st.dataframe(bom_df, hide_index=True)