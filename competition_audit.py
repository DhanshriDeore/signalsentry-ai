from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "features_5s.csv"
MODELS_DIR = ROOT / "models"
METRICS_DIR = ROOT / "results" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run Notebooks 04-05 first.")

    df = pd.read_csv(DATA_PATH)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    y_true = test_df["quality"].astype(int).values

    u_bundle = joblib.load(MODELS_DIR / "calibrated_uncertainty_ensemble.joblib")
    a_bundle = joblib.load(MODELS_DIR / "adaptive_dropout_model.joblib")
    ae_bundle = joblib.load(MODELS_DIR / "anomaly_autoencoder_ppg_acc.joblib")

    u_cols = u_bundle["feature_cols"]
    X_u = np.nan_to_num(test_df[u_cols].values.astype(float), nan=0.0)

    # 1. Calibrated Ensemble Probabilities & Predictive Uncertainty
    member_probs = np.column_stack([m.predict_proba(X_u)[:, 1] for _, m in u_bundle["ensemble_members"]])
    raw_mean = np.mean(member_probs, axis=1)
    epistemic_std = np.std(member_probs, axis=1)

    p_cal = u_bundle["platt_calibrator"].predict_proba(
        logit(np.clip(raw_mean, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    )[:, 1]
    p_clip = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    cal_entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
    unc_score = np.clip(0.7 * cal_entropy + 0.3 * np.minimum(epistemic_std / 0.25, 1.0), 0.0, 1.0)
    thresh = float(u_bundle["threshold"])

    # Autoencoder Anomaly Flag
    ae_cols = ae_bundle["feature_cols"]
    X_ae = ae_bundle["scaler"].transform(np.nan_to_num(test_df[ae_cols].values.astype(float), nan=0.0))
    ae_mse = np.mean((X_ae - ae_bundle["estimator"].predict(X_ae)) ** 2, axis=1)
    ae_anom = ae_mse >= float(ae_bundle["threshold"])

    test_df["p_raw"] = raw_mean
    test_df["p_cal"] = p_cal
    test_df["uncertainty"] = unc_score
    test_df["ae_mse"] = ae_mse
    test_df["ae_anomaly"] = ae_anom

    # 2. Calibration Audit (Raw vs. Platt-Calibrated ECE)
    ece_raw = compute_ece(y_true, raw_mean)
    ece_cal = compute_ece(y_true, p_cal)

    # 3. Downstream Clinical Impact: Heart-Rate MAE Reduction (PPG vs Reference ECG)
    if "ecg_est_hr_bpm" in test_df.columns:
        ref_hr = test_df["ecg_est_hr_bpm"].values
    elif "ecg_dom_freq" in test_df.columns:
        ref_hr = test_df["ecg_dom_freq"].values * 60.0
    else:
        ref_hr = np.full(len(test_df), np.nan)

    ppg_hr = test_df["ppg_est_hr_bpm"].values if "ppg_est_hr_bpm" in test_df.columns else np.full(len(test_df), np.nan)
    abs_hr_err = np.abs(ppg_hr - ref_hr)

    valid_ecg = (test_df["ecg_snr_db"].values > -5.0) if "ecg_snr_db" in test_df.columns else ~np.isnan(abs_hr_err)
    total_poor = int(np.sum(y_true == 0))

    operating_modes = [
        ("1. Unfiltered Raw PPG (No Quality Gate)", np.ones(len(test_df), dtype=bool)),
        ("2. Standard Binary Gate (No Abstention)", p_cal >= thresh),
        ("3. SIGNALSENTRY AI (Abstention Cutoff = 0.55)", (p_cal >= thresh) & (unc_score < 0.55)),
        ("4. SIGNALSENTRY AI Strict (Abstention Cutoff = 0.35)", (p_cal >= thresh) & (unc_score < 0.35)),
        ("5. SIGNALSENTRY AI + Autoencoder Guard (Cutoff = 0.55)", (p_cal >= thresh) & (unc_score < 0.55) & (~ae_anom)),
    ]

    audit_rows = []
    for mode_name, accept_mask in operating_modes:
        n_acc = int(np.sum(accept_mask))
        coverage_pct = 100.0 * n_acc / len(test_df)
        false_accepts = int(np.sum(accept_mask & (y_true == 0)))
        false_discovery_pct = (100.0 * false_accepts / n_acc) if n_acc > 0 else 0.0
        artifact_leakage_pct = (100.0 * false_accepts / total_poor) if total_poor > 0 else 0.0

        hr_mask = accept_mask & valid_ecg & (~np.isnan(abs_hr_err))
        hr_mae = float(np.mean(abs_hr_err[hr_mask])) if np.any(hr_mask) else np.nan
        hr_median_err = float(np.median(abs_hr_err[hr_mask])) if np.any(hr_mask) else np.nan

        audit_rows.append({
            "Operating_Mode": mode_name,
            "Accepted_Windows": n_acc,
            "Coverage_%": round(coverage_pct, 2),
            "False_Accepts_Count": false_accepts,
            "False_Accept_Share_%": round(false_discovery_pct, 2),
            "Artifact_Leakage_%": round(artifact_leakage_pct, 2),
            "HR_MAE_BPM": round(hr_mae, 2),
            "HR_Median_Err_BPM": round(hr_median_err, 2),
        })

    audit_df = pd.DataFrame(audit_rows)
    audit_path = METRICS_DIR / "11_competition_clinical_edge_audit.csv"
    audit_df.to_csv(audit_path, index=False)

    # 4. Real-Time Edge Latency & Memory Footprint Benchmark
    x_single_u = X_u[0:1]
    x_single_ae = X_ae[0:1]
    a_cols = [c for c in a_bundle["feature_cols"] if c not in ("has_acc", "has_ecg") and c in test_df.columns]
    X_a = np.nan_to_num(
        np.column_stack([
            test_df[a_cols].values.astype(float),
            np.ones(len(test_df)),
            np.ones(len(test_df)),
        ]),
        nan=0.0,
    )
    x_single_a = X_a[0:1]

    for _ in range(25):
        _ = [m.predict_proba(x_single_u)[0, 1] for _, m in u_bundle["ensemble_members"]]
        _ = a_bundle["estimator"].predict_proba(x_single_a)[0, 1]
        _ = ae_bundle["estimator"].predict(x_single_ae)

    n_runs = 400
    t_ens, t_adap, t_ae = [], [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        mp = np.array([m.predict_proba(x_single_u)[0, 1] for _, m in u_bundle["ensemble_members"]])
        _ = u_bundle["platt_calibrator"].predict_proba(logit(np.clip(np.mean(mp), 1e-6, 1 - 1e-6)).reshape(1, 1))
        t_ens.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = a_bundle["estimator"].predict_proba(x_single_a)
        t_adap.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = ae_bundle["estimator"].predict(x_single_ae)
        t_ae.append((time.perf_counter() - t0) * 1000.0)

    def file_kb(p: Path) -> float:
        return round(p.stat().st_size / 1024.0, 1) if p.exists() else 0.0

    edge_df = pd.DataFrame([
        {
            "Model_Component": "Calibrated 8-Member Uncertainty Ensemble (PPG+ACC)",
            "Mean_Latency_ms": round(float(np.mean(t_ens)), 3),
            "P95_Latency_ms": round(float(np.percentile(t_ens, 95)), 3),
            "Realtime_Budget_5000ms_Speedup": f"{int(5000.0 / max(np.mean(t_ens), 1e-4))}x",
            "Artifact_Size_KB": file_kb(MODELS_DIR / "calibrated_uncertainty_ensemble.joblib"),
        },
        {
            "Model_Component": "Adaptive Missing-Modality Classifier (PPG/ACC/ECG)",
            "Mean_Latency_ms": round(float(np.mean(t_adap)), 3),
            "P95_Latency_ms": round(float(np.percentile(t_adap, 95)), 3),
            "Realtime_Budget_5000ms_Speedup": f"{int(5000.0 / max(np.mean(t_adap), 1e-4))}x",
            "Artifact_Size_KB": file_kb(MODELS_DIR / "adaptive_dropout_model.joblib"),
        },
        {
            "Model_Component": "Unsupervised Bottleneck Autoencoder (OOD Detector)",
            "Mean_Latency_ms": round(float(np.mean(t_ae)), 3),
            "P95_Latency_ms": round(float(np.percentile(t_ae, 95)), 3),
            "Realtime_Budget_5000ms_Speedup": f"{int(5000.0 / max(np.mean(t_ae), 1e-4))}x",
            "Artifact_Size_KB": file_kb(MODELS_DIR / "anomaly_autoencoder_ppg_acc.joblib"),
        },
    ])
    edge_path = METRICS_DIR / "11_edge_latency_footprint.csv"
    edge_df.to_csv(edge_path, index=False)

    print("\n" + "=" * 82)
    print("SIGNALSENTRY AI - COMPETITION CLINICAL, SAFETY & EDGE BENCHMARK (UNSEEN TEST SET)")
    print("=" * 82)
    print(f"Unseen Test Windows: {len(test_df)} | Participants: {test_df['subject_id'].nunique()} | Calibration ECE: {ece_raw:.4f} (Raw) -> {ece_cal:.4f} (Platt)")
    print("\n[A] DOWNSTREAM HEART-RATE MAE & FALSE-ACCEPT SAFETY AUDIT")
    print(audit_df.to_string(index=False))

    print("\n[B] REAL-TIME EDGE INFERENCE LATENCY & STORAGE FOOTPRINT")
    print(edge_df.to_string(index=False))

    fa_df = test_df[(test_df["p_cal"] >= thresh) & (test_df["uncertainty"] < 0.55) & (test_df["quality"] == 0)].copy()
    fa_df = fa_df.sort_values("p_cal", ascending=False).head(3)
    print("\n[C] TOP FALSE-ACCEPT EDGE CASES AT CUTOFF 0.55 (FOR FAILURE MODE EXPLANATION)")
    if fa_df.empty:
        print("Zero False Accepts occurred at cutoff 0.55!")
    else:
        cols_show = [c for c in ["rec_id", "subject_id", "window_idx", "p_cal", "uncertainty", "ae_anomaly", "ppg_snr_db", "acc_jerk_rms"] if c in fa_df.columns]
        print(fa_df[cols_show].round(3).to_string(index=False))

    print(f"\nSaved dashboard tables:\n - {audit_path}\n - {edge_path}\n")


if __name__ == "__main__":
    main()
