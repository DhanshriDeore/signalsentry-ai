from datetime import datetime
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
RESEARCH_DIR = PROJECT_ROOT / "research"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_LOG = RESEARCH_DIR / "experiment_log.md"


def df_to_markdown_table(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a clean GitHub-flavored Markdown table without extra dependencies."""
    df_fmt = df.copy()
    for col in df_fmt.select_dtypes(include="number").columns:
        df_fmt[col] = df_fmt[col].map(lambda x: f"{x:.4f}" if pd.notnull(x) else "")
    headers = [str(c) for c in df_fmt.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df_fmt.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in df_fmt.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


sections = [
    "# SIGNALSENTRY AI — Consolidated Experimental Log & Research Results",
    f"*Generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M')} from `results/metrics/`.*",
    "",
    "## 1. Dataset & Experimental Protocol Summary",
    "- **Dataset:** BUT PPG Database v2.0.0 (PhysioNet) — 3,840 complete three-modality recordings (`PPG` @ 30 Hz, `ECG` @ 1,000 Hz, `ACC` @ 100 Hz) across 38 participants (`112`–`149`), segmented into 11,520 overlapping 5-second windows (50% overlap).",
    "- **Leakage Prevention:** Strict participant-wise split (`Train`: 27 participants / 2,706 recordings; `Validation`: 6 participants / 648 recordings; `Test`: 5 unseen participants / 486 recordings) with zero subject overlap.",
    "- **Threshold & Calibration Discipline:** All feature scalers, F1 decision thresholds, and Platt/Isotonic probability calibrators were fit strictly on `Train` / `Validation` participants before single-pass evaluation on unseen `Test` participants.",
    "",
]

experiment_files = [
    ("2. Baseline Single-Modality Results (PPG-Only — Notebook 06)", "06_baseline_ppg_results.csv"),
    ("3. Multimodal Fusion Comparison (RQ1 & RQ2 — Notebook 07)", "07_multimodal_fusion_results.csv"),
    ("4. Missing-Modality Sensor Dropout Adaptation (RQ5 — Notebook 07)", "07_missing_modality_results.csv"),
    ("5. Unsupervised Anomaly Detection (Clean-Only Training — Notebook 08)", "08_anomaly_detection_results.csv"),
    ("6. Controlled Synthetic Degradation Stress-Test (Notebook 08)", "08_synthetic_degradation_results.csv"),
    ("7. Global SHAP Feature Importance — Top 15 (RQ3 — Notebook 09)", "09_shap_feature_importance.csv"),
    ("8. Systematic Modality & Feature-Domain Ablation (RQ3 — Notebook 09)", "09_explainability_and_ablation.csv"),
    ("9. Probability Calibration & Brier/ECE Evaluation (RQ4 — Notebook 10)", "10_uncertainty_and_calibration.csv"),
    ("10. Uncertainty-Guided Selective Abstention Coverage-Risk Curve (RQ4 — Notebook 10)", "10_coverage_risk_curve.csv"),
]

for heading, fname in experiment_files:
    fpath = METRICS_DIR / fname
    sections.append(f"## {heading}")
    if fpath.exists():
        table_df = pd.read_csv(fpath)
        if fname == "09_shap_feature_importance.csv":
            table_df = table_df.head(15)
        sections.append(df_to_markdown_table(table_df))
    else:
        sections.append(f"*Pending file: `results/metrics/{fname}` (run corresponding notebook to populate).*")
    sections.append("")

sections.append("## 11. Generated Publication Figures (300 DPI)")
if FIGURES_DIR.exists():
    for png in sorted(FIGURES_DIR.glob("*.png")):
        sections.append(f"- `results/figures/{png.name}`")
sections.append("")

OUT_LOG.write_text("\n".join(sections), encoding="utf-8")
print(f"Successfully compiled all experimental tables into: {OUT_LOG}")