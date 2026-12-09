# SIGNALSENTRY AI — Consolidated Experimental Log & Research Results
*Generated automatically on 2026-12-08 01:57 from `results/metrics/`.*

## 1. Dataset & Experimental Protocol Summary
- **Dataset:** BUT PPG Database v2.0.0 (PhysioNet) — 3,840 complete three-modality recordings (`PPG` @ 30 Hz, `ECG` @ 1,000 Hz, `ACC` @ 100 Hz) across 38 participants (`112`–`149`), segmented into 11,520 overlapping 5-second windows (50% overlap).
- **Leakage Prevention:** Strict participant-wise split (`Train`: 27 participants / 2,706 recordings; `Validation`: 6 participants / 648 recordings; `Test`: 5 unseen participants / 486 recordings) with zero subject overlap.
- **Threshold & Calibration Discipline:** All feature scalers, F1 decision thresholds, and Platt/Isotonic probability calibrators were fit strictly on `Train` / `Validation` participants before single-pass evaluation on unseen `Test` participants.

## 2. Baseline Single-Modality Results (PPG-Only — Notebook 06)
| Modality | Level | Model | Threshold | Accuracy | Precision | Recall | F1_Score | AUROC | AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPG-only | Window (5s) | Logistic Regression | 0.6700 | 0.8388 | 0.6425 | 0.4524 | 0.5309 | 0.8157 | 0.5591 |
| PPG-only | Recording (10s) | Logistic Regression | 0.6700 | 0.8560 | 0.7593 | 0.4184 | 0.5395 | 0.8668 | 0.6432 |
| PPG-only | Window (5s) | SVM (RBF Kernel) | 0.2400 | 0.8272 | 0.5597 | 0.6701 | 0.6099 | 0.8407 | 0.5691 |
| PPG-only | Recording (10s) | SVM (RBF Kernel) | 0.2400 | 0.8621 | 0.6260 | 0.7857 | 0.6968 | 0.8918 | 0.6568 |
| PPG-only | Window (5s) | Random Forest | 0.4400 | 0.8272 | 0.5544 | 0.7279 | 0.6294 | 0.8600 | 0.6006 |
| PPG-only | Recording (10s) | Random Forest | 0.4400 | 0.8621 | 0.6202 | 0.8163 | 0.7048 | 0.9031 | 0.6844 |
| PPG-only | Window (5s) | Gradient Boosting | 0.4800 | 0.8333 | 0.5673 | 0.7313 | 0.6389 | 0.8665 | 0.6069 |
| PPG-only | Recording (10s) | Gradient Boosting | 0.4800 | 0.8765 | 0.6532 | 0.8265 | 0.7297 | 0.9106 | 0.6962 |

## 3. Multimodal Fusion Comparison (RQ1 & RQ2 — Notebook 07)
| Modality | Model | Threshold | Accuracy | Precision | Recall | F1_Score | AUROC | AUROC_95CI | AUPRC | AUPRC_95CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPG-only | Logistic Regression | 0.6700 | 0.8560 | 0.7593 | 0.4184 | 0.5395 | 0.8668 | [0.824, 0.908] | 0.6432 | [0.540, 0.750] |
| PPG-only | Random Forest | 0.4400 | 0.8621 | 0.6202 | 0.8163 | 0.7048 | 0.9031 | [0.867, 0.938] | 0.6844 | [0.586, 0.789] |
| PPG-only | Gradient Boosting | 0.4800 | 0.8765 | 0.6532 | 0.8265 | 0.7297 | 0.9106 | [0.878, 0.941] | 0.6962 | [0.595, 0.797] |
| PPG + ACC | Logistic Regression | 0.6200 | 0.8601 | 0.7083 | 0.5204 | 0.6000 | 0.8740 | [0.833, 0.913] | 0.6558 | [0.552, 0.767] |
| PPG + ACC | Random Forest | 0.4400 | 0.8498 | 0.5984 | 0.7755 | 0.6756 | 0.9014 | [0.867, 0.934] | 0.6599 | [0.564, 0.772] |
| PPG + ACC | Gradient Boosting | 0.5900 | 0.8724 | 0.7093 | 0.6224 | 0.6630 | 0.9032 | [0.871, 0.932] | 0.6543 | [0.555, 0.764] |
| PPG + ECG + ACC | Logistic Regression | 0.6300 | 0.8683 | 0.7179 | 0.5714 | 0.6364 | 0.8747 | [0.830, 0.915] | 0.6906 | [0.589, 0.793] |
| PPG + ECG + ACC | Random Forest | 0.3700 | 0.7922 | 0.4910 | 0.8367 | 0.6189 | 0.9016 | [0.869, 0.932] | 0.6739 | [0.573, 0.784] |
| PPG + ECG + ACC | Gradient Boosting | 0.4100 | 0.7963 | 0.4969 | 0.8265 | 0.6207 | 0.8905 | [0.854, 0.923] | 0.6242 | [0.525, 0.737] |

## 4. Missing-Modality Sensor Dropout Adaptation (RQ5 — Notebook 07)
| Scenario | Strategy | F1_Score | AUROC | AUPRC |
| --- | --- | --- | --- | --- |
| Full Sensors (PPG+ECG+ACC) | Naive Zero-Fill (Standard Model) | 0.6364 | 0.8747 | 0.6906 |
| Full Sensors (PPG+ECG+ACC) | Modality-Dropout Adaptive Model | 0.6920 | 0.8986 | 0.6695 |
| ECG Missing (PPG+ACC) | Naive Zero-Fill (Standard Model) | 0.5714 | 0.8718 | 0.6493 |
| ECG Missing (PPG+ACC) | Modality-Dropout Adaptive Model | 0.6949 | 0.8997 | 0.6704 |
| ACC & ECG Missing (PPG-only) | Naive Zero-Fill (Standard Model) | 0.5361 | 0.8632 | 0.6360 |
| ACC & ECG Missing (PPG-only) | Modality-Dropout Adaptive Model | 0.6888 | 0.8997 | 0.6800 |

## 5. Unsupervised Anomaly Detection (Clean-Only Training — Notebook 08)
| Modality | Detector | Anomaly_F1 | Anomaly_AUROC | Anomaly_AUPRC |
| --- | --- | --- | --- | --- |
| PPG-only | Isolation Forest | 0.8991 | 0.8048 | 0.9255 |
| PPG-only | One-Class SVM | 0.8860 | 0.7093 | 0.8946 |
| PPG-only | Bottleneck Autoencoder | 0.8917 | 0.7773 | 0.9077 |
| PPG + ACC | Isolation Forest | 0.8994 | 0.7956 | 0.9318 |
| PPG + ACC | One-Class SVM | 0.8843 | 0.6827 | 0.8908 |
| PPG + ACC | Bottleneck Autoencoder | 0.8891 | 0.7641 | 0.9131 |
| PPG + ECG + ACC | Isolation Forest | 0.8884 | 0.7882 | 0.9323 |
| PPG + ECG + ACC | One-Class SVM | 0.8768 | 0.6430 | 0.8792 |
| PPG + ECG + ACC | Bottleneck Autoencoder | 0.8811 | 0.7419 | 0.9088 |

## 6. Controlled Synthetic Degradation Stress-Test (Notebook 08)
| Controlled_Artifact | Windows_Tested | Mean_AE_Recon_Error | Unsupervised_AE_Caught_% | Supervised_PPG+ACC_Caught_% |
| --- | --- | --- | --- | --- |
| Gaussian Sensor Noise | 180.0000 | 1.7591 | 100.0000 | 100.0000 |
| Baseline Wander | 180.0000 | 1.0885 | 97.7800 | 52.2200 |
| Motion Burst Artifact | 180.0000 | 14.6436 | 100.0000 | 21.6700 |
| Flatline / Saturation | 180.0000 | 0.8903 | 99.4400 | 93.3300 |

## 7. Global SHAP Feature Importance — Top 15 (RQ3 — Notebook 09)
| Feature | Modality | Mean_Abs_SHAP | Mean_SHAP_Good1 | Mean_SHAP_Poor0 | Importance_Share_% |
| --- | --- | --- | --- | --- | --- |
| ppg_dom_freq | PPG | 0.0680 | 0.0297 | -0.0360 | 15.1700 |
| ppg_ibi_cv | PPG | 0.0389 | -0.0018 | -0.0246 | 8.6800 |
| ppg_autocorr_peak | PPG | 0.0370 | 0.0271 | -0.0184 | 8.2600 |
| ppg_snr_db | PPG | 0.0243 | 0.0081 | -0.0111 | 5.4200 |
| ppg_peak_prominence | PPG | 0.0242 | 0.0091 | -0.0116 | 5.4000 |
| ppg_cardiac_rel_power | PPG | 0.0222 | 0.0075 | -0.0104 | 4.9600 |
| ppg_ptp | PPG | 0.0180 | 0.0109 | -0.0089 | 4.0200 |
| ppg_spec_entropy | PPG | 0.0171 | 0.0017 | -0.0064 | 3.8200 |
| ppg_peak_count | PPG | 0.0150 | 0.0022 | -0.0061 | 3.3400 |
| ppg_est_hr_bpm | PPG | 0.0143 | 0.0017 | -0.0056 | 3.1800 |
| ecg_kurtosis | ECG | 0.0138 | -0.0164 | -0.0098 | 3.0700 |
| ppg_rms | PPG | 0.0132 | 0.0086 | -0.0050 | 2.9400 |
| ppg_cardiac_power | PPG | 0.0128 | 0.0078 | -0.0044 | 2.8400 |
| ppg_std | PPG | 0.0126 | 0.0077 | -0.0055 | 2.8100 |
| ecg_skewness | ECG | 0.0110 | -0.0067 | -0.0039 | 2.4600 |

## 8. Systematic Modality & Feature-Domain Ablation (RQ3 — Notebook 09)
| Experiment | Num_Features | Test_F1 | Test_AUROC | Test_AUPRC | Delta_AUPRC | Delta_AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| Full Model (All 38 Features) | 38.0000 | 0.6189 | 0.9016 | 0.6739 | 0.0000 | 0.0000 |
| Ablate ECG (Keep PPG + ACC) | 29.0000 | 0.6756 | 0.9014 | 0.6599 | -0.0140 | -0.0002 |
| Ablate ACC (Keep PPG + ECG) | 26.0000 | 0.6473 | 0.8945 | 0.6770 | 0.0031 | -0.0071 |
| Ablate ACC & ECG (PPG-Only) | 17.0000 | 0.7048 | 0.9031 | 0.6844 | 0.0106 | 0.0015 |
| Ablate PPG (ACC + ECG Only) | 19.0000 | 0.3573 | 0.6589 | 0.3472 | -0.3267 | -0.2427 |
| Ablate Spectral Features | 27.0000 | 0.6486 | 0.8869 | 0.6520 | -0.0218 | -0.0147 |
| Ablate Morphological/Peak Features | 30.0000 | 0.6497 | 0.8839 | 0.6896 | 0.0158 | -0.0177 |
| Ablate Statistical/Amplitude Features | 21.0000 | 0.6942 | 0.9060 | 0.6786 | 0.0047 | 0.0044 |

## 9. Probability Calibration & Brier/ECE Evaluation (RQ4 — Notebook 10)
| Modality | Calibration | Threshold | Brier_Score | ECE_10bin | Test_F1 | Test_AUROC | Test_AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPG + ACC (Wearable) | Uncalibrated Ensemble | 0.4100 | 0.1198 | 0.1581 | 0.7059 | 0.9022 | 0.6597 |
| PPG + ACC (Wearable) | Platt (Sigmoid) Calibrated | 0.2600 | 0.0959 | 0.0613 | 0.7059 | 0.9022 | 0.6597 |
| PPG + ACC (Wearable) | Isotonic Calibrated | 0.2700 | 0.0920 | 0.0254 | 0.7000 | 0.9019 | 0.6539 |
| PPG + ECG + ACC (Full) | Uncalibrated Ensemble | 0.3600 | 0.1174 | 0.1535 | 0.6891 | 0.8991 | 0.6468 |
| PPG + ECG + ACC (Full) | Platt (Sigmoid) Calibrated | 0.3200 | 0.0972 | 0.0461 | 0.7009 | 0.8991 | 0.6468 |
| PPG + ECG + ACC (Full) | Isotonic Calibrated | 0.2700 | 0.0976 | 0.0442 | 0.6862 | 0.8996 | 0.6540 |

## 10. Uncertainty-Guided Selective Abstention Coverage-Risk Curve (RQ4 — Notebook 10)
| Modality | Coverage_% | Abstained_% | Accepted_Recordings | Selective_Error_Rate_% | Selective_Accuracy_% | Selective_F1 | Selective_AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPG + ACC (Wearable) | 100.0000 | 0.0000 | 486.0000 | 13.3700 | 86.6300 | 0.7059 | 0.9022 |
| PPG + ACC (Wearable) | 95.0000 | 5.0000 | 462.0000 | 11.9000 | 88.1000 | 0.6995 | 0.9030 |
| PPG + ACC (Wearable) | 90.0000 | 10.0000 | 437.0000 | 10.3000 | 89.7000 | 0.6853 | 0.8998 |
| PPG + ACC (Wearable) | 85.0000 | 15.0000 | 413.0000 | 7.9900 | 92.0100 | 0.6972 | 0.8983 |
| PPG + ACC (Wearable) | 80.0000 | 20.0000 | 389.0000 | 7.2000 | 92.8000 | 0.6667 | 0.8923 |
| PPG + ACC (Wearable) | 75.0000 | 25.0000 | 364.0000 | 6.5900 | 93.4100 | 0.6129 | 0.8726 |
| PPG + ACC (Wearable) | 70.0000 | 30.0000 | 340.0000 | 5.5900 | 94.4100 | 0.6545 | 0.8828 |
| PPG + ACC (Wearable) | 60.0000 | 40.0000 | 292.0000 | 3.7700 | 96.2300 | 0.7027 | 0.8654 |
| PPG + ACC (Wearable) | 50.0000 | 50.0000 | 243.0000 | 3.2900 | 96.7100 | 0.6923 | 0.8593 |
| PPG + ECG + ACC (Full) | 100.0000 | 0.0000 | 486.0000 | 13.1700 | 86.8300 | 0.7009 | 0.8991 |
| PPG + ECG + ACC (Full) | 95.0000 | 5.0000 | 462.0000 | 11.6900 | 88.3100 | 0.6932 | 0.8999 |
| PPG + ECG + ACC (Full) | 90.0000 | 10.0000 | 437.0000 | 9.6100 | 90.3900 | 0.6957 | 0.8993 |
| PPG + ECG + ACC (Full) | 85.0000 | 15.0000 | 413.0000 | 7.9900 | 92.0100 | 0.6972 | 0.8957 |
| PPG + ECG + ACC (Full) | 80.0000 | 20.0000 | 389.0000 | 6.9400 | 93.0600 | 0.7216 | 0.8958 |
| PPG + ECG + ACC (Full) | 75.0000 | 25.0000 | 364.0000 | 7.1400 | 92.8600 | 0.6977 | 0.9013 |
| PPG + ECG + ACC (Full) | 70.0000 | 30.0000 | 340.0000 | 7.3500 | 92.6500 | 0.6835 | 0.9119 |
| PPG + ECG + ACC (Full) | 60.0000 | 40.0000 | 292.0000 | 5.1400 | 94.8600 | 0.6939 | 0.8997 |
| PPG + ECG + ACC (Full) | 50.0000 | 50.0000 | 243.0000 | 4.5300 | 95.4700 | 0.6667 | 0.8973 |

## 11. Generated Publication Figures (300 DPI)
- `results/figures/03_frequency_spectrum_comparison.png`
- `results/figures/03_time_domain_good_vs_poor.png`
- `results/figures/04_preprocessing_before_after.png`
- `results/figures/05_feature_distributions.png`
- `results/figures/06_baseline_roc_pr.png`
- `results/figures/07_multimodal_and_missing_modality.png`
- `results/figures/08_anomaly_and_synthetic_degradation.png`
- `results/figures/09_shap_and_ablation.png`
- `results/figures/10_calibration_and_abstention.png`
