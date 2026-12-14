# LeadPilot AI — Random Forest Model Evaluation Report

- **Model Version**: `rf-bank-v1.0`
- **Trained At (UTC)**: `2026-12-14T13:52:35.940359+00:00`
- **Training Samples**: 36,168 | **Held-Out Test Samples**: 9,043
- **Input Features Used**: 15 pre-call features (`duration` excluded)

## Cross-Validation Threshold & Validation Analysis (Training Set Only)
- Threshold calibration and out-of-fold validation were performed via **5-fold Stratified CV on the 80% training split** (the 20% test set remained untouched).
- **CV Out-of-Fold ROC-AUC**: `0.793`
- **CV Out-of-Fold PR-AUC**: `0.438`
- **CV Optimal F1 Threshold**: `0.511` (CV F1 = `0.4724`)
- **Operational Priority Tiers**: `Low` (< 0.35), `Medium` (0.35 – 0.65), `High` (>= 0.65)

## Held-Out Test Set Performance (At Operational Decision Threshold = 0.5)
- **Accuracy**: `0.859`
- **Precision (Positive Class `yes`)**: `0.4204`
- **Recall (Positive Class `yes`)**: `0.5416`
- **F1-Score (Positive Class `yes`)**: `0.4734`
- **ROC-AUC**: `0.8029`
- **Precision-Recall AUC (Average Precision)**: `0.4519`

### Confusion Matrix (Held-Out Test Set)
| | Predicted No (0) | Predicted Yes (1) |
|---|---:|---:|
| **Actual No (0)** | 7,195 (TN) | 790 (FP) |
| **Actual Yes (1)** | 485 (FN) | 573 (TP) |

### Priority Tier Conversion Lift (Held-Out Test Set)
| Priority Tier | Lead Count | Share (%) | Actual Positive Outcomes | Observed Conversion Rate (%) |
|---|---:|---:|---:|---:|
| **High** | 738 | 8.16% | 406 | 55.01% |
| **Medium** | 2,206 | 24.39% | 372 | 16.86% |
| **Low** | 6,099 | 67.44% | 280 | 4.59% |

## Top Pre-Call Drivers (Held-Out Permutation Importance, ROC-AUC)
| Rank | Feature | Mean Importance | Std Dev |
|---:|---|---:|---:|
| 1 | Contact Channel (`contact`) | 0.06703 | 0.00321 |
| 2 | Last Contact Month (`month`) | 0.05692 | 0.00433 |
| 3 | Last Contact Day of Month (`day`) | 0.01544 | 0.00196 |
| 4 | Housing Loan (`housing`) | 0.01452 | 0.00145 |
| 5 | Previous Campaign Outcome (`poutcome`) | 0.01151 | 0.00202 |
| 6 | Days Since Previous Contact (-1 or 999 = Never) (`pdays`) | 0.00872 | 0.00171 |
| 7 | Contacts in Current Campaign (`campaign`) | 0.00766 | 0.00169 |
| 8 | Average Yearly Balance (EUR) (`balance`) | 0.00710 | 0.00185 |
| 9 | Marital Status (`marital`) | 0.00638 | 0.00199 |
| 10 | Personal Loan (`loan`) | 0.00587 | 0.00134 |

## Scope & Limitations
- The model predicts term-deposit subscription on the UCI Portuguese Bank Marketing dataset as a proxy for marketing campaign conversion.
- Predictions represent statistical probabilities, not guaranteed conversions, and have not been validated across unrelated industries without domain retraining.