# UCI Bank Marketing Dataset Inspection Report

## Source & Attribution
- **Dataset**: Bank Marketing (`data/bank-full.csv`), UCI Machine Learning Repository (ID 222)
- **URL**: https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Citation**: S. Moro, R. Laureano, and P. Cortez (2011), *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*, ESM'2011.
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0).

## Verified Dataset Statistics
- **Total Records**: 45,211
- **Total Original Columns**: 17 (16 input attributes + target `y`)
- **Missing Values (`NaN`)**: 0
- **Exact Duplicate Rows**: 0
- **Class Distribution**: `no` = 39,922 (88.30%), `yes` = 5,289 (11.70%)

## Critical Data Leakage & Sentinel Handling Decisions
1. **Exclusion of `duration`**: `duration` records call length in seconds *after* the call completes. Including it leaks target information and makes pre-call lead scoring unrealistic. It is dropped in `BankFeatureEngineer` and never collected in pre-call lead forms.
2. **`pdays` Sentinel Discovery**: Direct inspection of `bank-full.csv` confirmed **36,954** records with `pdays = -1` (client not previously contacted) and **0** records with `pdays = 999`. `BankFeatureEngineer` handles both `-1` and `999` by creating a binary `previously_contacted` indicator and setting `pdays_clean = 0` for uncontacted leads.
3. **Stratified Splitting & Pipeline Isolation**: A stratified 80/20 train/test split (`random_state=42`) is applied before any scaling or encoding. `StandardScaler` and `OneHotEncoder` are fitted solely inside the Scikit-learn `Pipeline` on training folds.
4. **Class Imbalance**: Because positive subscriptions represent only 11.70% of records, the Random Forest uses `class_weight='balanced_subsample'`.

## Numeric Feature Ranges (Observed)
| Feature | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| `age` | 18 | 39.0 | 40.94 | 95 |
| `balance` | -8019 | 448.0 | 1362.27 | 102127 |
| `day` | 1 | 16.0 | 15.81 | 31 |
| `campaign` | 1 | 2.0 | 2.76 | 63 |
| `pdays` | -1 | -1.0 | 40.20 | 871 |
| `previous` | 0 | 0.0 | 0.58 | 275 |