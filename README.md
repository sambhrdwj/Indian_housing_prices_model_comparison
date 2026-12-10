# Indian Housing Price Prediction (Regression)

An end-to-end machine learning regression pipeline that predicts residential property prices (in INR Lakhs) across major Indian cities using structured property attributes, regex-parsed layout signals, and frequency-encoded neighborhood features.

---

## Key Highlights & Engineering Decisions

- **Leakage Prevention:** Excluded `Price_per_SQFT` and raw `Price` from the feature matrix, and fit all imputers, rare-category groupings, and percentile target caps strictly on the training split (`80/20`, `random_state=42`).
- **Regex Layout Extraction:** Parsed messy property titles (`5+ BHK`, `2 BH`, `1 R`, `3R`, `1 RK`) into clean numeric `bhk` counts, mapped `"Studio"` listings to `1` BHK with a dedicated `is_studio` indicator, and filtered out commercial `"Shop"` listings.
- **High-Cardinality Location Handling:** Grouped neighborhoods occurring fewer than 20 times in the training split into `"other"` prior to one-hot encoding (`drop_first=True`) to capture locality signal without overfitting sparse categories.
- **Handling Heavy Right-Skew & Outliers:** Applied `np.log1p` target transformation and 99th-percentile target capping (`725.00` lakhs) on `y_train` to reduce the pull of ultra-luxury/anomalous listings (up to `8,400` lakhs) while evaluating honestly against unclipped `y_test`.

---

## Model Progression & Results

All metrics are evaluated on the held-out test set in original **INR Lakhs**:

| Model / Iteration | Target & Feature Setup | MAE (Lakhs) | RMSE (Lakhs) | $R^2$ | MAPE | Within ±25% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression (Baseline) | Raw `price_lakhs`, city-level features | 58.05 | 202.69 | 0.1789 | — | — |
| Random Forest (Baseline) | Raw `price_lakhs`, city-level features | 54.21 | 206.51 | 0.1477 | — | — |
| XGBoost (Baseline) | Raw `price_lakhs`, city-level features | 52.58 | 208.14 | 0.1342 | — | — |
| Linear Regression (`log1p`) | `log1p` target + grouped `Location` | 54.43 | 207.04 | 0.1433 | — | — |
| Random Forest (`log1p`) | `log1p` target + grouped `Location` | 50.11 | 203.41 | 0.1731 | — | — |
| XGBoost (`log1p`) | `log1p` target + grouped `Location` | 48.10 | 204.78 | 0.1619 | 46.97% | 45.6% |
| **XGBoost (`log1p` + 99th Cap)** | **`log1p` target capped at 725L + `Location`** | **47.75** | **205.15** | **0.1589** | **46.17%** | **45.5%** |

### Key Takeaways from Error Analysis
- **Primary Price Drivers:** Feature importance analysis showed `city_Mumbai` (`34.9%`) and `Total_Area` (`18.9%`) account for over half of model split importance, followed by `city_Kolkata` (`7.6%`), `bhk` (`5.6%`), and `city_New Delhi` (`4.9%`).
- **MAE vs. RMSE Divergence:** Log-transforming and capping extreme training targets lowered typical prediction error (`MAE`) from `58.05` to `47.75` lakhs, while `RMSE` remained near `205` lakhs due to extreme high-value test listings (`3,500–8,400` lakhs) not captured by structural size features alone.

---

## Tech Stack
- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`

---

## Future Improvements
- Incorporate micro-market price-per-sqft priors computed strictly from training folds.
- Add interaction features such as `area_per_bhk` (`Total_Area / bhk`) and `bath_to_bhk_ratio`.
- Wrap the exported `indian_housing_price_model.joblib` artifact in a lightweight inference script or web UI.
