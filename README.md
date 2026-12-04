# CasaPulse — House Price Prediction

An end-to-end supervised regression project based on the CodeNova task brief. It includes leakage-safe feature engineering, a baseline comparison, cross-validation, evaluation plots, feature importance, and an animated Streamlit interface.

## 1. Set up the project

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Train the models

```bash
python train_model.py
```

The script tries to load California Housing. If the machine has no network access, it automatically uses a deterministic synthetic housing dataset, so the complete workflow still runs. It creates `artifacts/metrics.json`, `house_price_model.joblib`, and two charts.

## 3. Launch the animated dashboard

```bash
streamlit run app.py
```

The floating gradient orb, glass-style cards, and animated pulse are purely visual; the prediction itself uses the saved scikit-learn pipeline.

## Methodology

- Missing numeric values use median imputation; the categorical feature uses most-frequent imputation.
- Numeric features are standardized and the neighborhood category is one-hot encoded inside a `ColumnTransformer`.
- A mean `DummyRegressor` is the baseline. Ridge and Random Forest are compared on a held-out test set.
- The selected model is assessed with RMSE, MAE, R², and 5-fold cross-validation.
- Feature importance uses permutation importance on the held-out data.

## Limitations and assumptions

The public California Housing target is a median neighborhood value, not an individual appraisal. Location and income dominate the signal, and the data may not represent current local markets. The fallback data is synthetic and is intended only to keep the demo runnable offline. A production system should add time-aware validation, current local listings, uncertainty intervals, drift monitoring, and fairness review.

