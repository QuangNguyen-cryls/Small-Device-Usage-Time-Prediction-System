## Battery Time-to-Empty (TTE) ML System (non-deep-learning)

This repo implements a reproducible pipeline to predict time-to-empty (minutes) at the start of a usage session for small devices (fan, flashlight, speaker). It provides:

- Point prediction and uncertainty interval (quantile regression).
- Baseline comparison using a physics-inspired rule: remaining_mAh / avg_current.
- Device-grouped cross-validation for generalization to unseen devices.
- Robustness tests (noise, missing features, OOD temperatures).
- Explainability with SHAP.

### Dataset schema (session-level)

Required columns (one row = one session):

- `timestamp` (ISO string), `device_id` (string), `device_type` in {fan, flashlight, speaker}
- `capacity_mAh` (float), `age_months` (int), `cycles` (int)
- `soc_start_pct` (0–100), `avg_current_mA` (float), `avg_voltage_V` (float)
- `temperature_C` (float), `duration_sec` (float), `soc_end_pct` (0–100)
- `effective_capacity_mAh` (float), `remaining_mAh_start` (float)
- `time_until_empty_min` (target)
- Engineered: `current_mA_per_capacity_pct`, `duration_min` (created if missing)

For real data, supply the same fields and cite your source (telemetry, datasheet, lab tests).

### Quickstart

1) Create environment and install deps:
```bash
python -m venv .venv
.venv\\Scripts\\activate  # on Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

2) Prepare data (choose one):
   - Use existing data: `src/data/Battery.csv`
   - Generate synthetic data:
     ```bash
     python src/data/synthetic_generator.py --out data/sessions.csv --n-devices 60 --n-sessions 6000
     ```

3) Train and evaluate (grouped CV by `device_id`), export model:
   ```bash
   # Using existing data
   python scripts/train.py --data src/data/Battery.csv --artifacts artifacts/
   
   # Or using generated synthetic data
   python scripts/train.py --data data/sessions.csv --artifacts artifacts/
   ```

4) Run robustness tests and reports:
   ```bash
   # Using existing data
   python scripts/evaluate.py --data src/data/Battery.csv --artifacts artifacts/ --report reports/
   
   # Or using generated synthetic data
   python scripts/evaluate.py --data data/sessions.csv --artifacts artifacts/ --report reports/
   ```

5) Test prediction offline:
   ```bash
   # Using existing data
   python scripts/test_predict_offline.py --data src/data/Battery.csv --row 0
   
   # Or using generated synthetic data
   python scripts/test_predict_offline.py --data data/sessions.csv --row 0
   ```

6) Run Streamlit dashboard:
   ```bash
   streamlit run app_streamlit.py
   ```

7) Use the notebook in `notebooks/` for EDA and interactive demo.

### Outputs
- `artifacts/model.pkl` — main regressor (LightGBM if available, else GradientBoosting)
- `artifacts/quantiles.pkl` — quantile models for lower/upper bounds
- `artifacts/feature_config.json` — columns and scalers used
- Reports in `reports/` (metrics, breakdowns)

### Evaluation
- Metrics: MAE (primary), RMSE, R², and 90% CI coverage.
- Baseline vs model MAE delta (%).
- Group-MAE by `device_type` and by SOC bins: [0–20), [20–50), [50–100].
- Device-leave-out test.

### Notes
- This project uses only classical ML (no deep learning).
- Random seeds are set for reproducibility but minor differences can occur across platforms/versions.


