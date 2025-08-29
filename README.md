# Crowd Prediction

This repository contains a small script to predict potential overcrowding per zone using a time-series approach and generate alerts.

Files
- `demo_synthetic.csv`: sample dataset (timestamps, zone_id, people_count and other sensor fields).
- `crowd_prediction.py`: main script. Loads the CSV, preprocesses data, and trains per-zone forecasting models. Behavior:
	- If Prophet is installed, the script will prefer Prophet for forecasting.
	- Otherwise, if TensorFlow is installed, a small LSTM will be used when there is enough data.
	- Otherwise the script uses lag-feature LinearRegression (if available) or a persistence fallback.
	Predictions are exported to CSV and per-zone PNG plots are created.
- `crowd_predictions.csv`: generated predictions (per-zone, per-future-timestamp).
- `crowd_alerts.log`: runtime log containing alerts and info messages.
- `zone_thresholds.json`: optional file mapping `zone_id` to per-zone crowd_count thresholds (the script creates a default if missing).
- `pred_<zone>_<zone_name>.png`: per-zone forecast plots including the human-friendly zone name in the filename and plot title.

Usage
1. Create or activate a Python environment. The script was tested with Python 3.13 in the workspace virtualenv.
2. Install dependencies (if not already):

```powershell
# from workspace root (Windows PowerShell)
C:/path/to/python -m pip install pandas numpy scikit-learn matplotlib prophet tensorflow
```

3. Run the script:

```powershell
C:/path/to/python c:\Users\nbton\Desktop\ML_Ziyad\crowd_prediction.py
```

Outputs
- `crowd_predictions.csv` — CSV with columns: `zone_id`, `last_timestamp`, `pred_timestamp`, `predicted`.
- `pred_<zone>_<zone_name>.png` — PNG plots with historical data and prediction points (includes zone name in title and filename).
- `crowd_alerts.log` — logs including ALERT lines when predictions exceed per-zone thresholds.

Customization
- Edit `zone_thresholds.json` next to the script to provide per-zone thresholds. The script will use these thresholds when deciding whether to generate alerts and to annotate plots.
- Modify `DEFAULT_THRESHOLD` and `PREDICT_STEPS` variables in `crowd_prediction.py` to change the default overcrowding threshold and prediction horizon.
- The script chooses forecasting model automatically (Prophet -> LSTM -> LinearRegression -> Persistence). To force a different model, update `train_model_for_zone`.

Notes
- The script supports CSVs using either `timestamp` or `timestamp_gregorian` and `crowd_count` or `people_count` for the crowd column.
- The default `zone_thresholds.json` created by the script contains placeholder numeric thresholds; for meaningful overcrowding detection you should calibrate these to density or local capacity metrics (persons/m² converted to expected sensor counts where possible).
- This is a baseline; for production use consider careful evaluation, more advanced models, and integration with real-time streams and monitoring dashboards.
