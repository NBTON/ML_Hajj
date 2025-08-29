"""crowd_prediction.py

Simple per-zone time series forecasting and alerting for overcrowding.

This script:
- Loads `demo_synthetic.csv` (expects columns: zone_id, timestamp, crowd_count).
- Preprocesses timestamps and missing values.
- Trains a simple regression model per zone using lag features (with sklearn LinearRegression if available,
  otherwise falls back to a persistence predictor).
- Predicts N future steps and generates alerts if predicted crowd_count exceeds a threshold.
- Logs alerts to `crowd_alerts.log` and prints preventive suggestions.

The code is modular and includes basic edge-case handling.
"""

from pathlib import Path
import logging
import sys
from datetime import timedelta
from typing import Tuple

import pandas as pd
import numpy as np

# optional plotting
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    MATPLOTLIB_AVAILABLE = False

# Try optional advanced models
PROPHET_AVAILABLE = False
LSTM_AVAILABLE = False
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    try:
        # older package name
        from fbprophet import Prophet
        PROPHET_AVAILABLE = True
    except Exception:
        PROPHET_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    LSTM_AVAILABLE = True
except Exception:
    LSTM_AVAILABLE = False

# Try to import sklearn, but provide a fallback model if it's not available.
try:
    from sklearn.linear_model import LinearRegression
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


LOG_FILE = Path(__file__).with_name('crowd_alerts.log')
CSV_FILE = Path(__file__).with_name('demo_synthetic.csv')

DEFAULT_THRESHOLD = 100
PREDICT_STEPS = 6  # number of future time steps to predict


def setup_logging():
    logger = logging.getLogger('crowd_alerts')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    fh = logging.FileHandler(LOG_FILE, encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


class PersistenceModel:
    """Fallback model: predicts the last observed value (or mean) for future steps."""

    def __init__(self, last_value):
        self.last_value = float(last_value) if last_value is not None else 0.0

    def predict(self, X):
        # X is ignored; return last_value repeated
        n = len(X)
        return np.full(n, self.last_value, dtype=float)


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load CSV and ensure required columns exist and timestamp parsed.

    Accepts files that use `timestamp_gregorian` or `timestamp`, and
    `people_count` or `crowd_count` as crowd column names.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    cols = set(df.columns)
    # determine timestamp column
    if 'timestamp' in cols:
        ts_col = 'timestamp'
    elif 'timestamp_gregorian' in cols:
        ts_col = 'timestamp_gregorian'
    else:
        raise ValueError(f"CSV must contain a timestamp column (timestamp or timestamp_gregorian). Found: {list(df.columns)}")

    # determine crowd count column
    if 'crowd_count' in cols:
        crowd_col = 'crowd_count'
    elif 'people_count' in cols:
        crowd_col = 'people_count'
    else:
        raise ValueError(f"CSV must contain a crowd count column (crowd_count or people_count). Found: {list(df.columns)}")

    # parse timestamp
    df['timestamp'] = pd.to_datetime(df[ts_col], errors='coerce')
    # drop rows with invalid timestamps
    df = df.dropna(subset=['timestamp'])

    # ensure numeric crowd_count
    df['crowd_count'] = pd.to_numeric(df[crowd_col], errors='coerce')

    # sort
    df = df.sort_values(['zone_id', 'timestamp']).reset_index(drop=True)
    return df


def preprocess_zone(df_zone: pd.DataFrame) -> pd.DataFrame:
    """Handle missing data for a single zone and reindex to a regular frequency if possible.

    Returns a dataframe indexed by timestamp with a cleaned 'crowd_count' column.
    """
    df = df_zone.copy()
    df = df.set_index('timestamp')

    # If timestamps are too sparse or irregular, we'll avoid forcing a frequency.
    if len(df) < 3:
        # Not enough data to do much; just forward-fill/back-fill
        df['crowd_count'] = df['crowd_count'].fillna(method='ffill').fillna(method='bfill').fillna(0)
        return df

    # compute median delta; if it's reasonable (hourly, minutely, etc.) try to reindex
    deltas = df.index.to_series().diff().dropna().dt.total_seconds().abs()
    median_delta = deltas.median()

    if np.isfinite(median_delta) and median_delta > 0:
        # build a regular index at median_delta frequency (in seconds)
        freq = f"{int(median_delta)}S"
        try:
            new_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq=pd.to_timedelta(median_delta, unit='s'))
            df = df.reindex(new_index)
        except Exception:
            # If reindexing fails, just keep the original index
            pass

    # fill missing crowd_count values: linear interpolation then ffill/backfill
    df['crowd_count'] = df['crowd_count'].interpolate(method='time').fillna(method='ffill').fillna(method='bfill').fillna(0)
    return df


def make_lag_features(series: pd.Series, nlags=3) -> Tuple[np.ndarray, np.ndarray]:
    """Create lag features for supervised learning from a series.

    Returns X, y where X has nlags columns for t-1..t-nlags and y is the current value.
    """
    values = series.values
    n = len(values)
    if n <= nlags:
        return np.empty((0, nlags)), np.empty((0,))

    X = np.zeros((n - nlags, nlags))
    y = np.zeros(n - nlags)
    for i in range(n - nlags):
        X[i, :] = values[i:i + nlags][::-1]  # latest lag first
        y[i] = values[i + nlags]
    return X, y


def train_model_for_zone(df_zone_cleaned: pd.DataFrame, nlags=3):
    """Train a per-zone model. If sklearn is unavailable or data is small, return a persistence model."""
    series = df_zone_cleaned['crowd_count']
    last_value = series.iloc[-1] if len(series) > 0 else 0.0

    # If Prophet available, build a Prophet model
    if PROPHET_AVAILABLE and len(series) >= 10:
        try:
            dfp = pd.DataFrame({'ds': series.index, 'y': series.values})
            m = Prophet()
            m.fit(dfp)
            return ('prophet', m)
        except Exception:
            pass

    # If LSTM available and enough data, build a small LSTM model
    if LSTM_AVAILABLE and len(series) >= 20:
        try:
            # prepare supervised data
            X, y = make_lag_features(series, nlags=nlags)
            # scale small - we'll just reshape
            X3 = X.reshape((X.shape[0], X.shape[1], 1)).astype(np.float32)
            model = Sequential()
            model.add(LSTM(32, input_shape=(X3.shape[1], X3.shape[2])))
            model.add(Dense(1))
            model.compile(optimizer='adam', loss='mse')
            model.fit(X3, y, epochs=10, batch_size=16, verbose=0)
            return ('lstm', model, nlags)
        except Exception:
            pass

    # fallback to lag-based linear regression or persistence
    X, y = make_lag_features(series, nlags=nlags)
    if X.shape[0] == 0:
        return PersistenceModel(last_value)

    if SKLEARN_AVAILABLE:
        try:
            model = LinearRegression()
            model.fit(X, y)
            return model
        except Exception:
            return PersistenceModel(last_value)
    else:
        return PersistenceModel(last_value)


def iterative_forecast(model, recent_series: pd.Series, steps=6, nlags=3, future_timestamps=None):
    """Generate forecasts for `steps` steps using the supplied model.

    Supports:
    - Prophet model returned as ('prophet', model)
    - LSTM model returned as ('lstm', model, nlags)
    - scikit-learn or PersistenceModel with iterative lag-based prediction

    If Prophet is used, `future_timestamps` must be provided.
    """
    # Prophet path
    if isinstance(model, tuple) and model[0] == 'prophet':
        if future_timestamps is None:
            raise ValueError('future_timestamps required for Prophet forecasting')
        m = model[1]
        df_future = pd.DataFrame({'ds': pd.to_datetime(future_timestamps)})
        pred_df = m.predict(df_future)
        # prophet uses 'yhat' column
        return pred_df['yhat'].values

    # LSTM path
    if isinstance(model, tuple) and model[0] == 'lstm':
        _, lstm_model, model_nlags = model
        buffer = list(recent_series.values[-model_nlags:]) if len(recent_series) >= model_nlags else list(recent_series.values) + [recent_series.values[-1]] * (model_nlags - len(recent_series))
        preds = []
        for _ in range(steps):
            X_in = np.array(buffer[-model_nlags:][::-1]).reshape(1, model_nlags, 1).astype(np.float32)
            try:
                p = float(lstm_model.predict(X_in, verbose=0)[0][0])
            except Exception:
                p = float(buffer[-1])
            p = max(0.0, p)
            preds.append(p)
            buffer.append(p)
        return np.array(preds)

    # Default/sklearn/persistence path (use iterative lag features)
    preds = []
    buffer = list(recent_series.values[-nlags:]) if len(recent_series) >= nlags else list(recent_series.values) + [recent_series.values[-1]] * (nlags - len(recent_series))

    for _ in range(steps):
        X_in = np.array(buffer[-nlags:][::-1]).reshape(1, -1)  # shape (1, nlags)
        try:
            p = float(model.predict(X_in)[0])
        except Exception:
            try:
                p = float(model.predict(np.zeros((1, nlags)))[0])
            except Exception:
                p = float(buffer[-1])

        p = max(0.0, p)
        preds.append(p)
        buffer.append(p)

    return np.array(preds)


def plot_predictions(zone_id: str, zone_name: str, df_zone_clean: pd.DataFrame, future_timestamps, preds, threshold_override=None):
    """Plot historical series and predicted points to a PNG file per zone, include zone name and threshold."""
    threshold = threshold_override if threshold_override is not None else DEFAULT_THRESHOLD
    plt.figure(figsize=(8, 4))
    ts = df_zone_clean.index
    plt.plot(ts, df_zone_clean['crowd_count'].values, label='historical')
    plt.plot(future_timestamps, preds, marker='o', linestyle='--', color='red', label='predicted')
    plt.axhline(threshold, color='orange', linestyle=':', label=f'threshold={threshold}')
    plt.title(f'Zone {zone_id} — {zone_name} crowd_count forecast')
    plt.xlabel('timestamp')
    plt.ylabel('crowd_count')
    plt.legend()
    plt.tight_layout()
    # sanitize zone_name for filename
    safe_name = ''.join(c if c.isalnum() else '_' for c in str(zone_name))[:50]
    out = Path(__file__).with_name(f'pred_{zone_id}_{safe_name}.png')
    plt.savefig(out)
    plt.close()


def load_zone_thresholds(path: Path = None):
    """Load per-zone thresholds from JSON file next to the script. Returns dict zone_id->threshold.

    If the file doesn't exist, create a sensible default file using common zone ids.
    """
    import json
    if path is None:
        path = Path(__file__).with_name('zone_thresholds.json')
    if not path.exists():
        # create default thresholds (values are crowd_count equivalents — users should calibrate)
        default = {
            # mapping zone_id to crowd_count threshold (example numbers)
            "Z1": 100,  # Grand Mosque area (example)
            "Z2": 90,   # Mina
            "Z3": 85    # Arafat
        }
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(default, f, indent=2)
        except Exception:
            return default
        return default
    else:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data
        except Exception:
            return {}


def export_predictions_csv(prediction_records, out_path: Path = None):
    """Export prediction_records list of dicts to CSV."""
    if out_path is None:
        out_path = Path(__file__).with_name('crowd_predictions.csv')
    if not prediction_records:
        # write empty CSV with headers
        df_out = pd.DataFrame(columns=['zone_id', 'last_timestamp', 'pred_timestamp', 'predicted'])
    else:
        df_out = pd.DataFrame(prediction_records)
    # ensure timestamps are strings
    df_out['last_timestamp'] = pd.to_datetime(df_out['last_timestamp'])
    df_out['pred_timestamp'] = pd.to_datetime(df_out['pred_timestamp'])
    df_out.to_csv(out_path, index=False)
    return out_path


def generate_alerts_for_zone(zone_id, timestamps, predictions, threshold, logger):
    """Check predictions against threshold and log/print alerts with suggestions."""
    alerts = []
    for ts, pred in zip(timestamps, predictions):
        if pred > threshold:
            msg = (f"ALERT: zone {zone_id} predicted crowd_count={pred:.1f} at {ts} exceeds threshold={threshold}. "
                   f"Suggestion: deploy signages, redirect traffic, open alternate gates.")
            logger.warning(msg)
            alerts.append({'zone_id': zone_id, 'timestamp': ts, 'predicted': pred, 'message': msg})
    return alerts


def predict_and_alert(df: pd.DataFrame, threshold=DEFAULT_THRESHOLD, steps=PREDICT_STEPS, nlags=3):
    """Run predictions per zone, generate alerts, return alerts and prediction records.

    Returns a tuple: (alerts_list, predictions_records)
    predictions_records is a list of dicts: {zone_id, last_timestamp, pred_timestamp, predicted}
    """
    logger = setup_logging()
    zones = sorted(df['zone_id'].unique())
    all_alerts = []
    prediction_records = []

    # load per-zone thresholds if available
    thresholds = load_zone_thresholds()

    for zone in zones:
        # include zone_name if present
        cols = ['timestamp', 'crowd_count']
        if 'zone_name' in df.columns:
            cols.append('zone_name')
        df_zone = df[df['zone_id'] == zone][cols]
        if df_zone.empty:
            logger.info(f"No data for zone {zone}; skipping.")
            continue

        df_zone_clean = preprocess_zone(df_zone)
        model = train_model_for_zone(df_zone_clean, nlags=nlags)

        # determine future timestamps: use median delta if available, otherwise hourly
        idx = df_zone_clean.index
        if len(idx) >= 2:
            median_delta = int(idx.to_series().diff().dropna().dt.total_seconds().median())
            if not np.isfinite(median_delta) or median_delta <= 0:
                median_delta = 3600
        else:
            median_delta = 3600

        last_ts = idx.max()
        future_timestamps = [last_ts + timedelta(seconds=median_delta * (i + 1)) for i in range(steps)]

        # produce predictions (Prophet needs future_timestamps passed)
        try:
            preds = iterative_forecast(model, df_zone_clean['crowd_count'], steps=steps, nlags=nlags, future_timestamps=future_timestamps)
        except TypeError:
            preds = iterative_forecast(model, df_zone_clean['crowd_count'], steps=steps, nlags=nlags)

        # use per-zone threshold if provided
        zone_threshold = thresholds.get(zone, threshold)
        alerts = generate_alerts_for_zone(zone, future_timestamps, preds, zone_threshold, logger)
        all_alerts.extend(alerts)

        # Log summary
        logger.info(f"Zone {zone}: predictions for next {steps} steps: {[float(x) for x in preds]}")

        # collect predictions for CSV/export
        for ts, p in zip(future_timestamps, preds):
            prediction_records.append({'zone_id': zone, 'last_timestamp': last_ts, 'pred_timestamp': ts, 'predicted': float(p)})

        # generate plot per zone if possible
        try:
            zone_name = df_zone['zone_name'].iloc[-1] if 'zone_name' in df_zone.columns else zone
            if MATPLOTLIB_AVAILABLE:
                plot_predictions(zone, zone_name, df_zone_clean, future_timestamps, preds, threshold_override=thresholds.get(zone))
            else:
                logger.info(f"matplotlib not available; skipping plot for zone {zone}.")
        except Exception as e:
            logger.info(f"Failed generating plot for zone {zone}: {e}")

    if not all_alerts:
        logger.info("No overcrowding predicted in the next steps for any zone.")

    # export predictions CSV
    try:
        export_predictions_csv(prediction_records)
        logger.info("Exported predictions to crowd_predictions.csv")
    except Exception as e:
        logger.info(f"Failed to export predictions CSV: {e}")

    return all_alerts, prediction_records


def main():
    try:
        df = load_data(CSV_FILE)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)

    # Run prediction and alerting
    alerts = predict_and_alert(df)

    # Simple summary to stdout
    if alerts:
        print(f"Generated {len(alerts)} alerts. See {LOG_FILE} for details.")
    else:
        print("No alerts generated.")


if __name__ == '__main__':
    main()
