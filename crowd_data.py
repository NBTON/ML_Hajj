"""Synthetic Hajj-zone minute-level dataset generator.

Generates one-minute interval records with Hijri dates, zone metadata,
and smooth, explainable time series for weather and people counts.

Date format used: YYYY-MM-DD (Hijri) HH:MM:SS
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import random
from typing import List

import numpy as np
import pandas as pd

# convertdate is used to convert Gregorian -> Islamic (Hijri)
import convertdate.islamic as islamic


@dataclass
class Zone:
    id: str
    name: str
    lat: float
    lon: float


def gregorian_to_hijri(dt: datetime) -> str:
    """Return Hijri date string YYYY-MM-DD (Hijri) for a datetime.

    We append the time so each record has an exact timestamp.
    Format returned: "YYYY-MM-DD (Hijri) HH:MM:SS"
    """
    y, m, d = islamic.from_gregorian(dt.year, dt.month, dt.day)
    return f"{y:04d}-{m:02d}-{d:02d} (Hijri) {dt.strftime('%H:%M:%S')}"


def _limit_steps(series: np.ndarray, max_step: float) -> np.ndarray:
    """Ensure consecutive differences do not exceed max_step by clipping.

    This enforces smooth, explainable transitions between consecutive records.
    """
    diffs = np.diff(series, prepend=series[0])
    too_big = np.abs(diffs) > max_step
    if not np.any(too_big):
        return series

    # clip diffs and rebuild series
    diffs = np.clip(diffs, -max_step, max_step)
    return np.cumsum(diffs)


def generate_zone_timeseries(
    zone: Zone,
    start: datetime,
    end: datetime,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate minute-by-minute synthetic records for a single zone.

    - start/end are naive datetimes representing the Gregorian timespan.
    - Records include Hijri timestamp strings and zone metadata.
    - All numeric series are smooth; abrupt changes are clipped.
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    index = pd.date_range(start=start, end=end, freq="T", inclusive="left")
    n = len(index)

    # Base values influenced slightly by latitude (simple heuristic)
    base_temp = 35.0 - (zone.lat - 21.4) * 0.1  # Mecca lat ~21.4
    temp_amp = 6.0  # daily amplitude

    hours = np.array([t.hour + t.minute / 60.0 for t in index])

    # Diurnal temperature cycle + small random walk for smooth variability
    temp = (
        base_temp
        + temp_amp * np.sin(2 * math.pi * (hours - 14) / 24)
        + np.cumsum(np.random.normal(scale=0.03, size=n))
    )
    temp = _limit_steps(temp, max_step=0.5)

    # Humidity inversely related to temperature with smoother noise
    hum_base = 40.0
    humidity = hum_base - (temp - base_temp) * 1.5 + np.random.normal(scale=0.5, size=n)
    humidity = np.clip(humidity, 5.0, 100.0)
    humidity = _limit_steps(humidity, max_step=2.0)

    # Wind speed small variations
    wind = 3.0 + 1.5 * np.sin(2 * math.pi * (hours + 3) / 24) + np.random.normal(scale=0.2, size=n)
    wind = np.clip(wind, 0.0, 25.0)
    wind = _limit_steps(wind, max_step=0.5)

    # People count: diurnal pattern (more people midday/evening) + smooth random walk
    base_people = 100.0 + max(0, (zone.lat - 21.4)) * 10
    people_curve = (
        base_people
        + 800 * np.exp(-0.5 * ((hours - 12) / 3.5) ** 2)
        + 400 * np.exp(-0.5 * ((hours - 20) / 2.0) ** 2)
    )
    people = people_curve + np.cumsum(np.random.normal(scale=2.0, size=n))
    people = np.clip(people, 0, None)
    people = _limit_steps(people, max_step=20.0)  # at most 20 people change per minute

    df = pd.DataFrame(
        {
            "timestamp_gregorian": index.astype(str),
            "timestamp_hijri": [gregorian_to_hijri(t.to_pydatetime()) for t in index],
            "zone_id": zone.id,
            "zone_name": zone.name,
            "lat": zone.lat,
            "lon": zone.lon,
            "temperature_c": np.round(temp, 2),
            "humidity_pct": np.round(humidity, 1),
            "wind_m_s": np.round(wind, 2),
            "people_count": np.round(people).astype(int),
        }
    )

    return df


def generate_dataset(
    zones: List[Zone],
    start: datetime,
    end: datetime,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate combined dataset for multiple zones.

    Returns a DataFrame concatenating zones and sorted by timestamp.
    """
    parts = []
    for i, z in enumerate(zones):
        parts.append(generate_zone_timeseries(z, start, end, seed=(None if seed is None else seed + i)))

    df = pd.concat(parts, ignore_index=True)
    # sort by gregorian timestamp then zone
    df.sort_values(["timestamp_gregorian", "zone_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def sample_zones() -> List[Zone]:
    """Return a small list of example Hajj zones with approximate coords.

    These are illustrative. Replace or extend with official zone metadata if available.
    """
    return [
        Zone(id="Z1", name="Masjid al-Haram", lat=21.4225, lon=39.8262),
        Zone(id="Z2", name="Mina", lat=21.4267, lon=39.8933),
        Zone(id="Z3", name="Arafat", lat=21.3576, lon=39.9849),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic minute-level Hajj-zone data")
    parser.add_argument("--start", help="Start datetime (YYYY-MM-DD HH:MM)", required=False)
    parser.add_argument("--end", help="End datetime (YYYY-MM-DD HH:MM)", required=False)
    parser.add_argument("--out", help="Output CSV file", default="synthetic_hajj_data.csv")
    parser.add_argument("--seed", help="Random seed (int)", type=int, default=0)
    args = parser.parse_args()

    # Defaults: today's date UTC midnight to +120 minutes for a quick demo
    now = datetime.utcnow().replace(second=0, microsecond=0)
    if args.start:
        start = datetime.strptime(args.start, "%Y-%m-%d %H:%M")
    else:
        start = now
    if args.end:
        end = datetime.strptime(args.end, "%Y-%m-%d %H:%M")
    else:
        end = start + timedelta(minutes=120)

    zones = sample_zones()
    df = generate_dataset(zones, start, end, seed=args.seed)
    # Save to CSV
    df.to_csv(args.out, index=False)

    print(f"Generated {len(df)} records for {len(zones)} zones")
    print(f"Wrote: {args.out}")
    # Print a small sample
    print(df.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
