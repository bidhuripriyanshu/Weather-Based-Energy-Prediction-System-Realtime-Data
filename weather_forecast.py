import argparse
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from pathlib import Path

# project site (Bhopal region)
latitude = 23.077080
longitude = 76.85131

DATA_DIR = Path(__file__).resolve().parent / "data"
REALTIME_CSV = DATA_DIR / "realtime.csv"
MERGED_CSV = DATA_DIR / "merged.csv"

HOURLY = "temperature_2m,windspeed_10m,shortwave_radiation,cloudcover,relative_humidity_2m"


def fetch_weather(past_days=30):
    """Hourly weather for the last `past_days` days, today and tomorrow, plus the current site hour."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}&longitude={longitude}&hourly={HOURLY}&"
        f"past_days={past_days}&forecast_days=2&timezone=auto"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    body = response.json()
    # API times are site local time
    offset = timedelta(seconds=body.get('utc_offset_seconds', 0))
    now = (datetime.now(timezone.utc) + offset).replace(tzinfo=None, minute=0, second=0, microsecond=0)

    data = body['hourly']
    df = pd.DataFrame({
        'Date/Time': pd.to_datetime(data['time']),
        'Ambient_Temperature': data['temperature_2m'],
        'Wind_Speed': data['windspeed_10m'],
        'Cloud_Cover': data['cloudcover'],
        'Humidity': data['relative_humidity_2m'],
        'Solar_Irradiance': data['shortwave_radiation'],
    })
    return df.dropna(), now


def split_weather(df, now):
    # past hours up to now, and tomorrow's 24 forecast hours (rest of today is skipped)
    tomorrow_date = (now + timedelta(days=1)).date()
    history = df[df['Date/Time'] <= now]
    tomorrow = df[df['Date/Time'].dt.date == tomorrow_date]
    return history, tomorrow


def update_merged(history, tomorrow, now):
    # merged.csv = past hours + tomorrow's forecast, one row per timestamp
    df = pd.concat([history, tomorrow], ignore_index=True)
    if MERGED_CSV.exists():
        old = pd.read_csv(MERGED_CSV, parse_dates=['Date/Time'])
        df = pd.concat([old, df], ignore_index=True)

    df['Date/Time'] = pd.to_datetime(df['Date/Time'])
    df['Hour'] = df['Date/Time'].dt.hour
    df = df.drop_duplicates(subset='Date/Time', keep='last').sort_values('Date/Time')

    # drop stale forecast rows for hours that haven't come yet
    tomorrow_date = (now + timedelta(days=1)).date()
    not_yet = (df['Date/Time'] > now) & (df['Date/Time'].dt.date != tomorrow_date)
    df = df[~not_yet]

    df.to_csv(MERGED_CSV, index=False)
    return df


def run(past_days=30):
    DATA_DIR.mkdir(exist_ok=True)
    weather, now = fetch_weather(past_days)
    history, tomorrow = split_weather(weather, now)

    out = tomorrow.copy()
    out['Date/Time'] = out['Date/Time'].dt.strftime('%Y-%m-%dT%H:%M')
    out.to_csv(REALTIME_CSV, index=False)

    merged = update_merged(history, tomorrow, now)
    return history, tomorrow, merged, now


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pull real weather from Open-Meteo")
    ap.add_argument("--past-days", type=int, default=30, help="days of history to pull (max 92)")
    args = ap.parse_args()

    try:
        history, tomorrow, merged, now = run(args.past_days)
    except requests.RequestException as err:
        print(f"Failed to fetch weather data: {err}")
        raise SystemExit(1)

    print(f"Pulled at {now:%Y-%m-%d %H:00} (site time)")
    print(f"History : {len(history)} hourly rows, {history['Date/Time'].min():%Y-%m-%d %H:00} to {history['Date/Time'].max():%Y-%m-%d %H:00}")
    print(f"Tomorrow: {len(tomorrow)} hourly rows saved to {REALTIME_CSV}")
    print(f"merged.csv now has {len(merged)} rows")
