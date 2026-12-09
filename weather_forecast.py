import argparse
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# project site (Bhopal region)
latitude = 23.077080
longitude = 76.85131

DATA_DIR = Path(__file__).resolve().parent / "data"
REALTIME_CSV = DATA_DIR / "realtime.csv"
MERGED_CSV = DATA_DIR / "merged.csv"

HOURLY = "temperature_2m,windspeed_10m,shortwave_radiation,cloudcover,relative_humidity_2m"


def fetch_weather(past_days=30):
    """
    One call to Open-Meteo: the last `past_days` days of real hourly weather
    plus today and tomorrow's forecast.
    """
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}&longitude={longitude}&hourly={HOURLY}&"
        f"past_days={past_days}&forecast_days=2&timezone=auto"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()['hourly']
    df = pd.DataFrame({
        'Date/Time': pd.to_datetime(data['time']),
        'Ambient_Temperature': data['temperature_2m'],
        'Wind_Speed': data['windspeed_10m'],
        'Cloud_Cover': data['cloudcover'],
        'Humidity': data['relative_humidity_2m'],
        'Solar_Irradiance': data['shortwave_radiation'],
    })
    return df.dropna()


def split_tomorrow(df):
    tomorrow = (datetime.now() + timedelta(days=1)).date()
    is_tomorrow = df['Date/Time'].dt.date == tomorrow
    return df[~is_tomorrow], df[is_tomorrow]


def update_merged(df):
    # keep merged.csv as history + latest pull, one row per timestamp
    df = df.copy()
    df['Date/Time'] = pd.to_datetime(df['Date/Time'])
    df['Hour'] = df['Date/Time'].dt.hour

    if MERGED_CSV.exists():
        old = pd.read_csv(MERGED_CSV, parse_dates=['Date/Time'])
        df = pd.concat([old, df], ignore_index=True)

    df = df.drop_duplicates(subset='Date/Time', keep='last').sort_values('Date/Time')
    df.to_csv(MERGED_CSV, index=False)
    return df


def run(past_days=30):
    DATA_DIR.mkdir(exist_ok=True)
    weather = fetch_weather(past_days)
    history, tomorrow = split_tomorrow(weather)

    out = tomorrow.copy()
    out['Date/Time'] = out['Date/Time'].dt.strftime('%Y-%m-%dT%H:%M')
    out.to_csv(REALTIME_CSV, index=False)

    merged = update_merged(weather)
    return history, tomorrow, merged


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pull real weather from Open-Meteo")
    ap.add_argument("--past-days", type=int, default=30, help="days of history to pull (max 92)")
    args = ap.parse_args()

    try:
        history, tomorrow, merged = run(args.past_days)
    except requests.RequestException as err:
        print(f"Failed to fetch weather data: {err}")
        raise SystemExit(1)

    print(f"History : {len(history)} hourly rows ({args.past_days} days)")
    print(f"Tomorrow: {len(tomorrow)} hourly rows saved to {REALTIME_CSV}")
    print(f"merged.csv now has {len(merged)} rows")
