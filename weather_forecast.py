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


def fetch_tomorrow():
    day = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}&longitude={longitude}&"
        f"hourly=temperature_2m,windspeed_10m,shortwave_radiation,cloudcover,relative_humidity_2m&"
        f"start_date={day}&end_date={day}&timezone=auto"
    )
    response = requests.get(url, timeout=20)
    response.raise_for_status()

    data = response.json()['hourly']
    return pd.DataFrame({
        'Date/Time': data['time'],
        'Ambient_Temperature': data['temperature_2m'],
        'Wind_Speed': data['windspeed_10m'],
        'Cloud_Cover': data['cloudcover'],
        'Humidity': data['relative_humidity_2m']
    })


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
    return len(df)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    try:
        weather = fetch_tomorrow()
    except requests.RequestException as err:
        print(f"Failed to fetch weather data: {err}")
        raise SystemExit(1)

    weather.to_csv(REALTIME_CSV, index=False)
    print(f"Weather forecast saved to {REALTIME_CSV}")
    rows = update_merged(weather)
    print(f"merged.csv now has {rows} rows")
