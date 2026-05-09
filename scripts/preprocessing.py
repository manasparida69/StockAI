"""
    Data Preprocessing Script.
    Modernized for Python 3 — computes prev-day diff, 50-day MA,
    and 10-day volatility using pandas instead of manual loops.
"""

import os
import sys
import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered columns to a stock OHLCV DataFrame:
      - prev_day_diff    : change in adj_close from previous day
      - 50_day_moving_avg: 50-day simple moving average of adj_close
      - 10_day_volatility : 10-day rolling std-dev of adj_close
    """
    price_col = 'adj_close' if 'adj_close' in df.columns else 'close'

    df = df.sort_values('date').copy()
    df['prev_day_diff']     = df[price_col].diff().round(6)
    df['50_day_moving_avg'] = df[price_col].rolling(window=50).mean().round(6)
    df['10_day_volatility'] = df[price_col].rolling(window=10).std().round(6)

    return df


def main(dir_path: str, output_dir: str):
    """
    Read every CSV in dir_path, add engineered features, and write
    results to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    files = [f for f in os.listdir(dir_path) if f.endswith('.csv')]
    if not files:
        print(f'No CSV files found in {dir_path}')
        return

    for file_name in files:
        in_path  = os.path.join(dir_path,  file_name)
        out_path = os.path.join(output_dir, file_name)

        try:
            df = pd.read_csv(in_path)
            df.columns = [c.lower().strip() for c in df.columns]

            if 'date' not in df.columns:
                print(f'  [SKIP] {file_name} – no "date" column found.')
                continue

            df = preprocess(df)
            df.to_csv(out_path, index=False)
            print(f'  Processed: {file_name} → {out_path}')

        except Exception as exc:
            print(f'  [ERROR] {file_name}: {exc}')

    print('Preprocessing complete.')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python preprocessing.py <input-dir> <output-dir>')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])