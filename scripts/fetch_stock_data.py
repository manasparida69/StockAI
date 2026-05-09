#! /usr/bin/python
"""
    Fetch Stock Data using yfinance (replaces deprecated ychartspy).
    Modernized for Python 3.
"""

from __future__ import print_function

import os
import sys
import csv
import time
import datetime

import yfinance as yf
import pandas as pd


def fetch_stock(symbol: str, start_date: str = "2010-01-01",
                end_date: str = None) -> pd.DataFrame:
    """
    Download OHLCV data for `symbol` from Yahoo Finance.

    Parameters
    ----------
    symbol     : str  – Ticker symbol, e.g. 'AAPL'
    start_date : str  – ISO date string 'YYYY-MM-DD'
    end_date   : str  – ISO date string 'YYYY-MM-DD' (defaults to today)

    Returns
    -------
    pd.DataFrame with columns: symbol, date, open, high, low, close,
                                volume, adj_close
    """
    if end_date is None:
        end_date = datetime.date.today().isoformat()

    print(f'  Fetching {symbol} from {start_date} to {end_date}...')
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date, end=end_date, auto_adjust=False)

    if df.empty:
        print(f'  [WARNING] No data returned for {symbol}')
        return pd.DataFrame()

    df = df.reset_index()
    df.columns = [c.lower().replace(' ', '_') for c in df.columns]

    # Standardise column names
    rename_map = {
        'date':      'date',
        'open':      'open',
        'high':      'high',
        'low':       'low',
        'close':     'close',
        'volume':    'volume',
        'adj_close': 'adj_close',
    }
    df = df.rename(columns=rename_map)

    # Keep only the columns we need
    keep = [c for c in ['date', 'open', 'high', 'low', 'close', 'volume', 'adj_close']
            if c in df.columns]
    df = df[keep].copy()

    # Format date as string
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    df.insert(0, 'symbol', symbol)

    return df


def main(symbol_file: str, output_dir: str,
         start_date: str = "2010-01-01",
         end_date: str = None):
    """
    Read ticker symbols from `symbol_file` and download each one to
    `output_dir/<SYMBOL>.csv`.

    Parameters
    ----------
    symbol_file : str – path to newline-separated file of ticker symbols
    output_dir  : str – directory where CSV files will be saved
    start_date  : str – start date for historical data
    end_date    : str – end date (defaults to today)
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(symbol_file, 'r') as f:
        symbols = [line.strip() for line in f if line.strip()]

    print(f'Fetching data for {len(symbols)} symbol(s)...\n')

    for symbol in symbols:
        try:
            df = fetch_stock(symbol, start_date=start_date, end_date=end_date)
            if df.empty:
                continue

            out_path = os.path.join(output_dir, f'{symbol}.csv')
            df.to_csv(out_path, index=False)
            print(f'  Saved: {out_path}  ({len(df)} rows)')

            time.sleep(0.5)  # polite delay between requests

        except Exception as exc:
            print(f'  [ERROR] {symbol}: {exc}')

    print('\nDone.')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: python fetch_stock_data.py <symbol-file> <output-dir> '
              '[start-date] [end-date]')
        sys.exit(1)

    _start = sys.argv[3] if len(sys.argv) > 3 else "2010-01-01"
    _end   = sys.argv[4] if len(sys.argv) > 4 else None

    main(sys.argv[1], sys.argv[2], _start, _end)
