"""
    Flask API Backend for Stock Price Prediction Dashboard.
    Fetches real-time data via yfinance and runs ML predictions.
"""

from __future__ import print_function

import os
import sys
import json
import datetime
import traceback

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ─── Flask App Setup ──────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_DIR = os.path.join(BASE_DIR, 'dashboard')

app = Flask(__name__, static_folder=DASHBOARD_DIR, static_url_path='')
CORS(app)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def fetch_data(symbol: str, period: str = "2y") -> pd.DataFrame:
    """Download OHLCV data using yfinance."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for symbol '{symbol}'")
    df = df.reset_index()
    df.columns = [c.lower().replace(' ', '_') for c in df.columns]
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create technical indicator features."""
    df = df.sort_values('date').copy()
    price = df['close']

    df['ma_7']   = price.rolling(7).mean()
    df['ma_21']  = price.rolling(21).mean()
    df['ma_50']  = price.rolling(50).mean()
    df['ema_12'] = price.ewm(span=12, adjust=False).mean()
    df['ema_26'] = price.ewm(span=26, adjust=False).mean()
    df['macd']   = df['ema_12'] - df['ema_26']

    delta = price.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    df['volatility'] = price.rolling(10).std()
    df['returns']    = price.pct_change()
    df['target']     = price.shift(-1)   # next-day close

    df.dropna(inplace=True)
    return df


def train_and_predict(df: pd.DataFrame):
    """
    Train multiple models and return predictions + metrics.
    """
    feature_cols = [
        'open', 'high', 'low', 'close', 'volume',
        'ma_7', 'ma_21', 'ma_50', 'ema_12', 'ema_26',
        'macd', 'rsi', 'volatility', 'returns'
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].values
    y = df['target'].values
    dates = df['date'].values

    split = int(len(X) * 0.85)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = dates[split:]

    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        'Random Forest':        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting':    GradientBoostingRegressor(n_estimators=100, random_state=42),
        'SVR (RBF)':            SVR(kernel='rbf', C=1000, gamma=0.01, epsilon=0.1),
        'Linear Regression':    LinearRegression(),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        mse  = mean_squared_error(y_test, pred)
        r2   = r2_score(y_test, pred)
        results[name] = {
            'predictions': pred.tolist(),
            'mse':  round(float(mse), 4),
            'rmse': round(float(np.sqrt(mse)), 4),
            'r2':   round(float(r2), 4),
        }

    # Next-day forecast (using best model by R²)
    best_model_name = max(results, key=lambda k: results[k]['r2'])
    best_model = models[best_model_name]
    last_row = scaler.transform(X[-1].reshape(1, -1))
    next_day_price = float(best_model.predict(last_row)[0])

    return {
        'models':          results,
        'best_model':      best_model_name,
        'next_day_price':  round(next_day_price, 2),
        'actual':          y_test.tolist(),
        'dates':           dates_test.tolist(),
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the dashboard."""
    from flask import send_from_directory
    return send_from_directory(DASHBOARD_DIR, 'index.html')


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'time': datetime.datetime.utcnow().isoformat()})


@app.route('/api/stock/<symbol>', methods=['GET'])
def stock_data(symbol):
    """Return OHLCV data for a symbol."""
    try:
        period = request.args.get('period', '1y')
        df = fetch_data(symbol.upper(), period=period)
        return jsonify({
            'symbol': symbol.upper(),
            'data': df[['date', 'open', 'high', 'low', 'close', 'volume']].to_dict(orient='records'),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/predict/<symbol>', methods=['GET'])
def predict(symbol):
    """Return ML predictions for a symbol."""
    try:
        df = fetch_data(symbol.upper(), period='2y')
        df = build_features(df)

        result = train_and_predict(df)
        result['symbol'] = symbol.upper()
        result['current_price'] = round(float(df['close'].iloc[-1]), 2)
        result['price_change']  = round(float(df['close'].iloc[-1] - df['close'].iloc[-2]), 2)
        result['pct_change']    = round(float((df['close'].iloc[-1] - df['close'].iloc[-2]) / df['close'].iloc[-2] * 100), 2)

        # Technical indicators (last values)
        result['indicators'] = {
            'rsi':       round(float(df['rsi'].iloc[-1]), 2),
            'macd':      round(float(df['macd'].iloc[-1]), 4),
            'ma_7':      round(float(df['ma_7'].iloc[-1]), 2),
            'ma_21':     round(float(df['ma_21'].iloc[-1]), 2),
            'ma_50':     round(float(df['ma_50'].iloc[-1]), 2),
            'volatility': round(float(df['volatility'].iloc[-1]), 4),
        }

        # Historical prices for chart
        result['history'] = df[['date', 'close', 'ma_7', 'ma_21', 'ma_50']]\
                              .tail(252).to_dict(orient='records')

        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400


@app.route('/api/compare', methods=['GET'])
def compare():
    """Compare multiple symbols."""
    symbols_raw = request.args.get('symbols', 'AAPL,GOOGL,MSFT')
    symbols = [s.strip().upper() for s in symbols_raw.split(',')]

    results = {}
    for sym in symbols:
        try:
            df = fetch_data(sym, period='1y')
            if df.empty:
                continue
            df['close'] = pd.to_numeric(df['close'])
            start_price = float(df['close'].iloc[0])
            end_price   = float(df['close'].iloc[-1])
            results[sym] = {
                'prices': df[['date', 'close']].to_dict(orient='records'),
                'start_price':   round(start_price, 2),
                'current_price': round(end_price, 2),
                'total_return':  round((end_price - start_price) / start_price * 100, 2),
            }
        except Exception as e:
            results[sym] = {'error': str(e)}

    return jsonify(results)


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'production') == 'development'
    print(f'\n🚀 StockAI running on http://localhost:{port}\n')
    app.run(host='0.0.0.0', port=port, debug=debug)
