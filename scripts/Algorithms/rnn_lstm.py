#! /usr/bin/python
"""
    LSTM / RNN Model for Stock Price Prediction.
    Modernized for Python 3, TensorFlow 2.x / Keras.
"""

from __future__ import print_function

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def _load_data(series: np.ndarray, n_prev: int = 60):
    """
    Build supervised (X, y) sequences from a 1-D time series.
    X[i] = series[i : i+n_prev],  y[i] = series[i+n_prev]
    """
    X, y = [], []
    for i in range(len(series) - n_prev):
        X.append(series[i: i + n_prev])
        y.append(series[i + n_prev])
    return np.array(X), np.array(y)


def train_test_split_series(series: np.ndarray, test_size: float = 0.2,
                            n_prev: int = 60):
    """
    Split a time-series numpy array into (X_train, y_train), (X_test, y_test).
    """
    n_train = int(round(len(series) * (1 - test_size)))
    X, y = _load_data(series, n_prev)
    split = n_train - n_prev
    return (X[:split], y[:split]), (X[split:], y[split:])


def rnn_lstm(file_dataframe: pd.DataFrame,
             test_size: float = 0.2,
             col: str = 'close',
             n_prev: int = 60,
             epochs: int = 50,
             batch_size: int = 32) -> dict:
    """
    Train an LSTM model to predict the next day's closing price.

    Parameters
    ----------
    file_dataframe : pd.DataFrame  – must contain column `col`
    test_size      : float         – fraction of data for testing
    col            : str           – price column to predict
    n_prev         : int           – look-back window
    epochs         : int           – max training epochs
    batch_size     : int           – mini-batch size

    Returns
    -------
    dict with keys 'mse', 'rmse', 'history'
    """
    print(f'\n[LSTM] Column: {col}  |  look-back: {n_prev}')

    # ── Prepare data ──────────────────────────────────────────────────────────
    prices = file_dataframe[col].dropna().values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    prices_scaled = scaler.fit_transform(prices).ravel()

    (X_train, y_train), (X_test, y_test) = train_test_split_series(
        prices_scaled, test_size=test_size, n_prev=n_prev
    )

    # LSTM expects shape (samples, timesteps, features)
    X_train = X_train.reshape(*X_train.shape, 1)
    X_test  = X_test.reshape(*X_test.shape, 1)

    print(f'  Train: X={X_train.shape}  y={y_train.shape}')
    print(f'  Test : X={X_test.shape}   y={y_test.shape}')

    # ── Build model ───────────────────────────────────────────────────────────
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(n_prev, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1),
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()

    early_stop = EarlyStopping(monitor='val_loss', patience=10,
                               restore_best_weights=True)

    # ── Train ─────────────────────────────────────────────────────────────────
    print('\n[LSTM] Training...')
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred_scaled = model.predict(X_test).ravel()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

    mse  = mean_squared_error(y_actual, y_pred)
    rmse = np.sqrt(mse)
    print(f'\n[LSTM] MSE={mse:.4f}  RMSE={rmse:.4f}')

    return {
        'mse':     mse,
        'rmse':    rmse,
        'history': history.history,
        'y_actual': y_actual,
        'y_pred':   y_pred,
    }


def main(dir_path: str):
    """
    Run LSTM pipeline on the first CSV file found in dir_path.
    """
    files = [f for f in os.listdir(dir_path) if f.endswith('.csv')]
    if not files:
        print(f'No CSV files found in {dir_path}')
        sys.exit(1)

    file_name = files[0]
    print(f'Processing: {file_name}')

    df = pd.read_csv(os.path.join(dir_path, file_name))
    df.columns = [c.lower().strip() for c in df.columns]

    price_col = 'close' if 'close' in df.columns else df.columns[-1]
    result = rnn_lstm(df, test_size=0.2, col=price_col)

    print(f"\nFinal RMSE: {result['rmse']:.4f}")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python rnn_lstm.py <data-dir>')
        sys.exit(1)
    main(sys.argv[1])
