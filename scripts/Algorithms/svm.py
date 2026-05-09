#! /usr/bin/python
"""
    Support Vector Regression (SVR) for Stock Price Prediction.
    Modernized for Python 3 and current scikit-learn.
"""

from __future__ import print_function

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score


def convert_date_to_int(dt):
    """Convert a datetime to an integer ordinal for use as a feature."""
    return dt.toordinal()


def preprocess(file_dataframe, date_col='date', price_col='open'):
    """
    Prepare features (X) and target (y) from the dataframe.
    Uses date ordinal as X and closing price as y.
    """
    df = file_dataframe.copy()

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        X = df[date_col].map(convert_date_to_int).values.reshape(-1, 1)
    else:
        X = np.arange(len(df)).reshape(-1, 1)

    y = df[price_col].values
    return X, y


def svm(file_dataframe, test_size=0.2, price_col='open', date_col='date'):
    """
    Train and evaluate SVR models (RBF, Linear, Polynomial kernels).
    Returns a dict of {kernel: (mse, r2)} scores.
    """
    print('Loading data...')

    X, y = preprocess(file_dataframe, date_col=date_col, price_col=price_col)

    # Scale features and target
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=test_size, shuffle=False
    )

    kernels = {
        'rbf':    SVR(kernel='rbf',    C=1e3, gamma=0.1),
        'linear': SVR(kernel='linear', C=1e3),
        'poly':   SVR(kernel='poly',   C=1e3, degree=2),
    }

    results = {}
    for name, model in kernels.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2  = r2_score(y_test, y_pred)
        print(f'  SVR ({name:6s})  MSE={mse:.6f}  R²={r2:.4f}')
        results[name] = (mse, r2)

    return results


def main(dir_path):
    """
    Run SVR pipeline on each CSV file in dir_path.
    """
    files = [f for f in os.listdir(dir_path) if f.endswith('.csv')]

    for file_name in files:
        print(f'\nProcessing: {file_name}')
        filepath = os.path.join(dir_path, file_name)
        df = pd.read_csv(filepath)

        print(svm(df, test_size=0.2))
        break  # remove to process all files


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python svm.py <data-dir>')
        sys.exit(1)
    main(sys.argv[1])
