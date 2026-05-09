# -*- coding: utf-8 -*-
"""
    Run Stock-Regression Algorithms.
    Modernized for Python 3 and current scikit-learn / pandas.
"""

from __future__ import print_function
import sys
import os
import pickle
import traceback

# Adjust path so sibling imports work when run from any directory
sys.path.insert(0, os.path.dirname(__file__))

from regression_helpers import (
    load_dataset, addFeatures, mergeDataframes,
    count_missing, applyTimeLag, performRegression
)


def main(dir_path, output_dir):
    """
    Run full pipeline of regression algorithms on each CSV file.
    """
    os.makedirs(output_dir, exist_ok=True)

    scores = {}
    files = [f for f in os.listdir(dir_path) if f.endswith('.csv')]

    maxdelta = 30
    delta = range(8, maxdelta)
    print(f'Delta days accounted: {max(delta)}')

    for file_name in files:
        try:
            symbol = file_name.split('.')[0]
            print(f'\n{"="*60}\nProcessing: {symbol}\n{"="*60}')

            datasets = load_dataset(dir_path, file_name)

            for dataset in datasets:
                columns = dataset.columns
                adjclose = columns[-2]
                returns = columns[-1]
                for dele in delta:
                    addFeatures(dataset, adjclose, returns, dele)
                # Drop NaN rows introduced by rolling computations
                dataset.drop(dataset.index[:max(delta)], inplace=True)

            finance = mergeDataframes(datasets)

            high_value = min(365, finance.shape[0] - 1)
            lags = range(high_value, 30, -1)  # descending so max() works
            print(f'Maximum time lag applied: {high_value}')

            if 'symbol' in finance.columns:
                finance.drop('symbol', axis=1, inplace=True)

            print(f'DataFrame size: {finance.shape}')
            print(f'NaN before interpolation: {count_missing(finance)}')

            finance = finance.interpolate(method='time')
            print(f'NaN after time interpolation: {count_missing(finance)}')

            finance = finance.fillna(finance.mean(numeric_only=True))
            print(f'NaN after mean fill: {count_missing(finance)}')

            # Sanitize column names
            finance.columns = [str(col).replace('&', '_and_') for col in finance.columns]

            # Shift Open values back by one day
            if 'open' in finance.columns:
                finance['open'] = finance['open'].shift(-1)

            print(f'high_value = {high_value}')
            finance = applyTimeLag(finance, [high_value], delta)

            print(f'NaN after temporal shifting: {count_missing(finance)}')
            print(f'DataFrame size after feature creation: {finance.shape}')

            mean_squared_errors, r2_scores = performRegression(
                finance, 0.95, symbol, output_dir
            )
            scores[symbol] = [mean_squared_errors, r2_scores]

        except Exception:
            traceback.print_exc()

    scores_path = os.path.join(output_dir, 'scores.pickle')
    with open(scores_path, 'wb') as handle:
        pickle.dump(scores, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'\nScores saved to: {scores_path}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python regression_models.py <input-dir> <output-dir>')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
