# -*- coding: utf-8 -*-
"""
    Miscellaneous Functions for Regression File.
    Modernized for Python 3 and current library versions.
"""

from __future__ import print_function
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import (
    RandomForestRegressor, BaggingRegressor,
    AdaBoostRegressor, GradientBoostingRegressor,
    RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC, SVR
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def load_dataset(path_directory, symbol):
    """
    Import DataFrame from Dataset.
    """
    path = os.path.join(path_directory, symbol)
    out = pd.read_csv(path, index_col=2, parse_dates=[2])
    out.drop(out.columns[0], axis=1, inplace=True)
    return [out]


def count_missing(dataframe):
    """
    Count number of NaN values in dataframe.
    """
    return (dataframe.shape[0] * dataframe.shape[1]) - dataframe.count().sum()


def addFeatures(dataframe, adjclose, returns, n):
    """
    Compute rolling features for the dataset:
    - Percent change over n days from adjclose
    - Rolling mean of returns over n days
    - Exponential moving average of returns with halflife n
    n >= 2
    """
    return_n = adjclose[9:] + "Time" + str(n)
    dataframe[return_n] = dataframe[adjclose].pct_change(n)

    roll_n = returns[7:] + "RolMean" + str(n)
    dataframe[roll_n] = dataframe[returns].rolling(window=n).mean()

    exp_ma = returns[7:] + "ExponentMovingAvg" + str(n)
    dataframe[exp_ma] = dataframe[returns].ewm(halflife=n).mean()


def mergeDataframes(datasets):
    """
    Merge Datasets into a single DataFrame.
    """
    return pd.concat(datasets)


def applyTimeLag(dataset, lags, delta):
    """
    Apply time lag to return columns selected according to delta.
    Days to lag are contained in the lags list.
    Returns a NaN-free dataset obtained by cutting the lagged dataset
    at head and tail.
    """
    maxLag = max(lags)
    columns = dataset.columns[::(2 * max(delta) - 1)]
    for column in columns:
        newcolumn = column + str(maxLag)
        dataset[newcolumn] = dataset[column].shift(maxLag)
    return dataset.iloc[maxLag:-1, :]


# ─── CLASSIFICATION ────────────────────────────────────────────────────────────

def prepareDataForClassification(dataset, start_test):
    """
    Generates categorical target column (Up/Down), attaches to dataframe
    and label-encodes the categories.
    """
    le = preprocessing.LabelEncoder()

    dataset = dataset.copy()
    dataset['UpDown'] = dataset['Return_Out'].apply(
        lambda x: 'Up' if x >= 0 else 'Down'
    )
    dataset['UpDown'] = le.fit_transform(dataset['UpDown'])

    features = dataset.columns[1:-1]
    X = dataset[features]
    y = dataset['UpDown']

    X_train = X[X.index < start_test]
    y_train = y[y.index < start_test]
    X_test = X[X.index >= start_test]
    y_test = y[y.index >= start_test]

    return X_train, y_train, X_test, y_test


def prepareDataForModelSelection(X_train, y_train, start_validation):
    """
    Gets train set and generates a validation set by splitting the train set.
    """
    X = X_train[X_train.index < start_validation]
    y = y_train[y_train.index < start_validation]
    X_val = X_train[X_train.index >= start_validation]
    y_val = y_train[y_train.index >= start_validation]
    return X, y, X_val, y_val


def benchmark_classifier(clf, X_train, y_train, X_test, y_test):
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    return accuracy


def performClassification(X_train, y_train, X_test, y_test, method, parameters={}):
    """
    Perform Classification using several algorithms.
    """
    print('Performing ' + method + ' Classification...')
    print('Size of train set: ', X_train.shape)
    print('Size of test set:  ', X_test.shape)

    classifiers = [
        RandomForestClassifier(n_estimators=100, n_jobs=-1),
        KNeighborsClassifier(),
        SVC(degree=2, C=10000),
        AdaBoostClassifier(**parameters),
        GradientBoostingClassifier(n_estimators=100),
        QDA(),
    ]

    scores = []
    for classifier in classifiers:
        scores.append(benchmark_classifier(classifier,
                                           X_train, y_train, X_test, y_test))
    print(scores)


# ─── REGRESSION ────────────────────────────────────────────────────────────────

def getFeatures(X_train, y_train, X_test, num_features=5):
    """
    Select top features using ANOVA F-test.
    """
    selector = SelectKBest(f_classif, k=min(num_features, X_train.shape[1]))
    X_train = selector.fit_transform(X_train, y_train)
    X_test = selector.transform(X_test)
    return X_train, X_test


def benchmark_model(model, train, test, features, output, output_params,
                    *args, **kwargs):
    """
    Performs Training and Testing of the Data on the Model.
    """
    print('-' * 80)
    model_name = model.__class__.__name__.replace('Regressor', ' Regressor')
    print(model_name)

    symbol, output_dir = output_params

    X_train_vals = train[features].values
    y_train_vals = train[output].values
    X_test_vals = test[features].values

    model.fit(X_train_vals, y_train_vals, *args, **kwargs)
    predicted_value = model.predict(X_test_vals)

    actual = test[output].values
    plt.figure(figsize=(10, 5))
    plt.plot(actual, color='g', ls='-', label='Actual Value')
    plt.plot(predicted_value, color='b', ls='--', label='Predicted Value')
    plt.xlabel('Number of Set')
    plt.ylabel('Output Value')
    plt.title(model_name)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir,
                             str(symbol) + '_' + model_name + '.png'), dpi=100)
    plt.clf()
    plt.close()

    return predicted_value


def performRegression(dataset, split, symbol, output_dir):
    """
    Perform Regression using various algorithms.
    """
    features = dataset.columns[1:]
    index = int(np.floor(dataset.shape[0] * split))
    train, test = dataset.iloc[:index], dataset.iloc[index:]
    print('Size of train set: ', train.shape)
    print('Size of test set:  ', test.shape)

    out_params = (symbol, output_dir)
    output = dataset.columns[0]

    classifiers = [
        RandomForestRegressor(n_estimators=10, n_jobs=-1),
        SVR(C=100000, kernel='rbf', epsilon=0.1, gamma=1, degree=2),
        BaggingRegressor(),
        AdaBoostRegressor(),
        KNeighborsRegressor(),
        GradientBoostingRegressor(),
    ]

    predicted_values = []
    for clf in classifiers:
        pred = benchmark_model(clf, train, test, features, output, out_params)
        predicted_values.append(pred)

    print('-' * 80)

    mean_squared_errors = []
    r2_scores = []
    actual = test[output].values

    for pred in predicted_values:
        mean_squared_errors.append(mean_squared_error(actual, pred))
        r2_scores.append(r2_score(actual, pred))

    print('MSE scores: ', mean_squared_errors)
    print('R2  scores: ', r2_scores)

    return mean_squared_errors, r2_scores
