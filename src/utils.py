from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.base import BaseEstimator, TransformerMixin


class Gradients:
    def __init__(self, error_type):
        self.error_type = error_type
        self.error_funcs = {
            "mse": self._mse,
            "mae": self._mae,
            "log_cosh": self._log_cosh,
        }

        if error_type and error_type not in self.error_funcs:
            raise ValueError(f"Error {error_type} is not available")

    def __call__(self, predict, X, y):
        return self.error_funcs[self.error_type](predict, X, y)

    def _mse(self, predict, X, y):
        err = predict - y
        return 2 * X.T.dot(err) / X.shape[0]

    def _mae(self, predict, X, y):
        err = predict - y
        return X.T.dot(np.sign(err)) / X.shape[0]

    def _log_cosh(self, predict, X, y):
        err = predict - y
        return X.T.dot(np.tanh(err)) / X.shape[0]


class Penalty:
    """
    Penalty for GD
    """

    def __init__(
        self,
        lambda_val: float,
        penalty: Literal["l1", "l2", "elastic_net"] = "l2",
        l1_ratio: float = 0.5,
    ):
        self.penalty = penalty
        self.lambda_val = lambda_val
        self.l1_ratio = l1_ratio

        self.penalty_funcs = {
            "l1": self._l1,
            "l2": self._l2,
            "elastic_net": self._elastic_net,
        }

        if penalty and penalty not in self.penalty_funcs:
            raise ValueError(f"Penalty {penalty} is not available")

    def __call__(self, w: np.ndarray) -> np.ndarray:
        # If penalty not set (None), return zeros
        if not self.penalty:
            return np.zeros_like(w)

        return self.penalty_funcs[self.penalty](w)

    def _l1(self, w):
        return self.lambda_val * np.sign(w)

    def _l2(self, w):
        return 2 * self.lambda_val * w

    def _elastic_net(self, w):
        # Gradient of L1 part
        grad_l1 = self.l1_ratio * np.sign(w)

        # Gradient of L2 part
        grad_l2 = (1 - self.l1_ratio) * 2 * w

        return self.lambda_val * (grad_l1 + grad_l2)


class TransformedTargetRegressor(BaseEstimator, TransformerMixin):
    """
    Util for scale data before training and unscale before output result.
    """

    def __init__(self, regressor, func, inverse_func):
        self.regressor = regressor
        self.func = func
        self.inverse_func = inverse_func

    def fit(self, X, y):
        y_transformed = self.func(y)
        self.regressor.fit(X, y_transformed)
        return self

    def predict(self, X):
        return self.inverse_func(self.regressor.predict(X))


def r2_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    squared_error = 0
    for i in np.arange(len(y_true)):
        squared_error += (y_true[i] - y_pred[i]) ** 2

    mean = np.mean(y_true)
    naive = 0
    for i in np.arange(len(y_true)):
        naive += (y_true[i] - mean) ** 2

    return 1 - squared_error / naive


def train(
    regressor_name,
    regressor,
    X_train,
    y_train,
    X_test,
    y_test,
    RMSE: dict,
    MAE: dict,
    R2: dict,
    scaler=None,
):
    X_train = X_train.copy()
    y_train = y_train.copy()
    X_test = X_test.copy()
    y_test = y_test.copy()

    if scaler:
        feat_to_scale = ["bathrooms", "bedrooms"]
        X_train = pd.concat(
            [
                scaler.fit_transform(X_train[feat_to_scale]),
                X_train.drop(columns=feat_to_scale),
            ],
            axis=1,
        )
        X_test = pd.concat(
            [
                scaler.transform(X_test[feat_to_scale]),
                X_test.drop(columns=feat_to_scale),
            ],
            axis=1,
        )

    regressor.fit(X_train, y_train)

    train_predicted = regressor.predict(X_train)
    test_predicted = regressor.predict(X_test)

    RMSE[regressor_name] = {
        "train": root_mean_squared_error(y_train, train_predicted),
        "test": root_mean_squared_error(y_test, test_predicted),
    }

    MAE[regressor_name] = {
        "train": mean_absolute_error(y_train, train_predicted),
        "test": mean_absolute_error(y_test, test_predicted),
    }

    R2[regressor_name] = {
        "train": r2_score(y_train, train_predicted),
        "test": r2_score(y_test, test_predicted),
    }
