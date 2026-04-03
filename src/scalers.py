import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Literal


class MinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(
            self,
            feature_range: tuple[int, int] = (0, 1),
            clip: bool = False) -> None:

        if feature_range[0] >= feature_range[1]:
            raise RuntimeError("Invalid feature range")

        self.feature_range = feature_range
        self.clip = clip
        self.min_: pd.Series[float] | None = None
        self.max_: pd.Series[float] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        self.max_ = X.max()
        self.min_ = X.min()

        self.lower_bound_ = self.feature_range[0]
        self.upper_bound_ = self.feature_range[1]

        self.data_range_ = self.max_ - self.min_

        return self

    def transform(self, X):
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")

        X_copy = X.copy()

        X_std = (X_copy - self.min_) / self.data_range_

        X_scaled = X_std * (self.upper_bound_ -
                            self.lower_bound_) + self.lower_bound_

        if self.clip:
            X_scaled = np.clip(X_scaled, self.lower_bound_, self.upper_bound_)

        return X_scaled

    # def fit_transform(self, X, y=None):
    #     return self.fit(X, y).transform(X)


class StandardScaler(BaseEstimator, TransformerMixin):
    def __init__(
            self,
            with_mean: bool = True,
            with_std: bool = True) -> None:

        self.with_mean = with_mean
        self.with_std = with_std
        self.mean_ = None
        self.scale_ = None
        self.feature_names_in_ = None

    def fit(self, X: pd.DataFrame, y=None):
        if self.with_mean:
            self.mean_ = X.mean(axis=0)

        if self.with_std:
            self.scale_ = X.std(axis=0, ddof=0)

            self.scale_ = self.scale_.replace(0, 1.0)

        self.feature_names_in_ = X.columns
        return self

    def transform(self, X):
        if self.with_mean and self.mean_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")

        if self.with_std and self.scale_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")

        X_copy = X.copy()

        if self.with_mean:
            X_copy -= self.mean_

        if self.with_std:
            X_copy /= self.scale_

        return X_copy

    # def fit_transform(self, X, y=None):
    #     return self.fit(X, y).transform(X)
