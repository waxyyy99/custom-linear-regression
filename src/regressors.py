import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Literal
from utils import Gradients


class OwnSGDRegressor(BaseEstimator, TransformerMixin):
    def __init__(self,
                 error: Literal['mse', 'mae', 'log_cosh'] = 'mse',
                 max_generations=1000,
                 batch_size: float | int = 0.1,
                 alpha: float = 0.0001,
                 fit_intercept=True,
                 random_state=None):
        self.w_ = None
        self.fit_intercept = fit_intercept
        self.intercept_ = 0.0
        self.max_generations = max_generations
        self.alpha = alpha
        self.error = error
        self.grad_calculator = Gradients(self.error)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed=random_state)

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        self.w_ = np.zeros(X.shape[1])

        self.intercept_ = 0.0

        N = X.shape[0]

        if isinstance(self.batch_size, float):
            B = int(N * self.batch_size)
        else:
            B = int(self.batch_size)

        B = max(1, min(B, N))

        for epoch in range(self.max_generations):
            # shuffle
            indices = self.rng.permutation(N)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(0, N, B):
                X_i = X_shuffled[i: i + B]
                y_i = y_shuffled[i: i + B]

                current_bias = self.intercept_ if self.fit_intercept else 0.0

                f = X_i @ self.w_ + current_bias

                grad = self.grad_calculator(f, X_i, y_i)

                # decreasing alpha by epoch
                curr_alpha = self.alpha / (1 + 0.01 * epoch)

                self.w_ -= curr_alpha * grad

                if self.fit_intercept:
                    ones = np.ones((X_i.shape[0], 1))
                    grad_b = self.grad_calculator(f, ones, y_i)

                    self.intercept_ -= curr_alpha * grad_b[0]

        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")
        X = np.array(X)

        pred = X @ self.w_

        if self.fit_intercept:
            pred += self.intercept_

        return pred


class AnalyticalLinearRegression(BaseEstimator, TransformerMixin):
    def __init__(self, fit_intercept=True):
        self.w_ = None
        self.fit_intercept = fit_intercept

    def _add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        # Вариант 1
        # XT_X = X.T @ X
        # XT_y = X.T @ y

        # self.w_ = np.linalg.pinv(XT_X, XT_y)

        # Вариант 2
        self.w_, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")
        X = np.array(X)

        if self.fit_intercept:
            X = self._add_intercept(X)

        return X @ self.w_


class GradientDescent(BaseEstimator, TransformerMixin):
    def __init__(self,
                 error: Literal['mse', 'mae', 'log_cosh'] = 'mse',
                 max_generations=20,
                 alpha=0.1,
                 fit_intercept=True):
        self.w_ = None
        self.fit_intercept = fit_intercept
        self.max_generations = max_generations
        self.alpha = alpha
        self.error = error
        self.grad_calculator = Gradients(self.error)

    def _add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        self.w_ = np.zeros(X.shape[1])

        for _ in range(self.max_generations):
            f = X @ self.w_
            grad = self.grad_calculator(f, X, y)
            self.w_ -= self.alpha * grad

        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")
        X = np.array(X)

        if self.fit_intercept:
            X = self._add_intercept(X)

        return X @ self.w_


class Ridge(BaseEstimator, TransformerMixin):
    def __init__(self, alpha: float = 1, fit_intercept=True):
        self.w_ = None
        self.fit_intercept = fit_intercept
        self.alpha = alpha

    def _add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        XT_X = X.T @ X
        L2 = self.alpha * np.eye(X.shape[1])
        if self.fit_intercept:
            L2[0, 0] = 0

        XT_y = X.T @ y

        self.w_ = np.linalg.solve(XT_X + L2, XT_y)

        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")
        X = np.array(X)

        if self.fit_intercept:
            X = self._add_intercept(X)

        return X @ self.w_


class LassoCD(BaseEstimator, TransformerMixin):
    '''
    Lasso with coordinate descent (Centered version)
    '''

    def __init__(self, alpha=0.1, max_iter=1000, tol=1e-4, fit_intercept=True):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.w_ = None
        self.intercept_ = 0.0

    def _soft_threshold(self, rho, lam):
        if rho < -lam:
            return rho + lam
        elif rho > lam:
            return rho - lam
        else:
            return 0.0

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        n_samples, n_features = X.shape

        if self.fit_intercept:
            X_mean = np.mean(X, axis=0)
            y_mean = np.mean(y)

            X_centered = X - X_mean
            y_centered = y - y_mean
        else:
            X_centered = X
            y_centered = y
            X_mean = np.zeros(n_features)
            y_mean = 0.0

        if self.w_ is None:
            self.w_ = np.zeros(n_features)

        norm_cols = np.sum(X_centered**2, axis=0)

        residuals = y_centered - (X_centered @ self.w_)

        for iteration in range(self.max_iter):
            max_w_change = 0.0

            # updatind features weights
            for j in range(n_features):
                # if feature constant - skip
                if norm_cols[j] == 0:
                    continue

                old_w_j = self.w_[j]

                residuals_plus_term = residuals + old_w_j * X_centered[:, j]
                rho = X_centered[:, j] @ residuals_plus_term

                lambda_scaled = self.alpha * n_samples

                new_w_j = self._soft_threshold(
                    rho, lambda_scaled) / norm_cols[j]

                shift = new_w_j - old_w_j
                self.w_[j] = new_w_j

                if shift != 0:
                    residuals -= shift * X_centered[:, j]

                max_w_change = max(max_w_change, abs(shift))

            if max_w_change < self.tol:
                break

        # recovery Intercept
        if self.fit_intercept:
            self.intercept_ = y_mean - np.dot(X_mean, self.w_)
        else:
            self.intercept_ = 0.0

        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")
        return X @ self.w_ + self.intercept_


class ElasticNetCD(BaseEstimator, TransformerMixin):
    def __init__(self, alpha=1.0, l1_ratio=0.5, max_iter=1000, tol=1e-4):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.w_ = None
        self.intercept_ = 0.0

    def _soft_threshold(self, rho, lam):
        if rho < -lam:
            return rho + lam
        elif rho > lam:
            return rho - lam
        return 0.0

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples, n_features = X.shape

        # calculating lambdas for L1 и L2
        # l1
        lambda_l1 = self.alpha * self.l1_ratio * n_samples
        # l2
        lambda_l2 = self.alpha * (1 - self.l1_ratio) * n_samples

        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        X_centered = X - X_mean
        y_centered = y - y_mean

        self.w_ = np.zeros(n_features)

        norm_cols = np.sum(X_centered**2, axis=0)

        residuals = y_centered - (X_centered @ self.w_)

        for iteration in range(self.max_iter):
            max_w_change = 0.0

            for j in range(n_features):
                if norm_cols[j] == 0:
                    continue

                old_w_j = self.w_[j]

                residuals_plus_term = residuals + old_w_j * X_centered[:, j]
                rho = X_centered[:, j] @ residuals_plus_term

                # Lasso: w = S(rho, l1) / norm
                # ElasticNet: w = S(rho, l1) / (norm + l2)

                numerator = self._soft_threshold(rho, lambda_l1)
                denominator = norm_cols[j] + lambda_l2

                new_w_j = numerator / denominator

                self.w_[j] = new_w_j

                residuals = residuals_plus_term - new_w_j * X_centered[:, j]
                max_w_change = max(max_w_change, abs(new_w_j - old_w_j))

            if max_w_change < self.tol:
                break

        # recovery intercept
        self.intercept_ = y_mean - np.dot(X_mean, self.w_)
        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("Модель не обучена! Сначала вызовите .fit()")
        return X @ self.w_ + self.intercept_


class TransformedTargetRegressor(BaseEstimator, TransformerMixin):
    '''
    Util for scale data before training and unscale before output result.
    '''

    def __init__(
            self,
            regressor,
            func,
            inverse_func
    ):
        self.regressor = regressor
        self.func = func
        self.inverse_func = inverse_func

    def fit(self, X, y):
        y_transformed = self.func(y)
        self.regressor.fit(X, y_transformed)
        return self

    def predict(self, X):
        return self.inverse_func(self.regressor.predict(X))
