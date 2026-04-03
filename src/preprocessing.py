from collections import Counter
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.base import TransformerMixin




class CleanEmissions(BaseEstimator, TransformerMixin):
    def __init__(self,
                 features,
                 lower_quantile: float = 0.01,
                 upper_quantile: float = 0.99):
        self.features = features
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

        if not (0 < lower_quantile < upper_quantile < 1):
            raise ValueError('Invalid quantiles! ensure 0 < lower < upper < 1')

        self.lower_bounds_ = None
        self.upper_bounds_ = None

    def fit(self, X, y=None):
        self.lower_bounds_ = X[self.features].quantile(self.lower_quantile)
        self.upper_bounds_ = X[self.features].quantile(self.upper_quantile)
        return self

    def transform(self, X):
        if self.lower_bounds_ is None or self.upper_bounds_ is None:
            raise RuntimeError("Call fit before!")

        X = X.copy()

        is_outlier = pd.Series([False] * len(X), index=X.index)

        for feat in self.features:
            mask_feat = (X[feat] < self.lower_bounds_[feat]) | (
                X[feat] > self.upper_bounds_[feat])
            is_outlier = is_outlier | mask_feat

        return X[~is_outlier]


class ClipEmissions(BaseEstimator, TransformerMixin):
    def __init__(self,
                 features,
                 lower_quantile: float = 0.01,
                 upper_quantile: float = 0.99):
        """
        features: список колонок для клиппинга
        lower_quantile: нижняя граница (все что ниже, станет этим значением)
        upper_quantile: верхняя граница (все что выше, станет этим значением)
        """
        self.features = features
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

        if not (0 < lower_quantile < upper_quantile < 1):
            raise ValueError('Invalid quantiles! ensure 0 < lower < upper < 1')

        self.lower_bounds_ = {}
        self.upper_bounds_ = {}

    def fit(self, X, y=None):
        # Вычисляем границы только на обучающей выборке
        for feat in self.features:
            self.lower_bounds_[feat] = X[feat].quantile(self.lower_quantile)
            self.upper_bounds_[feat] = X[feat].quantile(self.upper_quantile)
        return self

    def transform(self, X):
        if not self.lower_bounds_ or not self.upper_bounds_:
            raise RuntimeError("Call fit before transform!")

        X = X.copy()

        for feat in self.features:
            # Pandas clip делает всю магию одной строкой:
            # значения < lower заменяются на lower
            # значения > upper заменяются на upper
            X[feat] = X[feat].clip(
                lower=self.lower_bounds_[feat],
                upper=self.upper_bounds_[feat]
            )

        return X


class RemoveSpareChars(BaseEstimator, TransformerMixin):

    def __init__(self, chars_to_remove="[]'\" "):
        self.chars_to_remove = chars_to_remove

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        table = str.maketrans('', '', self.chars_to_remove)
        X['features'] = [[s.translate(table) for s in sublist]
                         for sublist in X['features']]
        return X


class AddTopNFeatures(BaseEstimator, TransformerMixin):

    def __init__(self, n=20):
        self.n = n
        self.top_n_features_ = None

    def fit(self, X, y=None):
        counter = Counter()
        for items in X['features']:
            counter.update(items)

        most_common = counter.most_common(self.n)
        # print(most_common)
        self.top_n_features_ = [i[0] for i in most_common]
        return self

    def transform(self, X):
        X = X.copy()

        X_new = pd.DataFrame()

        if self.top_n_features_ is None:
            raise RuntimeError(
                "Трансформер не обучен! Сначала вызовите .fit()")

        for feature in self.top_n_features_:
            X_new[f'has_{feature}'] = X['features'].apply(
                lambda x: feature in x).astype('int8')

        X_new[['bedrooms', 'bathrooms', 'price']
              ] = X[['bedrooms', 'bathrooms', 'price']]

        return X_new
