import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin


# Fixed to the date used by the checked-in pipeline/results baseline.
DATE_FEATURE_REFERENCE = pd.Timestamp('2026-12-04')


def is_text(s):
    return not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s)


def text_cols(X):
    return [c for c in X.columns if is_text(X[c])]


def num_cols(X):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


def normalize_name(name, ignore_pattern=r'\(.*?\)', word_pattern=r'[a-z0-9]+', join_pattern=r'-'):
    name = re.sub(ignore_pattern, '', name.lower())
    words = re.findall(word_pattern, re.sub(join_pattern, '', name))
    return ' '.join(sorted(words))


class MergeSimilarColumns(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        names = pd.Series(X.columns, index=X.columns).groupby(X.columns.map(normalize_name)).apply(list)
        self.groups_ = {g[0]: g[1:] for g in names if len(g) > 1}
        return self

    def transform(self, X):
        X = X.copy()
        for main, others in self.groups_.items():
            for o in others:
                X[main] = X[main].combine_first(X[o])
            X = X.drop(columns=others)
        return X


class FixTypes(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_share, date_share, date_pattern, keep_pattern):
        self.numeric_share = numeric_share
        self.date_share = date_share
        self.date_pattern = date_pattern
        self.keep_pattern = keep_pattern

    def fit(self, X, y=None):
        self.to_numeric_, self.to_date_, self.strip_dates_ = [], [], []
        for c in text_cols(X):
            s = X[c].dropna().astype(str).str.strip()
            if s.empty:
                continue
            date_share = s.str.match(self.date_pattern).mean()
            if pd.to_numeric(s, errors='coerce').notnull().mean() >= self.numeric_share:
                self.to_numeric_.append(c)
            elif date_share >= self.date_share:
                self.to_date_.append(c)
            elif date_share > 0:
                self.strip_dates_.append(c)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.to_numeric_:
            X[c] = pd.to_numeric(X[c].astype(str).str.strip(), errors='coerce')
        for c in self.to_date_:
            X[c] = pd.to_datetime(X[c], errors='coerce')
        for c in self.strip_dates_:
            s = X[c].astype(str)
            X[c] = X[c].where(~s.str.match(self.date_pattern), np.nan)
        for c in text_cols(X):
            X[c] = X[c].astype(str).str.lower().str.replace(self.keep_pattern, '', regex=True).replace({'nan': np.nan, '': np.nan})
        return X


class SplitTextNumber(BaseEstimator, TransformerMixin):
    def __init__(self, pattern, share, match_share):
        self.pattern = pattern
        self.share = share
        self.match_share = match_share

    def fit(self, X, y=None):
        self.cols_ = []
        for c in text_cols(X):
            s = X[c].dropna().astype(str)
            if s.empty:
                continue
            parts = s.str.extract(self.pattern)
            if parts[0].notnull().mean() >= self.match_share and parts[1].notnull().mean() >= self.share and parts[0].nunique() < s.nunique():
                self.cols_.append(c)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            parts = X[c].astype(str).str.extract(self.pattern)
            X[c + '_type'] = parts[0]
            X[c + '_value'] = parts[1].astype(float)
            X = X.drop(columns=c)
        return X


class DateFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.cols_ = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]
        self.ref_ = DATE_FEATURE_REFERENCE
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[c + '_year'] = X[c].dt.year
            X[c + '_years_from_now'] = (X[c] - self.ref_).dt.days / 365.25
            X = X.drop(columns=c)
        return X


class AreaFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, keywords, name='area'):
        self.keywords = keywords
        self.name = name

    def fit(self, X, y=None):
        self.cols_ = [c for c in num_cols(X) if any(k in c.lower() for k in self.keywords)]
        return self

    def transform(self, X):
        X = X.copy()
        areas = X[self.cols_].fillna(0)
        X['total_' + self.name] = areas.sum(axis=1)
        X['n_' + self.name + '_types'] = (areas > 0).sum(axis=1)
        X['max_' + self.name + '_share'] = areas.max(axis=1) / X['total_' + self.name].replace(0, np.nan)
        return X


class DropUselessColumns(BaseEstimator, TransformerMixin):
    def __init__(self, missing_threshold, id_ratio, max_text_unique, codes=()):
        self.missing_threshold = missing_threshold
        self.id_ratio = id_ratio
        self.max_text_unique = max_text_unique
        self.codes = codes

    def fit(self, X, y=None):
        missing = X.isnull().mean()
        zero_or_missing = (X[num_cols(X)].isnull() | X[num_cols(X)].eq(0)).mean()
        unique = X.nunique()
        txt = text_cols(X)
        self.dropped_ = {
            'mostly_empty': missing[missing > self.missing_threshold].index.tolist(),
            'mostly_zero': [c for c in zero_or_missing.index if zero_or_missing[c] > self.missing_threshold and missing[c] <= self.missing_threshold],
            'constant': unique[unique <= 1].index.tolist(),
            'id_like': [c for c in txt if unique[c] / len(X) > self.id_ratio],
            'too_many_categories': [c for c in txt if self.max_text_unique < unique[c] <= self.id_ratio * len(X)],
            'codes': [c for c in self.codes if c in X.columns]
        }
        self.drop_ = sorted(set(sum(self.dropped_.values(), [])))
        return self

    def transform(self, X):
        return X.drop(columns=self.drop_, errors='ignore')


class DropRedundant(BaseEstimator, TransformerMixin):
    def __init__(self, threshold):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = X[num_cols(X)].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        self.drop_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        return self

    def transform(self, X):
        return X.drop(columns=self.drop_, errors='ignore')


class ReduceOutliers(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    def __init__(self, skew_limit, iqr_factor):
        self.skew_limit = skew_limit
        self.iqr_factor = iqr_factor

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(float)
        self.n_features_in_ = X.shape[1]
        self.log_ = ((X.min() >= 0) & (X.skew() > self.skew_limit)).to_numpy()
        X = self._log(X.to_numpy())
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        iqr = np.where(q3 > q1, q3 - q1, np.inf)
        self.low_ = q1 - self.iqr_factor * iqr
        self.high_ = q3 + self.iqr_factor * iqr
        return self

    def _log(self, X):
        X = np.array(X, dtype=float)
        X[:, self.log_] = np.log1p(np.clip(X[:, self.log_], 0, None))
        return X

    def transform(self, X):
        return np.clip(self._log(X), self.low_, self.high_)
