"""Module for feature scaling and normalization."""
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class RobustFeatureScaler(BaseEstimator, TransformerMixin):
    """
    A robust feature scaler that handles outliers using RobustScaler.
    
    Parameters:
    -----------
    with_centering : bool, default=True
        If True, center the data before scaling.
    with_scaling : bool, default=True
        If True, scale the data to interquartile range.
    quantile_range : tuple (q_min, q_max), default=(25.0, 75.0)
        Quantile range for scaling. Must be between 0 and 100.
    """
    
    def __init__(self, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0)):
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
        self.scaler_ = None
        
    def fit(self, X, y=None):
        """Compute the median and quantiles to be used for scaling."""
        self.scaler_ = RobustScaler(
            with_centering=self.with_centering,
            with_scaling=self.with_scaling,
            quantile_range=self.quantile_range
        )
        self.scaler_.fit(X)
        return self
    
    def transform(self, X):
        """Scale features of X according to feature_range."""
        check_is_fitted(self, 'scaler_')
        return self.scaler_.transform(X)
    
    def fit_transform(self, X, y=None, **fit_params):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X)
    
    def inverse_transform(self, X):
        """Scale back the data to the original representation."""
        check_is_fitted(self, 'scaler_')
        return self.scaler_.inverse_transform(X)
