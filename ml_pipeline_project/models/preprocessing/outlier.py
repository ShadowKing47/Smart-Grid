"""Module for handling outliers in the dataset."""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class Winsorizer(BaseEstimator, TransformerMixin):
    """
    A transformer that caps extreme values using winsorization.
    
    Parameters:
    -----------
    limits : tuple or float, default=(0.01, 0.99)
        Tuple of the percentages to cut on each side of the data.
        If single value, limits on both sides will be the same.
    """
    
    def __init__(self, limits=(0.01, 0.99)):
        self.limits = limits
        self.lower_bounds_ = None
        self.upper_bounds_ = None
        
    def fit(self, X, y=None):
        """Compute the percentiles used for winsorization."""
        if isinstance(self.limits, (int, float)):
            limits = (self.limits, 1 - self.limits)
        else:
            limits = self.limits
            
        # Calculate percentiles for each feature
        self.lower_bounds_ = np.percentile(X, limits[0] * 100, axis=0)
        self.upper_bounds_ = np.percentile(X, limits[1] * 100, axis=0)
        return self
    
    def transform(self, X):
        """Apply winsorization to the data."""
        check_is_fitted(self, ['lower_bounds_', 'upper_bounds_'])
        
        X = X.copy()
        for i in range(X.shape[1]):
            X[:, i] = np.clip(X[:, i], self.lower_bounds_[i], self.upper_bounds_[i])
        return X
    
    def fit_transform(self, X, y=None, **fit_params):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X)


class OutlierDetector(BaseEstimator, TransformerMixin):
    """
    A transformer that detects and optionally removes outliers using IQR or Z-score.
    
    Parameters:
    -----------
    method : str, default='iqr'
        Method to detect outliers. Options: 'iqr' or 'zscore'.
    threshold : float, default=3.0
        Threshold for outlier detection.
    action : str, default='clip'
        What to do with outliers. Options: 'clip', 'remove', 'mark'.
    """
    
    def __init__(self, method='iqr', threshold=3.0, action='clip'):
        self.method = method
        self.threshold = threshold
        self.action = action
        self.lower_bounds_ = None
        self.upper_bounds_ = None
        self.col_means_ = None
        self.col_stds_ = None
        
    def fit(self, X, y=None):
        """Compute statistics needed for outlier detection."""
        if self.method == 'iqr':
            q1 = np.percentile(X, 25, axis=0)
            q3 = np.percentile(X, 75, axis=0)
            iqr = q3 - q1
            self.lower_bounds_ = q1 - self.threshold * iqr
            self.upper_bounds_ = q3 + self.threshold * iqr
        elif self.method == 'zscore':
            self.col_means_ = np.mean(X, axis=0)
            self.col_stds_ = np.std(X, axis=0)
            self.lower_bounds_ = self.col_means_ - self.threshold * self.col_stds_
            self.upper_bounds_ = self.col_means_ + self.threshold * self.col_stds_
        else:
            raise ValueError(f"Unsupported method: {self.method}")
        return self
    
    def transform(self, X):
        """Apply outlier handling to the data."""
        check_is_fitted(self, ['lower_bounds_', 'upper_bounds_'])
        
        if self.action == 'remove':
            mask = np.ones(X.shape[0], dtype=bool)
            for i in range(X.shape[1]):
                col = X[:, i]
                mask &= (col >= self.lower_bounds_[i]) & (col <= self.upper_bounds_[i])
            return X[mask]
            
        X = X.copy()
        if self.action in ['clip', 'mark']:
            for i in range(X.shape[1]):
                if self.action == 'clip':
                    X[:, i] = np.clip(X[:, i], self.lower_bounds_[i], self.upper_bounds_[i])
                else:  # mark
                    X = np.column_stack([X, np.zeros(X.shape[0])])
                    for j in range(X.shape[0]):
                        if (X[j, i] < self.lower_bounds_[i] or 
                            X[j, i] > self.upper_bounds_[i]):
                            X[j, -1] = 1  # Mark as outlier
        return X
    
    def fit_transform(self, X, y=None, **fit_params):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X)
