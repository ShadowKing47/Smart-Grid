"""Module for handling missing values in the dataset."""
import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class RobustImputer(BaseEstimator, TransformerMixin):
    """
    A robust imputer that handles missing values using either median or KNN imputation.
    
    Parameters:
    -----------
    strategy : str, default='median'
        The imputation strategy.
        - 'median': replace missing values with the median of each column
        - 'knn': replace missing values using the k-Nearest Neighbors approach
    n_neighbors : int, default=5
        Number of neighbors to use for KNN imputation.
    """
    
    def __init__(self, strategy='median', n_neighbors=5):
        self.strategy = strategy
        self.n_neighbors = n_neighbors
        self.imputer_ = None
        
    def fit(self, X, y=None):
        """Fit the imputer on X."""
        if self.strategy == 'median':
            self.imputer_ = SimpleImputer(strategy='median')
        elif self.strategy == 'knn':
            self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
        else:
            raise ValueError(f"Unsupported imputation strategy: {self.strategy}")
            
        self.imputer_.fit(X)
        return self
    
    def transform(self, X):
        """Impute all missing values in X."""
        check_is_fitted(self, 'imputer_')
        return self.imputer_.transform(X)
    
    def fit_transform(self, X, y=None, **fit_params):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X)
