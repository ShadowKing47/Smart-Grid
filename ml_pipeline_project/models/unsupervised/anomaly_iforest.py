"""Isolation Forest anomaly detection implementation."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.base import BaseEstimator, OutlierMixin

class AnomalyDetector(BaseEstimator, OutlierMixin):
    """
    Anomaly detection using Isolation Forest with automatic contamination estimation.
    
    Parameters:
    -----------
    contamination : float or 'auto', default='auto'
        The amount of contamination of the data set, i.e. the proportion
        of outliers in the data set. If 'auto', it will be estimated from the data.
    n_estimators : int, default=100
        The number of base estimators in the ensemble.
    max_samples : int, float or 'auto', default='auto'
        The number of samples to draw from X to train each base estimator.
    random_state : int, RandomState instance, default=None
        Controls the random seed for reproducibility.
    """
    
    def __init__(self, contamination='auto', n_estimators=100, 
                 max_samples='auto', random_state=None):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.iforest_ = None
        self.threshold_ = None
        self.contamination_ = None
        
    def fit(self, X, y=None):
        """
        Fit the Isolation Forest model.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : Ignored
            Not used, present for API consistency.
            
        Returns:
        --------
        self : object
            Fitted estimator.
        """
        # If contamination is 'auto', estimate it using the median absolute deviation
        if self.contamination == 'auto':
            # Use a simple heuristic to estimate contamination
            from scipy import stats
            from sklearn.covariance import MinCovDet
            
            try:
                # Robust covariance estimation
                cov = MinCovDet(random_state=self.random_state).fit(X)
                mahal_dist = cov.mahalanobis(X - np.median(X, axis=0))
                # Use median absolute deviation to detect outliers
                mad = np.median(np.abs(mahal_dist - np.median(mahal_dist)))
                # Use 3 MADs as threshold (approximately 99.7% for normal distribution)
                threshold = np.median(mahal_dist) + 3 * 1.4826 * mad
                self.contamination_ = np.mean(mahal_dist > threshold)
            except:
                # Fallback to a small contamination value
                self.contamination_ = 0.01
                
            # Ensure contamination is within reasonable bounds
            self.contamination_ = np.clip(self.contamination_, 0.01, 0.5)
        else:
            self.contamination_ = self.contamination
        
        # Initialize and fit Isolation Forest
        self.iforest_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination_,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.iforest_.fit(X)
        
        # Compute decision function to find threshold
        scores = -self.iforest_.score_samples(X)  # Higher is more anomalous
        self.threshold_ = np.percentile(scores, 100 * (1 - self.contamination_))
        
        return self
    
    def predict(self, X):
        """
        Predict if samples are outliers or not.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Data to predict.
            
        Returns:
        --------
        is_outlier : ndarray of shape (n_samples,)
            For each observation, tells whether or not it should be considered
            as an outlier according to the fitted model. 1 stands for inlier
            and -1 for outlier.
        """
        check_is_fitted(self, 'iforest_')
        return self.iforest_.predict(X)
    
    def decision_function(self, X):
        """
        Average anomaly score of X of the base classifiers.
        
        The anomaly score of an input sample is computed as the mean anomaly score
        of the trees in the forest.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
            
        Returns:
        --------
        scores : ndarray of shape (n_samples,)
            The anomaly score of the input samples.
            The lower, the more abnormal.
        """
        check_is_fitted(self, 'iforest_')
        return -self.iforest_.score_samples(X)  # Higher is more anomalous
    
    def predict_proba(self, X, method='linear'):
        """
        Predict probability of a sample being an outlier.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        method : {'linear', 'sigmoid'}, default='linear'
            Method to convert decision scores to probabilities.
            
        Returns:
        --------
        proba : ndarray of shape (n_samples, 2)
            The probability of samples being inliers (first column) or
            outliers (second column).
        """
        check_is_fitted(self, 'iforest_')
        
        scores = self.decision_function(X)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        
        if method == 'linear':
            proba = np.column_stack([1 - scores, scores])
        elif method == 'sigmoid':
            from scipy.special import expit
            proba = np.column_stack([1 - expit(scores), expit(scores)])
        else:
            raise ValueError("method must be 'linear' or 'sigmoid'")
            
        return proba
    
    def get_anomaly_scores(self, X):
        """
        Get anomaly scores for each sample.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
            
        Returns:
        --------
        scores : ndarray of shape (n_samples,)
            The anomaly score of each sample (higher is more anomalous).
        """
        return self.decision_function(X)
