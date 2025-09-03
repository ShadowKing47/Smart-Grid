"""
Random Forest classifier implementation for supervised learning.
"""
from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

class RandomForestModel:
    """
    Wrapper class for Random Forest classifier with additional utilities.
    
    Parameters:
    -----------
    n_estimators : int, default=100
        Number of trees in the forest.
    max_depth : int, default=None
        Maximum depth of the tree.
    class_weight : str or dict, default='balanced'
        Weights associated with classes.
    random_state : int, default=42
        Random seed for reproducibility.
    n_jobs : int, default=-1
        Number of CPU cores to use.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 class_weight: str = 'balanced', random_state: int = 42, n_jobs: int = -1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs
        )
        self.feature_importances_ = None
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              cv: Optional[int] = None, scoring: str = 'f1_weighted') -> Dict[str, Any]:
        """
        Train the Random Forest model.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.
        cv : int, optional
            Number of cross-validation folds.
        scoring : str, default='f1_weighted'
            Scoring metric for cross-validation.
            
        Returns:
        --------
        dict
            Dictionary containing training results and metrics.
        """
        # Train the model
        self.model.fit(X, y)
        
        # Get feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        # Get predictions
        y_pred = self.model.predict(X)
        
        # Calculate metrics
        metrics = {
            'train_accuracy': accuracy_score(y, y_pred),
            'classification_report': classification_report(y, y_pred, output_dict=True)
        }
        
        # Perform cross-validation if specified
        if cv is not None:
            cv_scores = cross_val_score(
                self.model, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs
            )
            metrics['cv_scores'] = cv_scores.tolist()
            metrics['mean_cv_score'] = np.mean(cv_scores)
            metrics['std_cv_score'] = np.std(cv_scores)
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Input data.
            
        Returns:
        --------
        ndarray
            Predicted class labels.
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for X.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Input data.
            
        Returns:
        --------
        ndarray of shape (n_samples, n_classes)
            Class probabilities.
        """
        return self.model.predict_proba(X)
    
    def get_feature_importances(self, feature_names: list = None) -> Dict[str, float]:
        """
        Get feature importances.
        
        Parameters:
        -----------
        feature_names : list, optional
            List of feature names. If None, indices will be used.
            
        Returns:
        --------
        dict
            Dictionary mapping feature names to their importance scores.
        """
        if self.feature_importances_ is None:
            raise ValueError("Model has not been trained yet.")
            
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.feature_importances_))]
            
        return dict(zip(feature_names, self.feature_importances_))
    
    def save_model(self, filepath: str) -> None:
        """
        Save the model to disk.
        
        Parameters:
        -----------
        filepath : str
            Path where the model should be saved.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'RandomForestModel':
        """
        Load a saved model from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model.
            
        Returns:
        --------
        RandomForestModel
            Loaded model instance.
        """
        model = cls()
        model.model = joblib.load(filepath)
        model.feature_importances_ = model.model.feature_importances_
        return model

def train_random_forest(X: np.ndarray, y: np.ndarray, params: Optional[Dict[str, Any]] = None) -> Tuple[RandomForestModel, Dict[str, Any]]:
    """
    Train a Random Forest classifier.
    
    Parameters:
    -----------
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,)
        Target values.
    params : dict, optional
        Dictionary of parameters to pass to the RandomForestClassifier.
        
    Returns:
    --------
    tuple
        (trained_model, metrics)
    """
    if params is None:
        params = {}
    
    # Create and train the model
    model = RandomForestModel(**params)
    metrics = model.train(X, y)
    
    return model, metrics
