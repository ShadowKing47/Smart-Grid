import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Any
import logging
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, make_scorer
)
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
import optuna
import shap
import lime
import lime.lime_tabular
from config import SupervisedConfig, ModelType

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SupervisedModel:
    """A class for training and evaluating supervised learning models."""
    
    def __init__(self, config: SupervisedConfig):
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importances_ = None
        self.explainer = None
        self.is_fitted_ = False
        
        # Model mapping
        self.model_map = {
            'random_forest': {
                'classification': RandomForestClassifier,
                'regression': RandomForestRegressor
            },
            'xgboost': {
                'classification': XGBClassifier,
                'regression': XGBRegressor
            },
            'lightgbm': {
                'classification': LGBMClassifier,
                'regression': LGBMRegressor
            },
            'catboost': {
                'classification': CatBoostClassifier,
                'regression': CatBoostRegressor
            },
            'svm': {
                'classification': SVC,
                'regression': SVR
            },
            'logistic_regression': {
                'classification': LogisticRegression,
                'regression': None
            },
            'ridge': {'regression': Ridge},
            'lasso': {'regression': Lasso},
            'elasticnet': {'regression': ElasticNet}
        }
    
    def _get_model_class(self, model_name: str):
        """Get model class based on name and task type."""
        model_class = self.model_map.get(model_name, {}).get(self.config.model_type)
        if model_class is None:
            raise ValueError(f"Model {model_name} not supported for {self.config.model_type}")
        return model_class
    
    def _optimize_hyperparameters(self, model_name: str, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimize hyperparameters using Optuna."""
        def objective(trial):
            params = {}
            if model_name == 'random_forest':
                params.update({
                    'n_estimators': trial.suggest_int('n_estimators', 50, 200, 50),
                    'max_depth': trial.suggest_int('max_depth', 3, 20, 1),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 10, 1)
                })
            elif model_name in ['xgboost', 'lightgbm']:
                params.update({
                    'n_estimators': trial.suggest_int('n_estimators', 50, 200, 50),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    'max_depth': trial.suggest_int('max_depth', 3, 10, 1)
                })
            
            model_class = self._get_model_class(model_name)
            model = model_class(**params, random_state=42, n_jobs=-1)
            score = cross_val_score(
                model, X, y, 
                cv=self.config.cv_folds,
                scoring=self.config.scoring if self.config.model_type == 'classification' else 'r2'
            ).mean()
            return score
        
        study = optuna.create_study(
            direction='maximize' if self.config.model_type == 'classification' else 'minimize'
        )
        study.optimize(objective, n_trials=self.config.n_trials, n_jobs=1)
        return study.best_params
    
    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: np.ndarray) -> Dict:
        """Train the model with optional hyperparameter optimization."""
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        
        X_scaled = self.scaler.fit_transform(X)
        
        # Get model class and initialize with default params
        model_name = self.config.models[0] if self.config.models else 'random_forest'
        model_class = self._get_model_class(model_name)
        
        # Hyperparameter optimization
        if self.config.use_hyperopt and self.config.n_trials > 0:
            best_params = self._optimize_hyperparameters(model_name, X_scaled, y)
            model = model_class(**best_params, random_state=42, n_jobs=-1)
        else:
            model = model_class(random_state=42, n_jobs=-1)
        
        # Train model
        model.fit(X_scaled, y)
        self.model = model
        self.is_fitted_ = True
        
        # Store feature importances if available
        if hasattr(model, 'feature_importances_'):
            self.feature_importances_ = model.feature_importances_
        
        return self._evaluate_model(X_scaled, y)
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Make predictions using the trained model."""
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
            
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def _evaluate_model(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance."""
        y_pred = self.model.predict(X)
        
        if self.config.model_type == 'classification':
            metrics = {
                'accuracy': accuracy_score(y, y_pred),
                'precision': precision_score(y, y_pred, average='weighted'),
                'recall': recall_score(y, y_pred, average='weighted'),
                'f1': f1_score(y, y_pred, average='weighted')
            }
            if hasattr(self.model, 'predict_proba') and len(np.unique(y)) == 2:
                metrics['roc_auc'] = roc_auc_score(y, self.model.predict_proba(X)[:, 1])
        else:
            metrics = {
                'mse': mean_squared_error(y, y_pred),
                'mae': mean_absolute_error(y, y_pred),
                'r2': r2_score(y, y_pred)
            }
        
        return metrics
    
    def explain(self, X: Union[np.ndarray, pd.DataFrame], instance_idx: int = 0) -> Dict:
        """Generate model explanations using SHAP and LIME."""
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
            
        X_scaled = self.scaler.transform(X)
        instance = X_scaled[instance_idx:instance_idx+1]
        
        # SHAP explanation
        if hasattr(self.model, 'predict_proba'):
            explainer = shap.Explainer(self.model.predict_proba, X_scaled)
            shap_values = explainer(instance)
        else:
            explainer = shap.Explainer(self.model.predict, X_scaled)
            shap_values = explainer(instance)
        
        # LIME explanation
        lime_exp = lime.lime_tabular.LimeTabularExplainer(
            X_scaled,
            feature_names=self.feature_names,
            class_names=['class_0', 'class_1'] if self.config.model_type == 'classification' else None,
            mode='classification' if self.config.model_type == 'classification' else 'regression',
            random_state=42
        )
        
        return {
            'shap_values': shap_values,
            'lime_explainer': lime_exp
        }
