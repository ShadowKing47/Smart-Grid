"""
Model evaluation and metrics tracking.

This module provides functionality to evaluate models and track their performance
metrics in a standardized way.
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Union, Optional, Tuple
from datetime import datetime

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

from ..config.settings import SUPERVISED_MODELS_DIR, UNSUPERVISED_MODELS_DIR
from .model_persistence import load_model
from ..utils.artifact_manager import artifact_manager

class ModelEvaluator:
    """Handles model evaluation and metrics tracking."""
    
    def __init__(self, model_type: str = 'supervised'):
        """Initialize the ModelEvaluator.
        
        Args:
            model_type: Type of model ('supervised' or 'unsupervised')
        """
        self.model_type = model_type
        self.metrics = {}
    
    def evaluate_supervised(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        y_pred: Optional[np.ndarray] = None,
        y_proba: Optional[np.ndarray] = None,
        task_type: str = 'classification'
    ) -> Dict[str, float]:
        """Evaluate a supervised learning model.
        
        Args:
            model: The trained model
            X_test: Test features
            y_test: True labels
            y_pred: Predicted labels (if None, will use model.predict)
            y_proba: Predicted probabilities (for classification)
            task_type: Type of task ('classification' or 'regression')
            
        Returns:
            Dictionary of metrics
        """
        if y_pred is None:
            y_pred = model.predict(X_test)
        
        metrics = {}
        
        if task_type == 'classification':
            # Classification metrics
            metrics.update({
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
                'f1': f1_score(y_test, y_pred, average='weighted')
            })
            
            # ROC AUC (if probabilities are available)
            if y_proba is not None and hasattr(model, 'classes_') and len(model.classes_) == 2:
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1])
            elif y_proba is not None and hasattr(model, 'classes_') and len(model.classes_) > 2:
                metrics['roc_auc_ovr'] = roc_auc_score(
                    y_test, y_proba, multi_class='ovr', average='weighted'
                )
        
        elif task_type == 'regression':
            # Regression metrics
            metrics.update({
                'mse': mean_squared_error(y_test, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'mae': mean_absolute_error(y_test, y_pred),
                'r2': r2_score(y_test, y_pred)
            })
        
        self.metrics = metrics
        return metrics
    
    def evaluate_unsupervised(
        self,
        model: Any,
        X: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Evaluate an unsupervised learning model.
        
        Args:
            model: The trained model
            X: Input data
            labels: Cluster labels (if None, will use model.labels_ or model.predict(X))
            
        Returns:
            Dictionary of metrics
        """
        if labels is None:
            if hasattr(model, 'labels_'):
                labels = model.labels_
            else:
                labels = model.predict(X)
        
        metrics = {}
        
        # Only calculate metrics if we have more than one cluster and not all points are in one cluster
        unique_labels = np.unique(labels[labels != -1])  # Exclude noise points (-1)
        
        if len(unique_labels) > 1:
            # Silhouette score (higher is better)
            try:
                metrics['silhouette'] = silhouette_score(X, labels)
            except ValueError:
                pass
            
            # Calinski-Harabasz index (higher is better)
            try:
                metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
            except ValueError:
                pass
            
            # Davies-Bouldin index (lower is better)
            try:
                metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
            except ValueError:
                pass
        
        # Count clusters and noise points
        n_clusters = len(unique_labels)
        n_noise = np.sum(labels == -1) if -1 in labels else 0
        
        metrics.update({
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'n_samples': len(X)
        })
        
        self.metrics = metrics
        return metrics
    
    def save_evaluation(
        self,
        model_name: str,
        model_version: str,
        dataset_name: str,
        metrics: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Save evaluation results.
        
        Args:
            model_name: Name of the model
            model_version: Version of the model
            dataset_name: Name of the evaluation dataset
            metrics: Evaluation metrics (if None, use self.metrics)
            metadata: Additional metadata to store
            
        Returns:
            Dictionary with evaluation results
        """
        if metrics is None:
            metrics = self.metrics
        
        if metadata is None:
            metadata = {}
        
        # Create evaluation entry
        evaluation = {
            'model_name': model_name,
            'model_version': model_version,
            'dataset_name': dataset_name,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'metadata': metadata
        }
        
        # Determine save directory based on model type
        if self.model_type == 'supervised':
            eval_dir = SUPERVISED_MODELS_DIR / 'evaluations'
        else:
            eval_dir = UNSUPERVISED_MODELS_DIR / 'evaluations'
        
        eval_dir.mkdir(parents=True, exist_ok=True)
        
        # Save evaluation results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        eval_file = eval_dir / f"{model_name}_{timestamp}.json"
        
        with open(eval_file, 'w') as f:
            json.dump(evaluation, f, indent=2)
        
        # Register the evaluation artifact
        artifact_manager.register_artifact(
            artifact_type=self.model_type,
            name=f"{model_name}_evaluation",
            filepath=eval_file,
            metadata={
                'model_name': model_name,
                'model_version': model_version,
                'dataset_name': dataset_name,
                'metrics': list(metrics.keys()),
                **metadata
            }
        )
        
        return evaluation

def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: Optional[np.ndarray] = None,
    model_type: str = 'supervised',
    task_type: str = 'classification',
    model_name: Optional[str] = None,
    dataset_name: str = 'test',
    **kwargs
) -> Dict[str, Any]:
    """Convenience function to evaluate a model.
    
    Args:
        model: The trained model
        X_test: Test features
        y_test: Test labels (for supervised learning)
        model_type: Type of model ('supervised' or 'unsupervised')
        task_type: For supervised models, type of task ('classification' or 'regression')
        model_name: Name of the model (for saving results)
        dataset_name: Name of the evaluation dataset
        **kwargs: Additional arguments for the evaluator
        
    Returns:
        Dictionary with evaluation results
    """
    evaluator = ModelEvaluator(model_type=model_type)
    
    if model_type == 'supervised':
        if y_test is None:
            raise ValueError("y_test must be provided for supervised evaluation")
        
        # Get predictions
        y_pred = model.predict(X_test)
        y_proba = None
        
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)
        
        # Evaluate
        metrics = evaluator.evaluate_supervised(
            model=model,
            X_test=X_test,
            y_test=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            task_type=task_type
        )
    else:
        # Unsupervised evaluation
        metrics = evaluator.evaluate_unsupervised(model, X_test, **kwargs)
    
    # Save evaluation if model name is provided
    if model_name:
        model_version = getattr(model, 'version_', '1.0.0')
        return evaluator.save_evaluation(
            model_name=model_name,
            model_version=model_version,
            dataset_name=dataset_name,
            metrics=metrics,
            metadata=kwargs.get('metadata')
        )
    
    return metrics
