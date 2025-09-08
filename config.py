from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from enum import Enum

class ModelType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"

class PreprocessingConfig(BaseModel):
    missing_value_strategy: str = Field("median", description="Strategy for handling missing values")
    scale_features: bool = Field(True, description="Whether to scale features")
    winsorize: bool = Field(True, description="Whether to apply Winsorization")
    winsorization_limits: tuple = Field((0.05, 0.05), description="Lower and upper quantiles for Winsorization")
    outlier_handling: str = Field("robust", description="Method for handling outliers (robust/quantile)")

class UnsupervisedConfig(BaseModel):
    use_gmm: bool = Field(True, description="Whether to use Gaussian Mixture Models")
    use_hdbscan: bool = Field(True, description="Whether to use HDBSCAN clustering")
    use_isolation_forest: bool = Field(True, description="Whether to use Isolation Forest for anomaly detection")
    n_components_range: List[int] = Field([2, 5], description="Range of components for GMM")
    min_cluster_size: int = Field(5, description="Minimum cluster size for HDBSCAN")
    contamination: float = Field(0.1, description="Contamination parameter for Isolation Forest")

class SupervisedConfig(BaseModel):
    model_type: ModelType = Field(..., description="Type of supervised model")
    models: List[str] = Field(["xgboost", "lightgbm", "random_forest"], 
                             description="List of models to try")
    use_hyperopt: bool = Field(True, description="Whether to perform hyperparameter optimization")
    n_trials: int = Field(50, description="Number of optimization trials")
    cv_folds: int = Field(5, description="Number of cross-validation folds")
    scoring: str = Field("accuracy", description="Scoring metric for classification")
    regression_metric: str = Field("r2", description="Scoring metric for regression")

class DashboardConfig(BaseModel):
    theme: str = Field("light", description="Dashboard theme (light/dark)")
    port: int = Field(8501, description="Port to run the dashboard on")
    debug: bool = Field(False, description="Run in debug mode")
    max_upload_size: int = Field(100, description="Maximum upload size in MB")

class Config(BaseModel):
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    unsupervised: UnsupervisedConfig = Field(default_factory=UnsupervisedConfig)
    supervised: SupervisedConfig
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    
    class Config:
        use_enum_values = True
        extra = "forbid"

# Example configuration
def get_default_config(model_type: ModelType = ModelType.CLASSIFICATION) -> Dict[str, Any]:
    return {
        "preprocessing": {
            "missing_value_strategy": "median",
            "scale_features": True,
            "winsorize": True,
            "winsorization_limits": [0.05, 0.05],
            "outlier_handling": "robust"
        },
        "unsupervised": {
            "use_gmm": True,
            "use_hdbscan": True,
            "use_isolation_forest": True,
            "n_components_range": [2, 5],
            "min_cluster_size": 5,
            "contamination": 0.1
        },
        "supervised": {
            "model_type": model_type.value,
            "models": ["xgboost", "lightgbm", "random_forest"],
            "use_hyperopt": True,
            "n_trials": 50,
            "cv_folds": 5,
            "scoring": "accuracy",
            "regression_metric": "r2"
        },
        "dashboard": {
            "theme": "light",
            "port": 8501,
            "debug": False,
            "max_upload_size": 100
        }
    }
