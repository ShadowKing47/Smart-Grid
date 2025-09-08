import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import (
    RobustScaler,
    QuantileTransformer,
    StandardScaler
)
from scipy.stats.mstats import winsorize
from typing import Tuple, Optional, Union, Dict, Any
import logging
from config import PreprocessingConfig

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """
    A class for handling data preprocessing tasks including missing value imputation,
    feature scaling, outlier handling, and data validation.
    """
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """
        Initialize the DataPreprocessor with optional configuration.
        
        Args:
            config: Preprocessing configuration. If None, default values will be used.
        """
        self.config = config if config is not None else PreprocessingConfig()
        self.scaler = None
        self.imputer = None
        self.feature_names = None
        
    def validate_data(self, X: pd.DataFrame) -> None:
        """
        Validate input data for correctness and consistency.
        
        Args:
            X: Input DataFrame to validate
            
        Raises:
            ValueError: If data validation fails
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
            
        if X.empty:
            raise ValueError("Input DataFrame is empty")
            
        if X.duplicated().any():
            logger.warning("Duplicate rows found in the dataset. Removing duplicates.")
            X = X.drop_duplicates()
            
        # Check for constant columns
        constant_columns = X.columns[X.nunique() <= 1]
        if not constant_columns.empty:
            logger.warning(f"Constant columns found: {constant_columns.tolist()}")
    
    def handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            X: Input DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values handled
        """
        if X.isnull().sum().sum() == 0:
            return X
            
        strategy = self.config.missing_value_strategy.lower()
        
        if strategy == 'median':
            self.imputer = SimpleImputer(strategy='median')
        elif strategy == 'mean':
            self.imputer = SimpleImputer(strategy='mean')
        elif strategy == 'iterative':
            self.imputer = IterativeImputer(
                max_iter=10,
                random_state=42,
                n_nearest_features=min(5, X.shape[1])
            )
        else:
            raise ValueError(f"Unsupported missing value strategy: {strategy}")
        
        # Store feature names before imputation
        self.feature_names = X.columns.tolist()
        
        # Apply imputation
        X_imputed = self.imputer.fit_transform(X)
        
        # Convert back to DataFrame
        return pd.DataFrame(X_imputed, columns=self.feature_names)
    
    def handle_outliers(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Handle outliers in the dataset using Winsorization.
        
        Args:
            X: Input DataFrame
            
        Returns:
            DataFrame with outliers handled
        """
        if not self.config.winsorize:
            return X
            
        X_processed = X.copy()
        lower, upper = self.config.winsorization_limits
        
        for col in X_processed.select_dtypes(include=['float64', 'int64']).columns:
            X_processed[col] = winsorize(
                X_processed[col],
                limits=(lower, upper),
                nan_policy='raise'
            )
            
        return X_processed
    
    def scale_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Scale features using the specified scaling method.
        
        Args:
            X: Input DataFrame
            
        Returns:
            Scaled DataFrame
        """
        if not self.config.scale_features:
            return X
            
        if self.config.outlier_handling == 'robust':
            self.scaler = RobustScaler()
        elif self.config.outlier_handling == 'quantile':
            self.scaler = QuantileTransformer(
                output_distribution='normal',
                random_state=42
            )
        else:
            self.scaler = StandardScaler()
        
        # Store feature names before scaling
        self.feature_names = X.columns.tolist()
        
        # Apply scaling
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert back to DataFrame
        return pd.DataFrame(X_scaled, columns=self.feature_names)
    
    def preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the complete preprocessing pipeline.
        
        Args:
            X: Raw input DataFrame
            
        Returns:
            Preprocessed DataFrame
            
        Raises:
            ValueError: If preprocessing fails
        """
        try:
            logger.info("Starting data preprocessing...")
            logger.debug(f"Input data shape: {X.shape}")
            
            # Validate input data
            self.validate_data(X)
            
            # Make a copy to avoid modifying the original
            X_processed = X.copy()
            
            # Handle missing values
            if X_processed.isnull().any().any():
                logger.info("Handling missing values...")
                X_processed = self.handle_missing_values(X_processed)
                logger.debug(f"After handling missing values: {X_processed.shape}")
            else:
                logger.info("No missing values found.")
            
            # Handle outliers if enabled
            if self.config.winsorize:
                logger.info("Handling outliers with Winsorization...")
                X_processed = self.handle_outliers(X_processed)
            
            # Scale features if enabled
            if self.config.scale_features:
                logger.info("Scaling features...")
                X_processed = self.scale_features(X_processed)
            
            logger.info("Preprocessing completed successfully")
            logger.debug(f"Output data shape: {X_processed.shape}")
            
            return X_processed
            
        except Exception as e:
            logger.error(f"Error during preprocessing: {str(e)}", exc_info=True)
            raise ValueError(f"Preprocessing failed: {str(e)}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the same transformations to new data.
        
        Args:
            X: New data to transform
            
        Returns:
            Transformed DataFrame
        """
        if self.imputer is None or self.scaler is None:
            raise RuntimeError("Preprocessor has not been fitted. Call preprocess() first.")
            
        X_transformed = X.copy()
        
        # Apply imputation
        if hasattr(self, 'imputer') and self.imputer is not None:
            X_transformed = pd.DataFrame(
                self.imputer.transform(X_transformed),
                columns=self.feature_names
            )
        
        # Apply scaling
        if hasattr(self, 'scaler') and self.scaler is not None:
            X_transformed = pd.DataFrame(
                self.scaler.transform(X_transformed),
                columns=self.feature_names
            )
            
        return X_transformed
