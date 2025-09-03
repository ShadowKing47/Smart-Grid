"""
Data validation utilities for the ML pipeline.

This module provides functionality to validate data at different stages
of the pipeline to ensure data quality and consistency.
"""
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple
import pandas as pd
import numpy as np
import json
from dataclasses import dataclass

from ..config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, LABELED_DATA_DIR

@dataclass
class ValidationResult:
    """Container for validation results."""
    is_valid: bool
    message: str
    errors: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'is_valid': self.is_valid,
            'message': self.message,
            'error_count': len(self.errors),
            'errors': self.errors
        }
    
    def __bool__(self):
        return self.is_valid

class DataValidator:
    """Validates data at different stages of the pipeline."""
    
    def __init__(self):
        self.validators = {
            'raw': self._validate_raw_data,
            'processed': self._validate_processed_data,
            'labeled': self._validate_labeled_data
        }
    
    def validate(
        self,
        data: Union[pd.DataFrame, str, Path],
        stage: str = 'raw',
        schema: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> ValidationResult:
        """Validate data at a specific pipeline stage.
        
        Args:
            data: DataFrame or path to the data file
            stage: Pipeline stage ('raw', 'processed', or 'labeled')
            schema: Optional schema to validate against
            **kwargs: Additional arguments for the specific validator
            
        Returns:
            ValidationResult object
        """
        if stage not in self.validators:
            return ValidationResult(
                is_valid=False,
                message=f"Invalid stage: {stage}. Must be one of {list(self.validators.keys())}",
                errors=[{'error': 'invalid_stage', 'details': f"Stage must be one of {list(self.validators.keys())}"}]
            )
        
        # Load data if a path is provided
        if isinstance(data, (str, Path)):
            try:
                data = pd.read_parquet(data) if str(data).endswith('.parquet') else pd.read_csv(data)
            except Exception as e:
                return ValidationResult(
                    is_valid=False,
                    message=f"Failed to load data: {str(e)}",
                    errors=[{'error': 'load_error', 'details': str(e)}]
                )
        
        # Run the appropriate validator
        return self.validators[stage](data, schema=schema, **kwargs)
    
    def _validate_raw_data(
        self,
        data: pd.DataFrame,
        schema: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> ValidationResult:
        """Validate raw data.
        
        Args:
            data: DataFrame to validate
            schema: Expected schema (column names and dtypes)
            
        Returns:
            ValidationResult object
        """
        errors = []
        
        # Check for empty data
        if data.empty:
            errors.append({
                'error': 'empty_dataframe',
                'details': 'The DataFrame is empty.'
            })
        
        # Check for required columns if schema is provided
        if schema and 'required_columns' in schema:
            missing_columns = [col for col in schema['required_columns'] if col not in data.columns]
            if missing_columns:
                errors.append({
                    'error': 'missing_columns',
                    'details': f'Missing required columns: {missing_columns}'
                })
        
        # Check data types if schema is provided
        if schema and 'dtypes' in schema:
            for col, expected_dtype in schema['dtypes'].items():
                if col in data.columns:
                    actual_dtype = str(data[col].dtype)
                    if actual_dtype != expected_dtype:
                        errors.append({
                            'error': 'invalid_dtype',
                            'column': col,
                            'details': f'Expected {expected_dtype}, got {actual_dtype}'
                        })
        
        # Check for missing values
        if not data.empty:
            missing = data.isnull().sum()
            missing = missing[missing > 0]
            if not missing.empty:
                errors.append({
                    'error': 'missing_values',
                    'details': f'Columns with missing values: {missing.to_dict()}'
                })
        
        # Check for duplicate rows
        if not data.empty and data.duplicated().any():
            errors.append({
                'error': 'duplicate_rows',
                'details': f'Found {data.duplicated().sum()} duplicate rows.'
            })
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            message=f"Found {len(errors)} validation issues" if errors else "Data is valid",
            errors=errors
        )
    
    def _validate_processed_data(
        self,
        data: pd.DataFrame,
        schema: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> ValidationResult:
        """Validate processed data.
        
        Args:
            data: DataFrame to validate
            schema: Expected schema (column names and dtypes)
            
        Returns:
            ValidationResult object
        """
        # First run raw data validations
        result = self._validate_raw_data(data, schema)
        errors = result.errors
        
        # Additional validations for processed data
        if not data.empty:
            # Check for infinite values
            inf_cols = data.select_dtypes(include=[np.number]).apply(lambda x: np.isinf(x).any())
            inf_cols = inf_cols[inf_cols].index.tolist()
            if inf_cols:
                errors.append({
                    'error': 'infinite_values',
                    'details': f'Columns with infinite values: {inf_cols}'
                })
            
            # Check for constant columns
            constant_cols = data.columns[data.nunique() <= 1].tolist()
            if constant_cols:
                errors.append({
                    'error': 'constant_columns',
                    'details': f'Columns with constant values: {constant_cols}'
                })
            
            # Check for outliers if numerical columns exist
            if data.select_dtypes(include=[np.number]).shape[1] > 0:
                # Simple outlier detection using IQR
                num_data = data.select_dtypes(include=[np.number])
                q1 = num_data.quantile(0.25)
                q3 = num_data.quantile(0.75)
                iqr = q3 - q1
                
                # Define outliers as values outside of Q1 - 3*IQR and Q3 + 3*IQR
                outlier_mask = (num_data < (q1 - 3 * iqr)) | (num_data > (q3 + 3 * iqr))
                outlier_cols = outlier_mask.any()
                outlier_cols = outlier_cols[outlier_cols].index.tolist()
                
                if outlier_cols:
                    errors.append({
                        'error': 'potential_outliers',
                        'details': f'Columns with potential outliers: {outlier_cols}'
                    })
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            message=f"Found {len(errors)} validation issues" if errors else "Data is valid",
            errors=errors
        )
    
    def _validate_labeled_data(
        self,
        data: pd.DataFrame,
        label_columns: List[str],
        schema: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> ValidationResult:
        """Validate labeled data.
        
        Args:
            data: DataFrame to validate
            label_columns: List of column names containing labels
            schema: Expected schema (column names and dtypes)
            
        Returns:
            ValidationResult object
        """
        # First run processed data validations
        result = self._validate_processed_data(data, schema)
        errors = result.errors
        
        # Check that label columns exist
        missing_label_cols = [col for col in label_columns if col not in data.columns]
        if missing_label_cols:
            errors.append({
                'error': 'missing_label_columns',
                'details': f'Missing label columns: {missing_label_cols}'
            })
        
        # Check for missing values in label columns
        if not data.empty and label_columns:
            for col in label_columns:
                if col in data.columns and data[col].isnull().any():
                    errors.append({
                        'error': 'missing_labels',
                        'column': col,
                        'details': f'Found {data[col].isnull().sum()} missing values in label column.'
                    })
        
        # Check class distribution for classification tasks
        if not data.empty and label_columns:
            for col in label_columns:
                if col in data.columns and data[col].dtype in ['object', 'category']:
                    class_counts = data[col].value_counts(normalize=True)
                    if len(class_counts) == 1:
                        errors.append({
                            'error': 'single_class',
                            'column': col,
                            'details': 'Only one class present in the data.'
                        })
                    elif (class_counts < 0.01).any():
                        rare_classes = class_counts[class_counts < 0.01].index.tolist()
                        errors.append({
                            'error': 'rare_classes',
                            'column': col,
                            'details': f'Rare classes (<1%): {rare_classes}'
                        })
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            message=f"Found {len(errors)} validation issues" if errors else "Data is valid",
            errors=errors
        )

# Global instance for convenience
data_validator = DataValidator()
