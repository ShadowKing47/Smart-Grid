"""
Data validation and schema enforcement for secure data processing.

This module provides functionality to validate and sanitize input data
before it enters the processing pipeline, preventing injection attacks
and ensuring data integrity.
"""
import re
import json
from typing import Dict, List, Any, Optional, Union, TypeVar, Type, Tuple
from pathlib import Path
from datetime import datetime, date
import pandas as pd
import numpy as np
from pydantic import BaseModel, ValidationError, Field, create_model
from functools import wraps
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Type aliases
DataFrame = TypeVar('DataFrame', bound=pd.DataFrame)
JSONType = Union[Dict[str, Any], List[Any], str, int, float, bool, None]

class ExpectedSchemaError(ValueError):
    """Raised when data doesn't match the expected schema."""
    def __init__(self, message: str, errors: Optional[Dict[str, Any]] = None):
        self.errors = errors or {}
        super().__init__(message)

class InvalidDataError(ValueError):
    """Raised when data fails validation checks."""
    def __init__(self, message: str, field: Optional[str] = None, value: Any = None):
        self.field = field
        self.value = value
        super().__init__(message)

def sanitize_string(value: str) -> str:
    """Remove potentially dangerous characters from a string.
    
    Args:
        value: Input string to sanitize
        
    Returns:
        Sanitized string with control characters removed
    """
    if not isinstance(value, str):
        return value
    # Remove control characters except \t, \n, \r
    sanitized = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]', '', value)
    # Remove potentially dangerous patterns
    sanitized = re.sub(r'[\\/;|&$<>`]', '', sanitized)
    return sanitized.strip()

def validate_categorical(value: Any, allowed_values: List[Any]) -> bool:
    """Validate that a value is in the allowed set of categorical values.
    
    Args:
        value: Value to check
        allowed_values: List of allowed values
        
    Returns:
        bool: True if value is valid, False otherwise
    """
    return value in allowed_values

def validate_schema(
    df: pd.DataFrame,
    expected_schema: Dict[str, Dict[str, Any]],
    strict: bool = True
) -> Tuple[bool, Dict[str, List[str]]]:
    """Validate a pandas DataFrame against an expected schema.
    
    Args:
        df: Input DataFrame to validate
        expected_schema: Dictionary defining the expected schema
                        Example: {
                            'column1': {'type': 'int', 'required': True},
                            'column2': {'type': 'str', 'max_length': 100}
                        }
        strict: If True, raises exceptions on validation failures
               
    Returns:
        Tuple of (is_valid, errors) where errors is a dictionary
        mapping column names to lists of error messages
        
    Raises:
        ExpectedSchemaError: If validation fails and strict=True
    """
    if not isinstance(df, pd.DataFrame):
        error_msg = "Input must be a pandas DataFrame"
        if strict:
            raise ExpectedSchemaError(error_msg)
        return False, {'_schema': [error_msg]}
    
    errors = {}
    
    # Check for missing required columns
    required_columns = [col for col, rules in expected_schema.items() 
                       if rules.get('required', True)]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        errors['_missing_columns'] = missing_columns
    
    # Check for extra columns if strict mode
    if strict:
        extra_columns = [col for col in df.columns if col not in expected_schema]
        if extra_columns:
            errors['_extra_columns'] = extra_columns
    
    # Check each column against its schema
    for col, rules in expected_schema.items():
        if col not in df.columns:
            continue
            
        col_errors = []
        col_data = df[col]
        
        # Check data type
        expected_type = rules.get('type')
        if expected_type:
            type_check = _check_type(col_data, expected_type)
            if not type_check[0]:
                col_errors.append(f"Expected type {expected_type}, got {type_check[1]}")
        
        # Check for null values if required
        if rules.get('required', True) and col_data.isnull().any():
            col_errors.append("Contains null values")
        
        # Check min/max values for numeric types
        if pd.api.types.is_numeric_dtype(col_data):
            if 'min_value' in rules and col_data.min() < rules['min_value']:
                col_errors.append(f"Value below minimum {rules['min_value']}")
            if 'max_value' in rules and col_data.max() > rules['max_value']:
                col_errors.append(f"Value above maximum {rules['max_value']}")
        
        # Check string length
        if pd.api.types.is_string_dtype(col_data):
            max_len = rules.get('max_length')
            if max_len is not None:
                str_lengths = col_data.astype(str).str.len()
                if (str_lengths > max_len).any():
                    col_errors.append(f"String exceeds maximum length of {max_len}")
        
        # Check categorical values
        if 'allowed_values' in rules:
            invalid = ~col_data.isin(rules['allowed_values'])
            if invalid.any():
                col_errors.append(f"Contains values not in {rules['allowed_values']}")
        
        if col_errors:
            errors[col] = col_errors
    
    is_valid = len(errors) == 0
    
    if not is_valid and strict:
        raise ExpectedSchemaError("Data validation failed", errors)
    
    return is_valid, errors

def _check_type(series: pd.Series, type_name: str) -> Tuple[bool, str]:
    """Check if a pandas Series matches the expected type."""
    type_map = {
        'int': pd.api.types.is_integer_dtype,
        'float': pd.api.types.is_float_dtype,
        'numeric': pd.api.types.is_numeric_dtype,
        'string': pd.api.types.is_string_dtype,
        'datetime': pd.api.types.is_datetime64_any_dtype,
        'bool': pd.api.types.is_bool_dtype,
        'category': pd.api.types.is_categorical_dtype
    }
    
    if type_name not in type_map:
        return False, f"Unknown type: {type_name}"
    
    check_func = type_map[type_name]
    actual_type = str(series.dtype)
    
    return check_func(series), actual_type

def validate_json(
    payload: Union[str, bytes, Dict[str, Any], List[Any]],
    schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
    strict: bool = True
) -> Tuple[bool, Dict[str, Any]]:
    """Validate JSON payload against a schema.
    
    Args:
        payload: JSON string, bytes, or parsed JSON object
        schema: Either a Pydantic model class or a JSON Schema dictionary
        strict: If True, raises exceptions on validation failures
        
    Returns:
        Tuple of (is_valid, result) where result is either the parsed data
        or a dictionary of validation errors
        
    Raises:
        InvalidDataError: If validation fails and strict=True
    """
    # Parse JSON if needed
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON: {str(e)}"
            if strict:
                raise InvalidDataError(error_msg) from e
            return False, {'_parse_error': error_msg}
    
    # If no schema provided, just return the parsed JSON
    if schema is None:
        return True, payload
    
    # Validate against Pydantic model
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        try:
            model = schema(**payload) if isinstance(payload, dict) else schema(payload)
            return True, model.dict()
        except ValidationError as e:
            if strict:
                raise InvalidDataError("Validation failed") from e
            return False, json.loads(e.json())
    
    # Validate against JSON Schema
    if isinstance(schema, dict):
        try:
            from jsonschema import validate, ValidationError as JSONSchemaError
            validate(instance=payload, schema=schema)
            return True, payload
        except ImportError:
            logger.warning("jsonschema not installed, skipping validation")
            return True, payload
        except JSONSchemaError as e:
            if strict:
                raise InvalidDataError(f"Schema validation failed: {str(e)}") from e
            return False, {'_schema_error': str(e)}
    
    error_msg = "Schema must be a Pydantic model or JSON Schema dictionary"
    if strict:
        raise ValueError(error_msg)
    return False, {'_error': error_msg}

def sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitize a DataFrame by cleaning column names and string values.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Sanitized DataFrame
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Clean column names
    df.columns = [sanitize_string(str(col)) for col in df.columns]
    
    # Clean string columns
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).apply(sanitize_string)
    
    return df

def validate_and_sanitize(
    data: Union[pd.DataFrame, Dict[str, Any], str, bytes],
    schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
    strict: bool = True
) -> Union[Tuple[bool, Union[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]], Dict[str, Any]], 
           Union[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]]]:
    """Validate and sanitize input data.
    
    Args:
        data: Input data (DataFrame, dict, or JSON string/bytes)
        schema: Validation schema
        strict: If True, raises exceptions on validation failures
        
    Returns:
        If strict=False, returns a tuple of (is_valid, sanitized_data, errors)
        If strict=True, returns the sanitized data directly
    """
    errors = {}
    
    # Convert input to appropriate format
    if isinstance(data, (str, bytes)):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON: {str(e)}"
            if strict:
                raise InvalidDataError(error_msg) from e
            return False, None, {'_parse_error': error_msg}
    
    # Handle DataFrame or dict/list of dicts
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, list) and all(isinstance(x, dict) for x in data):
        df = pd.DataFrame(data)
    else:
        error_msg = "Input must be a DataFrame, dict, list of dicts, or JSON string/bytes"
        if strict:
            raise InvalidDataError(error_msg)
        return False, None, {'_error': error_msg}
    
    # Sanitize the DataFrame
    sanitized_df = sanitize_dataframe(df)
    
    # Validate against schema if provided
    if schema is not None:
        if isinstance(schema, dict) and all(isinstance(k, str) for k in schema.keys()):
            # DataFrame schema validation
            is_valid, validation_errors = validate_schema(
                sanitized_df, schema, strict=strict
            )
            if not is_valid:
                if strict:
                    raise ExpectedSchemaError("Schema validation failed", validation_errors)
                return False, sanitized_df, validation_errors
        else:
            # JSON schema validation for each row
            results = []
            for idx, row in sanitized_df.to_dict('records'):
                is_valid, result = validate_json(row, schema, strict=strict)
                if not is_valid and strict:
                    raise ExpectedSchemaError("Schema validation failed", result)
                results.append((is_valid, result))
            
            if not all(r[0] for r in results):
                errors = {
                    i: r[1] for i, r in enumerate(results) 
                    if not r[0]
                }
                if strict:
                    raise ExpectedSchemaError("Schema validation failed", errors)
                return False, sanitized_df, errors
            
            # Replace with validated data
            sanitized_df = pd.DataFrame([r[1] for r in results])
    
    # Convert back to original format if needed
    if isinstance(data, dict):
        result = sanitized_df.iloc[0].to_dict()
    elif isinstance(data, list) and all(isinstance(x, dict) for x in data):
        result = sanitized_df.to_dict('records')
    else:
        result = sanitized_df
    
    if strict:
        return result
    return True, result, {}

# Example Pydantic models for common validation scenarios
class BaseDataModel(BaseModel):
    """Base model with common validation rules."""
    class Config:
        extra = 'forbid'  # Reject extra fields
        anystr_strip_whitespace = True  # Strip whitespace from strings

class TimestampMixin(BaseModel):
    """Mixin for timestamp fields."""
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class PaginationParams(BaseModel):
    """Pagination parameters."""
    page: int = Field(1, ge=1)
    page_size: int = Field(10, ge=1, le=100)

# Example usage:
# class UserData(BaseDataModel, TimestampMixin):
#     user_id: str = Field(..., min_length=1, max_length=100)
#     email: str = Field(..., regex=r'^[\w\.-]+@[\w\.-]+\.\w+$')
#     age: int = Field(..., ge=0, le=150)
#     active: bool = True
#     tags: List[str] = Field(default_factory=list)
