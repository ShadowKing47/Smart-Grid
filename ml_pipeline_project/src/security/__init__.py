"""
Security package for the ML pipeline.

This package provides security utilities for data validation and secure file handling.
"""
from .data_validation import (
    ExpectedSchemaError,
    InvalidDataError,
    validate_schema,
    validate_json,
    sanitize_string,
    validate_categorical,
    sanitize_dataframe,
    validate_and_sanitize,
    BaseDataModel,
    TimestampMixin,
    PaginationParams
)

from .sandbox import (
    SecurityError,
    FileTypeNotAllowedError,
    FileSizeExceededError,
    is_safe_filename,
    get_safe_filename,
    validate_file_extension,
    validate_file_size,
    secure_open,
    temp_secure_file,
    calculate_file_hash,
    secure_file_upload
)

__all__ = [
    # Data Validation
    'ExpectedSchemaError',
    'InvalidDataError',
    'validate_schema',
    'validate_json',
    'sanitize_string',
    'validate_categorical',
    'sanitize_dataframe',
    'validate_and_sanitize',
    'BaseDataModel',
    'TimestampMixin',
    'PaginationParams',
    
    # Sandbox
    'SecurityError',
    'FileTypeNotAllowedError',
    'FileSizeExceededError',
    'is_safe_filename',
    'get_safe_filename',
    'validate_file_extension',
    'validate_file_size',
    'secure_open',
    'temp_secure_file',
    'calculate_file_hash',
    'secure_file_upload'
]
