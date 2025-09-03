"""
Secure file handling and sandboxing utilities.

This module provides secure file operations to prevent common security vulnerabilities
like directory traversal attacks and malicious file uploads.
"""
import os
import re
import tempfile
import shutil
import logging
import hashlib
from pathlib import Path
from typing import Optional, BinaryIO, TextIO, Union, Tuple, Callable, Any
from contextlib import contextmanager
import mimetypes

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
ALLOWED_EXTENSIONS = {
    '.csv': 'text/csv',
    '.json': 'application/json',
    '.parquet': 'application/octet-stream',
    '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    '.xls': 'application/vnd.ms-excel',
    '.txt': 'text/plain'
}

class SecurityError(Exception):
    """Base class for security-related exceptions."""
    pass

class FileTypeNotAllowedError(SecurityError):
    """Raised when a file type is not in the allowed list."""
    pass

class FileSizeExceededError(SecurityError):
    """Raised when a file exceeds the maximum allowed size."""
    pass

def is_safe_filename(filename: str) -> bool:
    """Check if a filename is safe to use.
    
    Args:
        filename: The filename to check
        
    Returns:
        bool: True if the filename is safe, False otherwise
    """
    if not isinstance(filename, str) or not filename.strip():
        return False
    
    # Check for directory traversal attempts
    if '..' in filename or filename.startswith('/') or '~' in filename:
        return False
    
    # Check for unsafe characters
    unsafe_chars = ['\\', '/', ':', '*', '?', '"', '<', '>', '|', ';', '&', '`', '$', '!']
    if any(char in filename for char in unsafe_chars):
        return False
    
    # Check for allowed file extensions
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False
    
    return True

def get_safe_filename(filename: str) -> str:
    """Sanitize a filename to make it safe for use.
    
    Args:
        filename: The original filename
        
    Returns:
        str: A sanitized version of the filename
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Invalid filename")
    
    # Remove directory traversal attempts
    filename = os.path.basename(filename)
    
    # Replace unsafe characters with underscores
    unsafe_chars = ['\\', '/', ':', '*', '?', '"', '<', '>', '|', ';', '&', '`', '$', '!']
    for char in unsafe_chars:
        filename = filename.replace(char, '_')
    
    # Ensure the extension is allowed
    name, ext = os.path.splitext(filename)
    if not ext or ext.lower() not in ALLOWED_EXTENSIONS:
        # If no extension or invalid, default to .txt
        ext = '.txt'
    
    # Generate a random prefix to prevent filename collisions
    import uuid
    safe_name = f"{uuid.uuid4().hex[:8]}_{name[:50]}{ext}"
    
    return safe_name

def validate_file_extension(filename: str) -> Tuple[bool, str]:
    """Validate that a file has an allowed extension.
    
    Args:
        filename: The filename to check
        
    Returns:
        Tuple of (is_valid, message)
    """
    if not filename:
        return False, "No filename provided"
    
    ext = os.path.splitext(filename)[1].lower()
    if not ext or ext not in ALLOWED_EXTENSIONS:
        return False, f"File type '{ext}' is not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS.keys())}"
    
    return True, ""

def validate_file_size(file_obj: Union[str, BinaryIO, TextIO]) -> Tuple[bool, str]:
    """Validate that a file does not exceed the maximum allowed size.
    
    Args:
        file_obj: File path or file-like object
        
    Returns:
        Tuple of (is_valid, message)
    """
    if isinstance(file_obj, str):
        # It's a file path
        try:
            size = os.path.getsize(file_obj)
        except OSError as e:
            return False, f"Could not determine file size: {str(e)}"
    else:
        # It's a file-like object
        try:
            current_pos = file_obj.tell()
            file_obj.seek(0, 2)  # Seek to end
            size = file_obj.tell()
            file_obj.seek(current_pos)  # Seek back to original position
        except (AttributeError, OSError) as e:
            return False, f"Could not determine file size: {str(e)}"
    
    if size > MAX_FILE_SIZE:
        return False, f"File size ({size/1024/1024:.2f}MB) exceeds maximum allowed size ({MAX_FILE_SIZE/1024/1024}MB)"
    
    return True, ""

@contextmanager
def secure_open(
    file_path: Union[str, os.PathLike],
    mode: str = 'r',
    base_dir: Optional[Union[str, os.PathLike]] = None,
    create_dir: bool = False,
    encoding: str = 'utf-8',
    **kwargs
):
    """Safely open a file with security checks.
    
    Args:
        file_path: Path to the file (can be relative or absolute)
        mode: File open mode ('r', 'w', 'rb', 'wb', etc.)
        base_dir: Base directory to resolve relative paths against
        create_dir: If True, create parent directories if they don't exist
        encoding: Text encoding to use (for text modes)
        **kwargs: Additional arguments to pass to open()
        
    Yields:
        File object
        
    Raises:
        SecurityError: If the file path is not safe
        FileNotFoundError: If the file doesn't exist and mode is 'r'
        OSError: For other file operation errors
    """
    # Convert to Path objects
    file_path = Path(file_path)
    if base_dir is not None:
        base_dir = Path(base_dir).resolve()
        # Resolve the full path and ensure it's inside base_dir
        try:
            full_path = (base_dir / file_path).resolve()
            full_path.relative_to(base_dir)  # Raises ValueError if not a subpath
        except (ValueError, RuntimeError) as e:
            logger.error(f"Attempted path traversal attack: {file_path}")
            raise SecurityError(f"Access to {file_path} is not allowed") from e
    else:
        full_path = file_path.resolve()
    
    # Check if we're in write mode
    is_write_mode = any(c in mode for c in 'wxa+')
    
    # For write operations, ensure the directory exists or create it
    if is_write_mode and create_dir:
        full_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Additional security checks for write operations
    if is_write_mode:
        # Ensure the file has an allowed extension
        is_valid, message = validate_file_extension(full_path.name)
        if not is_valid:
            logger.error(f"Invalid file extension: {full_path.name}")
            raise FileTypeNotAllowedError(message)
        
        # Ensure we're not overwriting important system files
        if full_path.exists() and full_path.is_symlink():
            logger.error(f"Attempted to write to a symlink: {full_path}")
            raise SecurityError("Cannot write to symlinks")
    
    # Check file size for read operations
    if 'r' in mode and full_path.exists() and full_path.is_file():
        is_valid, message = validate_file_size(str(full_path))
        if not is_valid:
            logger.error(f"File size validation failed: {full_path}")
            raise FileSizeExceededError(message)
    
    # Open the file with the specified mode
    file_obj = None
    try:
        if 'b' in mode:
            file_obj = open(full_path, mode, **kwargs)
        else:
            file_obj = open(full_path, mode, encoding=encoding, **kwargs)
        
        yield file_obj
    
    except Exception as e:
        logger.error(f"Error accessing file {full_path}: {str(e)}")
        raise
    
    finally:
        if file_obj is not None:
            try:
                file_obj.close()
            except Exception as e:
                logger.warning(f"Error closing file {full_path}: {str(e)}")

@contextmanager
def temp_secure_file(
    content: Optional[Union[bytes, str]] = None,
    suffix: str = '',
    prefix: str = 'tmp_',
    dir: Optional[Union[str, os.PathLike]] = None,
    mode: str = 'w+b',
    **kwargs
):
    """Create a temporary file with secure permissions.
    
    Args:
        content: Optional content to write to the file
        suffix: File suffix (including extension)
        prefix: File prefix
        dir: Directory to create the file in (default: system temp dir)
        mode: File open mode
        **kwargs: Additional arguments to pass to tempfile.NamedTemporaryFile
        
    Yields:
        Path to the temporary file
    """
    # Ensure the suffix has an allowed extension
    if suffix and not any(suffix.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS):
        suffix = f"{suffix}.tmp"
    
    # Create a temporary file with secure permissions
    with tempfile.NamedTemporaryFile(
        mode=mode,
        suffix=suffix,
        prefix=prefix,
        dir=dir,
        delete=False,
        **kwargs
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
        
        # Set secure permissions (read/write for owner only)
        os.chmod(tmp_path, 0o600)
        
        # Write content if provided
        if content is not None:
            if 'b' in mode and isinstance(content, str):
                content = content.encode('utf-8')
            elif 'b' not in mode and isinstance(content, bytes):
                content = content.decode('utf-8')
            tmp_file.write(content)
            tmp_file.flush()
    
    try:
        yield tmp_path
    finally:
        # Clean up the temporary file
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception as e:
            logger.warning(f"Failed to delete temporary file {tmp_path}: {str(e)}")

def calculate_file_hash(file_path: Union[str, os.PathLike], algorithm: str = 'sha256') -> str:
    """Calculate the hash of a file.
    
    Args:
        file_path: Path to the file
        algorithm: Hash algorithm to use (e.g., 'md5', 'sha1', 'sha256')
        
    Returns:
        str: The file's hash as a hexadecimal string
    """
    hash_obj = hashlib.new(algorithm)
    
    with secure_open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hash_obj.update(chunk)
    
    return hash_obj.hexdigest()

def secure_file_upload(
    file_obj: Union[BinaryIO, TextIO],
    upload_dir: Union[str, os.PathLike],
    filename: Optional[str] = None,
    allowed_extensions: Optional[list] = None
) -> Tuple[Path, str]:
    """Securely handle a file upload.
    
    Args:
        file_obj: File-like object to upload
        upload_dir: Directory to save the uploaded file
        filename: Original filename (will be sanitized)
        allowed_extensions: List of allowed file extensions (default: ALLOWED_EXTENSIONS)
        
    Returns:
        Tuple of (saved_file_path, sanitized_filename)
        
    Raises:
        SecurityError: If the upload is not allowed
    """
    if allowed_extensions is None:
        allowed_extensions = list(ALLOWED_EXTENSIONS.keys())
    
    # Generate a safe filename
    if filename is None:
        # If no filename is provided, generate a random one with a default extension
        import uuid
        ext = allowed_extensions[0] if allowed_extensions else '.bin'
        safe_name = f"upload_{uuid.uuid4().hex}{ext}"
    else:
        # Sanitize the provided filename
        safe_name = get_safe_filename(filename)
    
    # Ensure the upload directory exists
    upload_path = Path(upload_dir)
    upload_path.mkdir(parents=True, exist_ok=True)
    
    # Set secure permissions on the upload directory
    os.chmod(upload_path, 0o750)
    
    # Save the file with secure permissions
    dest_path = upload_path / safe_name
    
    try:
        # Read the file in chunks to handle large files
        with open(dest_path, 'wb') as dest_file:
            while True:
                chunk = file_obj.read(8192)  # 8KB chunks
                if not chunk:
                    break
                dest_file.write(chunk)
        
        # Set secure permissions (read/write for owner, read for group)
        os.chmod(dest_path, 0o640)
        
        return dest_path, safe_name
    
    except Exception as e:
        # Clean up in case of error
        if dest_path.exists():
            try:
                dest_path.unlink()
            except OSError:
                pass
        raise SecurityError(f"Failed to save uploaded file: {str(e)}") from e
