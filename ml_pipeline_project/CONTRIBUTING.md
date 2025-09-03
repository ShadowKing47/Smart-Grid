# Contributing to Data Science Pipeline

Thank you for your interest in contributing to the Data Science Pipeline project! This document outlines the process for contributing to the project.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/yourusername/ml-pipeline.git
   cd ml-pipeline
   ```
3. **Set up the development environment**:
   ```bash
   # Create and activate a virtual environment
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   
   # Install development dependencies
   pip install -r requirements-dev.txt
   ```
4. **Install pre-commit hooks** (recommended):
   ```bash
   pre-commit install
   ```

## Development Workflow

1. **Create a new branch** for your feature or bugfix:
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b bugfix/issue-number-description
   ```

2. **Make your changes** and ensure tests pass:
   ```bash
   # Run tests
   pytest
   
   # Run with coverage
   pytest --cov=src
   ```

3. **Commit your changes** with a descriptive message:
   ```bash
   git commit -m "Add new feature: your feature description"
   ```

4. **Push to your fork** and open a pull request

## Code Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide
- Use type hints for all function signatures
- Include docstrings for all public functions and classes
- Keep lines under 88 characters (Black's default line length)

## Testing

- Write tests for new features and bug fixes
- Aim for good test coverage (80%+)
- Place test files in the `tests/` directory, mirroring the source structure

## Documentation

- Update documentation when adding new features or changing behavior
- Keep docstrings up to date
- Document any breaking changes in the CHANGELOG.md

## Pull Request Process

1. Ensure all tests pass
2. Update documentation as needed
3. Ensure your code is properly formatted (Black, isort)
4. Open a pull request with a clear description of the changes
5. Reference any related issues

## Reporting Issues

When reporting issues, please include:
- A clear, descriptive title
- Steps to reproduce the issue
- Expected vs. actual behavior
- Environment details (Python version, OS, etc.)
- Any relevant error messages or logs

## Code of Conduct

This project adheres to the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.
