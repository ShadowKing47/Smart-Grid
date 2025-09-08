from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ml-pipeline",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A comprehensive machine learning pipeline for data preprocessing, unsupervised learning, supervised learning, and hybrid labeling.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ml-pipeline",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "scipy>=1.7.0",
        "hdbscan>=0.8.28",
        "xgboost>=1.5.0",
        "lightgbm>=3.3.0",
        "catboost>=1.0.0",
        "optuna>=2.10.0",
        "shap>=0.40.0",
        "lime>=0.2.0.1",
        "streamlit>=1.10.0",
        "plotly>=5.5.0",
        "seaborn>=0.11.2",
        "matplotlib>=3.5.0",
        "pyyaml>=6.0",
        "pydantic>=1.9.0",
        "joblib>=1.1.0",
    ],
    entry_points={
        'console_scripts': [
            'mlpipeline=app:main',
        ],
    },
)
