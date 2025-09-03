# Smart Grid Data Science Pipeline

An end-to-end machine learning pipeline for smart grid data analysis, featuring clustering, anomaly detection, and hybrid labeling capabilities with an interactive Streamlit interface.

## Project Overview

This project is a comprehensive data science pipeline designed for smart grid data analysis. It provides tools for data preprocessing, unsupervised learning, hybrid labeling, and interactive visualization. The system is built with a modular architecture that allows for easy extension and customization.

## Tech Stack

- **Core Language**: Python 3.8+
- **Data Processing**: 
  - NumPy
  - Pandas
  - Scikit-learn
- **Machine Learning**:
  - Scikit-learn (GMM, Isolation Forest)
  - HDBSCAN (density-based clustering)
  - UMAP (dimensionality reduction)
- **Visualization**:
  - Matplotlib
  - Seaborn
  - Plotly
- **Web Interface**:
  - Streamlit
  - Streamlit-Option-Menu
- **Model Management**:
  - Joblib (model persistence)
  - TensorFlow (optional for deep learning extensions)
- **Development Tools**:
  - Python-dotenv (environment management)
  - tqdm (progress bars)

## Key Features

### Data Preprocessing
- Robust imputation of missing values
- Feature scaling with outlier handling
- Winsorization for extreme value management
- Automated data validation and cleaning

### Unsupervised Learning
- Gaussian Mixture Model (GMM) clustering
- HDBSCAN density-based clustering
- Isolation Forest for anomaly detection
- UMAP for dimensionality reduction and visualization

### Hybrid Labeling System
- Combines multiple clustering and anomaly detection results
- Assigns confidence scores to each label
- Identifies core, borderline, and noise points
- Supports semi-supervised learning workflows

### Interactive Dashboard
- Intuitive Streamlit-based interface
- Real-time data exploration and visualization
- Interactive model configuration
- Results export and model persistence

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ml_pipeline_project
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Start the Streamlit app:
   ```bash
   streamlit run streamlit_app/app.py
   ```

2. Open your browser and navigate to the provided URL (typically http://localhost:8501)

3. Upload your dataset (CSV or Excel) and follow the steps in the app:
   - Explore the data
   - Configure preprocessing options
   - Run clustering and anomaly detection
   - View and download results

## Project Architecture

### Directory Structure

```
ml_pipeline_project/
├── data/                          # Data storage
│   ├── raw/                       # Original uploaded files
│   ├── processed/                 # Cleaned and preprocessed data
│   └── labeled/                   # Final labeled datasets
│
├── models/                        # Model artifacts
│   ├── unsupervised/              # Clustering and anomaly detection models
│   │   ├── gmm/                   # GMM model files
│   │   ├── hdbscan/               # HDBSCAN model files
│   │   └── iforest/               # Isolation Forest models
│   ├── supervised/                # Supervised models
│   └── preprocessing/             # Fitted preprocessing objects
│
├── src/                           # Core source code
│   ├── config/                    # Configuration management
│   │   └── settings.py            # Global settings and paths
│   │
│   ├── pipeline/                  # Main pipeline implementation
│   │   ├── main_pipeline.py       # Primary pipeline class
│   │   ├── data_manager.py        # Data loading and preparation
│   │   └── model_evaluation.py    # Model performance metrics
│   │
│   ├── preprocessing/             # Data preprocessing
│   │   ├── imputer.py            # Missing value imputation
│   │   ├── scaler.py             # Feature scaling
│   │   └── outlier.py            # Outlier detection and handling
│   │
│   ├── unsupervised/             # Unsupervised learning
│   │   ├── cluster_gmm.py        # GMM implementation
│   │   ├── cluster_hdbscan.py    # HDBSCAN implementation
│   │   └── anomaly_iforest.py    # Isolation Forest for anomalies
│   │
│   ├── labeling/                 # Hybrid labeling system
│   │   └── hybrid_labeler.py     # Combines multiple model outputs
│   │
│   └── utils/                    # Utility functions
│       └── model_io.py           # Model saving/loading
│
└── streamlit_app/                # Web interface
    ├── app.py                    # Main application
    └── components/               # UI components

```

### System Architecture Flow

```mermaid
flowchart TD
    %% Data Flow
    A[Streamlit UI] -->|Upload Data| B[Data Ingestion]
    B --> C[Data Validation]
    C --> D[Raw Data Storage]
    
    %% Preprocessing Flow
    D --> E[Preprocessing Pipeline]
    E -->|Missing Values| E1[RobustImputer]
    E -->|Feature Scaling| E2[RobustFeatureScaler]
    E -->|Outlier Handling| E3[Winsorizer]
    E --> F[Processed Data Storage]
    
    %% Model Training Flow
    F --> G[Unsupervised Learning]
    G --> G1[GMM Clustering]
    G --> G2[HDBSCAN Clustering]
    G --> G3[Isolation Forest]
    G --> H[Model Storage]
    
    %% Results Processing
    H --> I[Hybrid Labeling]
    I --> I1[Confidence Scoring]
    I --> I2[Noise Detection]
    I --> J[Labeled Data Storage]
    
    %% Visualization & Export
    J --> K[Visualization Engine]
    K --> K1[Interactive Plots]
    K --> K2[Performance Metrics]
    K --> L[Export Results]
    
    %% User Interaction
    L -->|Feedback| A
    K -->|Visual Feedback| A
```

### Execution Flow

1. **Data Ingestion**
   - Raw data is loaded through the Streamlit interface
   - Data validation and type inference are performed
   - Data is stored in the `data/raw/` directory

2. **Preprocessing Pipeline**
   - Missing value imputation using `RobustImputer`
   - Feature scaling with `RobustFeatureScaler`
   - Outlier detection and handling with `Winsorizer`
   - Processed data is stored in `data/processed/`

3. **Unsupervised Learning**
   - GMM clustering for probabilistic assignments
   - HDBSCAN for density-based clustering
   - Isolation Forest for anomaly detection
   - Models are saved in `models/unsupervised/`

4. **Hybrid Labeling**
   - Combines outputs from multiple models
   - Assigns confidence scores to each label
   - Identifies core, borderline, and noise points
   - Results are stored in `data/labeled/`

5. **Visualization & Export**
   - Interactive visualizations using Plotly
   - Export of labeled datasets
   - Model performance metrics and diagnostics

## Dependencies

Core dependencies are specified in `setup.py` and include:

- **Core**:
  - Python 3.8+
  - NumPy (>=1.21.0)
  - Pandas (>=1.3.0)
  - Scikit-learn (>=1.0.0)

- **Machine Learning**:
  - HDBSCAN (>=0.8.28)
  - UMAP-learn (>=0.5.2)
  - TensorFlow (>=2.6.0, optional)

- **Visualization**:
  - Matplotlib (>=3.4.0)
  - Seaborn (>=0.11.0)
  - Plotly (>=5.3.0)

- **Application**:
  - Streamlit (>=1.10.0)
  - streamlit-option-menu (>=0.3.6)
  - Joblib (>=1.1.0)
  - python-dotenv (>=0.19.0)
  - tqdm (>=4.62.0)

## Quick Start Guide

### Installation

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <repository-url>
   cd ml_pipeline_project
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Unix or MacOS:
   source venv/bin/activate
   ```

3. Install the package in development mode:
   ```bash
   pip install -e .
   ```

### Running the Application

1. Start the Streamlit app:
   ```bash
   streamlit run streamlit_app/app.py
   ```

2. Open your browser and navigate to `http://localhost:8501`

3. Use the sidebar to:
   - Upload your dataset (CSV/Excel)
   - Configure preprocessing steps
   - Run clustering and anomaly detection
   - Visualize and export results

## For Developers

### Key Components

1. **DataSciencePipeline Class** (`src/pipeline/main_pipeline.py`)
   - Main orchestrator of the entire workflow
   - Handles data flow between components
   - Manages model training and evaluation

2. **Preprocessing Modules** (`src/preprocessing/`)
   - `imputer.py`: Handles missing values
   - `scaler.py`: Feature scaling with outlier handling
   - `outlier.py`: Outlier detection and treatment

3. **Unsupervised Models** (`src/unsupervised/`)
   - `cluster_gmm.py`: Gaussian Mixture Model implementation
   - `cluster_hdbscan.py`: Density-based clustering
   - `anomaly_iforest.py`: Anomaly detection

4. **Hybrid Labeling** (`src/labeling/hybrid_labeler.py`)
   - Combines multiple model outputs
   - Assigns confidence scores
   - Handles noise and uncertainty

### Extending the Pipeline

To add a new model or preprocessing step:

1. Create a new module in the appropriate directory
2. Implement the required interface (fit/transform for transformers, fit/predict for models)
3. Update the `DataSciencePipeline` class to incorporate the new component
4. Add configuration options to the Streamlit interface if needed

### Testing

Run the test suite with:
```bash
pytest tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
