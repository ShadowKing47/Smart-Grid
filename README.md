# ML Pipeline with Hybrid Labeling System

A modular machine learning pipeline that combines unsupervised and supervised learning with a hybrid labeling system. This pipeline is designed to handle up to 12 input parameters and provides an interactive Streamlit dashboard for visualization and configuration.

## Project Workflow

```mermaid
flowchart TD
    A[Start: User Uploads Data] --> B[Data Preprocessing]
    B --> C[Unsupervised Learning]
    C --> D[Hybrid Labeling]
    D --> E[Supervised Learning]
    E --> F[Results & Visualization]
    
    subgraph Data Preprocessing
    B --> B1[Handle Missing Values]
    B1 --> B2[Feature Scaling]
    B2 --> B3[Outlier Detection]
    B3 --> B4[Feature Engineering]
    end
    
    subgraph Unsupervised Learning
    C --> C1[GMM Clustering]
    C --> C2[HDBSCAN Clustering]
    C --> C3[Isolation Forest]
    end
    
    subgraph Hybrid Labeling
    D --> D1[Combine Clustering Results]
    D1 --> D2[Incorporate Anomaly Scores]
    D2 --> D3[Generate Confidence Scores]
    end
    
    subgraph Supervised Learning
    E --> E1[Train Multiple Models]
    E1 --> E2[Hyperparameter Tuning]
    E2 --> E3[Model Evaluation]
    end
    
    subgraph Visualization
    F --> F1[Interactive Plots]
    F --> F2[Model Metrics]
    F --> F3[Feature Importance]
    F --> F4[Export Results]
    end
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style F fill:#9f9,stroke:#333,stroke-width:2px
```

## Key Components

## Features

- **Data Preprocessing**:
  - Robust imputation for missing values
  - Feature scaling with outlier handling
  - Winsorization for extreme value management
  - Automated data validation and cleaning

- **Unsupervised Learning**:
  - Gaussian Mixture Model (GMM) clustering
  - HDBSCAN for density-based clustering
  - Isolation Forest for anomaly detection

- **Hybrid Labeling System**:
  - Combines clustering and anomaly detection outputs
  - Assigns confidence scores to each label
  - Identifies core, borderline, and noise points

- **Supervised Learning**:
  - Classification: XGBoost, LightGBM, CatBoost, Random Forest, SVM, Logistic Regression
  - Regression: Linear, Ridge, Lasso, ElasticNet, XGBoost, LightGBM, CatBoost, Random Forest, SVR
  - Hyperparameter optimization with Optuna
  - Model explainability with SHAP and LIME

- **Interactive Dashboard**:
  - Upload and preprocess data
  - Visualize clustering results
  - Train and evaluate supervised models
  - Download results and visualizations

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Beyond
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open your web browser and navigate to `http://localhost:8501`

3. Follow the steps in the sidebar:
   - Upload your dataset (CSV or Excel)
   - Preprocess the data
   - Run clustering algorithms
   - Generate hybrid labels
   - Train and evaluate supervised models

## Project Structure

- `app.py`: Main Streamlit application
- `config.py`: Configuration settings and data models
- `preprocessing.py`: Data preprocessing module
- `unsupervised.py`: Unsupervised learning models (GMM, HDBSCAN, Isolation Forest)
- `hybrid_labeling.py`: Hybrid labeling system
- `supervised.py`: Supervised learning models and evaluation
- `requirements.txt`: Python dependencies

## Configuration

You can customize the pipeline behavior by modifying the default configuration in `config.py`. The configuration includes settings for:

- Data preprocessing (scaling, imputation, etc.)
- Unsupervised learning parameters
- Supervised learning models and hyperparameters
- Dashboard appearance

## Example Workflow

1. **Load Data**: Upload your dataset through the web interface
2. **Preprocess**: Handle missing values, scale features, and detect outliers
3. **Cluster**: Run clustering algorithms to discover patterns
4. **Label**: Generate hybrid labels using clustering and anomaly detection
5. **Train**: Train supervised models on the labeled data
6. **Evaluate**: Analyze model performance and feature importances

## Dependencies

- Python 3.8+
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- HDBSCAN
- Optuna
- SHAP
- LIME
- Streamlit
- Plotly

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
