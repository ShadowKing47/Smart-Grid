"""Minimal Streamlit app for the data science pipeline."""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

# Import pipeline components
from src.pipeline.main_pipeline import DataSciencePipeline
from src.config.settings import RAW_DATA_DIR

# Page config
st.set_page_config(
    page_title="Data Science Pipeline",
    page_icon="📊",
    layout="wide"
)

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

# Sidebar
st.sidebar.title("📊 Navigation")

# File upload
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

target_column = None

if uploaded_file is not None:
    try:
        # Read the file
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.session_state.data_loaded = True
        
        # Select target column
        target_column = st.sidebar.selectbox(
            "Select target column (optional):",
            ["None"] + list(df.columns)
        )
        
        if target_column == "None":
            target_column = None
        
        # Initialize pipeline
        if st.sidebar.button("Initialize Pipeline"):
            try:
                # Save uploaded file
                RAW_DATA_DIR.mkdir(exist_ok=True)
                file_path = RAW_DATA_DIR / uploaded_file.name
                
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Initialize pipeline
                st.session_state.pipeline = DataSciencePipeline(
                    data_path=str(file_path),
                    target_column=target_column
                )
                
                st.sidebar.success("Pipeline initialized!")
                
            except Exception as e:
                st.sidebar.error(f"Error initializing pipeline: {str(e)}")
        
    except Exception as e:
        st.sidebar.error(f"Error loading file: {str(e)}")

# Main content
st.title("Data Science Pipeline")

if not st.session_state.data_loaded:
    st.warning("Please upload a file to get started.")
    st.stop()

# Show data preview
st.subheader("Data Preview")
st.dataframe(df.head())

# Show data info
st.subheader("Data Information")
st.write(f"Number of rows: {len(df)}")
st.write(f"Number of columns: {len(df.columns)}")

# Show missing values
missing_values = df.isnull().sum()
if missing_values.sum() > 0:
    st.warning("Missing values detected:")
    st.bar_chart(missing_values[missing_values > 0])

# Run pipeline if initialized
if st.session_state.pipeline is not None:
    if st.button("Run Full Pipeline"):
        with st.spinner("Running pipeline..."):
            try:
                # Load and preprocess data
                st.session_state.pipeline.load_data()
                st.session_state.pipeline.preprocess_data()
                
                # Run clustering
                gmm_probs, hdbscan_labels = st.session_state.pipeline.cluster_data()
                
                # Detect anomalies
                anomaly_scores = st.session_state.pipeline.detect_anomalies()
                
                # Generate labels
                labels, confidences = st.session_state.pipeline.generate_labels(
                    gmm_probs, hdbscan_labels, anomaly_scores
                )
                
                # Show results
                st.success("Pipeline completed successfully!")
                
                # Create result dataframe
                result_df = pd.DataFrame({
                    'GMM_Cluster': np.argmax(gmm_probs, axis=1),
                    'HDBSCAN_Cluster': hdbscan_labels,
                    'Anomaly_Score': anomaly_scores,
                    'Final_Label': labels,
                    'Confidence': confidences
                })
                
                st.subheader("Results Preview")
                st.dataframe(result_df.head())
                
                # Show label distribution
                st.subheader("Label Distribution")
                st.bar_chart(result_df['Final_Label'].value_counts())
                
                # Save results
                st.session_state.pipeline.labeled_data = result_df
                
                # Download button
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="Download Results",
                    data=csv,
                    file_name="pipeline_results.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"Error running pipeline: {str(e)}")
else:
    st.info("Please initialize the pipeline using the sidebar.")
