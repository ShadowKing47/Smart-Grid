from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import Config, ModelType, get_default_config
from hybrid_labeling import HybridLabeler
from preprocessing import DataPreprocessor
from supervised import SupervisedModel
from unsupervised import UnsupervisedModel

# Set page config
st.set_page_config(
    page_title="ML Pipeline Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

class MLPipelineApp:
    def __init__(self):
        # Initialize session state if not already done
        if 'app_initialized' not in st.session_state:
            st.session_state.app_initialized = True
            st.session_state.data_loaded = False
            st.session_state.data_processing = False
            st.session_state.data = None
            st.session_state.processed_data = None
            st.session_state.results = {}
        
        # Initialize instance variables
        self.config = get_default_config()
        self.preprocessor = None
        self.unsupervised_model = None
        self.supervised_model = None
        self.hybrid_labeler = None
        
    def load_data(self, file):
        """Load data from uploaded file."""
        try:
            st.session_state.data_processing = True
            
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                st.sidebar.error("❌ Unsupported file format")
                st.error("Please upload a CSV or Excel file.")
                st.session_state.data_processing = False
                return False
            
            # Update session state
            st.session_state.data = df
            st.session_state.data_loaded = True
            st.session_state.processed_data = None
            st.session_state.results = {}
            
            # Reset models
            self.preprocessor = None
            self.unsupervised_model = None
            self.supervised_model = None
            self.hybrid_labeler = None
            
            # Force a rerun to update the UI
            st.session_state.data_processing = False
            st.rerun()
            return True
            
        except Exception as e:
            st.sidebar.error("❌ Error loading file")
            st.error(f"Error loading file: {str(e)}")
            logger.exception("Error loading file:")
            st.session_state.data_processing = False
            return False
    
    def preprocess_data(self):
        """Preprocess the loaded data."""
        if not st.session_state.data_loaded or st.session_state.data is None:
            st.sidebar.warning("⚠️ Please load data first.")
            st.warning("Please load your data using the sidebar before preprocessing.")
            return False
            
        try:
            st.session_state.data_processing = True
            
            # Get data from session state
            data = st.session_state.data
            
            # Initialize and run preprocessor
            self.preprocessor = DataPreprocessor(self.config.preprocessing)
            processed_data = self.preprocessor.preprocess(data)
            
            # Update session state
            st.session_state.processed_data = processed_data
            st.session_state.results = {}
            
            # Reset models
            self.unsupervised_model = None
            self.supervised_model = None
            self.hybrid_labeler = None
            
            # Force a rerun to update the UI
            st.session_state.data_processing = False
            st.rerun()
            return True
                
        except Exception as e:
            st.sidebar.error("❌ Error during preprocessing")
            st.error(f"Error during preprocessing: {str(e)}")
            logger.exception("Preprocessing error:")
            st.session_state.data_processing = False
            return False
    
    def run_unsupervised_learning(self):
        """Run unsupervised learning models."""
        if 'processed_data' not in st.session_state or st.session_state.processed_data is None:
            st.warning("Please preprocess data first.")
            return False
            
        try:
            st.session_state.data_processing = True
            
            # Get processed data from session state
            processed_data = st.session_state.processed_data
            
            # Initialize and run unsupervised model
            self.unsupervised_model = UnsupervisedModel(self.config.unsupervised)
            results = self.unsupervised_model.fit(processed_data.values)
            
            # Update results in session state
            if 'results' not in st.session_state:
                st.session_state.results = {}
            st.session_state.results['unsupervised'] = results
            
            # Reset dependent models
            self.supervised_model = None
            self.hybrid_labeler = None
            
            # Update UI
            st.session_state.data_processing = False
            st.rerun()
            return True
            
        except Exception as e:
            st.sidebar.error("❌ Error during unsupervised learning")
            st.error(f"Error during unsupervised learning: {str(e)}")
            logger.exception("Unsupervised learning error:")
            st.session_state.data_processing = False
            return False
    
    def generate_hybrid_labels(self):
        """Generate hybrid labels using clustering and anomaly detection."""
        if 'results' not in st.session_state or 'unsupervised' not in st.session_state.results:
            st.warning("Please run unsupervised learning first.")
            return False
            
        try:
            st.session_state.data_processing = True
            
            # Get data from session state
            processed_data = st.session_state.processed_data
            unsupervised_results = st.session_state.results['unsupervised']
            
            # Initialize and run hybrid labeler
            self.hybrid_labeler = HybridLabeler()
            
            # Extract cluster results and anomaly scores from unsupervised results
            cluster_results = unsupervised_results.get('clustering', {})
            anomaly_scores = unsupervised_results.get('anomaly_scores', None)
            
            # Generate hybrid labels
            hybrid_results = self.hybrid_labeler.generate_labels(
                processed_data.values,
                cluster_results=cluster_results,
                anomaly_scores=anomaly_scores
            )
            
            # Update results in session state
            if 'results' not in st.session_state:
                st.session_state.results = {}
                
            st.session_state.results['hybrid_labels'] = hybrid_results
            
            # Add labels to processed data for visualization
            if 'labels' in hybrid_results:
                processed_data = processed_data.copy()
                processed_data['cluster'] = hybrid_results['labels']
                
                if 'confidences' in hybrid_results:
                    processed_data['confidence'] = hybrid_results['confidences']
                if 'is_border' in hybrid_results:
                    processed_data['is_border'] = hybrid_results['is_border']
                
                st.session_state.processed_data = processed_data
            
            # Reset supervised model since we have new labels
            self.supervised_model = None
            
            # Update UI
            st.session_state.data_processing = False
            st.rerun()
            return True
        except Exception as e:
            st.error(f"Error generating hybrid labels: {str(e)}")
            return False
    
    def run_supervised_learning(self, target_col: str):
        """Run supervised learning on the labeled data."""
        if 'results' not in st.session_state or 'hybrid_labels' not in st.session_state.results:
            st.warning("Please generate hybrid labels first.")
            return False
            
        try:
            st.session_state.data_processing = True
            
            # Get data from session state
            processed_data = st.session_state.processed_data
            
            # Check if target column exists
            if target_col not in processed_data.columns:
                raise ValueError(f"Target column '{target_col}' not found in the data.")
            
            # Prepare features and target
            X = processed_data.drop(columns=[target_col], errors='ignore')
            y = processed_data[target_col]
            
            # Initialize and train supervised model
            self.supervised_model = SupervisedModel(self.config.supervised)
            supervised_results = self.supervised_model.train(X, y)
            
            # Update results in session state
            if 'results' not in st.session_state:
                st.session_state.results = {}
            
            # Store supervised results with feature importances
            st.session_state.results['supervised'] = {
                **supervised_results,
                'feature_importances': getattr(self.supervised_model, 'feature_importances_', None)
            }
            
            return True
        except (pd.IndexError, KeyError):
            st.error("Please select a valid target column.")
            return False
        except Exception as e:
            st.error(f"Error during supervised learning: {str(e)}")
            return False
    
    def get_download_link(self, df: pd.DataFrame, filename: str) -> str:
        """Generate a download link for a DataFrame."""
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        return f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download {filename}</a>'
    
    def render(self):
        """Render the Streamlit app."""
        st.title("🔍 ML Pipeline Dashboard")
        
        # Show loading state if processing
        if st.session_state.get('data_processing', False):
            with st.spinner("Processing... Please wait..."):
                st.empty()
                return
        
        # Sidebar for configuration
        st.sidebar.header("Configuration")
        
        # File upload
        st.sidebar.subheader("1. Upload Data")
        uploaded_file = st.sidebar.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx", "xls"]
        )
        
        if uploaded_file is not None and st.sidebar.button("Load Data", key="load_data_btn"):
            self.load_data(uploaded_file)
        
        # Show data info if loaded
        if st.session_state.get('data_loaded', False) and st.session_state.data is not None:
            st.sidebar.success("✅ Data loaded successfully!")
            with st.expander("📊 View Raw Data", expanded=False):
                st.dataframe(st.session_state.data.head())
        
        # Preprocessing options
        st.sidebar.subheader("2. Preprocessing")
        if st.session_state.get('data_loaded', False):
            if st.sidebar.button("🚀 Preprocess Data", key="preprocess_btn", 
                              help="Click to preprocess the loaded data",
                              disabled=st.session_state.get('data_processing', False)):
                self.preprocess_data()
        
        # Show preprocessing results if available
        if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
            st.sidebar.success("✅ Data preprocessed successfully!")
            
            with st.expander("🔍 View Preprocessing Summary", expanded=True):
                st.subheader("Preprocessing Summary")
                
                # Basic info
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Original Features", len(st.session_state.data.columns))
                    st.metric("Original Rows", len(st.session_state.data))
                
                # Missing values info
                missing_before = st.session_state.data.isnull().sum().sum()
                missing_after = st.session_state.processed_data.isnull().sum().sum()
                
                with col2:
                    st.metric("Missing Values (Before)", missing_before)
                    st.metric("Missing Values (After)", missing_after)
                
                # Show sample of processed data
                st.subheader("Processed Data Sample")
                st.dataframe(st.session_state.processed_data.head())
                
                # Show preprocessing results
                if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
                    st.subheader("Processed Data")
                    st.dataframe(st.session_state.processed_data.head())
                    
                    # Show data distribution
                    st.subheader("Data Distribution")
                    num_cols = st.session_state.processed_data.select_dtypes(include=[np.number]).columns
                    if len(num_cols) > 0:
                        col1, col2 = st.columns(2)
                        with col1:
                            selected_col = st.selectbox("Select a numeric column", num_cols, key="num_col_selector")
                        with col2:
                            bins = st.slider("Number of bins", 5, 100, 20, key="bins_slider")
                        
                        fig = px.histogram(
                            st.session_state.processed_data, 
                            x=selected_col,
                            nbins=bins,
                            title=f"Distribution of {selected_col}",
                            color_discrete_sequence=["#1f77b4"]
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No numeric columns found for visualization")
        
        # Unsupervised learning options
        st.sidebar.subheader("3. Unsupervised Learning")
        if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
            if st.sidebar.button("Run Clustering", key="run_clustering_btn"):
                self.run_unsupervised_learning()
        
        # Show clustering results if available
        if 'results' in st.session_state and 'unsupervised' in st.session_state.results:
            st.sidebar.success("✅ Clustering completed!")
            with st.expander("📊 View Clustering Results", expanded=False):
                st.subheader("Clustering Results")
                # Add visualization of clustering results here
                pass
        
        # Hybrid labeling options
        st.sidebar.subheader("4. Hybrid Labeling")
        if 'results' in st.session_state and 'unsupervised' in st.session_state.results:
            if st.sidebar.button("Generate Hybrid Labels", key="gen_hybrid_labels_btn"):
                self.generate_hybrid_labels()
        
        # Show hybrid labeling results if available
        if 'results' in st.session_state and 'hybrid_labels' in st.session_state.results:
            st.sidebar.success("✅ Hybrid labels generated!")
            with st.expander("🏷️ View Hybrid Labels", expanded=False):
                st.subheader("Hybrid Labeling Results")
                # Add visualization of hybrid labels here
                pass
        
        # Supervised learning options
        st.sidebar.subheader("5. Supervised Learning")
        if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
            target_col = st.sidebar.selectbox(
                "Select target column for supervised learning",
                st.session_state.processed_data.columns,
                key="target_col_selector"
            )
            
            if st.sidebar.button("Train Supervised Model", key="train_supervised_btn"):
                self.run_supervised_learning(target_col)
        
        # Show supervised learning results if available
        if 'results' in st.session_state and 'supervised' in st.session_state.results:
            st.sidebar.success("✅ Supervised model trained!")
            with st.expander("📈 View Model Results", expanded=False):
                st.subheader("Supervised Learning Results")
                # Add visualization of model results here
                pass
        
        # Main content area
        if st.session_state.get('data_loaded', False) and st.session_state.data is not None:
            st.subheader("Data Preview")
            st.dataframe(st.session_state.data.head())
            
            # Show data info
            buffer = io.StringIO()
            st.session_state.data.info(buf=buffer)
            with st.expander("Show Data Info"):
                st.text(buffer.getvalue())
            
            # Show missing values
            if st.session_state.data.isnull().sum().sum() > 0:
                st.warning("Missing values detected in the data!")
                missing = pd.DataFrame({
                    'column': self.data.columns,
                    'missing_count': self.data.isnull().sum(),
                    'missing_percent': self.data.isnull().mean() * 100
                })
                st.dataframe(missing[missing['missing_count'] > 0])
        
        # Show preprocessing results
        if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
            st.subheader("Preprocessing Results")
            st.write("Processed data shape:", st.session_state.processed_data.shape)
            
            # Show distribution of numerical features
            num_cols = st.session_state.processed_data.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                selected_col = st.selectbox("Select a feature to visualize", num_cols, key="feature_selector")
                fig = px.histogram(
                    st.session_state.processed_data, 
                    x=selected_col, 
                    title=f"Distribution of {selected_col}",
                    color_discrete_sequence=["#1f77b4"]
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Show clustering results
        if 'results' in st.session_state and 'unsupervised' in st.session_state.results:
            st.subheader("Clustering Results")
            
            # Show metrics for each model
            for model_name, result in st.session_state.results['unsupervised'].items():
                if 'metrics' in result:
                    with st.expander(f"{model_name.upper()} Metrics"):
                        st.json(result['metrics'])
            
            # Visualize clusters if we have 2D or 3D data
            if 'processed_data' in st.session_state and len(st.session_state.processed_data.columns) >= 2:
                dim_cols = st.multiselect(
                    "Select columns for visualization",
                    st.session_state.processed_data.select_dtypes(include=[np.number]).columns.tolist(),
                    default=st.session_state.processed_data.columns[:2].tolist(),
                    max_selections=3,
                    key="cluster_viz_cols"
                )
                
                if len(dim_cols) >= 2:
                    fig = px.scatter(
                        st.session_state.processed_data,
                        x=dim_cols[0],
                        y=dim_cols[1],
                        color='cluster' if 'cluster' in st.session_state.processed_data.columns else None,
                        size='confidence' if 'confidence' in st.session_state.processed_data.columns else None,
                        title="Cluster Visualization",
                        color_discrete_sequence=px.colors.qualitative.Plotly
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        # Show supervised learning results
        if 'results' in st.session_state and 'supervised' in st.session_state.results:
            st.subheader("Supervised Learning Results")
            
            # Show metrics
            with st.expander("Model Metrics"):
                metrics_df = pd.DataFrame([st.session_state.results['supervised']['metrics']])
                st.dataframe(metrics_df.T.rename(columns={0: 'Value'}), use_container_width=True)
            
            # Show feature importances
            if 'feature_importances' in st.session_state.results['supervised']:
                with st.expander("Feature Importances"):
                    importances = st.session_state.results['supervised']['feature_importances']
                    if importances is not None and len(importances) > 0:
                        importances_df = pd.DataFrame({
                            'feature': list(importances.keys()),
                            'importance': list(importances.values())
                        }).sort_values('importance', ascending=False)
                        
                        fig = px.bar(
                            importances_df.head(10),
                            x='importance',
                            y='feature',
                        orientation='h',
                        title="Top 10 Most Important Features"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        # Download results
        if st.button("Download Results"):
            if self.processed_data is not None:
                st.markdown(self.get_download_link(self.processed_data, "processed_results.csv"), unsafe_allow_html=True)
            if 'supervised' in self.results and 'metrics' in self.results['supervised']:
                metrics_df = pd.DataFrame([self.results['supervised']['metrics']])
                st.markdown(self.get_download_link(metrics_df, "model_metrics.csv"), unsafe_allow_html=True)

def main():
    # Initialize app
    app = MLPipelineApp()
    app.config = Config(**get_default_config())
    app.render()

if __name__ == "__main__":
    main()
