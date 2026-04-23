"""
Iris Classification Prediction App
==================================

A Streamlit web application for making predictions using trained ML models.
Users can input flower measurements and get species predictions.

Author: AI Assistant
Date: April 23, 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import os

# Set page configuration
st.set_page_config(
    page_title="Iris Classification Predictor",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        padding: 2rem;
        border-radius: 10px;
        border: 2px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-bar {
        height: 20px;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .feature-input {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class IrisPredictor:
    """Class to handle model loading and predictions"""

    def __init__(self):
        self.models = {}
        self.scaler = None
        self.target_names = ['setosa', 'versicolor', 'virginica']
        self.feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        self.load_models()

    def load_models(self):
        """Load trained models and scaler"""
        try:
            # Load scaler
            self.scaler = joblib.load('models/scaler.pkl')

            # Load models
            model_files = [f for f in os.listdir('models') if f.endswith('_model.pkl')]
            for model_file in model_files:
                model_name = model_file.replace('_model.pkl', '')
                self.models[model_name] = joblib.load(f'models/{model_file}')

            st.success(f"✅ Loaded {len(self.models)} models successfully!")

        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            st.info("Please run the training script first: `python iris_mlflow_tracker.py`")

    def predict(self, features, model_name):
        """Make prediction using selected model"""
        if model_name not in self.models:
            return None, None

        model = self.models[model_name]

        # Scale features
        features_scaled = self.scaler.transform([features])

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]

        species = self.target_names[prediction]
        confidence = prediction_proba[prediction]

        return species, confidence, prediction_proba

def create_feature_input():
    """Create input widgets for flower features"""
    st.markdown("### 🌸 Enter Flower Measurements")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="feature-input">', unsafe_allow_html=True)
        sepal_length = st.slider(
            "Sepal Length (cm)",
            min_value=4.0, max_value=8.0, value=5.8, step=0.1,
            help="Length of the sepal (outer petal)"
        )
        sepal_width = st.slider(
            "Sepal Width (cm)",
            min_value=2.0, max_value=4.5, value=3.0, step=0.1,
            help="Width of the sepal (outer petal)"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="feature-input">', unsafe_allow_html=True)
        petal_length = st.slider(
            "Petal Length (cm)",
            min_value=1.0, max_value=7.0, value=4.4, step=0.1,
            help="Length of the petal (inner petal)"
        )
        petal_width = st.slider(
            "Petal Width (cm)",
            min_value=0.1, max_value=2.5, value=1.4, step=0.1,
            help="Width of the petal (inner petal)"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    return [sepal_length, sepal_width, petal_length, petal_width]

def display_prediction(species, confidence, probabilities):
    """Display prediction results"""
    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
    st.markdown("### 🎯 Prediction Results")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(f"**Predicted Species:** {species.title()}")
        st.markdown(f"**Confidence:** {confidence:.1%}")

        # Confidence bar
        st.markdown('<div class="confidence-bar" style="background: linear-gradient(to right, #ff6b6b 0%, #4ecdc4 100%);">',
                   unsafe_allow_html=True)
        st.progress(confidence)

    with col2:
        # Species emoji
        species_emojis = {
            'setosa': '🌼',
            'versicolor': '🌸',
            'virginica': '🌺'
        }
        st.markdown(f"# {species_emojis.get(species, '🌸')}")

    st.markdown('</div>', unsafe_allow_html=True)

    # Probability breakdown
    st.markdown("### 📊 Prediction Probabilities")
    prob_df = pd.DataFrame({
        'Species': [name.title() for name in predictor.target_names],
        'Probability': probabilities
    })
    prob_df = prob_df.sort_values('Probability', ascending=False)

    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(prob_df['Species'], prob_df['Probability'],
                   color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_xlabel('Probability')
    ax.set_title('Prediction Confidence by Species')
    ax.grid(True, alpha=0.3)

    # Add percentage labels on bars
    for bar, prob in zip(bars, prob_df['Probability']):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
               '.1%', ha='left', va='center')

    st.pyplot(fig)

def show_model_comparison():
    """Show model comparison section"""
    st.markdown("### 🏆 Model Performance Comparison")

    # Sample performance data (in real app, this would come from MLflow)
    performance_data = {
        'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest'],
        'Accuracy': [0.967, 0.933, 0.967],
        'Precision': [0.968, 0.936, 0.968],
        'F1-Score': [0.967, 0.933, 0.967]
    }

    perf_df = pd.DataFrame(performance_data)
    st.dataframe(perf_df.style.highlight_max(axis=0), use_container_width=True)

def show_feature_importance():
    """Show feature importance visualization"""
    st.markdown("### 📈 Feature Importance")

    # Sample feature importance (would be loaded from actual model)
    features = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
    importance = [0.15, 0.05, 0.45, 0.35]  # Sample values

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(features, importance, color='#1f77b4')
    ax.set_xlabel('Importance')
    ax.set_title('Feature Importance (Random Forest)')
    ax.grid(True, alpha=0.3)

    for bar, imp in zip(bars, importance):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
               '.1%', ha='left', va='center')

    st.pyplot(fig)

def main():
    """Main Streamlit application"""
    st.markdown('<h1 class="main-header">🌸 Iris Flower Classification Predictor</h1>', unsafe_allow_html=True)

    st.markdown("""
    Welcome to the **Iris Classification Predictor**! This application uses machine learning models
    trained on the famous Iris dataset to predict the species of iris flowers based on their measurements.

    **How it works:**
    1. Adjust the sliders to input flower measurements
    2. Select a machine learning model
    3. Click "Predict" to see the results!
    """)

    # Initialize predictor
    global predictor
    predictor = IrisPredictor()

    if not predictor.models:
        st.error("❌ No trained models found. Please run the training script first.")
        return

    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Model Analysis", "ℹ️ About"])

    with tab1:
        st.markdown("---")

        # Model selection
        available_models = list(predictor.models.keys())
        selected_model = st.selectbox(
            "Select Machine Learning Model:",
            available_models,
            help="Choose which trained model to use for prediction"
        )

        # Feature inputs
        features = create_feature_input()

        # Display current feature values
        st.markdown("### 📋 Current Measurements")
        feature_df = pd.DataFrame({
            'Feature': [name.replace('_', ' ').title() for name in predictor.feature_names],
            'Value': features,
            'Unit': ['cm'] * 4
        })
        st.dataframe(feature_df, use_container_width=True)

        # Prediction button
        if st.button("🔮 Predict Species", type="primary", use_container_width=True):
            with st.spinner("Analyzing flower characteristics..."):
                species, confidence, probabilities = predictor.predict(features, selected_model)

                if species:
                    display_prediction(species, confidence, probabilities)
                else:
                    st.error("❌ Prediction failed. Please try again.")

        # Sample data button
        st.markdown("---")
        if st.button("🎲 Load Sample Measurements", use_container_width=True):
            # Sample measurements for each species
            samples = {
                'Setosa': [5.1, 3.5, 1.4, 0.2],
                'Versicolor': [5.9, 2.8, 4.9, 1.8],
                'Virginica': [6.3, 3.3, 6.0, 2.5]
            }

            sample_species = st.selectbox("Choose a sample:", list(samples.keys()))
            st.session_state.features = samples[sample_species]
            st.success(f"✅ Loaded sample measurements for {sample_species}")
            st.rerun()

    with tab2:
        st.markdown("### 🤖 Model Performance & Analysis")

        show_model_comparison()
        st.markdown("---")
        show_feature_importance()

        st.markdown("""
        **Model Details:**
        - **Logistic Regression**: Simple and interpretable linear model
        - **Decision Tree**: Tree-based model that can capture non-linear relationships
        - **Random Forest**: Ensemble method combining multiple decision trees

        All models were trained on the Iris dataset and their performance is tracked using MLflow.
        """)

    with tab3:
        st.markdown("### ℹ️ About This Application")

        st.markdown("""
        **🎯 Purpose:**
        This application demonstrates end-to-end machine learning product development using:
        - Data preprocessing and feature engineering
        - Multiple machine learning algorithms
        - Model evaluation and comparison
        - Experiment tracking with MLflow
        - Web application deployment with Streamlit

        **📊 Dataset:**
        The Iris dataset contains measurements of 150 iris flowers from three species:
        - *Iris setosa*
        - *Iris versicolor*
        - *Iris virginica*

        Each flower is described by four features:
        - Sepal length and width
        - Petal length and width

        **🔬 Technology Stack:**
        - **Python** - Programming language
        - **Scikit-learn** - Machine learning library
        - **MLflow** - Experiment tracking
        - **Streamlit** - Web application framework
        - **Pandas & NumPy** - Data manipulation
        - **Matplotlib & Seaborn** - Data visualization

        **🚀 Getting Started:**
        1. Run the training script: `python iris_mlflow_tracker.py`
        2. Launch MLflow UI: `mlflow ui`
        3. Start this app: `streamlit run app.py`

        **📈 MLflow Integration:**
        All experiments, models, and metrics are automatically logged to MLflow for:
        - Experiment reproducibility
        - Model versioning
        - Performance comparison
        - Artifact management
        """)

        st.markdown("---")
        st.markdown("**Built with ❤️ by AI Assistant**")

if __name__ == "__main__":
    main()