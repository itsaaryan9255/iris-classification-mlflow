"""
Iris Classification Prediction App - Streamlit Cloud Version
============================================================

A Streamlit web application for making predictions using trained ML models.
This version is optimized for Streamlit Cloud deployment.

Author: AI Assistant
Date: April 23, 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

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

@st.cache_resource
def load_and_train_models():
    """Load data and train models - cached for performance"""
    with st.spinner("🤖 Training models... This may take a moment on first load."):

        # Load dataset
        iris = load_iris()
        X = pd.DataFrame(iris.data, columns=iris.feature_names)
        y = iris.target
        target_names = iris.target_names

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train models
        models = {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'DecisionTree': DecisionTreeClassifier(random_state=42),
            'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100)
        }

        trained_models = {}
        model_performance = {}

        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            trained_models[name] = model
            model_performance[name] = accuracy

    return trained_models, scaler, target_names, model_performance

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

def display_prediction(species, confidence, probabilities, target_names):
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
        'Species': [name.title() for name in target_names],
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

def show_model_comparison(model_performance):
    """Show model comparison section"""
    st.markdown("### 🏆 Model Performance Comparison")

    performance_data = {
        'Model': list(model_performance.keys()),
        'Accuracy': list(model_performance.values())
    }

    perf_df = pd.DataFrame(performance_data)
    perf_df['Model'] = perf_df['Model'].replace({
        'LogisticRegression': 'Logistic Regression',
        'DecisionTree': 'Decision Tree',
        'RandomForest': 'Random Forest'
    })

    st.dataframe(perf_df.style.highlight_max(axis=0), use_container_width=True)

    # Performance chart
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(perf_df['Model'], perf_df['Accuracy'], color='#1f77b4')
    ax.set_ylabel('Accuracy')
    ax.set_title('Model Accuracy Comparison')
    ax.set_ylim(0.8, 1.0)
    ax.grid(True, alpha=0.3)

    for bar, acc in zip(bars, perf_df['Accuracy']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
               '.1%', ha='center', va='bottom')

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

    # Load models and data
    try:
        models, scaler, target_names, model_performance = load_and_train_models()
        st.success("✅ Models loaded and ready for predictions!")
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return

    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Model Analysis", "ℹ️ About"])

    with tab1:
        st.markdown("---")

        # Model selection
        available_models = list(models.keys())
        model_display_names = {
            'LogisticRegression': 'Logistic Regression',
            'DecisionTree': 'Decision Tree',
            'RandomForest': 'Random Forest'
        }
        selected_model = st.selectbox(
            "Select Machine Learning Model:",
            available_models,
            format_func=lambda x: model_display_names.get(x, x),
            help="Choose which trained model to use for prediction"
        )

        # Feature inputs
        features = create_feature_input()

        # Display current feature values
        st.markdown("### 📋 Current Measurements")
        feature_df = pd.DataFrame({
            'Feature': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'],
            'Value': features,
            'Unit': ['cm'] * 4
        })
        st.dataframe(feature_df, use_container_width=True)

        # Prediction button
        if st.button("🔮 Predict Species", type="primary", use_container_width=True):
            with st.spinner("Analyzing flower characteristics..."):
                # Scale features
                features_scaled = scaler.transform([features])

                # Make prediction
                model = models[selected_model]
                prediction = model.predict(features_scaled)[0]
                prediction_proba = model.predict_proba(features_scaled)[0]

                species = target_names[prediction]
                confidence = prediction_proba[prediction]

                display_prediction(species, confidence, prediction_proba, target_names)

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

        show_model_comparison(model_performance)

        st.markdown("""
        **Model Details:**
        - **Logistic Regression**: Simple and interpretable linear model
        - **Decision Tree**: Tree-based model that can capture non-linear relationships
        - **Random Forest**: Ensemble method combining multiple decision trees

        All models were trained on the Iris dataset with 80/20 train/test split.
        """)

    with tab3:
        st.markdown("### ℹ️ About This Application")

        st.markdown("""
        **🎯 Purpose:**
        This application demonstrates end-to-end machine learning product development using:
        - Data preprocessing and feature engineering
        - Multiple machine learning algorithms
        - Model evaluation and comparison
        - Web application deployment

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
        - **Streamlit** - Web application framework
        - **Pandas & NumPy** - Data manipulation
        - **Matplotlib & Seaborn** - Data visualization

        **🚀 Features:**
        - Real-time predictions with confidence scores
        - Interactive model comparison
        - Sample data loading
        - Responsive web interface
        """)

        st.markdown("---")
        st.markdown("**Built with ❤️ for learning and demonstration purposes**")

if __name__ == "__main__":
    main()