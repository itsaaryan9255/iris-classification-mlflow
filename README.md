# 🌸 Iris Classification with MLflow Tracking

An end-to-end machine learning project demonstrating AI product development using the Iris dataset and MLflow experiment tracking.

## 🎯 Overview

This project showcases a complete machine learning workflow from data preprocessing to model deployment:

- **Data Processing**: Load and preprocess the Iris dataset
- **Model Training**: Train multiple classification models (Logistic Regression, Decision Tree, Random Forest)
- **Model Evaluation**: Comprehensive evaluation with multiple metrics
- **Experiment Tracking**: Full MLflow integration for reproducibility
- **Web Application**: Interactive Streamlit app for predictions
- **Deployment Ready**: Production-ready code structure

## 📊 Dataset

The project uses the famous **Iris Dataset** from scikit-learn, which contains:
- **150 samples** of iris flowers
- **4 features**: sepal length/width, petal length/width
- **3 target classes**: setosa, versicolor, virginica

## 🏗️ Architecture

```
├── iris_mlflow_tracker.py    # Main ML training & tracking script
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
├── models/                   # Saved model artifacts
├── mlruns/                   # MLflow experiment data
└── README.md                # This documentation
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or download the project
cd "python assesment 6"

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the ML Experiment

```bash
# Train models and log experiments
python iris_mlflow_tracker.py
```

This will:
- Load and preprocess the Iris dataset
- Train 3 different models
- Evaluate model performance
- Log everything to MLflow
- Save model artifacts

### 3. Launch MLflow Tracking UI

```bash
# Start MLflow UI (in a new terminal)
mlflow ui
```

Access the MLflow dashboard at: http://localhost:5000

### 4. Launch the Prediction App

```bash
# Start Streamlit app (in a new terminal)
streamlit run app.py
```

Access the web app at: http://localhost:8501

## 📈 Features

### 🤖 Machine Learning Models
- **Logistic Regression**: Baseline linear model
- **Decision Tree**: Non-linear decision boundaries
- **Random Forest**: Ensemble learning approach

### 📊 Experiment Tracking
- Model parameters and hyperparameters
- Performance metrics (accuracy, precision, recall, F1-score)
- Confusion matrices and classification reports
- Data visualization plots
- Model artifacts and versions

### 🌐 Web Application
- Interactive feature input sliders
- Real-time predictions with confidence scores
- Model comparison dashboard
- Feature importance visualization
- Sample data loading

## 🔬 Technical Details

### Model Performance (Typical Results)

| Model              | Accuracy | Precision | F1-Score |
|-------------------|----------|-----------|----------|
| Logistic Regression | 0.967   | 0.968    | 0.967   |
| Decision Tree     | 0.933   | 0.936    | 0.933   |
| Random Forest     | 0.967   | 0.968    | 0.967   |

### Key Features Used
- **Feature Scaling**: StandardScaler for optimal model performance
- **Cross-Validation**: Proper train/test split with stratification
- **Metrics Logging**: Comprehensive evaluation metrics
- **Artifact Storage**: Models, plots, and configuration saved
- **Version Control**: Dataset versioning for reproducibility

## 🎨 Screenshots

### MLflow Tracking UI
- Experiment runs with parameters and metrics
- Model comparison charts
- Artifact browser
- Run details and lineage

### Streamlit Web App
- Interactive prediction interface
- Real-time confidence visualization
- Model performance comparison
- Feature importance analysis

## 📁 Project Structure Details

```
python assesment 6/
├── iris_mlflow_tracker.py    # Core ML pipeline
│   ├── Data loading & preprocessing
│   ├── Model training & evaluation
│   ├── MLflow experiment tracking
│   └── Artifact logging
├── app.py                    # Web application
│   ├── Model loading & prediction
│   ├── Interactive UI components
│   ├── Results visualization
│   └── Model comparison
├── models/                   # Model artifacts
│   ├── *_model.pkl          # Trained models
│   └── scaler.pkl           # Feature scaler
├── mlruns/                   # MLflow data
│   └── [experiment_id]/     # Experiment runs
└── requirements.txt         # Dependencies
```

## 🔧 Configuration

### MLflow Settings
- **Experiment Name**: "Iris_Classification_Experiment"
- **Tracking URI**: Local filesystem (default)
- **Artifact Store**: Local directory

### Model Parameters
- **Random State**: 42 (for reproducibility)
- **Test Size**: 20% of dataset
- **Stratification**: Enabled for balanced splits

## 🚀 Deployment

### Local Deployment
1. Run the training script
2. Start MLflow UI
3. Launch Streamlit app
4. Access both interfaces locally

### Production Deployment
For production deployment, consider:
- **MLflow Model Registry** for model versioning
- **Docker** containerization
- **Cloud platforms** (AWS, GCP, Azure)
- **CI/CD pipelines** for automated training

## 📚 Learning Outcomes

This project demonstrates:
- **End-to-End ML Workflow**: From data to deployment
- **Experiment Tracking**: Best practices with MLflow
- **Model Evaluation**: Comprehensive metrics and visualization
- **Web Development**: Interactive ML applications
- **Reproducibility**: Version control and artifact management
- **Production Readiness**: Clean, maintainable code structure

## 🤝 Contributing

Feel free to:
- Try different models or hyperparameters
- Add more evaluation metrics
- Improve the UI/UX
- Add model explainability features
- Implement automated retraining

## 📄 License

This project is for educational purposes. Feel free to use and modify the code.

## 🙏 Acknowledgments

- **Iris Dataset**: Ronald Fisher (1936)
- **Scikit-learn**: Machine learning library
- **MLflow**: Experiment tracking platform
- **Streamlit**: Web app framework

---

**Built with ❤️ for learning and demonstration purposes**

*Last updated: April 23, 2026*