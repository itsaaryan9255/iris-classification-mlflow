"""
Iris Classification with MLflow Tracking
========================================

This script demonstrates end-to-end AI product development using the Iris dataset and MLflow.
It includes data preprocessing, model training, evaluation, experiment tracking, and deployment.

Author: AI Assistant
Date: April 23, 2026
"""

import os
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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class IrisMLflowTracker:
    """Main class for Iris classification with MLflow tracking"""

    def __init__(self, experiment_name="Iris_Classification_Experiment"):
        """Initialize the tracker with experiment setup"""
        self.experiment_name = experiment_name
        self.models = {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'DecisionTree': DecisionTreeClassifier(random_state=42),
            'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
        self.scaler = StandardScaler()

        # Set up MLflow
        mlflow.set_experiment(self.experiment_name)
        self.client = MlflowClient()

        print(f"✓ MLflow experiment '{self.experiment_name}' set up")

    def load_and_preprocess_data(self, test_size=0.2, random_state=42):
        """Load Iris dataset and preprocess it"""
        print("\n📊 Loading and preprocessing Iris dataset...")

        # Load dataset
        iris = load_iris()
        X = pd.DataFrame(iris.data, columns=iris.feature_names)
        y = pd.Series(iris.target, name='species')
        target_names = iris.target_names

        print(f"Dataset shape: {X.shape}")
        print(f"Features: {list(X.columns)}")
        print(f"Target classes: {target_names}")

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Convert back to DataFrame for better handling
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)

        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")

        return X_train_scaled, X_test_scaled, y_train, y_test, target_names

    def plot_data_analysis(self, X, y, target_names):
        """Create exploratory data analysis plots"""
        print("\n📈 Creating data analysis plots...")

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Iris Dataset Exploratory Data Analysis', fontsize=16)

        # Pair plot (simplified version)
        iris_df = X.copy()
        iris_df['species'] = y.map({0: target_names[0], 1: target_names[1], 2: target_names[2]})

        # Scatter plots for sepal features
        axes[0,0].scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, cmap='viridis', alpha=0.7)
        axes[0,0].set_xlabel('Sepal Length (cm)')
        axes[0,0].set_ylabel('Sepal Width (cm)')
        axes[0,0].set_title('Sepal Features')
        axes[0,0].grid(True, alpha=0.3)

        # Scatter plots for petal features
        axes[0,1].scatter(X.iloc[:, 2], X.iloc[:, 3], c=y, cmap='viridis', alpha=0.7)
        axes[0,1].set_xlabel('Petal Length (cm)')
        axes[0,1].set_ylabel('Petal Width (cm)')
        axes[0,1].set_title('Petal Features')
        axes[0,1].grid(True, alpha=0.3)

        # Box plots
        feature_data = []
        for i, feature in enumerate(X.columns):
            for j, species in enumerate(target_names):
                mask = y == j
                feature_data.extend([feature] * sum(mask))

        # Simplified box plot
        X_melted = X.copy()
        X_melted['species'] = y.map({0: target_names[0], 1: target_names[1], 2: target_names[2]})
        X_melted = X_melted.melt(id_vars=['species'], var_name='feature', value_name='value')

        sns.boxplot(data=X_melted, x='feature', y='value', hue='species', ax=axes[1,0])
        axes[1,0].set_title('Feature Distributions by Species')
        axes[1,0].tick_params(axis='x', rotation=45)

        # Correlation heatmap
        corr_matrix = X.corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=axes[1,1])
        axes[1,1].set_title('Feature Correlation Matrix')

        plt.tight_layout()
        return fig

    def evaluate_model(self, model, X_test, y_test, target_names):
        """Evaluate model performance and return metrics"""
        y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # Classification report
        report = classification_report(y_test, y_pred, target_names=target_names)

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report
        }

        return metrics, y_pred

    def plot_confusion_matrix(self, cm, target_names):
        """Create confusion matrix plot"""
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        plt.tight_layout()
        return fig

    def train_and_log_model(self, model_name, model, X_train, X_test, y_train, y_test, target_names):
        """Train a model and log everything to MLflow"""
        print(f"\n🤖 Training {model_name}...")

        with mlflow.start_run(run_name=f"{model_name}_run"):

            # Train the model
            model.fit(X_train, y_train)

            # Evaluate the model
            metrics, y_pred = self.evaluate_model(model, X_test, y_test, target_names)

            # Log parameters
            if hasattr(model, 'get_params'):
                params = model.get_params()
                for param_name, param_value in params.items():
                    mlflow.log_param(param_name, param_value)

            # Log additional parameters
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("dataset", "Iris")
            mlflow.log_param("dataset_version", "scikit-learn_1.3+")
            mlflow.log_param("features", list(X_train.columns))
            mlflow.log_param("target_classes", list(target_names))
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))

            # Log metrics
            mlflow.log_metric("accuracy", metrics['accuracy'])
            mlflow.log_metric("precision", metrics['precision'])
            mlflow.log_metric("recall", metrics['recall'])
            mlflow.log_metric("f1_score", metrics['f1_score'])

            # Create and log confusion matrix plot
            cm_fig = self.plot_confusion_matrix(metrics['confusion_matrix'], target_names)
            mlflow.log_figure(cm_fig, f"{model_name}_confusion_matrix.png")
            plt.close(cm_fig)

            # Log the model
            mlflow.sklearn.log_model(model, f"{model_name}_model")

            # Save model locally for deployment
            model_path = f"models/{model_name}_model.pkl"
            os.makedirs("models", exist_ok=True)
            joblib.dump(model, model_path)

            # Save scaler if not already saved
            scaler_path = "models/scaler.pkl"
            if not os.path.exists(scaler_path):
                joblib.dump(self.scaler, scaler_path)
                print("✓ Scaler saved for deployment")

            print(f"✓ {model_name} trained and logged to MLflow")
            print(".3f")
            print(".3f")
            print(".3f")
            print(".3f")

            return metrics

    def compare_runs(self):
        """Compare all runs in the experiment"""
        print("\n📊 Comparing experiment runs...")

        # Get all runs from the experiment
        experiment = self.client.get_experiment_by_name(self.experiment_name)
        runs = self.client.search_runs([experiment.experiment_id])

        if not runs:
            print("No runs found in the experiment.")
            return

        # Extract run data
        run_data = []
        for run in runs:
            data = {
                'run_id': run.info.run_id,
                'run_name': run.info.run_name,
                'accuracy': run.data.metrics.get('accuracy', 0),
                'precision': run.data.metrics.get('precision', 0),
                'recall': run.data.metrics.get('recall', 0),
                'f1_score': run.data.metrics.get('f1_score', 0),
                'start_time': run.info.start_time
            }
            run_data.append(data)

        # Convert to DataFrame for easy analysis
        df = pd.DataFrame(run_data)

        # Sort by accuracy (descending)
        df = df.sort_values('accuracy', ascending=False)

        print("\n🏆 Model Performance Comparison:")
        print(df[['run_name', 'accuracy', 'precision', 'recall', 'f1_score']].to_string(index=False))

        # Find best model
        best_run = df.iloc[0]
        print(f"\n🎯 Best performing model: {best_run['run_name']} (Accuracy: {best_run['accuracy']:.3f})")

        return df

    def run_experiment(self):
        """Run the complete experiment pipeline"""
        print("🚀 Starting Iris Classification Experiment with MLflow Tracking")

        # Load and preprocess data
        X_train, X_test, y_train, y_test, target_names = self.load_and_preprocess_data()

        # Create EDA plots and log them
        with mlflow.start_run(run_name="Data_Analysis"):
            eda_fig = self.plot_data_analysis(
                pd.DataFrame(self.scaler.inverse_transform(X_train), columns=X_train.columns),
                y_train, target_names
            )
            mlflow.log_figure(eda_fig, "eda_plots.png")
            plt.close(eda_fig)
            print("✓ EDA plots logged to MLflow")

        # Train and evaluate all models
        results = {}
        for model_name, model in self.models.items():
            metrics = self.train_and_log_model(
                model_name, model, X_train, X_test, y_train, y_test, target_names
            )
            results[model_name] = metrics

        # Compare runs
        self.compare_runs()

        print("\n✅ Experiment completed successfully!")
        return results

def main():
    """Main function to run the complete ML pipeline"""
    # Initialize the tracker
    tracker = IrisMLflowTracker()

    # Run the experiment
    results = tracker.run_experiment()

    # Print final summary
    print("\n" + "="*60)
    print("🎉 EXPERIMENT SUMMARY")
    print("="*60)
    print("✓ Data loaded and preprocessed")
    print("✓ Models trained and evaluated")
    print("✓ Experiments tracked with MLflow")
    print("✓ Artifacts and metrics logged")
    print("\n📋 Next steps:")
    print("1. Run 'mlflow ui' to launch the tracking UI")
    print("2. Run 'streamlit run app.py' to launch the prediction app")
    print("3. Access the MLflow UI at http://localhost:5000")
    print("="*60)

if __name__ == "__main__":
    main()