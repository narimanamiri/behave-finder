#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E-Commerce AI System with Separate Dataset Processing and Local UI
- Each dataset processed independently based on LLM analysis
- Specialized models trained for each dataset
- Local web UI for interaction without internet
- Advanced visualization and model management
"""

import json
import datetime
import warnings
import re
import logging
import pickle
import os
import sys
import glob
import argparse
import socket
import threading
import http.server
import socketserver
import webbrowser
from urllib.parse import urlparse, parse_qs

# --- Heavy / optional third-party imports are guarded so that lightweight
# sub-commands (dataset summaries, --help, etc.) work even when TensorFlow,
# numpy, pandas or the visualization stack are not installed. Code paths that
# need a missing dependency raise a clear error at call time instead of
# crashing at import time. ---
try:
    import numpy as np
except Exception:  # pragma: no cover - environment dependent
    np = None

try:
    import pandas as pd
except Exception:  # pragma: no cover - environment dependent
    pd = None

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:  # pragma: no cover - environment dependent
    tf = None
    keras = None
    layers = None

try:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
except Exception:  # pragma: no cover - environment dependent
    train_test_split = None
    StandardScaler = None
    LabelEncoder = None
    accuracy_score = None
    classification_report = None
    confusion_matrix = None

try:
    import requests
except Exception:  # pragma: no cover - environment dependent
    requests = None

# Purely optional extras used only in helper/visualization paths.
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.corpus import stopwords
except Exception:  # pragma: no cover - environment dependent
    nltk = None

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:  # pragma: no cover - environment dependent
    plt = None
    sns = None

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except Exception:  # pragma: no cover - environment dependent
    px = None
    go = None
    make_subplots = None

try:
    import shap
except Exception:  # pragma: no cover - environment dependent
    shap = None

try:
    import mlflow
    import mlflow.tensorflow
except Exception:  # pragma: no cover - environment dependent
    mlflow = None

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ecommerce_ai_enhanced.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')
if tf is not None:
    tf.get_logger().setLevel('ERROR')

    # Initialize GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"GPU available: {len(gpus)}")
        except RuntimeError as e:
            logger.error(f"GPU setup error: {e}")


def ensure_nltk_resources():
    """Download NLTK resources on demand (only when text features are needed)."""
    if nltk is None:
        return
    try:
        nltk.download('vader_lexicon')
        nltk.download('stopwords')
        nltk.download('punkt')
    except Exception as e:
        logger.warning(f"NLTK resources download failed: {e}")

# === LM Studio Integration ===
class LMStudioIntegration:
    """Enhanced class for integration with LM Studio API"""
    
    def __init__(self, base_url="http://localhost:1234/v1", api_key="lm-studio"):
        self.base_url = base_url
        self.api_key = api_key
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        self.available_models = []
        
    def list_models(self):
        """Get available models from LM Studio"""
        try:
            response = requests.get(f"{self.base_url}/models", headers=self.headers, timeout=30)
            if response.status_code == 200:
                self.available_models = response.json()['data']
                logger.info(f"Found {len(self.available_models)} models in LM Studio")
                return self.available_models
            else:
                logger.warning(f"Failed to fetch models: {response.status_code}")
                return []
        except Exception as e:
            logger.error(f"Error connecting to LM Studio: {e}")
            return []
    
    def generate_text(self, prompt, model=None, max_tokens=500, temperature=0.7):
        """Generate text using LM Studio model"""
        if not self.available_models:
            self.list_models()
            
        if not model and self.available_models:
            model = self.available_models[0]['id']
            
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant specialized in data science and machine learning."},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(f"{self.base_url}/chat/completions", 
                                   headers=self.headers, 
                                   json=payload,
                                   timeout=120)
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                logger.error(f"API request failed: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            return None
    
    def analyze_dataset(self, dataset_info, dataset_sample):
        """Analyze dataset using LLM and provide insights"""
        prompt = f"""
        As a data scientist, analyze the following e-commerce dataset and provide specific recommendations for:
        1. What type of predictive model would be most appropriate
        2. Which column should be the target variable
        3. What preprocessing steps are needed
        4. What features are most important
        
        Dataset Information:
        {dataset_info}
        
        Dataset Sample (first 5 rows):
        {dataset_sample}
        
        Provide a structured analysis with specific recommendations.
        """
        
        return self.generate_text(prompt, max_tokens=800)
    
    def suggest_model_architecture(self, dataset_info, problem_type):
        """Suggest model architecture using LLM"""
        prompt = f"""
        As a machine learning expert, suggest an optimal neural network architecture for {problem_type} 
        on the following e-commerce dataset:
        
        Dataset Information:
        {dataset_info}
        
        Provide specific recommendations for:
        1. Number and size of layers
        2. Activation functions
        3. Regularization techniques
        4. Optimizer and learning rate
        5. Any special layers needed (e.g., embeddings, attention)
        
        Format your response as a JSON object with specific values.
        """
        
        return self.generate_text(prompt, max_tokens=600)

# === Dataset-Specific Processor ===
class DatasetSpecificProcessor:
    """Process each dataset separately based on LLM analysis"""
    
    def __init__(self, lm_studio_integration):
        self.lm_studio = lm_studio_integration
        self.dataset_analyses = {}
        self.processed_datasets = {}
        self.target_columns = {}
        
    def process_datasets_separately(self, data_directory, target_override=None):
        """Process each dataset separately based on LLM analysis.

        ``target_override`` optionally forces the target column for every
        dataset (used by the ``--target-column`` CLI flag). When the named
        column is absent from a given dataset the normal LLM/heuristic
        selection is used for that dataset instead.
        """
        csv_files = glob.glob(os.path.join(data_directory, "*.csv"))

        for file_path in csv_files:
            try:
                dataset_name = os.path.basename(file_path).replace('.csv', '')
                logger.info(f"Processing dataset: {dataset_name}")

                # Load dataset
                df = pd.read_csv(file_path)

                # Analyze dataset with LLM
                dataset_info = self._create_dataset_info(df, dataset_name)
                analysis = self.lm_studio.analyze_dataset(dataset_info, df.head(5).to_string())
                self.dataset_analyses[dataset_name] = analysis

                logger.info(f"LLM Analysis for {dataset_name} completed")

                # Determine target column: explicit override wins when valid,
                # otherwise fall back to LLM analysis / heuristics.
                if target_override and target_override in df.columns:
                    target_column = target_override
                    logger.info(f"Using overridden target column for {dataset_name}: {target_column}")
                else:
                    if target_override:
                        logger.warning(
                            f"Override column '{target_override}' not in {dataset_name}; "
                            f"falling back to automatic selection.")
                    target_column = self._extract_target_column(analysis, df, dataset_name)
                self.target_columns[dataset_name] = target_column
                
                # Process dataset based on type
                processed_data = self._process_dataset(df, dataset_name, target_column)
                self.processed_datasets[dataset_name] = processed_data
                
                # Save analysis to file
                with open(f"llm_analysis_{dataset_name}.txt", "w", encoding='utf-8') as f:
                    f.write(f"Dataset: {dataset_name}\n")
                    f.write(f"Analysis Date: {datetime.datetime.now()}\n")
                    f.write("=" * 50 + "\n")
                    f.write(analysis if analysis else "No LLM analysis available (LM Studio unavailable).")
                
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
        
        return self.processed_datasets, self.target_columns
    
    def _create_dataset_info(self, df, dataset_name):
        """Create dataset information string for LLM analysis"""
        info = f"""
        Name: {dataset_name}
        Shape: {df.shape}
        Columns: {list(df.columns)}
        Data Types: {df.dtypes.to_dict()}
        Missing Values: {df.isnull().sum().to_dict()}
        Numerical Columns: {df.select_dtypes(include=['int64', 'float64']).columns.tolist()}
        Categorical Columns: {df.select_dtypes(include=['object']).columns.tolist()}
        """
        return info
    
    def _extract_target_column(self, analysis, df, dataset_name):
        """Extract target column from LLM analysis or use heuristic"""
        # Try to extract target from LLM analysis. ``analysis`` is None when
        # LM Studio is unavailable, in which case we fall back to heuristics.
        target_keywords = ["target", "label", "output", "predict", "dependent", "response"]
        if analysis:
            analysis_lower = analysis.lower()
            for col in df.columns:
                if any(keyword in analysis_lower and col.lower() in analysis_lower for keyword in target_keywords):
                    logger.info(f"LLM suggested target column for {dataset_name}: {col}")
                    return col
        
        # Heuristic: use last column if it seems appropriate
        last_col = df.columns[-1]
        if df[last_col].dtype in ['int64', 'float64'] or df[last_col].nunique() < 20:
            logger.info(f"Using heuristic target column for {dataset_name}: {last_col}")
            return last_col
        
        # Default to first column if nothing else works
        logger.info(f"Using default target column for {dataset_name}: {df.columns[0]}")
        return df.columns[0]
    
    def _process_dataset(self, df, dataset_name, target_column):
        """Process dataset based on its type and target column"""
        processed_df = df.copy()
        
        # Handle missing values
        for col in processed_df.columns:
            if processed_df[col].dtype in ['int64', 'float64']:
                processed_df[col].fillna(processed_df[col].median(), inplace=True)
            else:
                processed_df[col].fillna(processed_df[col].mode()[0] if len(processed_df[col].mode()) > 0 else 'Unknown', inplace=True)
        
        # Encode categorical variables
        categorical_cols = processed_df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != target_column or processed_df[col].dtype == 'object':
                le = LabelEncoder()
                processed_df[col] = le.fit_transform(processed_df[col].astype(str))
        
        # Create additional features for specific dataset types
        if 'review' in dataset_name.lower():
            # For review datasets, create sentiment features
            processed_df = self._add_sentiment_features(processed_df, dataset_name)
        elif 'customer' in dataset_name.lower():
            # For customer datasets, create behavioral features
            processed_df = self._add_behavioral_features(processed_df, dataset_name)
        
        return processed_df
    
    def _add_sentiment_features(self, df, dataset_name):
        """Add sentiment-related features to review datasets"""
        text_columns = [col for col in df.columns if any(keyword in col.lower() for keyword in ['text', 'review', 'comment'])]
        
        for col in text_columns:
            if col in df.columns:
                # Add simple text-based features
                df[f'{col}_length'] = df[col].astype(str).apply(len)
                df[f'{col}_word_count'] = df[col].astype(str).apply(lambda x: len(x.split()))
        
        return df
    
    def _add_behavioral_features(self, df, dataset_name):
        """Add behavioral features to customer datasets"""
        # Identify potential behavioral columns
        behavioral_columns = [col for col in df.columns if any(keyword in col.lower() for keyword in 
                                                             ['purchase', 'click', 'view', 'session', 'time'])]
        
        for col in behavioral_columns:
            if df[col].dtype in ['int64', 'float64']:
                # Add interaction features
                for other_col in behavioral_columns:
                    if other_col != col and df[other_col].dtype in ['int64', 'float64']:
                        df[f'{col}_ratio_{other_col}'] = df[col] / (df[other_col] + 1)  # Avoid division by zero
        
        return df

# === Specialized Model Trainer ===
class SpecializedModelTrainer:
    """Train specialized models for each dataset based on LLM guidance"""
    
    def __init__(self, lm_studio_integration):
        self.lm_studio = lm_studio_integration
        self.trained_models = {}
        self.model_histories = {}
        self.model_performances = {}
        
    def train_models_separately(self, processed_datasets, target_columns):
        """Train a separate model for each dataset"""
        for dataset_name, df in processed_datasets.items():
            try:
                target_column = target_columns[dataset_name]
                
                # Prepare features and target
                X = df.drop(columns=[target_column])
                y = df[target_column]
                
                # Determine problem type
                problem_type = self._determine_problem_type(y, dataset_name)
                
                # Get model architecture from LLM
                dataset_info = f"Dataset: {dataset_name}, Shape: {df.shape}, Target: {target_column}, Problem Type: {problem_type}"
                architecture = self.lm_studio.suggest_model_architecture(dataset_info, problem_type)
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y if problem_type == 'classification' else None
                )
                
                # Scale features
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
                
                # Build and train model
                num_classes = int(y.nunique()) if problem_type == 'classification' else 1
                model = self._build_model(X_train.shape[1], problem_type, architecture, dataset_name, num_classes)
                history = model.fit(
                    X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=1
                )
                
                # Evaluate model
                performance = self._evaluate_model(model, X_test, y_test, problem_type, dataset_name)
                
                # Store results
                self.trained_models[dataset_name] = {
                    'model': model,
                    'scaler': scaler,
                    'target_column': target_column,
                    'problem_type': problem_type,
                    'feature_columns': list(X.columns)
                }
                
                self.model_histories[dataset_name] = history
                self.model_performances[dataset_name] = performance
                
                logger.info(f"Model for {dataset_name} trained with {performance['accuracy']:.4f} accuracy")
                
            except Exception as e:
                logger.error(f"Error training model for {dataset_name}: {e}")
        
        return self.trained_models, self.model_histories, self.model_performances
    
    def _determine_problem_type(self, y, dataset_name):
        """Determine if the problem is classification or regression"""
        if y.dtype == 'object' or y.nunique() < 20:
            return 'classification'
        else:
            return 'regression'
    
    def _build_model(self, input_dim, problem_type, architecture, dataset_name, num_classes=1):
        """Build model based on problem type and LLM suggestions.

        ``num_classes`` is the number of output units for classification
        (computed by the caller from the training labels). It is ignored for
        regression, which always uses a single linear output.
        """
        # Default architecture if LLM doesn't provide specific guidance
        if problem_type == 'classification':
            model = keras.Sequential([
                layers.Dense(128, activation='relu', input_shape=(input_dim,)),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(32, activation='relu'),
                layers.Dense(num_classes, activation='softmax')
            ])
            
            model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy' if problem_type == 'classification' else 'mse',
                metrics=['accuracy']
            )
        else:  # regression
            model = keras.Sequential([
                layers.Dense(128, activation='relu', input_shape=(input_dim,)),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(32, activation='relu'),
                layers.Dense(1, activation='linear')
            ])
            
            model.compile(
                optimizer='adam',
                loss='mse',
                metrics=['mae', 'mse']
            )
        
        return model
    
    def _evaluate_model(self, model, X_test, y_test, problem_type, dataset_name):
        """Evaluate model performance"""
        if problem_type == 'classification':
            y_pred = np.argmax(model.predict(X_test), axis=1)
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            
            return {
                'accuracy': accuracy,
                'classification_report': report,
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
            }
        else:  # regression
            y_pred = model.predict(X_test).flatten()
            mse = np.mean((y_test - y_pred) ** 2)
            mae = np.mean(np.abs(y_test - y_pred))
            r2 = 1 - (np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2))
            
            return {
                'mse': mse,
                'mae': mae,
                'r2': r2
            }

# === Unified Prediction System ===
class UnifiedPredictionSystem:
    """Unified system for making predictions using all trained models"""
    
    def __init__(self, trained_models):
        self.trained_models = trained_models
        self.prediction_functions = {
            'classification': self._predict_classification,
            'regression': self._predict_regression
        }
    
    def predict(self, dataset_name, input_data):
        """Make prediction using the specified dataset's model"""
        if dataset_name not in self.trained_models:
            raise ValueError(f"No model found for dataset: {dataset_name}")
        
        model_info = self.trained_models[dataset_name]
        problem_type = model_info['problem_type']
        
        # Scale input data
        scaled_data = model_info['scaler'].transform(input_data)
        
        # Make prediction
        prediction_function = self.prediction_functions[problem_type]
        prediction = prediction_function(model_info['model'], scaled_data)
        
        return prediction, model_info
    
    def _predict_classification(self, model, input_data):
        """Make classification prediction"""
        probabilities = model.predict(input_data)
        predicted_class = np.argmax(probabilities, axis=1)
        confidence = np.max(probabilities, axis=1)
        
        return {
            'class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities
        }
    
    def _predict_regression(self, model, input_data):
        """Make regression prediction"""
        prediction = model.predict(input_data).flatten()
        
        return {
            'prediction': prediction
        }
    
    def ensemble_predict(self, input_data_dict):
        """Make ensemble prediction using all models"""
        results = {}
        
        for dataset_name, input_data in input_data_dict.items():
            if dataset_name in self.trained_models:
                results[dataset_name] = self.predict(dataset_name, input_data)
        
        return results

# === Local Web UI ===
class LocalWebUI:
    """Local web UI for model interaction without internet"""
    
    def __init__(self, trained_models, prediction_system, port=8000,
                 open_browser=True, model_performances=None):
        self.trained_models = trained_models
        self.prediction_system = prediction_system
        self.port = port
        self.open_browser = open_browser
        self.model_performances = model_performances or {}
        self.server = None
        
    def generate_html_interface(self):
        """Generate HTML interface for the local web UI"""
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>E-Commerce AI System</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background-color: #f5f5f5;
                }
                .container {
                    max-width: 1200px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 20px;
                    border-radius: 8px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
                h1, h2 {
                    color: #333;
                }
                .dataset-section {
                    margin-bottom: 30px;
                    padding: 15px;
                    border: 1px solid #ddd;
                    border-radius: 5px;
                }
                .input-group {
                    margin-bottom: 15px;
                }
                .input-group label {
                    display: block;
                    margin-bottom: 5px;
                    font-weight: bold;
                }
                .input-group input {
                    width: 100%;
                    padding: 8px;
                    border: 1px solid #ddd;
                    border-radius: 4px;
                }
                button {
                    background-color: #4CAF50;
                    color: white;
                    padding: 10px 15px;
                    border: none;
                    border-radius: 4px;
                    cursor: pointer;
                }
                button:hover {
                    background-color: #45a049;
                }
                .result {
                    margin-top: 20px;
                    padding: 15px;
                    background-color: #f9f9f9;
                    border-radius: 4px;
                    border-left: 4px solid #4CAF50;
                }
                .model-info {
                    background-color: #e7f3fe;
                    padding: 10px;
                    border-radius: 4px;
                    margin-bottom: 15px;
                    border-left: 4px solid #2196F3;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>E-Commerce AI System</h1>
                <p>Local interface for model predictions without internet</p>
                
                <div class="model-info">
                    <h2>Available Models</h2>
                    <ul>
        """
        
        # Add dataset list
        for dataset_name in self.trained_models.keys():
            html_content += f"<li>{dataset_name} ({self.trained_models[dataset_name]['problem_type']})</li>"
        
        html_content += """
                    </ul>
                </div>
        """
        
        # Add input forms for each dataset
        for dataset_name, model_info in self.trained_models.items():
            html_content += f"""
                <div class="dataset-section">
                    <h2>{dataset_name} Predictor</h2>
                    <form id="form-{dataset_name}">
                        <input type="hidden" name="dataset" value="{dataset_name}">
            """
            
            # Add input fields for each feature
            for feature in model_info['feature_columns']:
                html_content += f"""
                        <div class="input-group">
                            <label for="{feature}">{feature}:</label>
                            <input type="number" step="any" id="{feature}" name="{feature}" required>
                        </div>
                """
            
            html_content += f"""
                        <button type="button" onclick="makePrediction('{dataset_name}')">Predict</button>
                    </form>
                    <div id="result-{dataset_name}" class="result" style="display: none;"></div>
                </div>
            """
        
        # Add JavaScript for making predictions. This now performs a real
        # POST to the /predict endpoint (form-urlencoded to match the server's
        # parse_qs handler) and renders the actual model output.
        html_content += """
            <script>
                async function makePrediction(datasetName) {
                    const form = document.getElementById(`form-${datasetName}`);
                    const formData = new FormData(form);
                    const params = new URLSearchParams();
                    const shown = {};

                    for (const [key, value] of formData.entries()) {
                        params.append(key, value);
                        if (key !== 'dataset') { shown[key] = value; }
                    }

                    const resultDiv = document.getElementById(`result-${datasetName}`);
                    resultDiv.style.display = 'block';
                    resultDiv.innerHTML = '<p>Predicting...</p>';

                    try {
                        const resp = await fetch('/predict', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/x-www-form-urlencoded'},
                            body: params.toString()
                        });
                        const result = await resp.json();
                        if (!resp.ok) {
                            resultDiv.innerHTML = `<h3>Error</h3><pre>${JSON.stringify(result, null, 2)}</pre>`;
                            return;
                        }
                        resultDiv.innerHTML = `
                            <h3>Prediction Result</h3>
                            <p><strong>Target:</strong> ${result.model_info.target_column}
                               (${result.model_info.problem_type})</p>
                            <p><strong>Input:</strong> ${JSON.stringify(shown)}</p>
                            <pre>${JSON.stringify(result.prediction, null, 2)}</pre>
                        `;
                    } catch (e) {
                        resultDiv.innerHTML = `<h3>Error</h3><p>${e}</p>`;
                    }
                }
            </script>
        </body>
        </html>
        """
        
        return html_content
    
    def start_server(self):
        """Start a local web server"""
        handler = self._create_request_handler()
        self.server = socketserver.TCPServer(("", self.port), handler)
        
        print(f"Starting server at http://localhost:{self.port}")
        print(f"  UI:      http://localhost:{self.port}/")
        print(f"  Health:  http://localhost:{self.port}/health")
        print(f"  Metrics: http://localhost:{self.port}/metrics")
        print("Press Ctrl+C to stop the server")

        # Open browser automatically unless disabled (--no-browser).
        if self.open_browser:
            try:
                webbrowser.open(f"http://localhost:{self.port}")
            except Exception:
                print(f"Please open http://localhost:{self.port} in your browser")

        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server")
            self.server.shutdown()
    
    def _create_request_handler(self):
        """Create a request handler for the web server"""
        html_content = self.generate_html_interface()
        
        class RequestHandler(http.server.SimpleHTTPRequestHandler):
            def _send_json(self, payload, status=200):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header('Content-type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == '/':
                    self.send_response(200)
                    self.send_header('Content-type', 'text/html')
                    self.end_headers()
                    self.wfile.write(html_content.encode())
                elif self.path == '/health':
                    # Liveness/readiness probe: confirms the server is up and how
                    # many models are loaded and ready to serve predictions.
                    self._send_json({
                        'status': 'ok',
                        'models_loaded': len(self.trained_models),
                        'datasets': list(self.trained_models.keys()),
                        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
                    })
                elif self.path == '/metrics':
                    # Machine-readable view of per-model metadata and (when
                    # available) the training metrics for each dataset.
                    metrics = {}
                    for name, info in self.trained_models.items():
                        metrics[name] = {
                            'target_column': info.get('target_column'),
                            'problem_type': info.get('problem_type'),
                            'feature_count': len(info.get('feature_columns', [])),
                            'feature_columns': info.get('feature_columns', []),
                            'performance': _json_safe(self.model_performances.get(name, {})),
                        }
                    self._send_json({'models': metrics})
                else:
                    super().do_GET()
            
            def do_POST(self):
                if self.path == '/predict':
                    content_length = int(self.headers['Content-Length'])
                    post_data = self.rfile.read(content_length).decode('utf-8')

                    # Parse the URL-encoded post data. parse_qs handles values
                    # that themselves contain '=' and performs URL decoding.
                    data = {k: v[0] for k, v in parse_qs(post_data).items()}
                    
                    # Make prediction
                    try:
                        dataset_name = data['dataset']
                        input_data = []
                        
                        for feature in self.trained_models[dataset_name]['feature_columns']:
                            input_data.append(float(data[feature]))
                        
                        input_array = np.array(input_data).reshape(1, -1)
                        prediction, model_info = self.prediction_system.predict(dataset_name, input_array)

                        # Convert numpy types to native Python so json.dumps works
                        def _to_native(obj):
                            if isinstance(obj, np.ndarray):
                                return obj.tolist()
                            if isinstance(obj, np.generic):
                                return obj.item()
                            if isinstance(obj, dict):
                                return {k: _to_native(v) for k, v in obj.items()}
                            return obj

                        # Prepare response
                        response = {
                            'dataset': dataset_name,
                            'prediction': _to_native(prediction),
                            'model_info': {
                                'target_column': model_info['target_column'],
                                'problem_type': model_info['problem_type']
                            }
                        }
                        
                        self.send_response(200)
                        self.send_header('Content-type', 'application/json')
                        self.end_headers()
                        self.wfile.write(json.dumps(response).encode())
                        
                    except Exception as e:
                        self.send_response(500)
                        self.send_header('Content-type', 'application/json')
                        self.end_headers()
                        self.wfile.write(json.dumps({'error': str(e)}).encode())
                else:
                    self.send_response(404)
                    self.end_headers()
        
        # Add reference to the parent object
        RequestHandler.trained_models = self.trained_models
        RequestHandler.prediction_system = self.prediction_system
        RequestHandler.model_performances = self.model_performances

        return RequestHandler

# === Advanced Visualization ===
class AdvancedVisualization:
    """Advanced visualization for model results and dataset analysis"""
    
    def __init__(self):
        self.figures = {}
    
    def create_dataset_overview(self, processed_datasets, target_columns):
        """Create overview visualization of all datasets"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Dataset Sizes", "Target Variable Distributions", 
                           "Feature Correlation", "Model Performances")
        )
        
        # Dataset sizes
        dataset_sizes = [df.shape[0] for df in processed_datasets.values()]
        fig.add_trace(
            go.Bar(x=list(processed_datasets.keys()), y=dataset_sizes, name="Dataset Sizes"),
            row=1, col=1
        )
        
        # Target variable distributions
        for i, (dataset_name, df) in enumerate(processed_datasets.items()):
            target_col = target_columns[dataset_name]
            value_counts = df[target_col].value_counts().nlargest(10)
            fig.add_trace(
                go.Bar(x=value_counts.index.astype(str), y=value_counts.values, name=dataset_name),
                row=1, col=2
            )
        
        fig.update_layout(height=800, width=1000, title_text="Dataset Overview")
        return fig
    
    def create_model_performance_dashboard(self, model_performances):
        """Create dashboard of model performances"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Accuracy by Dataset", "Loss Curves", 
                           "Confusion Matrix", "Feature Importance")
        )
        
        # Accuracy by dataset
        accuracies = []
        dataset_names = []
        for dataset_name, performance in model_performances.items():
            if 'accuracy' in performance:
                accuracies.append(performance['accuracy'])
                dataset_names.append(dataset_name)
        
        if accuracies:
            fig.add_trace(
                go.Bar(x=dataset_names, y=accuracies, name="Accuracy"),
                row=1, col=1
            )
        
        # TODO: Add more visualizations based on available data
        
        fig.update_layout(height=800, width=1000, title_text="Model Performance Dashboard")
        return fig

# === Dataset Summary Report (NEW) ===
def _require(dep, name):
    """Raise a clear error when an optional dependency is missing."""
    if dep is None:
        raise RuntimeError(
            f"This feature requires the '{name}' package, which is not installed. "
            f"Install it (e.g. `pip install {name}`) and re-run.")


def build_dataset_summary(data_directory):
    """Build a structured summary of every CSV dataset in ``data_directory``.

    Reports row/column counts, per-column dtype, missing-value percentage and
    (for low-cardinality columns) class balance. Reads CSVs in a memory-bounded
    way so it works even on the very large datasets shipped with the project.

    Returns a list of per-dataset summary dicts.
    """
    _require(pd, "pandas")
    summaries = []
    csv_files = sorted(glob.glob(os.path.join(data_directory, "*.csv")))
    for file_path in csv_files:
        dataset_name = os.path.basename(file_path)
        try:
            # Sample up to 200k rows to keep multi-hundred-MB files tractable
            # while still giving representative dtype/missing/balance stats.
            df = pd.read_csv(file_path, nrows=200_000)
        except Exception as e:
            logger.error(f"Could not read {dataset_name} for summary: {e}")
            summaries.append({"dataset": dataset_name, "error": str(e)})
            continue

        n_rows = int(len(df))
        columns = []
        for col in df.columns:
            series = df[col]
            missing_pct = round(float(series.isnull().mean()) * 100.0, 4)
            nunique = int(series.nunique(dropna=True))
            col_info = {
                "name": str(col),
                "dtype": str(series.dtype),
                "missing_pct": missing_pct,
                "unique_values": nunique,
            }
            # Class balance for low-cardinality / categorical columns.
            if nunique > 0 and nunique <= 20:
                counts = series.value_counts(dropna=True)
                balance = {str(k): int(v) for k, v in counts.head(20).items()}
                total = int(counts.sum())
                col_info["class_balance"] = balance
                if total > 0:
                    col_info["class_balance_pct"] = {
                        str(k): round(v / total * 100.0, 2) for k, v in balance.items()
                    }
            columns.append(col_info)

        summaries.append({
            "dataset": dataset_name,
            "rows_analyzed": n_rows,
            "sampled": n_rows >= 200_000,
            "column_count": int(df.shape[1]),
            "columns": columns,
        })
        logger.info(f"Summarized {dataset_name}: {n_rows} rows x {df.shape[1]} cols")
    return summaries


def write_dataset_summary(data_directory, out_dir="reports"):
    """Write the dataset summary to JSON and a human-readable Markdown report.

    Returns ``(json_path, md_path)``.
    """
    summaries = build_dataset_summary(data_directory)
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "dataset_summary.json")
    md_path = os.path.join(out_dir, "dataset_summary.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated": datetime.datetime.now().isoformat(timespec="seconds"),
            "data_directory": os.path.abspath(data_directory),
            "datasets": summaries,
        }, f, indent=2)

    lines = ["# Dataset Summary Report",
             "",
             f"_Generated: {datetime.datetime.now().isoformat(timespec='seconds')}_",
             f"_Source: `{os.path.abspath(data_directory)}`_",
             ""]
    for s in summaries:
        lines.append(f"## {s['dataset']}")
        if "error" in s:
            lines.append(f"- **Error:** {s['error']}")
            lines.append("")
            continue
        note = " (sampled to 200k rows)" if s.get("sampled") else ""
        lines.append(f"- Rows analyzed: {s['rows_analyzed']}{note}")
        lines.append(f"- Columns: {s['column_count']}")
        lines.append("")
        lines.append("| Column | Dtype | Missing % | Unique |")
        lines.append("|---|---|---|---|")
        for c in s["columns"]:
            lines.append(f"| {c['name']} | {c['dtype']} | {c['missing_pct']} | {c['unique_values']} |")
        lines.append("")
        # Surface class-balance details for the low-cardinality columns.
        for c in s["columns"]:
            if "class_balance" in c:
                lines.append(f"### Class balance: `{c['name']}`")
                for k, v in c["class_balance"].items():
                    pct = c.get("class_balance_pct", {}).get(k)
                    pct_str = f" ({pct}%)" if pct is not None else ""
                    lines.append(f"- `{k}`: {v}{pct_str}")
                lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"Dataset summary written to {json_path} and {md_path}")
    return json_path, md_path


# === Metrics / Predictions Export (NEW) ===
def _json_safe(obj):
    """Recursively convert numpy/pandas scalars to JSON-serializable types."""
    if np is not None and isinstance(obj, np.ndarray):
        return obj.tolist()
    if np is not None and isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def export_metrics(model_performances, target_columns, out_dir="reports"):
    """Export per-dataset training metrics to JSON and a flat CSV summary.

    The JSON keeps the full nested report (classification report, confusion
    matrix, etc.); the CSV holds one row per dataset with the headline metrics
    for easy spreadsheet/diff use. Returns ``(json_path, csv_path)``.
    """
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "model_metrics.json")
    csv_path = os.path.join(out_dir, "model_metrics.csv")

    payload = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "datasets": {},
    }
    rows = []
    for name, perf in model_performances.items():
        payload["datasets"][name] = {
            "target_column": target_columns.get(name),
            "metrics": _json_safe(perf),
        }
        rows.append({
            "dataset": name,
            "target_column": target_columns.get(name, ""),
            "accuracy": perf.get("accuracy", ""),
            "mse": perf.get("mse", ""),
            "mae": perf.get("mae", ""),
            "r2": perf.get("r2", ""),
        })

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Write the CSV with the stdlib so this works without pandas.
    import csv as _csv
    fieldnames = ["dataset", "target_column", "accuracy", "mse", "mae", "r2"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    logger.info(f"Model metrics exported to {json_path} and {csv_path}")
    return json_path, csv_path


# === Model Persistence / Batch Prediction (NEW) ===
def load_saved_model(dataset_name, model_dir="models"):
    """Load a previously trained model bundle (model + scaler + metadata).

    Returns a ``model_info`` dict compatible with ``UnifiedPredictionSystem``.
    """
    _require(keras, "tensorflow")
    model_path = os.path.join(model_dir, f"{dataset_name}_model.keras")
    scaler_path = os.path.join(model_dir, f"{dataset_name}_scaler.pkl")
    metadata_path = os.path.join(model_dir, f"{dataset_name}_metadata.json")

    for p in (model_path, scaler_path, metadata_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing model artifact: {p}")

    model = keras.models.load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "model": model,
        "scaler": scaler,
        "target_column": metadata.get("target_column"),
        "problem_type": metadata.get("problem_type"),
        "feature_columns": metadata.get("feature_columns", []),
    }


def list_saved_models(model_dir="models"):
    """Return the names of all datasets that have a saved model bundle."""
    if not os.path.isdir(model_dir):
        return []
    names = []
    for path in glob.glob(os.path.join(model_dir, "*_metadata.json")):
        names.append(os.path.basename(path)[:-len("_metadata.json")])
    return sorted(names)


def predict_csv(input_csv, dataset_name=None, model_dir="models", out_path=None):
    """Batch-predict every row of ``input_csv`` using a saved model.

    ``dataset_name`` selects which saved model to use; if omitted it is inferred
    from the CSV file name. Only the feature columns the model was trained on
    are used (missing ones are filled with 0). Writes results to ``out_path``
    (defaults to ``<input>_predictions.csv``) and returns that path.
    """
    _require(pd, "pandas")
    _require(np, "numpy")
    _require(keras, "tensorflow")

    if dataset_name is None:
        dataset_name = os.path.splitext(os.path.basename(input_csv))[0]

    model_info = load_saved_model(dataset_name, model_dir=model_dir)
    feature_columns = model_info["feature_columns"]

    df = pd.read_csv(input_csv)

    # Build the feature matrix in the exact training column order. Categorical
    # values are coerced numerically (factorized) so the saved scaler can be
    # applied; absent columns default to 0.
    feature_frame = pd.DataFrame(index=df.index)
    for col in feature_columns:
        if col in df.columns:
            series = df[col]
            if series.dtype == "object":
                series = pd.factorize(series)[0]
            feature_frame[col] = pd.to_numeric(series, errors="coerce").fillna(0)
        else:
            logger.warning(f"Column '{col}' not in input; filling with 0.")
            feature_frame[col] = 0.0

    X = feature_frame.to_numpy(dtype="float64")

    prediction_system = UnifiedPredictionSystem({dataset_name: model_info})
    prediction, _ = prediction_system.predict(dataset_name, X)

    out_df = df.copy()
    if model_info["problem_type"] == "classification":
        out_df["predicted_class"] = prediction["class"]
        out_df["confidence"] = prediction["confidence"]
    else:
        out_df["prediction"] = prediction["prediction"]

    if out_path is None:
        base = os.path.splitext(input_csv)[0]
        out_path = f"{base}_predictions.csv"
    out_df.to_csv(out_path, index=False)
    logger.info(f"Wrote {len(out_df)} predictions to {out_path}")
    return out_path


# === Main Execution ===
def build_arg_parser():
    """Construct the command-line interface for app.py."""
    parser = argparse.ArgumentParser(
        prog="app.py",
        description="E-Commerce user-behavior analysis: summarize datasets, train "
                    "per-dataset models, serve a local prediction UI, or run batch "
                    "predictions from a saved model - all offline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default="./data",
                        help="Directory containing input CSV datasets.")
    parser.add_argument("--model-dir", default="models",
                        help="Directory for saving/loading trained model artifacts.")
    parser.add_argument("--report-dir", default="reports",
                        help="Directory for summary and metrics reports.")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port for the local web UI.")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                        help="LM Studio OpenAI-compatible API URL.")
    parser.add_argument("--target-column", default=None,
                        help="Force this column as the training target for every "
                             "dataset (falls back to auto-selection if absent).")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not auto-open a web browser when serving the UI.")
    parser.add_argument("--train-only", action="store_true",
                        help="Train and save models, then exit without serving the UI.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Only write the dataset summary report, then exit "
                             "(no training; works without TensorFlow).")
    parser.add_argument("--predict", metavar="CSV", default=None,
                        help="Batch-predict rows of CSV using a saved model and "
                             "write a *_predictions.csv file, then exit.")
    parser.add_argument("--predict-model", default=None,
                        help="Dataset/model name to use with --predict "
                             "(defaults to the CSV file's base name).")
    parser.add_argument("--predict-out", default=None,
                        help="Output path for --predict results.")
    return parser


def run_pipeline(args):
    """Run the full process -> train -> save -> (serve) pipeline."""
    _require(pd, "pandas")
    _require(tf, "tensorflow")

    lm_studio = LMStudioIntegration(base_url=args.lm_studio_url)
    data_processor = DatasetSpecificProcessor(lm_studio)
    model_trainer = SpecializedModelTrainer(lm_studio)

    data_directory = args.data_dir
    if not os.path.isdir(data_directory):
        logger.error(f"Data directory '{data_directory}' does not exist. "
                     f"Create it and add CSV files, then re-run.")
        return
    if not glob.glob(os.path.join(data_directory, "*.csv")):
        logger.error(f"No CSV files found in '{data_directory}'. "
                     f"Add dataset CSV files, then re-run.")
        return

    processed_datasets, target_columns = data_processor.process_datasets_separately(
        data_directory, target_override=args.target_column)

    if not processed_datasets:
        logger.error("No datasets could be processed. Aborting.")
        return

    # Train models
    trained_models, model_histories, model_performances = model_trainer.train_models_separately(
        processed_datasets, target_columns
    )

    # Create prediction system
    prediction_system = UnifiedPredictionSystem(trained_models)

    # Save models
    os.makedirs(args.model_dir, exist_ok=True)
    for dataset_name, model_info in trained_models.items():
        model_info['model'].save(os.path.join(args.model_dir, f"{dataset_name}_model.keras"))
        with open(os.path.join(args.model_dir, f"{dataset_name}_scaler.pkl"), "wb") as f:
            pickle.dump(model_info['scaler'], f)

        # Save metadata
        metadata = {
            'target_column': model_info['target_column'],
            'problem_type': model_info['problem_type'],
            'feature_columns': model_info['feature_columns']
        }
        with open(os.path.join(args.model_dir, f"{dataset_name}_metadata.json"), "w") as f:
            json.dump(metadata, f)

    logger.info("All models saved successfully")

    # Export per-dataset metrics report.
    try:
        export_metrics(model_performances, target_columns, out_dir=args.report_dir)
    except Exception as e:
        logger.warning(f"Metrics export failed: {e}")

    if args.train_only:
        logger.info("--train-only set; skipping web UI.")
        return

    # Create and start local web UI
    web_ui = LocalWebUI(trained_models, prediction_system, port=args.port,
                        open_browser=not args.no_browser,
                        model_performances=model_performances)
    web_ui.start_server()


def main(argv=None):
    """Main entry point: parse CLI args and dispatch the requested action."""
    args = build_arg_parser().parse_args(argv)

    # Sub-command: dataset summary only (lightweight, no TF needed).
    if args.summary_only:
        if not os.path.isdir(args.data_dir):
            logger.error(f"Data directory '{args.data_dir}' does not exist.")
            return 1
        write_dataset_summary(args.data_dir, out_dir=args.report_dir)
        return 0

    # Sub-command: batch prediction from a saved model.
    if args.predict:
        if not os.path.exists(args.predict):
            logger.error(f"Input CSV '{args.predict}' not found.")
            return 1
        try:
            out = predict_csv(args.predict, dataset_name=args.predict_model,
                              model_dir=args.model_dir, out_path=args.predict_out)
            print(f"Predictions written to: {out}")
            return 0
        except FileNotFoundError as e:
            available = list_saved_models(args.model_dir)
            logger.error(f"{e}")
            if available:
                logger.error(f"Available saved models: {', '.join(available)}")
            else:
                logger.error(f"No saved models found in '{args.model_dir}'. Train first.")
            return 1

    # Default: write a dataset summary (best-effort) then run the full pipeline.
    try:
        write_dataset_summary(args.data_dir, out_dir=args.report_dir)
    except Exception as e:
        logger.warning(f"Could not write dataset summary: {e}")

    run_pipeline(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())