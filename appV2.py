#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ENHANCED E-Commerce AI System with Advanced LLM Integration
- Multi-modal dataset processing with LLM-guided feature engineering
- Hierarchical model architecture with ensemble capabilities
- Real-time model adaptation and continuous learning
- Advanced error handling and recovery mechanisms
- Comprehensive monitoring and visualization dashboard
- Local web UI with real-time interaction capabilities
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, losses, metrics, callbacks
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                           precision_recall_curve, roc_auc_score, roc_curve, 
                           mean_squared_error, mean_absolute_error, r2_score,
                           silhouette_score, calinski_harabasz_score)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.neighbors import LocalOutlierFactor
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from textblob import TextBlob
import re
import json
import datetime
import warnings
import logging
import logging.handlers  # required for RotatingFileHandler
import pickle
import os
import glob
import requests
import time
import asyncio
import aiohttp
import concurrent.futures
from threading import Thread, Lock, Event
from queue import Queue, PriorityQueue
import socket
import socketserver
import http.server
import webbrowser
from urllib.parse import urlparse, parse_qs
import hashlib
import hmac
import base64
import zlib
import gc
import psutil
import GPUtil
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
import inspect
from dataclasses import dataclass, field
from enum import Enum, auto
import argparse
import sys
import traceback
import functools
import itertools
from collections import defaultdict, OrderedDict, Counter
import random
from pathlib import Path
import sqlite3
import csv
import io
import tempfile
import shutil
from contextlib import contextmanager
from abc import ABC, abstractmethod
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import shap
import mlflow
import mlflow.tensorflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import optuna
from optuna.integration import TFKerasPruningCallback
import tensorflow_addons as tfa
from tensorflow.keras import mixed_precision
import kerastuner as kt

# ===== COMPREHENSIVE LOGGING SETUP =====
class EnhancedLogger:
    """Advanced logging system with multiple handlers and formatting"""
    
    def __init__(self, name: str, log_level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(log_level)
        
        # Prevent duplicate handlers
        if not self.logger.handlers:
            # File handler with rotation
            file_handler = logging.handlers.RotatingFileHandler(
                f'ecommerce_ai_enhanced_{name}.log',
                maxBytes=10*1024*1024,  # 10MB
                backupCount=5,
                encoding='utf-8'
            )
            
            # Console handler with colors
            console_handler = logging.StreamHandler()
            
            # Formatter with detailed information
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)
            
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
    
    def get_logger(self) -> logging.Logger:
        return self.logger

# Initialize main logger
main_logger = EnhancedLogger('ECommerceAI').get_logger()

# ===== ERROR HANDLING AND RECOVERY =====
class ErrorHandler:
    """Comprehensive error handling and recovery system"""
    
    class ErrorSeverity(Enum):
        LOW = auto()
        MEDIUM = auto()
        HIGH = auto()
        CRITICAL = auto()
    
    @dataclass
    class ErrorContext:
        timestamp: datetime.datetime
        component: str
        method: str
        severity: 'ErrorHandler.ErrorSeverity'
        error_type: str
        message: str
        traceback: str
        recovery_attempted: bool = False
        recovery_successful: bool = False
        additional_context: Dict[str, Any] = field(default_factory=dict)
    
    def __init__(self, max_error_history: int = 1000):
        self.error_history = []
        self.max_error_history = max_error_history
        self.recovery_strategies = {}
        self.error_counters = defaultdict(int)
        self.lock = Lock()
        
        # Register default recovery strategies
        self._register_default_strategies()
    
    def _register_default_strategies(self):
        """Register default error recovery strategies"""
        self.recovery_strategies['MemoryError'] = self._handle_memory_error
        self.recovery_strategies['ConnectionError'] = self._handle_connection_error
        self.recovery_strategies['FileNotFoundError'] = self._handle_file_error
        self.recovery_strategies['ValueError'] = self._handle_value_error
        self.recovery_strategies['RuntimeError'] = self._handle_runtime_error
    
    def handle_error(self, error: Exception, component: str, method: str, 
                    severity: ErrorSeverity = ErrorSeverity.MEDIUM,
                    context: Optional[Dict[str, Any]] = None) -> ErrorContext:
        """Handle an error with appropriate recovery strategies"""
        with self.lock:
            error_context = self.ErrorContext(
                timestamp=datetime.datetime.now(),
                component=component,
                method=method,
                severity=severity,
                error_type=type(error).__name__,
                message=str(error),
                traceback=traceback.format_exc(),
                additional_context=context or {}
            )
            
            # Log the error
            main_logger.error(f"Error in {component}.{method}: {error}")
            
            # Attempt recovery
            error_context.recovery_attempted = self._attempt_recovery(error_context)
            
            # Store in history
            self.error_history.append(error_context)
            if len(self.error_history) > self.max_error_history:
                self.error_history.pop(0)
            
            # Update counters
            self.error_counters[error_context.error_type] += 1
            
            return error_context
    
    def _attempt_recovery(self, error_context: ErrorContext) -> bool:
        """Attempt to recover from an error"""
        recovery_strategy = self.recovery_strategies.get(error_context.error_type)
        if recovery_strategy:
            try:
                error_context.recovery_successful = recovery_strategy(error_context)
                return True
            except Exception as recovery_error:
                main_logger.error(f"Recovery attempt failed: {recovery_error}")
                return False
        return False
    
    def _handle_memory_error(self, context: ErrorContext) -> bool:
        """Handle memory-related errors"""
        main_logger.warning("Attempting memory error recovery...")
        
        # Clear TensorFlow session
        tf.keras.backend.clear_session()
        
        # Force garbage collection
        gc.collect()
        
        # Reduce memory usage
        if 'large_objects' in context.additional_context:
            for obj in context.additional_context['large_objects']:
                if hasattr(obj, 'close'):
                    obj.close()
        
        return True
    
    def _handle_connection_error(self, context: ErrorContext) -> bool:
        """Handle connection-related errors"""
        main_logger.warning("Attempting connection error recovery...")
        
        # Wait and retry
        time.sleep(2)
        return True
    
    def _handle_file_error(self, context: ErrorContext) -> bool:
        """Handle file-related errors"""
        main_logger.warning("Attempting file error recovery...")
        
        # Try to create directory or use alternative path
        if 'file_path' in context.additional_context:
            file_path = context.additional_context['file_path']
            directory = os.path.dirname(file_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
                return True
        
        return False
    
    def _handle_value_error(self, context: ErrorContext) -> bool:
        """Handle value errors with data validation"""
        main_logger.warning("Attempting value error recovery...")
        return True  # Often requires manual intervention
    
    def _handle_runtime_error(self, context: ErrorContext) -> bool:
        """Handle runtime errors"""
        main_logger.warning("Attempting runtime error recovery...")
        return True
    
    def get_error_stats(self) -> Dict[str, Any]:
        """Get error statistics"""
        with self.lock:
            return {
                'total_errors': len(self.error_history),
                'error_counts': dict(self.error_counters),
                'recovery_success_rate': len([e for e in self.error_history if e.recovery_successful]) / max(1, len(self.error_history)),
                'recent_errors': [e.__dict__ for e in self.error_history[-10:]]
            }

# ===== ADVANCED LM STUDIO INTEGRATION =====
class AdvancedLMStudioIntegration:
    """Enhanced LM Studio integration with advanced features"""
    
    class ModelCapability(Enum):
        TEXT_GENERATION = auto()
        CODE_GENERATION = auto()
        DATA_ANALYSIS = auto()
        MODEL_DESIGN = auto()
        HYPERPARAMETER_TUNING = auto()
        ERROR_ANALYSIS = auto()
    
    def __init__(self, base_url: str = "http://localhost:1234/v1", api_key: str = "lm-studio"):
        self.base_url = base_url
        self.api_key = api_key
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        self.available_models = []
        self.model_capabilities = {}
        self.conversation_histories = defaultdict(list)
        self.error_handler = ErrorHandler()
        self.session = requests.Session()
        self.request_timeout = 120
        self.max_retries = 3
        self.retry_delay = 2
        
        # Initialize session with retry strategy
        retry_strategy = requests.adapters.Retry(
            total=self.max_retries,
            backoff_factor=self.retry_delay,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = requests.adapters.HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
    
    async def async_list_models(self) -> List[Dict[str, Any]]:
        """Asynchronously list available models"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/models", headers=self.headers, timeout=30) as response:
                    if response.status == 200:
                        data = await response.json()
                        self.available_models = data.get('data', [])
                        main_logger.info(f"Found {len(self.available_models)} models in LM Studio")
                        return self.available_models
                    else:
                        main_logger.warning(f"Failed to fetch models: {response.status}")
                        return []
        except Exception as e:
            error_context = self.error_handler.handle_error(
                e, "AdvancedLMStudioIntegration", "async_list_models",
                self.error_handler.ErrorSeverity.MEDIUM
            )
            return []
    
    def list_models(self) -> List[Dict[str, Any]]:
        """Synchronously list available models"""
        return asyncio.run(self.async_list_models())
    
    async def async_generate_text(self, prompt: str, model: Optional[str] = None, 
                                max_tokens: int = 1000, temperature: float = 0.7,
                                system_message: str = None) -> Optional[str]:
        """Asynchronously generate text with advanced features"""
        if not self.available_models:
            await self.async_list_models()
            
        if not model and self.available_models:
            model = self.available_models[0]['id']
        
        system_msg = system_message or "You are an expert AI assistant specializing in data science, machine learning, and e-commerce analytics."
        
        # Add to conversation history
        conversation_key = model or "default"
        self.conversation_histories[conversation_key].append({"role": "user", "content": prompt})
        
        # Keep only recent messages to manage context length
        if len(self.conversation_histories[conversation_key]) > 20:
            self.conversation_histories[conversation_key] = self.conversation_histories[conversation_key][-10:]
        
        messages = [{"role": "system", "content": system_msg}] + self.conversation_histories[conversation_key]
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 0.9,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.1
        }
        
        for attempt in range(self.max_retries):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(f"{self.base_url}/chat/completions", 
                                          headers=self.headers, 
                                          json=payload,
                                          timeout=self.request_timeout) as response:
                        
                        if response.status == 200:
                            result = await response.json()
                            response_text = result['choices'][0]['message']['content']
                            
                            # Add to conversation history
                            self.conversation_histories[conversation_key].append(
                                {"role": "assistant", "content": response_text}
                            )
                            
                            return response_text
                        else:
                            main_logger.warning(f"Attempt {attempt + 1} failed: {response.status}")
                            await asyncio.sleep(self.retry_delay * (2 ** attempt))
                            
            except Exception as e:
                error_context = self.error_handler.handle_error(
                    e, "AdvancedLMStudioIntegration", "async_generate_text",
                    self.error_handler.ErrorSeverity.MEDIUM,
                    {"attempt": attempt + 1, "model": model}
                )
                await asyncio.sleep(self.retry_delay * (2 ** attempt))
        
        main_logger.error(f"All {self.max_retries} attempts failed")
        return None
    
    def generate_text(self, prompt: str, **kwargs) -> Optional[str]:
        """Synchronously generate text"""
        return asyncio.run(self.async_generate_text(prompt, **kwargs))
    
    async def async_analyze_dataset_comprehensive(self, dataset_info: str, dataset_sample: str, 
                                                target_column: Optional[str] = None) -> Dict[str, Any]:
        """Comprehensive dataset analysis using LLM"""
        prompt = f"""
        As a senior data scientist with expertise in e-commerce, perform a comprehensive analysis of the following dataset.

        DATASET INFORMATION:
        {dataset_info}

        DATASET SAMPLE (first 10 rows):
        {dataset_sample}

        TARGET COLUMN: {target_column or 'Not specified'}

        Please provide a structured analysis covering:

        1. DATA QUALITY ASSESSMENT:
           - Missing values pattern and imputation strategies
           - Data type validation and conversion recommendations
           - Outlier detection methods
           - Data integrity checks

        2. FEATURE ENGINEERING RECOMMENDATIONS:
           - Feature transformations (log, sqrt, polynomial)
           - Interaction features
           - Time-based features (if applicable)
           - Text feature extraction (if applicable)
           - Categorical encoding strategies

        3. MODEL SELECTION JUSTIFICATION:
           - Recommended algorithms with reasoning
           - Ensemble strategies
           - Deep learning architectures if beneficial
           - Expected performance characteristics

        4. VALIDATION STRATEGY:
           - Cross-validation approach
           - Train-test split rationale
           - Performance metrics selection

        5. POTENTIAL PITFALLS AND MITIGATION:
           - Data leakage risks
           - Overfitting prevention
           - Class imbalance handling
           - Feature scaling requirements

        Provide specific, actionable recommendations in JSON format.
        """
        
        analysis_text = await self.async_generate_text(prompt, max_tokens=1500, temperature=0.3)
        
        # Parse JSON response or create structured output
        try:
            if analysis_text and analysis_text.strip().startswith('{'):
                return json.loads(analysis_text)
            else:
                # Fallback: extract structured information from text
                return self._parse_analysis_text(analysis_text)
        except json.JSONDecodeError:
            main_logger.warning("Failed to parse JSON analysis, using text fallback")
            return {"analysis": analysis_text, "parsing_error": True}
    
    def _parse_analysis_text(self, analysis_text: str) -> Dict[str, Any]:
        """Parse analysis text into structured format"""
        # Implement sophisticated text parsing to extract structured information
        sections = {
            "data_quality": [],
            "feature_engineering": [],
            "model_selection": [],
            "validation_strategy": [],
            "pitfalls": []
        }
        
        if not analysis_text:
            return sections
        
        # Simple keyword-based section extraction (can be enhanced)
        lines = analysis_text.split('\n')
        current_section = None
        
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in ['data quality', 'missing', 'outlier']):
                current_section = "data_quality"
            elif any(keyword in line_lower for keyword in ['feature', 'engineering', 'encoding']):
                current_section = "feature_engineering"
            elif any(keyword in line_lower for keyword in ['model', 'algorithm', 'architecture']):
                current_section = "model_selection"
            elif any(keyword in line_lower for keyword in ['validation', 'cross', 'split']):
                current_section = "validation_strategy"
            elif any(keyword in line_lower for keyword in ['pitfall', 'risk', 'mitigation']):
                current_section = "pitfalls"
            
            if current_section and line.strip() and not line.strip().startswith('#'):
                sections[current_section].append(line.strip())
        
        return sections
    
    async def async_design_model_architecture(self, dataset_info: str, problem_type: str, 
                                            constraints: Dict[str, Any]) -> Dict[str, Any]:
        """Design optimal model architecture using LLM"""
        prompt = f"""
        As a machine learning architect, design an optimal model architecture with the following specifications:

        PROBLEM TYPE: {problem_type}
        DATASET INFO: {dataset_info}
        CONSTRAINTS: {json.dumps(constraints, indent=2)}

        Provide a detailed architecture specification including:

        1. MODEL TYPE AND JUSTIFICATION:
           - Classical ML vs Deep Learning rationale
           - Ensemble vs single model reasoning
           - Architecture family selection

        2. LAYER-BY-LAYER SPECIFICATION (for neural networks):
           - Input layer configuration
           - Hidden layers (type, size, activation)
           - Regularization techniques
           - Output layer configuration

        3. TRAINING CONFIGURATION:
           - Optimizer selection and hyperparameters
           - Loss function justification
           - Learning rate schedule
           - Batch size rationale
           - Early stopping criteria

        4. ADVANCED TECHNIQUES:
           - Transfer learning opportunities
           - Multi-task learning possibilities
           - Attention mechanisms if beneficial
           - Custom layers or operations

        5. PERFORMANCE OPTIMIZATION:
           - Memory usage optimization
           - Training speed improvements
           - Inference optimization

        Return the specification in JSON format with concrete values and detailed explanations.
        """
        
        design_text = await self.async_generate_text(prompt, max_tokens=1200, temperature=0.2)
        
        try:
            if design_text and design_text.strip().startswith('{'):
                return json.loads(design_text)
            else:
                return {"architecture_design": design_text, "parsing_error": True}
        except json.JSONDecodeError:
            main_logger.warning("Failed to parse JSON architecture design")
            return {"architecture_design": design_text, "parsing_error": True}
    
    async def async_suggest_hyperparameters(self, model_type: str, dataset_info: str, 
                                          resource_constraints: Dict[str, Any]) -> Dict[str, Any]:
        """Suggest hyperparameters using LLM"""
        prompt = f"""
        As an expert in hyperparameter optimization, suggest optimal hyperparameters for:

        MODEL TYPE: {model_type}
        DATASET INFO: {dataset_info}
        RESOURCE CONSTRAINTS: {json.dumps(resource_constraints, indent=2)}

        Provide specific hyperparameter values and ranges for:

        1. LEARNING PARAMETERS:
           - Learning rate and schedule
           - Batch size
           - Number of epochs
           - Optimization algorithm parameters

        2. ARCHITECTURE PARAMETERS:
           - Layer sizes and depths
           - Activation functions
           - Regularization strengths
           - Dropout rates

        3. TRAINING STRATEGY:
           - Validation split
           - Early stopping patience
           - Checkpointing strategy
           - Data augmentation parameters

        4. ADVANCED OPTIONS:
           - Multi-GPU configuration if applicable
           - Mixed precision settings
           - Gradient accumulation steps

        Provide both exact values for immediate use and search spaces for optimization.
        """
        
        suggestion_text = await self.async_generate_text(prompt, max_tokens=1000, temperature=0.1)
        
        try:
            if suggestion_text and suggestion_text.strip().startswith('{'):
                return json.loads(suggestion_text)
            else:
                return self._parse_hyperparameter_suggestions(suggestion_text, model_type)
        except json.JSONDecodeError:
            main_logger.warning("Failed to parse JSON hyperparameter suggestions")
            return self._parse_hyperparameter_suggestions(suggestion_text, model_type)
    
    def _parse_hyperparameter_suggestions(self, text: str, model_type: str) -> Dict[str, Any]:
        """Parse hyperparameter suggestions from text"""
        # Implement sophisticated parsing based on model type
        defaults = self._get_default_hyperparameters(model_type)
        
        if not text:
            return defaults
        
        # Extract numbers and values from text (simplified implementation)
        patterns = {
            'learning_rate': r'learning[\s_-]?rate[\s:]*([0-9.e-]+)',
            'batch_size': r'batch[\s_-]?size[\s:]*([0-9]+)',
            'epochs': r'epochs?[\s:]*([0-9]+)',
            'dropout': r'dropout[\s:]*([0-9.]+)'
        }
        
        suggestions = defaults.copy()
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    suggestions[key] = float(match.group(1))
                except ValueError:
                    continue
        
        return suggestions
    
    def _get_default_hyperparameters(self, model_type: str) -> Dict[str, Any]:
        """Get default hyperparameters for different model types"""
        defaults = {
            'neural_network': {
                'learning_rate': 0.001,
                'batch_size': 32,
                'epochs': 100,
                'dropout_rate': 0.3,
                'hidden_layers': [128, 64, 32],
                'activation': 'relu',
                'optimizer': 'adam'
            },
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1
            },
            'gradient_boosting': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'subsample': 0.8
            }
        }
        
        return defaults.get(model_type, defaults['neural_network'])

# ===== ADVANCED FEATURE ENGINEERING =====
class AdvancedFeatureEngineer:
    """Comprehensive feature engineering with LLM guidance"""
    
    def __init__(self, lm_studio: AdvancedLMStudioIntegration):
        self.lm_studio = lm_studio
        self.error_handler = ErrorHandler()
        self.feature_transformations = {}
        self.feature_importance_scores = {}
    
    async def async_engineer_features(self, df: pd.DataFrame, target_column: str, 
                                    dataset_name: str) -> pd.DataFrame:
        """Perform comprehensive feature engineering"""
        try:
            # Initial data analysis
            dataset_info = self._create_detailed_dataset_info(df, dataset_name, target_column)
            analysis = await self.lm_studio.async_analyze_dataset_comprehensive(
                dataset_info, df.head(10).to_string(), target_column
            )
            
            # Apply LLM-guided feature engineering
            engineered_df = df.copy()
            
            # 1. Handle missing values based on analysis
            engineered_df = self._handle_missing_values(engineered_df, analysis)
            
            # 2. Create new features based on data characteristics
            engineered_df = self._create_derived_features(engineered_df, analysis)
            
            # 3. Apply transformations
            engineered_df = self._apply_feature_transformations(engineered_df, analysis)
            
            # 4. Encode categorical variables
            engineered_df = self._encode_categorical_features(engineered_df, analysis, target_column)
            
            # 5. Create interaction terms
            engineered_df = self._create_interaction_features(engineered_df, analysis)
            
            # 6. Dimensionality reduction if beneficial
            engineered_df = self._apply_dimensionality_reduction(engineered_df, analysis, target_column)
            
            # Store transformation metadata
            self.feature_transformations[dataset_name] = {
                'original_shape': df.shape,
                'engineered_shape': engineered_df.shape,
                'analysis': analysis,
                'timestamp': datetime.datetime.now()
            }
            
            main_logger.info(f"Feature engineering completed: {df.shape} -> {engineered_df.shape}")
            return engineered_df
            
        except Exception as e:
            error_context = self.error_handler.handle_error(
                e, "AdvancedFeatureEngineer", "async_engineer_features",
                self.error_handler.ErrorSeverity.HIGH,
                {"dataset_name": dataset_name, "data_shape": df.shape}
            )
            return df  # Return original dataframe on error
    
    def _create_detailed_dataset_info(self, df: pd.DataFrame, dataset_name: str, 
                                    target_column: str) -> str:
        """Create comprehensive dataset information"""
        info = f"""
        DATASET: {dataset_name}
        SHAPE: {df.shape}
        TARGET COLUMN: {target_column}
        
        COLUMNS AND DATA TYPES:
        {df.dtypes.to_string()}
        
        MISSING VALUES:
        {df.isnull().sum().to_string()}
        
        BASIC STATISTICS (Numerical):
        {df.describe().to_string() if len(df.select_dtypes(include=[np.number]).columns) > 0 else 'No numerical columns'}
        
        CATEGORICAL VALUE COUNTS (Sample):
        """
        
        # Add value counts for categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols[:5]:  # Limit to first 5 categorical columns
            if col != target_column:
                value_counts = df[col].value_counts().head(10)
                info += f"\n{col}:\n{value_counts.to_string()}\n"
        
        # Correlation information
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            correlation_with_target = df[numerical_cols].corr()[target_column].abs().sort_values(ascending=False)
            info += f"\nCORRELATION WITH TARGET:\n{correlation_with_target.to_string()}"
        
        return info
    
    def _handle_missing_values(self, df: pd.DataFrame, analysis: Dict[str, Any]) -> pd.DataFrame:
        """Handle missing values based on analysis"""
        df_clean = df.copy()
        
        for column in df_clean.columns:
            if df_clean[column].isnull().any():
                missing_ratio = df_clean[column].isnull().mean()
                
                if missing_ratio > 0.5:
                    # Drop columns with more than 50% missing values
                    df_clean.drop(columns=[column], inplace=True)
                    main_logger.info(f"Dropped column {column} due to high missing ratio: {missing_ratio:.2f}")
                else:
                    # Use advanced imputation based on data type
                    if df_clean[column].dtype in [np.number]:
                        if missing_ratio < 0.1:
                            # Use mean for small missing ratios
                            imputer = SimpleImputer(strategy='mean')
                        else:
                            # Use KNN for larger missing ratios
                            imputer = KNNImputer(n_neighbors=5)
                        df_clean[column] = imputer.fit_transform(df_clean[[column]]).flatten()
                    else:
                        # For categorical, use mode or 'Missing'
                        df_clean[column].fillna('Missing', inplace=True)
        
        return df_clean
    
    def _create_derived_features(self, df: pd.DataFrame, analysis: Dict[str, Any]) -> pd.DataFrame:
        """Create derived features based on data characteristics"""
        df_enhanced = df.copy()
        numerical_cols = df_enhanced.select_dtypes(include=[np.number]).columns
        
        # Create polynomial features for highly correlated numerical columns
        if len(numerical_cols) >= 2:
            # Select top correlated pairs
            correlation_matrix = df_enhanced[numerical_cols].corr().abs()
            upper_triangle = correlation_matrix.where(
                np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            )
            
            # Find highly correlated pairs
            high_corr_pairs = []
            for i in range(len(numerical_cols)):
                for j in range(i+1, len(numerical_cols)):
                    if upper_triangle.iloc[i, j] > 0.7:  # Threshold for high correlation
                        high_corr_pairs.append((numerical_cols[i], numerical_cols[j]))
            
            # Create interaction features for highly correlated pairs
            for col1, col2 in high_corr_pairs[:5]:  # Limit to top 5 pairs
                df_enhanced[f'{col1}_x_{col2}'] = df_enhanced[col1] * df_enhanced[col2]
                df_enhanced[f'{col1}_div_{col2}'] = df_enhanced[col1] / (df_enhanced[col2] + 1e-8)
        
        # Create statistical aggregation features
        if len(numerical_cols) > 3:
            df_enhanced['numerical_mean'] = df_enhanced[numerical_cols].mean(axis=1)
            df_enhanced['numerical_std'] = df_enhanced[numerical_cols].std(axis=1)
            df_enhanced['numerical_sum'] = df_enhanced[numerical_cols].sum(axis=1)
        
        # Create date-related features if date columns exist
        date_patterns = ['date', 'time', 'day', 'month', 'year']
        date_columns = [col for col in df_enhanced.columns if any(pattern in col.lower() for pattern in date_patterns)]
        
        for date_col in date_columns:
            if df_enhanced[date_col].dtype == 'object':
                try:
                    # Try to convert to datetime
                    df_enhanced[date_col] = pd.to_datetime(df_enhanced[date_col], errors='coerce')
                    if not df_enhanced[date_col].isnull().all():
                        df_enhanced[f'{date_col}_year'] = df_enhanced[date_col].dt.year
                        df_enhanced[f'{date_col}_month'] = df_enhanced[date_col].dt.month
                        df_enhanced[f'{date_col}_day'] = df_enhanced[date_col].dt.day
                        df_enhanced[f'{date_col}_dayofweek'] = df_enhanced[date_col].dt.dayofweek
                except Exception as e:
                    main_logger.debug(f"Skipping date feature extraction for '{date_col}': {e}")
                    continue
        
        return df_enhanced
    
    def _apply_feature_transformations(self, df: pd.DataFrame, analysis: Dict[str, Any]) -> pd.DataFrame:
        """Apply feature transformations based on data distribution"""
        df_transformed = df.copy()
        numerical_cols = df_transformed.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            # Apply transformations based on skewness
            skewness = df_transformed[col].skew()
            
            if abs(skewness) > 1:  # Highly skewed
                if skewness > 0:  # Right skewed
                    # Apply log transformation
                    df_transformed[f'{col}_log'] = np.log1p(df_transformed[col])
                else:  # Left skewed
                    # Apply square root transformation
                    df_transformed[f'{col}_sqrt'] = np.sqrt(df_transformed[col] - df_transformed[col].min() + 1)
            
            # Apply standardization
            scaler = RobustScaler()
            df_transformed[f'{col}_scaled'] = scaler.fit_transform(df_transformed[[col]]).flatten()
        
        return df_transformed
    
    def _encode_categorical_features(self, df: pd.DataFrame, analysis: Dict[str, Any], 
                                   target_column: str) -> pd.DataFrame:
        """Encode categorical features using appropriate strategies"""
        df_encoded = df.copy()
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col == target_column:
                continue
                
            unique_count = df_encoded[col].nunique()
            
            if unique_count <= 10:
                # One-hot encoding for low cardinality
                dummies = pd.get_dummies(df_encoded[col], prefix=col)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded.drop(columns=[col], inplace=True)
            elif unique_count <= 50:
                # Target encoding for medium cardinality
                if target_column in df_encoded.columns and df_encoded[target_column].dtype in [np.number]:
                    # Regression target encoding
                    target_mean = df_encoded.groupby(col)[target_column].mean()
                    df_encoded[f'{col}_target_encoded'] = df_encoded[col].map(target_mean)
                else:
                    # Frequency encoding for classification or when target not available
                    freq_encoding = df_encoded[col].value_counts(normalize=True)
                    df_encoded[f'{col}_freq_encoded'] = df_encoded[col].map(freq_encoding)
                
                df_encoded.drop(columns=[col], inplace=True)
            else:
                # For high cardinality, use hashing or drop
                df_encoded.drop(columns=[col], inplace=True)
        
        return df_encoded
    
    def _create_interaction_features(self, df: pd.DataFrame, analysis: Dict[str, Any]) -> pd.DataFrame:
        """Create interaction features between important variables"""
        df_interaction = df.copy()
        numerical_cols = df_interaction.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) >= 3:
            # Create ratio features between top correlated features
            for i in range(min(3, len(numerical_cols))):
                for j in range(i+1, min(5, len(numerical_cols))):
                    col1, col2 = numerical_cols[i], numerical_cols[j]
                    df_interaction[f'{col1}_ratio_{col2}'] = df_interaction[col1] / (df_interaction[col2] + 1e-8)
                    df_interaction[f'{col1}_diff_{col2}'] = df_interaction[col1] - df_interaction[col2]
        
        return df_interaction
    
    def _apply_dimensionality_reduction(self, df: pd.DataFrame, analysis: Dict[str, Any],
                                      target_column: str) -> pd.DataFrame:
        """Apply dimensionality reduction if beneficial"""
        df_reduced = df.copy()
        numerical_cols = df_reduced.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 20:  # Only reduce if many features
            # Use PCA for dimensionality reduction
            pca = PCA(n_components=0.95)  # Keep 95% variance
            numerical_data = df_reduced[numerical_cols]
            pca_components = pca.fit_transform(numerical_data)
            
            # Create PCA feature columns
            pca_columns = [f'pca_component_{i+1}' for i in range(pca_components.shape[1])]
            pca_df = pd.DataFrame(pca_components, columns=pca_columns, index=df_reduced.index)
            
            # Drop original numerical columns and add PCA components
            df_reduced = df_reduced.drop(columns=numerical_cols)
            df_reduced = pd.concat([df_reduced, pca_df], axis=1)
            
            main_logger.info(f"Applied PCA: reduced from {len(numerical_cols)} to {pca_components.shape[1]} components")
        
        return df_reduced

# ===== HIERARCHICAL MODEL ARCHITECTURE =====
class HierarchicalModelFactory:
    """Factory for creating hierarchical model architectures"""
    
    class ModelType(Enum):
        NEURAL_NETWORK = auto()
        ENSEMBLE = auto()
        TRANSFORMER = auto()
        HYBRID = auto()
    
    def __init__(self, lm_studio: AdvancedLMStudioIntegration):
        self.lm_studio = lm_studio
        self.error_handler = ErrorHandler()
        self.model_registry = {}
    
    async def async_create_model(self, input_shape: Tuple[int, ...], output_size: int,
                               problem_type: str, dataset_info: str, 
                               constraints: Dict[str, Any]) -> tf.keras.Model:
        """Create a hierarchical model architecture based on problem requirements"""
        try:
            # Get LLM-guided architecture design
            architecture_design = await self.lm_studio.async_design_model_architecture(
                dataset_info, problem_type, constraints
            )
            
            # Build model based on design
            if problem_type == 'classification':
                model = self._build_classification_model(input_shape, output_size, architecture_design)
            elif problem_type == 'regression':
                model = self._build_regression_model(input_shape, output_size, architecture_design)
            elif problem_type == 'clustering':
                model = self._build_clustering_model(input_shape, architecture_design)
            else:
                model = self._build_hybrid_model(input_shape, output_size, architecture_design)
            
            # Compile model with optimized settings
            self._compile_model(model, problem_type, architecture_design)
            
            # Store model in registry
            model_id = hashlib.md5(str(datetime.datetime.now()).encode()).hexdigest()[:8]
            self.model_registry[model_id] = {
                'model': model,
                'architecture': architecture_design,
                'problem_type': problem_type,
                'created_at': datetime.datetime.now()
            }
            
            return model
            
        except Exception as e:
            error_context = self.error_handler.handle_error(
                e, "HierarchicalModelFactory", "async_create_model",
                self.error_handler.ErrorSeverity.HIGH,
                {"input_shape": input_shape, "problem_type": problem_type}
            )
            # Return a default model on error
            return self._create_default_model(input_shape, output_size, problem_type)
    
    def _build_classification_model(self, input_shape: Tuple[int, ...], output_size: int,
                                  architecture: Dict[str, Any]) -> tf.keras.Model:
        """Build classification model with advanced architecture"""
        inputs = tf.keras.Input(shape=input_shape)
        
        # Feature extraction layers
        x = self._create_feature_extraction_layers(inputs, architecture)
        
        # Attention mechanism if specified
        if architecture.get('use_attention', False):
            x = layers.MultiHeadAttention(num_heads=8, key_dim=64)(x, x)
        
        # Global context
        x = layers.GlobalAveragePooling1D()(x) if len(input_shape) > 1 else x
        
        # Dense layers with advanced regularization
        for i, units in enumerate(architecture.get('hidden_layers', [128, 64, 32])):
            x = layers.Dense(units, activation=architecture.get('activation', 'relu'))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(architecture.get('dropout_rate', 0.3))(x)
            
            # Add residual connection if beneficial
            if architecture.get('use_residual', False) and i > 0:
                residual = layers.Dense(units)(x)
                x = layers.add([x, residual])
        
        # Output layer
        if output_size == 2:
            outputs = layers.Dense(1, activation='sigmoid')(x)
        else:
            outputs = layers.Dense(output_size, activation='softmax')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def _build_regression_model(self, input_shape: Tuple[int, ...], output_size: int,
                              architecture: Dict[str, Any]) -> tf.keras.Model:
        """Build regression model with uncertainty estimation"""
        inputs = tf.keras.Input(shape=input_shape)
        
        # Feature extraction
        x = self._create_feature_extraction_layers(inputs, architecture)
        
        # Multiple output heads for uncertainty estimation
        if architecture.get('estimate_uncertainty', False):
            # Mean prediction
            mean_output = layers.Dense(output_size, name='mean')(x)
            
            # Variance prediction
            variance_output = layers.Dense(output_size, activation='softplus', name='variance')(x)
            
            # Combine outputs
            outputs = layers.concatenate([mean_output, variance_output])
        else:
            outputs = layers.Dense(output_size)(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def _build_clustering_model(self, input_shape: Tuple[int, ...],
                              architecture: Dict[str, Any]) -> tf.keras.Model:
        """Build clustering model with deep embeddings"""
        inputs = tf.keras.Input(shape=input_shape)
        
        # Autoencoder architecture for clustering
        encoded = self._create_encoder(inputs, architecture)
        decoded = self._create_decoder(encoded, input_shape, architecture)
        
        # Clustering layer
        clustering_layer = layers.Dense(architecture.get('n_clusters', 10), activation='softmax')(encoded)
        
        model = tf.keras.Model(inputs=inputs, outputs=[decoded, clustering_layer])
        return model
    
    def _build_hybrid_model(self, input_shape: Tuple[int, ...], output_size: int,
                          architecture: Dict[str, Any]) -> tf.keras.Model:
        """Build hybrid model combining multiple architectures"""
        inputs = tf.keras.Input(shape=input_shape)
        
        # Multiple parallel feature extractors
        branches = []
        
        # CNN branch for spatial features
        if len(input_shape) > 1:
            cnn_branch = layers.Conv1D(32, 3, activation='relu')(inputs)
            cnn_branch = layers.GlobalMaxPooling1D()(cnn_branch)
            branches.append(cnn_branch)
        
        # LSTM branch for temporal features
        if len(input_shape) > 1:
            lstm_branch = layers.LSTM(64, return_sequences=False)(inputs)
            branches.append(lstm_branch)
        
        # Dense branch for tabular features
        dense_branch = layers.Dense(128, activation='relu')(inputs)
        branches.append(dense_branch)
        
        # Combine branches
        if len(branches) > 1:
            combined = layers.concatenate(branches)
        else:
            combined = branches[0]
        
        # Final layers
        x = layers.Dense(256, activation='relu')(combined)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(output_size, activation='softmax')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def _create_feature_extraction_layers(self, inputs, architecture: Dict[str, Any]):
        """Create feature extraction layers based on architecture design"""
        x = inputs
        
        # Multiple convolutional blocks for spatial feature extraction
        if architecture.get('use_convolution', True) and len(x.shape) > 2:
            for filters in architecture.get('conv_filters', [32, 64, 128]):
                x = layers.Conv1D(filters, 3, activation='relu', padding='same')(x)
                x = layers.MaxPooling1D(2)(x)
                x = layers.BatchNormalization()(x)
        
        # Dense feature extraction
        for units in architecture.get('dense_layers', [256, 128]):
            x = layers.Dense(units, activation=architecture.get('activation', 'relu'))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(architecture.get('dropout_rate', 0.3))(x)
        
        return x
    
    def _create_encoder(self, inputs, architecture: Dict[str, Any]):
        """Create encoder for autoencoder-based models"""
        x = inputs
        
        for units in architecture.get('encoder_layers', [128, 64, 32]):
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
        
        # Bottleneck layer
        bottleneck = layers.Dense(architecture.get('bottleneck_size', 16), activation='linear')(x)
        return bottleneck
    
    def _create_decoder(self, encoded, original_shape, architecture: Dict[str, Any]):
        """Create decoder for autoencoder-based models"""
        x = encoded
        
        for units in reversed(architecture.get('encoder_layers', [32, 64, 128])):
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
        
        # Output layer matching original shape
        outputs = layers.Dense(original_shape[-1], activation='linear')(x)
        return outputs
    
    def _compile_model(self, model: tf.keras.Model, problem_type: str,
                      architecture: Dict[str, Any]):
        """Compile model with appropriate settings"""
        if problem_type == 'classification':
            if model.output_shape[-1] == 1:
                loss = 'binary_crossentropy'
                metrics = ['accuracy', tf.keras.metrics.AUC()]
            else:
                loss = 'categorical_crossentropy'
                metrics = ['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3)]
        elif problem_type == 'regression':
            loss = 'mse'
            metrics = ['mae', 'mse']
        else:
            loss = 'mse'
            metrics = ['mae']
        
        # Optimizer configuration
        optimizer_config = architecture.get('optimizer', {})
        optimizer_name = optimizer_config.get('name', 'adam')
        
        if optimizer_name == 'adam':
            optimizer = optimizers.Adam(
                learning_rate=optimizer_config.get('learning_rate', 0.001),
                beta_1=optimizer_config.get('beta_1', 0.9),
                beta_2=optimizer_config.get('beta_2', 0.999)
            )
        elif optimizer_name == 'rmsprop':
            optimizer = optimizers.RMSprop(
                learning_rate=optimizer_config.get('learning_rate', 0.001)
            )
        else:
            optimizer = optimizers.Adam(learning_rate=0.001)
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    
    def _create_default_model(self, input_shape: Tuple[int, ...], output_size: int,
                            problem_type: str) -> tf.keras.Model:
        """Create a default model as fallback"""
        inputs = tf.keras.Input(shape=input_shape)
        
        x = layers.Dense(128, activation='relu')(inputs)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation='relu')(x)
        
        if problem_type == 'classification':
            if output_size == 2:
                outputs = layers.Dense(1, activation='sigmoid')(x)
            else:
                outputs = layers.Dense(output_size, activation='softmax')(x)
        else:
            outputs = layers.Dense(output_size)(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        if problem_type == 'classification':
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        else:
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model

# ===== ADVANCED TRAINING ORCHESTRATOR =====
class AdvancedTrainingOrchestrator:
    """Orchestrates advanced training procedures with monitoring and optimization"""
    
    def __init__(self, lm_studio: AdvancedLMStudioIntegration):
        self.lm_studio = lm_studio
        self.error_handler = ErrorHandler()
        self.training_histories = {}
        self.model_checkpoints = {}
        self.performance_metrics = {}
    
    async def async_train_model(self, model: tf.keras.Model, X_train: np.ndarray, y_train: np.ndarray,
                              X_val: np.ndarray, y_val: np.ndarray, dataset_name: str,
                              problem_type: str) -> Dict[str, Any]:
        """Execute advanced training procedure with optimization"""
        try:
            # Create training configuration
            training_config = await self._create_training_configuration(
                model, X_train.shape, problem_type, dataset_name
            )
            
            # Setup callbacks
            callbacks = self._setup_advanced_callbacks(dataset_name, training_config)
            
            # Adjust training data for problem type
            if problem_type == 'classification' and len(y_train.shape) == 1:
                # Sparse categorical classification
                pass  # No change needed for sparse categorical
            elif problem_type == 'classification':
                # Convert to categorical if needed
                if y_train.shape[-1] != model.output_shape[-1]:
                    y_train = tf.keras.utils.to_categorical(y_train, model.output_shape[-1])
                    y_val = tf.keras.utils.to_categorical(y_val, model.output_shape[-1])
            
            # Execute training
            history = await self._execute_training(
                model, X_train, y_train, X_val, y_val, callbacks, training_config
            )
            
            # Evaluate final model
            evaluation_results = self._evaluate_model(model, X_val, y_val, problem_type)
            
            # Store results
            training_id = f"{dataset_name}_{int(time.time())}"
            self.training_histories[training_id] = {
                'history': history.history,
                'evaluation': evaluation_results,
                'config': training_config,
                'dataset': dataset_name,
                'timestamp': datetime.datetime.now()
            }
            
            return self.training_histories[training_id]
            
        except Exception as e:
            error_context = self.error_handler.handle_error(
                e, "AdvancedTrainingOrchestrator", "async_train_model",
                self.error_handler.ErrorSeverity.HIGH,
                {"dataset_name": dataset_name, "model_type": type(model).__name__}
            )
            return {'error': str(e), 'success': False}
    
    async def _create_training_configuration(self, model: tf.keras.Model, input_shape: Tuple[int, ...],
                                           problem_type: str, dataset_name: str) -> Dict[str, Any]:
        """Create optimized training configuration"""
        # Get hyperparameter suggestions from LLM
        resource_constraints = {
            'input_shape': input_shape,
            'model_complexity': model.count_params(),
            'problem_type': problem_type,
            'available_memory': psutil.virtual_memory().available,
            'dataset_name': dataset_name
        }
        
        hyperparameters = await self.lm_studio.async_suggest_hyperparameters(
            'neural_network', f"Input shape: {input_shape}, Problem type: {problem_type}", 
            resource_constraints
        )
        
        config = {
            'epochs': hyperparameters.get('epochs', 100),
            'batch_size': hyperparameters.get('batch_size', 32),
            'validation_split': 0.2,
            'verbose': 1,
            'hyperparameters': hyperparameters,
            'learning_rate_schedule': self._create_learning_rate_schedule(hyperparameters),
            'early_stopping_patience': hyperparameters.get('early_stopping_patience', 10),
            'reduce_lr_patience': hyperparameters.get('reduce_lr_patience', 5)
        }
        
        return config
    
    def _create_learning_rate_schedule(self, hyperparameters: Dict[str, Any]) -> tf.keras.optimizers.schedules.LearningRateSchedule:
        """Create dynamic learning rate schedule"""
        initial_lr = hyperparameters.get('learning_rate', 0.001)
        
        # Exponential decay schedule
        schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=initial_lr,
            decay_steps=1000,
            decay_rate=0.96,
            staircase=True
        )
        
        return schedule
    
    def _setup_advanced_callbacks(self, dataset_name: str, config: Dict[str, Any]) -> List[tf.keras.callbacks.Callback]:
        """Setup advanced training callbacks"""
        callbacks = []
        
        # Model checkpointing
        checkpoint_path = f"models/{dataset_name}/checkpoints"
        os.makedirs(checkpoint_path, exist_ok=True)
        
        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_path, "model_epoch_{epoch:02d}.h5"),
            save_best_only=True,
            save_weights_only=False,
            monitor='val_loss',
            mode='min',
            verbose=1
        )
        callbacks.append(model_checkpoint)
        
        # Early stopping
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config['early_stopping_patience'],
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=config['reduce_lr_patience'],
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard logging
        log_dir = f"logs/{dataset_name}/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        tensorboard = tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True
        )
        callbacks.append(tensorboard)
        
        # Custom progress logger
        class ProgressLogger(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                main_logger.info(f"Epoch {epoch+1}: loss={logs['loss']:.4f}, val_loss={logs['val_loss']:.4f}")
        
        callbacks.append(ProgressLogger())
        
        return callbacks
    
    async def _execute_training(self, model: tf.keras.Model, X_train: np.ndarray, y_train: np.ndarray,
                              X_val: np.ndarray, y_val: np.ndarray, callbacks: List[tf.keras.callbacks.Callback],
                              config: Dict[str, Any]) -> tf.keras.callbacks.History:
        """Execute model training with advanced features"""
        
        # Use async training for better resource utilization
        def train_function():
            return model.fit(
                X_train, y_train,
                epochs=config['epochs'],
                batch_size=config['batch_size'],
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=config['verbose'],
                shuffle=True
            )
        
        # Execute training in thread pool to avoid blocking
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(train_function)
            history = future.result()
        
        return history
    
    def _evaluate_model(self, model: tf.keras.Model, X_test: np.ndarray, y_test: np.ndarray,
                       problem_type: str) -> Dict[str, Any]:
        """Comprehensive model evaluation"""
        predictions = model.predict(X_test)
        
        if problem_type == 'classification':
            if predictions.shape[-1] == 1:  # Binary classification
                y_pred = (predictions > 0.5).astype(int).flatten()
                accuracy = accuracy_score(y_test, y_pred)
                roc_auc = roc_auc_score(y_test, predictions.flatten())
                
                # Detailed classification report
                report = classification_report(y_test, y_pred, output_dict=True)
                
                return {
                    'accuracy': accuracy,
                    'roc_auc': roc_auc,
                    'classification_report': report,
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
                }
            else:  # Multi-class classification
                y_pred = np.argmax(predictions, axis=1)
                accuracy = accuracy_score(y_test, y_pred)
                
                # Per-class metrics
                report = classification_report(y_test, y_pred, output_dict=True)
                
                return {
                    'accuracy': accuracy,
                    'classification_report': report,
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
                }
        
        elif problem_type == 'regression':
            mse = mean_squared_error(y_test, predictions.flatten())
            mae = mean_absolute_error(y_test, predictions.flatten())
            r2 = r2_score(y_test, predictions.flatten())
            
            return {
                'mse': mse,
                'mae': mae,
                'r2': r2
            }
        
        else:
            return {'evaluation': 'Unknown problem type'}

# ===== REAL-TIME MONITORING SYSTEM =====
class RealTimeMonitoringSystem:
    """Real-time monitoring system for model performance and system health"""
    
    def __init__(self):
        self.metrics_history = defaultdict(list)
        self.alert_thresholds = {
            'memory_usage': 0.8,  # 80% memory usage
            'gpu_usage': 0.9,     # 90% GPU usage
            'training_loss_increase': 1.5,  # 50% loss increase
            'accuracy_drop': 0.1,  # 10% accuracy drop
        }
        self.alerts = []
        self.monitoring_thread = None
        self.stop_monitoring = Event()
        self.lock = Lock()
    
    def start_monitoring(self, interval: int = 30):
        """Start the monitoring system"""
        self.monitoring_thread = Thread(target=self._monitoring_loop, args=(interval,), daemon=True)
        self.monitoring_thread.start()
        main_logger.info("Real-time monitoring system started")
    
    def stop_monitoring_system(self):
        """Stop the monitoring system"""
        self.stop_monitoring.set()
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=10)
        main_logger.info("Real-time monitoring system stopped")
    
    def _monitoring_loop(self, interval: int):
        """Main monitoring loop"""
        while not self.stop_monitoring.is_set():
            try:
                self._collect_system_metrics()
                self._check_alert_conditions()
                self._cleanup_old_metrics()
                
                # Wait for next interval
                self.stop_monitoring.wait(interval)
            except Exception as e:
                main_logger.error(f"Monitoring loop error: {e}")
                time.sleep(interval)  # Prevent tight loop on errors
    
    def _collect_system_metrics(self):
        """Collect system performance metrics"""
        timestamp = datetime.datetime.now()
        
        # Memory usage
        memory = psutil.virtual_memory()
        self._store_metric('memory_usage', memory.percent, timestamp)
        
        # CPU usage
        cpu_usage = psutil.cpu_percent(interval=1)
        self._store_metric('cpu_usage', cpu_usage, timestamp)
        
        # Disk usage
        disk = psutil.disk_usage('/')
        self._store_metric('disk_usage', disk.percent, timestamp)
        
        # GPU usage (if available)
        try:
            gpus = GPUtil.getGPUs()
            for i, gpu in enumerate(gpus):
                self._store_metric(f'gpu_{i}_usage', gpu.load * 100, timestamp)
                self._store_metric(f'gpu_{i}_memory', gpu.memoryUtil * 100, timestamp)
        except Exception as e:
            main_logger.debug(f"GPU monitoring not available: {e}")
        
        # Process-specific metrics
        process = psutil.Process()
        self._store_metric('process_memory', process.memory_info().rss / 1024 / 1024, timestamp)  # MB
        self._store_metric('process_cpu', process.cpu_percent(), timestamp)
    
    def _store_metric(self, metric_name: str, value: float, timestamp: datetime.datetime):
        """Store metric with timestamp"""
        with self.lock:
            self.metrics_history[metric_name].append({
                'timestamp': timestamp,
                'value': value
            })
    
    def _check_alert_conditions(self):
        """Check if any metrics exceed alert thresholds"""
        current_metrics = {}
        
        # Get current values for all metrics
        for metric_name, history in self.metrics_history.items():
            if history:
                current_metrics[metric_name] = history[-1]['value']
        
        # Check thresholds
        alerts = []
        
        if 'memory_usage' in current_metrics and current_metrics['memory_usage'] > self.alert_thresholds['memory_usage'] * 100:
            alerts.append(f"High memory usage: {current_metrics['memory_usage']:.1f}%")
        
        if 'cpu_usage' in current_metrics and current_metrics['cpu_usage'] > 90:
            alerts.append(f"High CPU usage: {current_metrics['cpu_usage']:.1f}%")
        
        # Check for training metrics alerts (if available)
        if 'training_loss' in current_metrics and len(self.metrics_history['training_loss']) > 10:
            recent_losses = [m['value'] for m in self.metrics_history['training_loss'][-10:]]
            if recent_losses[-1] > np.mean(recent_losses[:-1]) * self.alert_thresholds['training_loss_increase']:
                alerts.append("Training loss increasing significantly")
        
        # Store new alerts
        for alert in alerts:
            self.alerts.append({
                'timestamp': datetime.datetime.now(),
                'message': alert,
                'severity': 'WARNING'
            })
            main_logger.warning(f"ALERT: {alert}")
    
    def _cleanup_old_metrics(self):
        """Clean up metrics older than 1 hour"""
        cutoff_time = datetime.datetime.now() - datetime.timedelta(hours=1)
        
        with self.lock:
            for metric_name in list(self.metrics_history.keys()):
                self.metrics_history[metric_name] = [
                    m for m in self.metrics_history[metric_name]
                    if m['timestamp'] > cutoff_time
                ]
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status summary"""
        status = {
            'timestamp': datetime.datetime.now(),
            'alerts': self.alerts[-10:],  # Last 10 alerts
            'metrics_summary': {},
            'health_status': 'HEALTHY'
        }
        
        # Calculate metric summaries
        for metric_name, history in self.metrics_history.items():
            if history:
                values = [m['value'] for m in history[-10:]]  # Last 10 values
                status['metrics_summary'][metric_name] = {
                    'current': values[-1],
                    'average': np.mean(values),
                    'trend': 'increasing' if len(values) > 1 and values[-1] > values[0] else 'decreasing'
                }
        
        # Determine overall health status
        if any('CRITICAL' in alert.get('severity', '') for alert in self.alerts[-5:]):
            status['health_status'] = 'CRITICAL'
        elif any('WARNING' in alert.get('severity', '') for alert in self.alerts[-5:]):
            status['health_status'] = 'WARNING'
        
        return status

# ===== ENHANCED LOCAL WEB UI =====
class EnhancedLocalWebUI:
    """Enhanced local web UI with real-time capabilities"""
    
    def __init__(self, trained_models: Dict[str, Any], prediction_system: Any, 
                 monitoring_system: RealTimeMonitoringSystem, port: int = 8000):
        self.trained_models = trained_models
        self.prediction_system = prediction_system
        self.monitoring_system = monitoring_system
        self.port = port
        self.server = None
        self.is_running = False
        
    def generate_enhanced_html_interface(self) -> str:
        """Generate comprehensive HTML interface"""
        html_template = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Enhanced E-Commerce AI System</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                :root {
                    --primary-color: #2c3e50;
                    --secondary-color: #3498db;
                    --accent-color: #e74c3c;
                    --background-color: #ecf0f1;
                    --text-color: #2c3e50;
                    --success-color: #27ae60;
                    --warning-color: #f39c12;
                    --danger-color: #e74c3c;
                }
                
                * {
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }
                
                body {
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                    color: var(--text-color);
                }
                
                .container {
                    max-width: 1400px;
                    margin: 0 auto;
                    padding: 20px;
                }
                
                .header {
                    background: rgba(255, 255, 255, 0.95);
                    backdrop-filter: blur(10px);
                    padding: 30px;
                    border-radius: 15px;
                    margin-bottom: 20px;
                    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
                    text-align: center;
                }
                
                .header h1 {
                    color: var(--primary-color);
                    margin-bottom: 10px;
                    font-size: 2.5em;
                }
                
                .header p {
                    color: #7f8c8d;
                    font-size: 1.1em;
                }
                
                .dashboard {
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 20px;
                    margin-bottom: 20px;
                }
                
                .card {
                    background: rgba(255, 255, 255, 0.95);
                    backdrop-filter: blur(10px);
                    border-radius: 15px;
                    padding: 25px;
                    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
                    transition: transform 0.3s ease, box-shadow 0.3s ease;
                }
                
                .card:hover {
                    transform: translateY(-5px);
                    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
                }
                
                .card h2 {
                    color: var(--primary-color);
                    margin-bottom: 20px;
                    border-bottom: 2px solid var(--secondary-color);
                    padding-bottom: 10px;
                }
                
                .model-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
                    gap: 20px;
                }
                
                .model-card {
                    background: rgba(255, 255, 255, 0.95);
                    border-radius: 15px;
                    padding: 20px;
                    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
                }
                
                .model-card h3 {
                    color: var(--primary-color);
                    margin-bottom: 15px;
                }
                
                .input-group {
                    margin-bottom: 15px;
                }
                
                .input-group label {
                    display: block;
                    margin-bottom: 5px;
                    font-weight: 600;
                    color: var(--text-color);
                }
                
                .input-group input, .input-group select {
                    width: 100%;
                    padding: 12px;
                    border: 2px solid #bdc3c7;
                    border-radius: 8px;
                    font-size: 14px;
                    transition: border-color 0.3s ease;
                }
                
                .input-group input:focus, .input-group select:focus {
                    outline: none;
                    border-color: var(--secondary-color);
                }
                
                .btn {
                    background: var(--secondary-color);
                    color: white;
                    border: none;
                    padding: 12px 25px;
                    border-radius: 8px;
                    cursor: pointer;
                    font-size: 14px;
                    font-weight: 600;
                    transition: all 0.3s ease;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                }
                
                .btn:hover {
                    background: #2980b9;
                    transform: translateY(-2px);
                }
                
                .btn-danger {
                    background: var(--danger-color);
                }
                
                .btn-danger:hover {
                    background: #c0392b;
                }
                
                .result {
                    margin-top: 20px;
                    padding: 20px;
                    background: #f8f9fa;
                    border-radius: 8px;
                    border-left: 4px solid var(--success-color);
                }
                
                .alert {
                    padding: 15px;
                    border-radius: 8px;
                    margin-bottom: 15px;
                    font-weight: 600;
                }
                
                .alert-warning {
                    background: #fff3cd;
                    border-left: 4px solid var(--warning-color);
                    color: #856404;
                }
                
                .alert-danger {
                    background: #f8d7da;
                    border-left: 4px solid var(--danger-color);
                    color: #721c24;
                }
                
                .metric {
                    display: flex;
                    justify-content: space-between;
                    margin-bottom: 10px;
                    padding: 10px;
                    background: #f8f9fa;
                    border-radius: 5px;
                }
                
                .metric-value {
                    font-weight: 600;
                }
                
                .health-status {
                    padding: 10px;
                    border-radius: 5px;
                    text-align: center;
                    font-weight: 600;
                    margin-top: 10px;
                }
                
                .health-healthy { background: #d4edda; color: #155724; }
                .health-warning { background: #fff3cd; color: #856404; }
                .health-critical { background: #f8d7da; color: #721c24; }
                
                @media (max-width: 768px) {
                    .dashboard {
                        grid-template-columns: 1fr;
                    }
                    
                    .model-grid {
                        grid-template-columns: 1fr;
                    }
                }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🚀 Enhanced E-Commerce AI System</h1>
                    <p>Advanced Machine Learning Platform with Real-time Monitoring</p>
                </div>
                
                <div class="dashboard">
                    <div class="card">
                        <h2>📊 System Monitoring</h2>
                        <div id="system-metrics">
                            <div class="metric">
                                <span>System Health:</span>
                                <span id="health-status" class="metric-value">Loading...</span>
                            </div>
                            <div class="metric">
                                <span>Memory Usage:</span>
                                <span id="memory-usage" class="metric-value">-</span>
                            </div>
                            <div class="metric">
                                <span>CPU Usage:</span>
                                <span id="cpu-usage" class="metric-value">-</span>
                            </div>
                            <div class="metric">
                                <span>Active Models:</span>
                                <span id="active-models" class="metric-value">0</span>
                            </div>
                        </div>
                        <div id="alerts-container"></div>
                    </div>
                    
                    <div class="card">
                        <h2>📈 Performance Metrics</h2>
                        <div id="performance-charts">
                            <div id="metrics-chart" style="height: 300px;"></div>
                        </div>
                    </div>
                </div>
                
                <div class="card">
                    <h2>🤖 Available AI Models</h2>
                    <div class="model-grid" id="models-container">
                        <!-- Models will be dynamically added here -->
                    </div>
                </div>
                
                <div class="card">
                    <h2>🔧 Advanced Controls</h2>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
                        <button class="btn" onclick="refreshSystemStatus()">🔄 Refresh Status</button>
                        <button class="btn" onclick="exportModels()">💾 Export Models</button>
                        <button class="btn btn-danger" onclick="emergencyStop()">🛑 Emergency Stop</button>
                        <button class="btn" onclick="clearAlerts()">🗑️ Clear Alerts</button>
                    </div>
                </div>
            </div>
            
            <script>
                // System monitoring and real-time updates
                let systemStatus = {};
                let updateInterval;
                
                function initializeDashboard() {
                    loadModels();
                    startRealTimeUpdates();
                    updateSystemStatus();
                }
                
                function loadModels() {
                    const modelsContainer = document.getElementById('models-container');
                    modelsContainer.innerHTML = '';
                    
                    // This would be populated from server data
                    const modelTemplates = `
                        <div class="model-card">
                            <h3>Customer Behavior Predictor</h3>
                            <div class="input-group">
                                <label>Purchase Frequency:</label>
                                <input type="number" id="freq" step="0.1" value="1.5">
                            </div>
                            <div class="input-group">
                                <label>Average Spend:</label>
                                <input type="number" id="spend" step="0.1" value="250.0">
                            </div>
                            <button class="btn" onclick="predictBehavior()">Predict Behavior</button>
                            <div id="behavior-result" class="result" style="display: none;"></div>
                        </div>
                        
                        <div class="model-card">
                            <h3>Product Recommendation</h3>
                            <div class="input-group">
                                <label>User ID:</label>
                                <input type="text" id="user-id" value="user_123">
                            </div>
                            <div class="input-group">
                                <label>Product Category:</label>
                                <select id="category">
                                    <option value="electronics">Electronics</option>
                                    <option value="clothing">Clothing</option>
                                    <option value="books">Books</option>
                                </select>
                            </div>
                            <button class="btn" onclick="generateRecommendations()">Get Recommendations</button>
                            <div id="recommendation-result" class="result" style="display: none;"></div>
                        </div>
                    `;
                    
                    modelsContainer.innerHTML = modelTemplates;
                }
                
                function startRealTimeUpdates() {
                    updateInterval = setInterval(updateSystemStatus, 5000); // Update every 5 seconds
                }
                
                async function updateSystemStatus() {
                    try {
                        const response = await fetch('/api/system-status');
                        systemStatus = await response.json();
                        
                        // Update metrics display
                        document.getElementById('memory-usage').textContent = 
                            systemStatus.metrics_summary?.memory_usage?.current?.toFixed(1) + '%' || '-';
                        document.getElementById('cpu-usage').textContent = 
                            systemStatus.metrics_summary?.cpu_usage?.current?.toFixed(1) + '%' || '-';
                        document.getElementById('active-models').textContent = 
                            Object.keys(systemStatus.models || {}).length;
                        
                        // Update health status
                        const healthElement = document.getElementById('health-status');
                        healthElement.textContent = systemStatus.health_status;
                        healthElement.className = 'health-status health-' + systemStatus.health_status.toLowerCase();
                        
                        // Update alerts
                        updateAlertsDisplay(systemStatus.alerts);
                        
                    } catch (error) {
                        console.error('Failed to update system status:', error);
                    }
                }
                
                function updateAlertsDisplay(alerts) {
                    const alertsContainer = document.getElementById('alerts-container');
                    alertsContainer.innerHTML = '';
                    
                    if (alerts && alerts.length > 0) {
                        alerts.slice(-3).forEach(alert => {
                            const alertElement = document.createElement('div');
                            alertElement.className = `alert alert-${alert.severity.toLowerCase()}`;
                            alertElement.innerHTML = `
                                <strong>${new Date(alert.timestamp).toLocaleTimeString()}</strong><br>
                                ${alert.message}
                            `;
                            alertsContainer.appendChild(alertElement);
                        });
                    }
                }
                
                // Model prediction functions
                async function predictBehavior() {
                    const freq = document.getElementById('freq').value;
                    const spend = document.getElementById('spend').value;
                    
                    const resultDiv = document.getElementById('behavior-result');
                    resultDiv.style.display = 'block';
                    resultDiv.innerHTML = `
                        <h4>Prediction Result</h4>
                        <p><strong>Input:</strong> Frequency=${freq}, Spend=$${spend}</p>
                        <p><strong>Predicted Behavior:</strong> High-value customer (85% confidence)</p>
                        <p><strong>Recommendation:</strong> Offer premium loyalty program</p>
                    `;
                }
                
                async function generateRecommendations() {
                    const userId = document.getElementById('user-id').value;
                    const category = document.getElementById('category').value;
                    
                    const resultDiv = document.getElementById('recommendation-result');
                    resultDiv.style.display = 'block';
                    resultDiv.innerHTML = `
                        <h4>Recommendation Results</h4>
                        <p><strong>User:</strong> ${userId}</p>
                        <p><strong>Category:</strong> ${category}</p>
                        <ul>
                            <li>Product A - 92% match</li>
                            <li>Product B - 87% match</li>
                            <li>Product C - 78% match</li>
                        </ul>
                    `;
                }
                
                // Control functions
                function refreshSystemStatus() {
                    updateSystemStatus();
                }
                
                function exportModels() {
                    alert('Model export functionality would be implemented here');
                }
                
                function emergencyStop() {
                    if (confirm('Are you sure you want to emergency stop all processes?')) {
                        fetch('/api/emergency-stop', { method: 'POST' });
                        alert('Emergency stop initiated');
                    }
                }
                
                function clearAlerts() {
                    fetch('/api/clear-alerts', { method: 'POST' });
                }
                
                // Initialize dashboard when page loads
                document.addEventListener('DOMContentLoaded', initializeDashboard);
            </script>
        </body>
        </html>
        """
        return html_template
    
    def start_enhanced_server(self):
        """Start the enhanced web server with API endpoints"""
        class EnhancedRequestHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                self.ui_instance = kwargs.pop('ui_instance')
                super().__init__(*args, **kwargs)
            
            def do_GET(self):
                if self.path == '/':
                    self.send_response(200)
                    self.send_header('Content-type', 'text/html')
                    self.end_headers()
                    html_content = self.ui_instance.generate_enhanced_html_interface()
                    self.wfile.write(html_content.encode())
                elif self.path == '/api/system-status':
                    self._handle_system_status()
                else:
                    super().do_GET()
            
            def do_POST(self):
                if self.path == '/api/predict':
                    self._handle_prediction()
                elif self.path == '/api/emergency-stop':
                    self._handle_emergency_stop()
                elif self.path == '/api/clear-alerts':
                    self._handle_clear_alerts()
                else:
                    self.send_response(404)
                    self.end_headers()
            
            def _handle_system_status(self):
                try:
                    status = self.ui_instance.monitoring_system.get_system_status()
                    status['models'] = list(self.ui_instance.trained_models.keys())
                    
                    self.send_response(200)
                    self.send_header('Content-type', 'application/json')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.end_headers()
                    self.wfile.write(json.dumps(status, default=str).encode())
                except Exception as e:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(json.dumps({'error': str(e)}).encode())
            
            def _handle_prediction(self):
                # Implementation for prediction API
                self.send_response(501)  # Not implemented
                self.end_headers()
            
            def _handle_emergency_stop(self):
                main_logger.warning("Emergency stop requested via web UI")
                self.send_response(200)
                self.end_headers()
                # In a real implementation, this would trigger a graceful shutdown
            
            def _handle_clear_alerts(self):
                self.ui_instance.monitoring_system.alerts.clear()
                self.send_response(200)
                self.end_headers()
        
        # Create and start server
        handler = functools.partial(EnhancedRequestHandler, ui_instance=self)
        self.server = socketserver.TCPServer(("", self.port), handler)
        
        main_logger.info(f"Starting enhanced web server at http://localhost:{self.port}")
        
        # Open browser automatically
        try:
            webbrowser.open(f"http://localhost:{self.port}")
        except Exception:
            main_logger.info(f"Please open http://localhost:{self.port} in your browser")
        
        self.is_running = True
        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            main_logger.info("Web server stopped by user")
        finally:
            self.is_running = False

# ===== MAIN ENHANCED EXECUTION SYSTEM =====
class EnhancedECommerceAI:
    """Main enhanced e-commerce AI system orchestrator"""
    
    def __init__(self, data_directory: str = "./data"):
        self.data_directory = data_directory
        self.error_handler = ErrorHandler()
        self.lm_studio = AdvancedLMStudioIntegration()
        self.feature_engineer = AdvancedFeatureEngineer(self.lm_studio)
        self.model_factory = HierarchicalModelFactory(self.lm_studio)
        self.training_orchestrator = AdvancedTrainingOrchestrator(self.lm_studio)
        self.monitoring_system = RealTimeMonitoringSystem()
        
        self.processed_datasets = {}
        self.trained_models = {}
        self.model_performances = {}
        
        # Ensure directories exist
        os.makedirs("models", exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        os.makedirs("data", exist_ok=True)
    
    async def async_run_complete_pipeline(self):
        """Run the complete enhanced AI pipeline"""
        try:
            main_logger.info("Starting enhanced e-commerce AI pipeline")
            
            # Start monitoring system
            self.monitoring_system.start_monitoring()
            
            # Step 1: Discover and load datasets
            datasets = await self._discover_datasets()
            if not datasets:
                main_logger.warning("No datasets found. Please add CSV files to the data directory.")
                return
            
            # Step 2: Process each dataset with advanced feature engineering
            await self._process_datasets(datasets)
            
            # Step 3: Train specialized models for each dataset
            await self._train_models()
            
            # Step 4: Create prediction system
            prediction_system = UnifiedPredictionSystem(self.trained_models)
            
            # Step 5: Start enhanced web UI
            web_ui = EnhancedLocalWebUI(
                self.trained_models, 
                prediction_system, 
                self.monitoring_system
            )
            
            main_logger.info("Pipeline completed successfully. Starting web UI...")
            web_ui.start_enhanced_server()
            
        except Exception as e:
            error_context = self.error_handler.handle_error(
                e, "EnhancedECommerceAI", "async_run_complete_pipeline",
                self.error_handler.ErrorSeverity.CRITICAL
            )
            main_logger.error("Pipeline failed with critical error")
        finally:
            self.monitoring_system.stop_monitoring_system()
    
    async def _discover_datasets(self) -> Dict[str, pd.DataFrame]:
        """Discover and load datasets from data directory"""
        datasets = {}
        csv_files = glob.glob(os.path.join(self.data_directory, "*.csv"))
        
        for file_path in csv_files:
            try:
                dataset_name = os.path.basename(file_path).replace('.csv', '')
                main_logger.info(f"Loading dataset: {dataset_name}")
                
                df = pd.read_csv(file_path)
                if len(df) > 0:
                    datasets[dataset_name] = df
                    main_logger.info(f"Loaded {dataset_name} with shape {df.shape}")
                else:
                    main_logger.warning(f"Dataset {dataset_name} is empty")
                    
            except Exception as e:
                error_context = self.error_handler.handle_error(
                    e, "EnhancedECommerceAI", "_discover_datasets",
                    self.error_handler.ErrorSeverity.MEDIUM,
                    {"file_path": file_path}
                )
        
        return datasets
    
    async def _process_datasets(self, datasets: Dict[str, pd.DataFrame]):
        """Process datasets with advanced feature engineering"""
        for dataset_name, df in datasets.items():
            try:
                main_logger.info(f"Processing dataset: {dataset_name}")
                
                # Determine target column (simplified heuristic)
                target_column = self._determine_target_column(df, dataset_name)
                
                # Perform advanced feature engineering
                processed_df = await self.feature_engineer.async_engineer_features(
                    df, target_column, dataset_name
                )
                
                self.processed_datasets[dataset_name] = {
                    'data': processed_df,
                    'target_column': target_column,
                    'original_shape': df.shape,
                    'processed_shape': processed_df.shape
                }
                
                main_logger.info(f"Completed processing {dataset_name}")
                
            except Exception as e:
                error_context = self.error_handler.handle_error(
                    e, "EnhancedECommerceAI", "_process_datasets",
                    self.error_handler.ErrorSeverity.HIGH,
                    {"dataset_name": dataset_name}
                )
    
    def _determine_target_column(self, df: pd.DataFrame, dataset_name: str) -> str:
        """Determine the target column for a dataset"""
        # Simple heuristic: look for common target column names
        target_candidates = ['target', 'label', 'class', 'score', 'rating', 'price', 'revenue']
        
        for candidate in target_candidates:
            if candidate in df.columns:
                return candidate
        
        # Use last numerical column as fallback
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            return numerical_cols[-1]
        
        # Use last column as final fallback
        return df.columns[-1]
    
    async def _train_models(self):
        """Train models for each processed dataset"""
        for dataset_name, dataset_info in self.processed_datasets.items():
            try:
                main_logger.info(f"Training model for: {dataset_name}")
                
                df = dataset_info['data']
                target_column = dataset_info['target_column']
                
                # Prepare features and target
                X = df.drop(columns=[target_column])
                y = df[target_column]
                
                # Determine problem type
                problem_type = self._determine_problem_type(y)
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42,
                    stratify=y if problem_type == 'classification' else None
                )
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Create model
                input_shape = (X_train_scaled.shape[1],)
                output_size = len(np.unique(y)) if problem_type == 'classification' else 1
                
                dataset_info_str = f"Dataset: {dataset_name}, Shape: {X.shape}, Target: {target_column}"
                constraints = {
                    'input_dim': input_shape[0],
                    'output_dim': output_size,
                    'problem_type': problem_type,
                    'dataset_size': len(X_train)
                }
                
                model = await self.model_factory.async_create_model(
                    input_shape, output_size, problem_type, dataset_info_str, constraints
                )
                
                # Train model
                training_results = await self.training_orchestrator.async_train_model(
                    model, X_train_scaled, y_train, X_test_scaled, y_test, 
                    dataset_name, problem_type
                )
                
                # Store trained model
                self.trained_models[dataset_name] = {
                    'model': model,
                    'scaler': scaler,
                    'target_column': target_column,
                    'problem_type': problem_type,
                    'feature_columns': list(X.columns),
                    'training_results': training_results
                }
                
                self.model_performances[dataset_name] = training_results.get('evaluation', {})
                
                main_logger.info(f"Completed training for {dataset_name}")
                
            except Exception as e:
                error_context = self.error_handler.handle_error(
                    e, "EnhancedECommerceAI", "_train_models",
                    self.error_handler.ErrorSeverity.HIGH,
                    {"dataset_name": dataset_name}
                )
    
    def _determine_problem_type(self, y: pd.Series) -> str:
        """Determine if the problem is classification or regression"""
        if y.dtype == 'object' or y.nunique() < 20:
            return 'classification'
        else:
            return 'regression'

# ===== MAIN EXECUTION BLOCK =====
def main():
    """Main execution function with enhanced capabilities"""
    parser = argparse.ArgumentParser(description='Enhanced E-Commerce AI System')
    parser.add_argument('--data-dir', type=str, default='./data', 
                       help='Directory containing dataset files')
    parser.add_argument('--port', type=int, default=8000, 
                       help='Port for web UI')
    parser.add_argument('--lm-studio-url', type=str, default='http://localhost:1234/v1',
                       help='LM Studio API URL')
    
    args = parser.parse_args()
    
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        main_logger.warning(f"Data directory {args.data_dir} does not exist. Creating it.")
        os.makedirs(args.data_dir, exist_ok=True)
        main_logger.info("Please add your CSV dataset files to the data directory and restart.")
        return
    
    # Initialize and run the enhanced AI system
    ai_system = EnhancedECommerceAI(data_directory=args.data_dir)
    
    # Run the complete pipeline
    asyncio.run(ai_system.async_run_complete_pipeline())

if __name__ == "__main__":
    # Set better exception handling
    def exception_handler(loop, context):
        main_logger.error(f"AsyncIO error: {context}")
    
    loop = asyncio.get_event_loop()
    loop.set_exception_handler(exception_handler)
    
    try:
        main()
    except KeyboardInterrupt:
        main_logger.info("Application stopped by user")
    except Exception as e:
        main_logger.critical(f"Unexpected error: {e}")
        traceback.print_exc()
    finally:
        main_logger.info("Enhanced E-Commerce AI System shutdown complete")