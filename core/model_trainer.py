"""
Model Training Module for Voice Authentication System.
Handles training, saving, and loading the voice recognition model.
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

from utils.config import (
    MODEL_PATH,
    MODELS_DIR,
    MIN_USERS_FOR_TRAINING,
    RANDOM_STATE,
    TEST_SPLIT
)
from utils.helpers import (
    get_registered_users,
    log_info,
    log_error,
    log_warning,
    log_success,
    setup_directories
)
from core.feature_extractor import get_feature_extractor


class VoiceModelTrainer:
    """
    Trains and manages the voice recognition machine learning model.
    Supports both Random Forest and SVM classifiers.
    """
    
    def __init__(self, model_type='random_forest'):
        """
        Initialize the model trainer.
        
        Args:
            model_type (str): Type of model to use ('random_forest' or 'svm')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.user_mapping = None
        self.feature_extractor = get_feature_extractor()
        
        # Ensure directories exist
        setup_directories()
        
        log_info(f"VoiceModelTrainer initialized with {model_type} classifier")
    
    def _create_model(self):
        """
        Create a new untrained model based on the specified type.
        
        Returns:
            sklearn classifier: The model instance
        """
        if self.model_type == 'svm':
            # SVM with probability estimates for confidence scoring
            return SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=RANDOM_STATE
            )
        else:
            # Random Forest classifier (default)
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1  # Use all CPU cores
            )
    
    def check_training_requirements(self):
        """
        Check if training requirements are met.
        
        Returns:
            tuple: (can_train: bool, message: str)
        """
        users = get_registered_users()
        
        if len(users) < MIN_USERS_FOR_TRAINING:
            return False, (
                f"At least {MIN_USERS_FOR_TRAINING} users required for training. "
                f"Currently registered: {len(users)}"
            )
        
        return True, f"Ready to train with {len(users)} users"
    
    def train(self):
        """
        Train the voice recognition model using all registered users.
        
        Returns:
            tuple: (success: bool, result: dict or str)
                   On success: (True, {'accuracy': float, 'report': str})
                   On failure: (False, error_message)
        """
        # Check requirements
        can_train, message = self.check_training_requirements()
        if not can_train:
            return False, message
        
        log_info("Starting model training...")
        
        # Extract features from all users
        features, labels, user_mapping = self.feature_extractor.extract_all_user_features()
        
        if features is None:
            return False, "Failed to extract features from voice samples"
        
        self.user_mapping = user_mapping
        
        log_info(f"Training data: {len(features)} samples, {len(user_mapping)} users")
        
        # Scale features
        log_info("Scaling features...")
        features_scaled = self.scaler.fit_transform(features)
        
        # Split data for evaluation
        if len(features) > 10:  # Only split if enough data
            X_train, X_test, y_train, y_test = train_test_split(
                features_scaled, labels,
                test_size=TEST_SPLIT,
                random_state=RANDOM_STATE,
                stratify=labels
            )
        else:
            # Use all data for training if dataset is small
            X_train, X_test = features_scaled, features_scaled
            y_train, y_test = labels, labels
        
        # Create and train model
        log_info("Training classifier...")
        self.model = self._create_model()
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Generate classification report
        target_names = [user_mapping[i] for i in sorted(user_mapping.keys())]
        report = classification_report(y_test, y_pred, target_names=target_names)
        
        log_success(f"Model trained with accuracy: {accuracy:.2%}")
        log_info(f"\nClassification Report:\n{report}")
        
        # Perform cross-validation for more robust evaluation
        if len(features) >= 10:
            cv_scores = cross_val_score(
                self._create_model(), 
                features_scaled, 
                labels, 
                cv=min(5, len(user_mapping))
            )
            log_info(f"Cross-validation accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std()*2:.2%})")
        
        # Save the model
        save_success, save_message = self.save_model()
        if not save_success:
            log_warning(f"Model trained but save failed: {save_message}")
        
        return True, {
            'accuracy': accuracy,
            'report': report,
            'num_users': len(user_mapping),
            'num_samples': len(features)
        }
    
    def save_model(self, path=None):
        """
        Save the trained model to disk.
        
        Args:
            path (str, optional): Path to save the model. Defaults to MODEL_PATH.
            
        Returns:
            tuple: (success: bool, message: str)
        """
        if self.model is None:
            return False, "No trained model to save"
        
        save_path = path or MODEL_PATH
        
        try:
            # Ensure directory exists
            directory = os.path.dirname(save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)
            
            # Save model, scaler, and user mapping together
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'user_mapping': self.user_mapping,
                'model_type': self.model_type
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            log_success(f"Model saved to: {save_path}")
            return True, save_path
            
        except Exception as e:
            log_error(f"Failed to save model: {e}")
            return False, str(e)
    
    def load_model(self, path=None):
        """
        Load a trained model from disk.
        
        Args:
            path (str, optional): Path to load the model from. Defaults to MODEL_PATH.
            
        Returns:
            tuple: (success: bool, message: str)
        """
        load_path = path or MODEL_PATH
        
        if not os.path.exists(load_path):
            return False, f"Model file not found: {load_path}"
        
        try:
            with open(load_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.user_mapping = model_data['user_mapping']
            self.model_type = model_data.get('model_type', 'random_forest')
            
            log_success(f"Model loaded from: {load_path}")
            log_info(f"Model type: {self.model_type}")
            log_info(f"Registered users: {list(self.user_mapping.values())}")
            
            return True, f"Model loaded with {len(self.user_mapping)} users"
            
        except Exception as e:
            log_error(f"Failed to load model: {e}")
            return False, str(e)
    
    def is_model_available(self):
        """
        Check if a trained model is available (loaded or exists on disk).
        
        Returns:
            bool: True if model is available
        """
        if self.model is not None:
            return True
        
        return os.path.exists(MODEL_PATH)
    
    def get_model_info(self):
        """
        Get information about the current model.
        
        Returns:
            dict or None: Model information or None if no model
        """
        if self.model is None:
            # Try to load model first
            if os.path.exists(MODEL_PATH):
                self.load_model()
        
        if self.model is None:
            return None
        
        return {
            'model_type': self.model_type,
            'num_users': len(self.user_mapping) if self.user_mapping else 0,
            'users': list(self.user_mapping.values()) if self.user_mapping else []
        }


# Singleton instance
_trainer_instance = None

def get_model_trainer():
    """
    Get the singleton VoiceModelTrainer instance.
    
    Returns:
        VoiceModelTrainer: The model trainer instance
    """
    global _trainer_instance
    if _trainer_instance is None:
        _trainer_instance = VoiceModelTrainer()
    return _trainer_instance
