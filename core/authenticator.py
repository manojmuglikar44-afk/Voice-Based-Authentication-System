"""
Voice Authentication Module.
Handles user verification using voice biometrics.
"""

import os
import numpy as np

from utils.config import CONFIDENCE_THRESHOLD, MODEL_PATH
from utils.helpers import (
    sanitize_username,
    user_exists,
    format_confidence,
    log_info,
    log_error,
    log_warning,
    log_success
)
from core.audio_recorder import get_recorder
from core.feature_extractor import get_feature_extractor
from core.model_trainer import get_model_trainer


class VoiceAuthenticator:
    """
    Performs voice-based authentication using trained models.
    Verifies user identity by comparing voice samples against registered patterns.
    """
    
    def __init__(self):
        """Initialize the authenticator."""
        self.recorder = get_recorder()
        self.feature_extractor = get_feature_extractor()
        self.model_trainer = get_model_trainer()
        self.confidence_threshold = CONFIDENCE_THRESHOLD
        
        log_info("VoiceAuthenticator initialized")
    
    def authenticate(self, claimed_username):
        """
        Authenticate a user by their voice.
        
        Args:
            claimed_username (str): The username the person claims to be
            
        Returns:
            dict: Authentication result with keys:
                  - success (bool): Whether authentication succeeded
                  - message (str): Human-readable result message
                  - predicted_user (str): Who the model thinks spoke
                  - confidence (float): Confidence score (0-1)
                  - details (dict): Additional information
        """
        result = {
            'success': False,
            'message': '',
            'predicted_user': None,
            'confidence': 0.0,
            'details': {}
        }
        
        # Sanitize username
        claimed_username = sanitize_username(claimed_username)
        
        log_info(f"Authentication attempt for user: {claimed_username}")
        
        # Check if user exists
        if not user_exists(claimed_username):
            result['message'] = f"User '{claimed_username}' is not registered"
            log_warning(result['message'])
            return result
        
        # Check if model is available
        if not self.model_trainer.is_model_available():
            result['message'] = "Voice model not trained. Please train the model first."
            log_warning(result['message'])
            return result
        
        # Load model if needed
        if self.model_trainer.model is None:
            success, msg = self.model_trainer.load_model()
            if not success:
                result['message'] = f"Failed to load model: {msg}"
                log_error(result['message'])
                return result
        
        # Check if claimed user is in the model
        if claimed_username not in self.model_trainer.user_mapping.values():
            result['message'] = (
                f"User '{claimed_username}' not in trained model. "
                "Please retrain the model."
            )
            log_warning(result['message'])
            return result
        
        # Record voice sample
        log_info("Recording voice for authentication...")
        record_success, audio_data = self.recorder.record_for_authentication()
        
        if not record_success:
            result['message'] = f"Failed to record voice: {audio_data}"
            log_error(result['message'])
            return result
        
        # Extract features
        log_info("Extracting voice features...")
        features = self.feature_extractor.extract_features_from_array(audio_data)
        
        if features is None:
            result['message'] = "Failed to extract voice features. Please try again."
            log_error(result['message'])
            return result
        
        # Scale features
        features_scaled = self.model_trainer.scaler.transform(features.reshape(1, -1))
        
        # Predict speaker
        prediction = self.model_trainer.model.predict(features_scaled)[0]
        probabilities = self.model_trainer.model.predict_proba(features_scaled)[0]
        
        # Get predicted username
        predicted_user = self.model_trainer.user_mapping[prediction]
        confidence = float(np.max(probabilities))
        
        # Get all prediction probabilities for detailed output
        all_predictions = {
            self.model_trainer.user_mapping[i]: float(prob)
            for i, prob in enumerate(probabilities)
        }
        
        result['predicted_user'] = predicted_user
        result['confidence'] = confidence
        result['details'] = {
            'all_predictions': all_predictions,
            'threshold': self.confidence_threshold
        }
        
        log_info(f"Predicted user: {predicted_user} with confidence: {format_confidence(confidence)}")
        
        # Verify authentication
        if predicted_user == claimed_username and confidence >= self.confidence_threshold:
            result['success'] = True
            result['message'] = (
                f"Authentication successful!\n"
                f"Identity verified: {claimed_username}\n"
                f"Confidence: {format_confidence(confidence)}"
            )
            log_success(f"User {claimed_username} authenticated successfully")
        else:
            if predicted_user != claimed_username:
                result['message'] = (
                    f"Authentication failed!\n"
                    f"Voice does not match claimed identity.\n"
                    f"Claimed: {claimed_username}\n"
                    f"Detected: {predicted_user}\n"
                    f"Confidence: {format_confidence(confidence)}"
                )
            else:
                result['message'] = (
                    f"Authentication failed!\n"
                    f"Confidence too low: {format_confidence(confidence)}\n"
                    f"Required: {format_confidence(self.confidence_threshold)}\n"
                    f"Please try again with clearer speech."
                )
            log_warning(f"Authentication failed for {claimed_username}")
        
        return result
    
    def quick_identify(self):
        """
        Identify a speaker without requiring a claimed username.
        Useful for testing or when the user is unknown.
        
        Returns:
            dict: Identification result with keys:
                  - success (bool): Whether identification succeeded
                  - identified_user (str): Who the model thinks spoke
                  - confidence (float): Confidence score
                  - all_predictions (dict): Probability for each user
        """
        result = {
            'success': False,
            'identified_user': None,
            'confidence': 0.0,
            'all_predictions': {}
        }
        
        log_info("Starting voice identification...")
        
        # Check model
        if not self.model_trainer.is_model_available():
            log_warning("No model available for identification")
            return result
        
        if self.model_trainer.model is None:
            self.model_trainer.load_model()
        
        # Record and process
        record_success, audio_data = self.recorder.record_for_authentication()
        if not record_success:
            return result
        
        features = self.feature_extractor.extract_features_from_array(audio_data)
        if features is None:
            return result
        
        features_scaled = self.model_trainer.scaler.transform(features.reshape(1, -1))
        
        prediction = self.model_trainer.model.predict(features_scaled)[0]
        probabilities = self.model_trainer.model.predict_proba(features_scaled)[0]
        
        result['identified_user'] = self.model_trainer.user_mapping[prediction]
        result['confidence'] = float(np.max(probabilities))
        result['all_predictions'] = {
            self.model_trainer.user_mapping[i]: float(prob)
            for i, prob in enumerate(probabilities)
        }
        result['success'] = True
        
        log_info(f"Identified as: {result['identified_user']} ({format_confidence(result['confidence'])})")
        
        return result


# Singleton instance
_authenticator_instance = None

def get_authenticator():
    """
    Get the singleton VoiceAuthenticator instance.
    
    Returns:
        VoiceAuthenticator: The authenticator instance
    """
    global _authenticator_instance
    if _authenticator_instance is None:
        _authenticator_instance = VoiceAuthenticator()
    return _authenticator_instance
