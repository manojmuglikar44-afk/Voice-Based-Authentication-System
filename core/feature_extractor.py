"""
Feature Extraction Module for Voice Authentication System.
Extracts MFCC (Mel-Frequency Cepstral Coefficients) from voice samples.
"""

import os
import numpy as np
import librosa
import warnings

from utils.config import (
    SAMPLE_RATE,
    N_MFCC,
    N_FFT,
    HOP_LENGTH,
    FIXED_DURATION,
    USERS_DIR
)
from utils.helpers import (
    get_user_directory,
    get_registered_users,
    log_info,
    log_error,
    log_warning
)

# Suppress librosa warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


class FeatureExtractor:
    """
    Extracts audio features (MFCCs) from voice recordings.
    Handles preprocessing, noise reduction, and feature normalization.
    """
    
    def __init__(self):
        """Initialize the feature extractor with configuration."""
        self.sample_rate = SAMPLE_RATE
        self.n_mfcc = N_MFCC
        self.n_fft = N_FFT
        self.hop_length = HOP_LENGTH
        self.fixed_duration = FIXED_DURATION
        self.fixed_length = int(FIXED_DURATION * SAMPLE_RATE)
        
        log_info("FeatureExtractor initialized")
    
    def extract_features_from_file(self, file_path):
        """
        Extract MFCC features from an audio file.
        
        Args:
            file_path (str): Path to the .wav file
            
        Returns:
            numpy.ndarray or None: Feature vector, or None if extraction fails
        """
        try:
            # Load audio file
            audio, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
            
            # Preprocess audio
            audio = self._preprocess_audio(audio)
            
            if audio is None or len(audio) == 0:
                log_warning(f"Empty audio after preprocessing: {file_path}")
                return None
            
            # Extract features
            features = self._extract_mfcc(audio)
            
            return features
            
        except Exception as e:
            log_error(f"Feature extraction failed for {file_path}: {e}")
            return None
    
    def extract_features_from_array(self, audio_data):
        """
        Extract MFCC features from audio array (for live recording).
        
        Args:
            audio_data (numpy.ndarray): Audio samples
            
        Returns:
            numpy.ndarray or None: Feature vector, or None if extraction fails
        """
        try:
            # Convert to float and normalize
            if audio_data.dtype == np.int16:
                audio = audio_data.astype(np.float32) / 32768.0
            else:
                audio = audio_data.astype(np.float32)
            
            # Preprocess audio
            audio = self._preprocess_audio(audio)
            
            if audio is None or len(audio) == 0:
                log_warning("Empty audio after preprocessing")
                return None
            
            # Extract features
            features = self._extract_mfcc(audio)
            
            return features
            
        except Exception as e:
            log_error(f"Feature extraction from array failed: {e}")
            return None
    
    def _preprocess_audio(self, audio):
        """
        Preprocess audio signal: trim silence, normalize, fix duration.
        
        Args:
            audio (numpy.ndarray): Raw audio samples
            
        Returns:
            numpy.ndarray: Preprocessed audio samples
        """
        # Remove leading/trailing silence
        audio = self._trim_silence(audio)
        
        if len(audio) < 1000:  # Too short
            return None
        
        # Normalize amplitude
        audio = self._normalize_amplitude(audio)
        
        # Fix duration (pad or truncate)
        audio = self._fix_duration(audio)
        
        # Apply pre-emphasis filter to boost high frequencies
        audio = self._pre_emphasis(audio)
        
        return audio
    
    def _trim_silence(self, audio, threshold_db=20):
        """
        Remove silence from beginning and end of audio.
        
        Args:
            audio (numpy.ndarray): Audio samples
            threshold_db (int): Threshold in decibels for silence detection
            
        Returns:
            numpy.ndarray: Trimmed audio
        """
        try:
            # Use librosa's trim function
            trimmed, _ = librosa.effects.trim(
                audio, 
                top_db=threshold_db,
                frame_length=2048,
                hop_length=512
            )
            return trimmed
        except Exception:
            # If trimming fails, return original
            return audio
    
    def _normalize_amplitude(self, audio):
        """
        Normalize audio amplitude to consistent level.
        
        Args:
            audio (numpy.ndarray): Audio samples
            
        Returns:
            numpy.ndarray: Normalized audio
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def _fix_duration(self, audio):
        """
        Pad or truncate audio to fixed duration.
        
        Args:
            audio (numpy.ndarray): Audio samples
            
        Returns:
            numpy.ndarray: Audio with fixed length
        """
        current_length = len(audio)
        
        if current_length > self.fixed_length:
            # Truncate from center
            start = (current_length - self.fixed_length) // 2
            return audio[start:start + self.fixed_length]
        elif current_length < self.fixed_length:
            # Pad with zeros
            padding = self.fixed_length - current_length
            pad_left = padding // 2
            pad_right = padding - pad_left
            return np.pad(audio, (pad_left, pad_right), mode='constant')
        
        return audio
    
    def _pre_emphasis(self, audio, coefficient=0.97):
        """
        Apply pre-emphasis filter to boost high frequencies.
        This helps with voice recognition by enhancing consonants.
        
        Args:
            audio (numpy.ndarray): Audio samples
            coefficient (float): Pre-emphasis coefficient
            
        Returns:
            numpy.ndarray: Filtered audio
        """
        return np.append(audio[0], audio[1:] - coefficient * audio[:-1])
    
    def _extract_mfcc(self, audio):
        """
        Extract MFCC features from preprocessed audio.
        
        Args:
            audio (numpy.ndarray): Preprocessed audio samples
            
        Returns:
            numpy.ndarray: Feature vector (flattened MFCCs with statistics)
        """
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Calculate delta MFCCs (first derivative)
        delta_mfccs = librosa.feature.delta(mfccs)
        
        # Calculate delta-delta MFCCs (second derivative)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        
        # Compute statistics for each coefficient
        features = []
        
        for mfcc_type in [mfccs, delta_mfccs, delta2_mfccs]:
            # Mean of each coefficient
            features.extend(np.mean(mfcc_type, axis=1))
            # Standard deviation of each coefficient
            features.extend(np.std(mfcc_type, axis=1))
            # Min and max
            features.extend(np.min(mfcc_type, axis=1))
            features.extend(np.max(mfcc_type, axis=1))
        
        # Add spectral features for additional discrimination
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
        zero_crossings = librosa.feature.zero_crossing_rate(audio)
        
        features.extend([
            np.mean(spectral_centroids),
            np.std(spectral_centroids),
            np.mean(spectral_rolloff),
            np.std(spectral_rolloff),
            np.mean(zero_crossings),
            np.std(zero_crossings)
        ])
        
        return np.array(features)
    
    def extract_all_user_features(self):
        """
        Extract features from all registered users' voice samples.
        
        Returns:
            tuple: (features_array, labels_array, user_mapping)
                   features_array: numpy array of feature vectors
                   labels_array: numpy array of user labels
                   user_mapping: dict mapping label indices to usernames
        """
        users = get_registered_users()
        
        if len(users) == 0:
            log_warning("No registered users found")
            return None, None, None
        
        all_features = []
        all_labels = []
        user_mapping = {}
        
        log_info(f"Extracting features for {len(users)} users...")
        
        for label_idx, username in enumerate(users):
            user_mapping[label_idx] = username
            user_dir = get_user_directory(username)
            
            log_info(f"Processing user: {username}")
            
            # Get all audio files for this user
            audio_files = [
                os.path.join(user_dir, f) 
                for f in os.listdir(user_dir) 
                if f.endswith('.wav')
            ]
            
            for audio_file in audio_files:
                features = self.extract_features_from_file(audio_file)
                
                if features is not None:
                    all_features.append(features)
                    all_labels.append(label_idx)
                else:
                    log_warning(f"Skipped: {audio_file}")
        
        if len(all_features) == 0:
            log_error("No valid features extracted")
            return None, None, None
        
        features_array = np.array(all_features)
        labels_array = np.array(all_labels)
        
        log_info(f"Extracted {len(all_features)} feature vectors")
        log_info(f"Feature vector size: {features_array.shape[1]}")
        
        return features_array, labels_array, user_mapping


# Singleton instance for easy access
_extractor_instance = None

def get_feature_extractor():
    """
    Get the singleton FeatureExtractor instance.
    
    Returns:
        FeatureExtractor: The feature extractor instance
    """
    global _extractor_instance
    if _extractor_instance is None:
        _extractor_instance = FeatureExtractor()
    return _extractor_instance
