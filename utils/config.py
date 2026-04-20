"""
Configuration constants for the Voice Authentication System.
Centralizes all configurable parameters for easy maintenance.
"""

import os

# ============================================================================
# DIRECTORY PATHS
# ============================================================================

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directory to store user voice samples
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_DIR = os.path.join(DATA_DIR, "users")

# Directory to store trained models
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "voice_model.pkl")

# ============================================================================
# AUDIO RECORDING SETTINGS
# ============================================================================

# Sample rate in Hz (standard for voice)
SAMPLE_RATE = 22050

# Recording duration in seconds per sample
RECORD_DURATION = 3

# Number of voice samples required per user during registration
SAMPLES_PER_USER = 10

# Audio format settings
AUDIO_CHANNELS = 1  # Mono recording
AUDIO_FORMAT = "wav"

# ============================================================================
# FEATURE EXTRACTION SETTINGS (MFCC)
# ============================================================================

# Number of MFCC coefficients to extract
N_MFCC = 40

# FFT window size
N_FFT = 2048

# Hop length between frames
HOP_LENGTH = 512

# Fixed duration for audio normalization (seconds)
FIXED_DURATION = 3.0

# ============================================================================
# MODEL TRAINING SETTINGS
# ============================================================================

# Minimum number of users required before training
MIN_USERS_FOR_TRAINING = 2

# Random state for reproducibility
RANDOM_STATE = 42

# Test split ratio for validation
TEST_SPLIT = 0.2

# ============================================================================
# AUTHENTICATION SETTINGS
# ============================================================================

# Minimum confidence threshold for successful authentication
CONFIDENCE_THRESHOLD = 0.75

# ============================================================================
# GUI SETTINGS
# ============================================================================

# Window dimensions
WINDOW_WIDTH = 600
WINDOW_HEIGHT = 500

# Color scheme (dark theme)
COLORS = {
    "bg_primary": "#1a1a2e",      # Main background
    "bg_secondary": "#16213e",    # Secondary background
    "bg_tertiary": "#0f3460",     # Tertiary elements
    "accent": "#e94560",          # Accent color (buttons)
    "accent_hover": "#ff6b6b",    # Accent hover state
    "text_primary": "#ffffff",    # Primary text
    "text_secondary": "#a0a0a0",  # Secondary text
    "success": "#00d26a",         # Success messages
    "error": "#ff4757",           # Error messages
    "warning": "#ffa502",         # Warning messages
    "input_bg": "#0f3460",        # Input field background
    "input_border": "#e94560",    # Input field border
}

# Font settings
FONTS = {
    "title": ("Segoe UI", 24, "bold"),
    "subtitle": ("Segoe UI", 12),
    "button": ("Segoe UI", 11, "bold"),
    "label": ("Segoe UI", 11),
    "input": ("Segoe UI", 12),
    "status": ("Segoe UI", 10),
}
