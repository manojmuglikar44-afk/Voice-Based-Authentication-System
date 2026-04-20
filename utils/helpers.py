"""
Utility helper functions for the Voice Authentication System.
Provides common operations used across modules.
"""

import os
import logging
from datetime import datetime
from utils.config import USERS_DIR, MODELS_DIR, DATA_DIR

# Configure logging with timestamps and levels
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def setup_directories():
    """
    Create necessary directories if they don't exist.
    Called at application startup to ensure folder structure is ready.
    """
    directories = [DATA_DIR, USERS_DIR, MODELS_DIR]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")


def get_user_directory(username):
    """
    Get the directory path for a specific user's voice samples.
    
    Args:
        username (str): The username
        
    Returns:
        str: Full path to the user's directory
    """
    return os.path.join(USERS_DIR, sanitize_username(username))


def sanitize_username(username):
    """
    Sanitize username to be safe for filesystem operations.
    Removes/replaces characters that could cause issues.
    
    Args:
        username (str): Raw username input
        
    Returns:
        str: Sanitized username safe for directory names
    """
    # Remove leading/trailing whitespace
    username = username.strip()
    
    # Replace spaces with underscores
    username = username.replace(" ", "_")
    
    # Remove characters that are problematic in file paths
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        username = username.replace(char, "")
    
    # Convert to lowercase for consistency
    username = username.lower()
    
    return username


def validate_username(username):
    """
    Validate that a username meets requirements.
    
    Args:
        username (str): Username to validate
        
    Returns:
        tuple: (is_valid: bool, error_message: str or None)
    """
    if not username:
        return False, "Username cannot be empty"
    
    sanitized = sanitize_username(username)
    
    if len(sanitized) < 3:
        return False, "Username must be at least 3 characters"
    
    if len(sanitized) > 50:
        return False, "Username cannot exceed 50 characters"
    
    if not sanitized[0].isalpha():
        return False, "Username must start with a letter"
    
    return True, None


def user_exists(username):
    """
    Check if a user is already registered.
    
    Args:
        username (str): Username to check
        
    Returns:
        bool: True if user exists, False otherwise
    """
    user_dir = get_user_directory(username)
    return os.path.exists(user_dir) and os.path.isdir(user_dir)


def get_registered_users():
    """
    Get a list of all registered users.
    
    Returns:
        list: List of registered usernames
    """
    if not os.path.exists(USERS_DIR):
        return []
    
    users = []
    for item in os.listdir(USERS_DIR):
        item_path = os.path.join(USERS_DIR, item)
        if os.path.isdir(item_path):
            # Count audio files in directory
            audio_files = [f for f in os.listdir(item_path) if f.endswith('.wav')]
            if len(audio_files) > 0:
                users.append(item)
    
    return users


def count_user_samples(username):
    """
    Count the number of voice samples for a user.
    
    Args:
        username (str): Username to check
        
    Returns:
        int: Number of .wav files in user's directory
    """
    user_dir = get_user_directory(username)
    
    if not os.path.exists(user_dir):
        return 0
    
    audio_files = [f for f in os.listdir(user_dir) if f.endswith('.wav')]
    return len(audio_files)


def generate_sample_filename(username, sample_number):
    """
    Generate a filename for a voice sample.
    
    Args:
        username (str): Username
        sample_number (int): Sample index (1-based)
        
    Returns:
        str: Filename for the audio sample
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{sanitize_username(username)}_sample{sample_number:02d}_{timestamp}.wav"


def format_confidence(confidence):
    """
    Format confidence score for display.
    
    Args:
        confidence (float): Confidence value between 0 and 1
        
    Returns:
        str: Formatted percentage string
    """
    return f"{confidence * 100:.1f}%"


def log_info(message):
    """Log an info message."""
    logger.info(message)


def log_error(message):
    """Log an error message."""
    logger.error(message)


def log_warning(message):
    """Log a warning message."""
    logger.warning(message)


def log_success(message):
    """Log a success message (info level with SUCCESS prefix)."""
    logger.info(f"SUCCESS - {message}")
