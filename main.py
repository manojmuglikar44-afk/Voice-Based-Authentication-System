"""
Voice Authentication System - Main Entry Point
==============================================

A secure biometric authentication system that identifies and verifies
users using their voice through machine learning.

Features:
- User registration with multiple voice samples
- MFCC-based feature extraction using librosa
- Machine learning model training (Random Forest/SVM)
- Secure voice-based login with confidence scoring
- Modern dark-themed GUI

Author: Voice Auth Project Team
Version: 1.0.0
"""

import os
import sys

# Ensure the project root is in the Python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import and run the GUI application
from gui.app import main

if __name__ == "__main__":
    print("=" * 60)
    print("  Voice Authentication System")
    print("  Secure Biometric Authentication using Voice Recognition")
    print("=" * 60)
    print()
    print("Starting application...")
    print()
    
    # Launch the GUI
    main()
