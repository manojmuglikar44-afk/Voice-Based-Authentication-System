"""
Audio Recording Module for Voice Authentication System.
Handles microphone input, recording, and saving voice samples.
"""

import os
import wave
import threading
import numpy as np

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False

from utils.config import (
    SAMPLE_RATE, 
    RECORD_DURATION, 
    AUDIO_CHANNELS,
    SAMPLES_PER_USER
)
from utils.helpers import (
    get_user_directory, 
    generate_sample_filename,
    log_info, 
    log_error,
    setup_directories
)


class AudioRecorder:
    """
    Handles voice recording operations using PyAudio.
    Provides methods for recording single samples and batch recording.
    """
    
    def __init__(self):
        """Initialize the audio recorder."""
        self.sample_rate = SAMPLE_RATE
        self.duration = RECORD_DURATION
        self.channels = AUDIO_CHANNELS
        self.chunk_size = 1024
        self.format = pyaudio.paInt16 if PYAUDIO_AVAILABLE else None
        
        self._is_recording = False
        self._audio_data = []
        
        # Ensure directories exist
        setup_directories()
        
        log_info("AudioRecorder initialized")
    
    def check_microphone(self):
        """
        Check if a microphone is available.
        
        Returns:
            tuple: (is_available: bool, message: str)
        """
        if not PYAUDIO_AVAILABLE:
            return False, "PyAudio not installed. Run: pip install pyaudio"
        
        try:
            audio = pyaudio.PyAudio()
            
            # Check for input devices
            device_count = audio.get_device_count()
            input_devices = []
            
            for i in range(device_count):
                device_info = audio.get_device_info_by_index(i)
                if device_info['maxInputChannels'] > 0:
                    input_devices.append(device_info['name'])
            
            audio.terminate()
            
            if not input_devices:
                return False, "No microphone detected"
            
            return True, f"Microphone ready: {input_devices[0]}"
            
        except Exception as e:
            log_error(f"Microphone check failed: {e}")
            return False, f"Microphone error: {str(e)}"
    
    def record_sample(self, save_path=None):
        """
        Record a single voice sample.
        
        Args:
            save_path (str, optional): Path to save the recording.
                                       If None, returns raw audio data.
        
        Returns:
            tuple: (success: bool, result: str or numpy.ndarray)
                   On success with save_path: (True, file_path)
                   On success without save_path: (True, audio_data)
                   On failure: (False, error_message)
        """
        if not PYAUDIO_AVAILABLE:
            return False, "PyAudio not installed"
        
        try:
            audio = pyaudio.PyAudio()
            
            # Open audio stream
            stream = audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            log_info(f"Recording for {self.duration} seconds...")
            
            frames = []
            total_chunks = int(self.sample_rate / self.chunk_size * self.duration)
            
            # Record audio in chunks
            for _ in range(total_chunks):
                try:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    frames.append(data)
                except Exception as e:
                    log_error(f"Error reading audio chunk: {e}")
            
            log_info("Recording complete")
            
            # Clean up
            stream.stop_stream()
            stream.close()
            audio.terminate()
            
            # Convert to numpy array
            audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
            
            # Normalize audio data
            audio_data = self._normalize_audio(audio_data)
            
            if save_path:
                # Save to file
                self._save_wav(save_path, audio_data)
                log_info(f"Saved recording to: {save_path}")
                return True, save_path
            else:
                return True, audio_data
                
        except Exception as e:
            log_error(f"Recording failed: {e}")
            return False, str(e)
    
    def record_user_samples(self, username, callback=None):
        """
        Record multiple voice samples for user registration.
        
        Args:
            username (str): Username for the new user
            callback (callable, optional): Function to call with progress updates.
                                          Called with (sample_num, total, status)
        
        Returns:
            tuple: (success: bool, message: str)
        """
        user_dir = get_user_directory(username)
        
        # Create user directory
        if not os.path.exists(user_dir):
            os.makedirs(user_dir)
            log_info(f"Created user directory: {user_dir}")
        
        successful_samples = 0
        
        for i in range(1, SAMPLES_PER_USER + 1):
            if callback:
                callback(i, SAMPLES_PER_USER, "recording")
            
            # Generate filename
            filename = generate_sample_filename(username, i)
            save_path = os.path.join(user_dir, filename)
            
            # Record sample
            success, result = self.record_sample(save_path)
            
            if success:
                successful_samples += 1
                log_info(f"Sample {i}/{SAMPLES_PER_USER} saved successfully")
            else:
                log_error(f"Failed to record sample {i}: {result}")
                if callback:
                    callback(i, SAMPLES_PER_USER, f"error: {result}")
        
        if successful_samples == SAMPLES_PER_USER:
            return True, f"Successfully recorded {successful_samples} samples"
        elif successful_samples > 0:
            return True, f"Recorded {successful_samples}/{SAMPLES_PER_USER} samples"
        else:
            return False, "Failed to record any samples"
    
    def record_for_authentication(self):
        """
        Record a single sample for authentication purposes.
        
        Returns:
            tuple: (success: bool, result: str or numpy.ndarray)
        """
        return self.record_sample(save_path=None)
    
    def _normalize_audio(self, audio_data):
        """
        Normalize audio data to reduce volume variations.
        
        Args:
            audio_data (numpy.ndarray): Raw audio samples
            
        Returns:
            numpy.ndarray: Normalized audio samples
        """
        # Convert to float for processing
        audio_float = audio_data.astype(np.float32)
        
        # Find max amplitude
        max_amplitude = np.max(np.abs(audio_float))
        
        if max_amplitude > 0:
            # Normalize to use full 16-bit range
            normalized = audio_float / max_amplitude * 32767 * 0.9  # 90% to avoid clipping
            return normalized.astype(np.int16)
        
        return audio_data
    
    def _save_wav(self, filepath, audio_data):
        """
        Save audio data to a WAV file.
        
        Args:
            filepath (str): Path to save the file
            audio_data (numpy.ndarray): Audio samples to save
        """
        # Ensure directory exists
        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        
        with wave.open(filepath, 'wb') as wav_file:
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(2)  # 16-bit = 2 bytes
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_data.tobytes())


class MockAudioRecorder(AudioRecorder):
    """
    Mock recorder for testing when no microphone is available.
    Generates synthetic audio data for development purposes.
    """
    
    def check_microphone(self):
        """Always returns True for testing."""
        return True, "Mock microphone ready (testing mode)"
    
    def record_sample(self, save_path=None):
        """Generate synthetic audio for testing."""
        log_info("Generating synthetic audio (mock mode)")
        
        # Generate synthetic voice-like audio
        duration_samples = int(self.sample_rate * self.duration)
        t = np.linspace(0, self.duration, duration_samples)
        
        # Create a mix of frequencies to simulate voice
        frequencies = [200, 400, 800, 1200]  # Voice formant frequencies
        audio_data = np.zeros(duration_samples)
        
        for freq in frequencies:
            audio_data += np.sin(2 * np.pi * freq * t) * np.random.uniform(0.1, 0.3)
        
        # Add some noise
        audio_data += np.random.normal(0, 0.05, duration_samples)
        
        # Normalize to 16-bit range
        audio_data = (audio_data / np.max(np.abs(audio_data)) * 32767 * 0.8).astype(np.int16)
        
        if save_path:
            self._save_wav(save_path, audio_data)
            return True, save_path
        
        return True, audio_data


def get_recorder():
    """
    Factory function to get the appropriate recorder.
    Returns MockAudioRecorder if PyAudio is not available.
    
    Returns:
        AudioRecorder: An audio recorder instance
    """
    if PYAUDIO_AVAILABLE:
        recorder = AudioRecorder()
        available, _ = recorder.check_microphone()
        if available:
            return recorder
    
    log_warning = lambda msg: print(f"WARNING: {msg}")
    log_warning("Using mock recorder - install pyaudio for real recording")
    return MockAudioRecorder()
