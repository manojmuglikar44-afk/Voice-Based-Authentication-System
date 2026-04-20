"""
GUI Application for Voice Authentication System.
Modern, professional dark-themed interface using Tkinter.
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import (
    WINDOW_WIDTH, 
    WINDOW_HEIGHT, 
    COLORS, 
    FONTS,
    SAMPLES_PER_USER,
    CONFIDENCE_THRESHOLD
)
from utils.helpers import (
    validate_username,
    user_exists,
    get_registered_users,
    count_user_samples,
    setup_directories,
    format_confidence,
    sanitize_username
)
from core.audio_recorder import get_recorder
from core.model_trainer import get_model_trainer
from core.authenticator import get_authenticator


class VoiceAuthApp:
    """
    Main GUI application for Voice Authentication System.
    Provides a modern, user-friendly interface for registration,
    training, and authentication operations.
    """
    
    def __init__(self, root):
        """
        Initialize the application.
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Voice Authentication System")
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.resizable(False, False)
        self.root.configure(bg=COLORS['bg_primary'])
        
        # Center window on screen
        self._center_window()
        
        # Initialize components
        self.recorder = get_recorder()
        self.trainer = get_model_trainer()
        self.authenticator = get_authenticator()
        
        # Setup directories
        setup_directories()
        
        # State variables
        self.is_processing = False
        
        # Build UI
        self._create_styles()
        self._create_widgets()
        self._update_status()
    
    def _center_window(self):
        """Center the window on the screen."""
        self.root.update_idletasks()
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width - WINDOW_WIDTH) // 2
        y = (screen_height - WINDOW_HEIGHT) // 2
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}+{x}+{y}")
    
    def _create_styles(self):
        """Configure ttk styles for modern appearance."""
        style = ttk.Style()
        
        # Configure frame style
        style.configure(
            'Dark.TFrame',
            background=COLORS['bg_primary']
        )
        
        # Configure label styles
        style.configure(
            'Title.TLabel',
            background=COLORS['bg_primary'],
            foreground=COLORS['text_primary'],
            font=FONTS['title']
        )
        
        style.configure(
            'Subtitle.TLabel',
            background=COLORS['bg_primary'],
            foreground=COLORS['text_secondary'],
            font=FONTS['subtitle']
        )
        
        style.configure(
            'Status.TLabel',
            background=COLORS['bg_secondary'],
            foreground=COLORS['text_secondary'],
            font=FONTS['status'],
            padding=10
        )
    
    def _create_widgets(self):
        """Create and layout all UI widgets."""
        # Main container
        self.main_frame = ttk.Frame(self.root, style='Dark.TFrame')
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=20)
        
        # Title section
        self._create_title_section()
        
        # Username input section
        self._create_input_section()
        
        # Action buttons section
        self._create_buttons_section()
        
        # Status section
        self._create_status_section()
        
        # Progress section
        self._create_progress_section()
    
    def _create_title_section(self):
        """Create the title and subtitle."""
        # Title
        title_label = ttk.Label(
            self.main_frame,
            text="🎤 Voice Authentication System",
            style='Title.TLabel'
        )
        title_label.pack(pady=(0, 5))
        
        # Subtitle
        subtitle_label = ttk.Label(
            self.main_frame,
            text="Secure biometric authentication using voice recognition",
            style='Subtitle.TLabel'
        )
        subtitle_label.pack(pady=(0, 30))
    
    def _create_input_section(self):
        """Create the username input field."""
        # Input frame
        input_frame = tk.Frame(self.main_frame, bg=COLORS['bg_primary'])
        input_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Username label
        username_label = tk.Label(
            input_frame,
            text="Username",
            bg=COLORS['bg_primary'],
            fg=COLORS['text_primary'],
            font=FONTS['label']
        )
        username_label.pack(anchor=tk.W)
        
        # Username entry with custom styling
        entry_frame = tk.Frame(
            input_frame,
            bg=COLORS['input_border'],
            padx=2,
            pady=2
        )
        entry_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.username_entry = tk.Entry(
            entry_frame,
            font=FONTS['input'],
            bg=COLORS['input_bg'],
            fg=COLORS['text_primary'],
            insertbackground=COLORS['text_primary'],
            relief=tk.FLAT,
            width=40
        )
        self.username_entry.pack(fill=tk.X, ipady=10, ipadx=10)
        
        # Bind Enter key to login
        self.username_entry.bind('<Return>', lambda e: self._on_login())
    
    def _create_buttons_section(self):
        """Create action buttons."""
        # Buttons frame
        buttons_frame = tk.Frame(self.main_frame, bg=COLORS['bg_primary'])
        buttons_frame.pack(fill=tk.X, pady=20)
        
        # Button style configurations
        button_config = {
            'font': FONTS['button'],
            'width': 20,
            'height': 2,
            'relief': tk.FLAT,
            'cursor': 'hand2'
        }
        
        # Register button
        self.register_btn = tk.Button(
            buttons_frame,
            text="📝 Register User",
            bg=COLORS['bg_tertiary'],
            fg=COLORS['text_primary'],
            activebackground=COLORS['accent'],
            activeforeground=COLORS['text_primary'],
            command=self._on_register,
            **button_config
        )
        self.register_btn.pack(side=tk.LEFT, padx=(0, 10))
        self._add_hover_effect(self.register_btn, COLORS['bg_tertiary'], COLORS['accent'])
        
        # Train button
        self.train_btn = tk.Button(
            buttons_frame,
            text="🧠 Train Model",
            bg=COLORS['bg_tertiary'],
            fg=COLORS['text_primary'],
            activebackground=COLORS['accent'],
            activeforeground=COLORS['text_primary'],
            command=self._on_train,
            **button_config
        )
        self.train_btn.pack(side=tk.LEFT, padx=(0, 10))
        self._add_hover_effect(self.train_btn, COLORS['bg_tertiary'], COLORS['accent'])
        
        # Login button (primary action)
        self.login_btn = tk.Button(
            buttons_frame,
            text="🔐 Login with Voice",
            bg=COLORS['accent'],
            fg=COLORS['text_primary'],
            activebackground=COLORS['accent_hover'],
            activeforeground=COLORS['text_primary'],
            command=self._on_login,
            **button_config
        )
        self.login_btn.pack(side=tk.LEFT)
        self._add_hover_effect(self.login_btn, COLORS['accent'], COLORS['accent_hover'])
        
        # Exit button (separate row)
        exit_frame = tk.Frame(self.main_frame, bg=COLORS['bg_primary'])
        exit_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.exit_btn = tk.Button(
            exit_frame,
            text="Exit",
            bg=COLORS['bg_secondary'],
            fg=COLORS['text_secondary'],
            activebackground=COLORS['error'],
            activeforeground=COLORS['text_primary'],
            font=FONTS['button'],
            width=10,
            height=1,
            relief=tk.FLAT,
            cursor='hand2',
            command=self._on_exit
        )
        self.exit_btn.pack()
        self._add_hover_effect(self.exit_btn, COLORS['bg_secondary'], COLORS['error'])
    
    def _create_status_section(self):
        """Create the status display area."""
        # Status frame with border
        status_outer = tk.Frame(
            self.main_frame,
            bg=COLORS['accent'],
            padx=1,
            pady=1
        )
        status_outer.pack(fill=tk.X, pady=(20, 10))
        
        status_frame = tk.Frame(status_outer, bg=COLORS['bg_secondary'])
        status_frame.pack(fill=tk.X)
        
        # Status title
        status_title = tk.Label(
            status_frame,
            text="System Status",
            bg=COLORS['bg_secondary'],
            fg=COLORS['text_primary'],
            font=('Segoe UI', 10, 'bold')
        )
        status_title.pack(anchor=tk.W, padx=10, pady=(10, 5))
        
        # Status content
        self.status_label = tk.Label(
            status_frame,
            text="Initializing...",
            bg=COLORS['bg_secondary'],
            fg=COLORS['text_secondary'],
            font=FONTS['status'],
            justify=tk.LEFT,
            anchor=tk.W
        )
        self.status_label.pack(fill=tk.X, padx=10, pady=(0, 10))
    
    def _create_progress_section(self):
        """Create the progress bar and message area."""
        progress_frame = tk.Frame(self.main_frame, bg=COLORS['bg_primary'])
        progress_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Progress message
        self.progress_label = tk.Label(
            progress_frame,
            text="",
            bg=COLORS['bg_primary'],
            fg=COLORS['text_secondary'],
            font=FONTS['status']
        )
        self.progress_label.pack(anchor=tk.W)
        
        # Progress bar (custom styled)
        self.progress_var = tk.DoubleVar(value=0)
        
        progress_bg = tk.Frame(progress_frame, bg=COLORS['bg_secondary'], height=4)
        progress_bg.pack(fill=tk.X, pady=(5, 0))
        
        self.progress_fill = tk.Frame(progress_bg, bg=COLORS['accent'], height=4, width=0)
        self.progress_fill.place(x=0, y=0, relheight=1)
    
    def _add_hover_effect(self, button, normal_color, hover_color):
        """Add hover effect to a button."""
        def on_enter(e):
            if button['state'] != 'disabled':
                button.configure(bg=hover_color)
        
        def on_leave(e):
            if button['state'] != 'disabled':
                button.configure(bg=normal_color)
        
        button.bind('<Enter>', on_enter)
        button.bind('<Leave>', on_leave)
    
    def _update_status(self):
        """Update the system status display."""
        users = get_registered_users()
        model_available = self.trainer.is_model_available()
        mic_ok, mic_msg = self.recorder.check_microphone()
        
        status_lines = [
            f"👥 Registered Users: {len(users)}",
            f"🎤 Microphone: {'✓ Ready' if mic_ok else '✗ ' + mic_msg}",
            f"🧠 Model: {'✓ Trained' if model_available else '✗ Not trained'}",
            f"🔒 Confidence Threshold: {format_confidence(CONFIDENCE_THRESHOLD)}"
        ]
        
        if users:
            status_lines.append(f"📋 Users: {', '.join(users)}")
        
        self.status_label.configure(text='\n'.join(status_lines))
    
    def _update_progress(self, value, message=""):
        """Update progress bar and message."""
        self.progress_label.configure(text=message)
        self.progress_var.set(value)
        
        # Update progress bar fill width
        total_width = self.main_frame.winfo_width() - 60  # Account for padding
        fill_width = int((value / 100) * total_width)
        self.progress_fill.configure(width=max(0, fill_width))
        
        self.root.update_idletasks()
    
    def _set_processing(self, processing):
        """Enable or disable UI during processing."""
        self.is_processing = processing
        state = 'disabled' if processing else 'normal'
        
        self.register_btn.configure(state=state)
        self.train_btn.configure(state=state)
        self.login_btn.configure(state=state)
        self.username_entry.configure(state=state)
    
    def _on_register(self):
        """Handle user registration."""
        if self.is_processing:
            return
        
        username = self.username_entry.get().strip()
        
        # Validate username
        is_valid, error = validate_username(username)
        if not is_valid:
            messagebox.showerror("Invalid Username", error)
            return
        
        sanitized = sanitize_username(username)
        
        # Check if user exists
        if user_exists(sanitized):
            result = messagebox.askyesno(
                "User Exists",
                f"User '{sanitized}' already exists with "
                f"{count_user_samples(sanitized)} samples.\n\n"
                "Do you want to record additional samples?"
            )
            if not result:
                return
        
        # Confirm recording
        result = messagebox.askyesno(
            "Start Registration",
            f"You will now record {SAMPLES_PER_USER} voice samples.\n\n"
            "Tips for best results:\n"
            "• Speak naturally for 3 seconds per sample\n"
            "• Minimize background noise\n"
            "• Use a consistent speaking voice\n\n"
            "Ready to start?"
        )
        
        if not result:
            return
        
        # Start recording in background thread
        self._set_processing(True)
        
        def record_thread():
            try:
                for i in range(1, SAMPLES_PER_USER + 1):
                    self._update_progress(
                        (i - 1) / SAMPLES_PER_USER * 100,
                        f"Recording sample {i}/{SAMPLES_PER_USER}... Speak now!"
                    )
                    
                    # Small delay before recording
                    time.sleep(0.5)
                    
                    # Update to show recording is active
                    self.root.after(0, lambda i=i: self._update_progress(
                        (i - 1) / SAMPLES_PER_USER * 100,
                        f"🎤 Recording sample {i}/{SAMPLES_PER_USER}... Speak now!"
                    ))
                    
                    success, result_data = self.recorder.record_user_samples(
                        sanitized,
                        callback=lambda s, t, st: None  # Handled above
                    )
                    
                    if success:
                        break  # record_user_samples handles all samples
                
                self._update_progress(100, "Registration complete!")
                
                self.root.after(0, lambda: self._registration_complete(sanitized, True))
                
            except Exception as e:
                self.root.after(0, lambda: self._registration_complete(sanitized, False, str(e)))
        
        thread = threading.Thread(target=record_thread, daemon=True)
        thread.start()
    
    def _registration_complete(self, username, success, error=None):
        """Handle registration completion."""
        self._set_processing(False)
        self._update_progress(0, "")
        self._update_status()
        
        if success:
            samples = count_user_samples(username)
            messagebox.showinfo(
                "Registration Complete",
                f"✓ User '{username}' registered successfully!\n\n"
                f"Voice samples recorded: {samples}\n\n"
                "Next step: Train the model to include this user."
            )
        else:
            messagebox.showerror(
                "Registration Failed",
                f"Failed to register user '{username}'.\n\n"
                f"Error: {error or 'Unknown error'}"
            )
    
    def _on_train(self):
        """Handle model training."""
        if self.is_processing:
            return
        
        # Check requirements
        can_train, message = self.trainer.check_training_requirements()
        
        if not can_train:
            messagebox.showwarning("Cannot Train", message)
            return
        
        users = get_registered_users()
        
        # Confirm training
        result = messagebox.askyesno(
            "Train Model",
            f"Train voice recognition model with {len(users)} users?\n\n"
            f"Users: {', '.join(users)}\n\n"
            "This may take a moment..."
        )
        
        if not result:
            return
        
        self._set_processing(True)
        self._update_progress(10, "Extracting voice features...")
        
        def train_thread():
            try:
                self.root.after(0, lambda: self._update_progress(30, "Training classifier..."))
                
                success, result_data = self.trainer.train()
                
                self.root.after(0, lambda: self._update_progress(90, "Saving model..."))
                time.sleep(0.3)
                
                self.root.after(0, lambda: self._training_complete(success, result_data))
                
            except Exception as e:
                self.root.after(0, lambda: self._training_complete(False, str(e)))
        
        thread = threading.Thread(target=train_thread, daemon=True)
        thread.start()
    
    def _training_complete(self, success, result):
        """Handle training completion."""
        self._set_processing(False)
        self._update_progress(100 if success else 0, "")
        self._update_status()
        
        if success and isinstance(result, dict):
            messagebox.showinfo(
                "Training Complete",
                f"✓ Model trained successfully!\n\n"
                f"Accuracy: {result['accuracy']:.1%}\n"
                f"Users: {result['num_users']}\n"
                f"Samples: {result['num_samples']}\n\n"
                "The system is ready for authentication."
            )
        else:
            error_msg = result if isinstance(result, str) else "Unknown error"
            messagebox.showerror(
                "Training Failed",
                f"Failed to train model.\n\n{error_msg}"
            )
        
        self._update_progress(0, "")
    
    def _on_login(self):
        """Handle voice authentication."""
        if self.is_processing:
            return
        
        username = self.username_entry.get().strip()
        
        # Validate
        is_valid, error = validate_username(username)
        if not is_valid:
            messagebox.showerror("Invalid Username", error)
            return
        
        sanitized = sanitize_username(username)
        
        # Check if user exists
        if not user_exists(sanitized):
            messagebox.showerror(
                "User Not Found",
                f"User '{sanitized}' is not registered.\n\n"
                "Please register first."
            )
            return
        
        # Check if model is available
        if not self.trainer.is_model_available():
            messagebox.showwarning(
                "Model Not Trained",
                "The voice model has not been trained yet.\n\n"
                "Please train the model first."
            )
            return
        
        # Start authentication
        self._set_processing(True)
        self._update_progress(20, "🎤 Speak now for authentication...")
        
        def auth_thread():
            try:
                time.sleep(0.3)  # Brief delay for UI update
                
                self.root.after(0, lambda: self._update_progress(
                    30, "🎤 Recording... Please speak naturally"
                ))
                
                # Perform authentication
                result = self.authenticator.authenticate(sanitized)
                
                self.root.after(0, lambda: self._update_progress(80, "Analyzing voice..."))
                time.sleep(0.3)
                
                self.root.after(0, lambda: self._authentication_complete(result))
                
            except Exception as e:
                self.root.after(0, lambda: self._authentication_complete({
                    'success': False,
                    'message': str(e)
                }))
        
        thread = threading.Thread(target=auth_thread, daemon=True)
        thread.start()
    
    def _authentication_complete(self, result):
        """Handle authentication completion."""
        self._set_processing(False)
        self._update_progress(0, "")
        
        if result['success']:
            # Success - show green themed message
            self._show_auth_result(
                "Access Granted ✓",
                result['message'],
                COLORS['success']
            )
        else:
            # Failure - show red themed message
            self._show_auth_result(
                "Access Denied ✗",
                result['message'],
                COLORS['error']
            )
    
    def _show_auth_result(self, title, message, color):
        """Show authentication result in a styled dialog."""
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.geometry("400x250")
        dialog.resizable(False, False)
        dialog.configure(bg=COLORS['bg_primary'])
        dialog.transient(self.root)
        dialog.grab_set()
        
        # Center on parent
        dialog.update_idletasks()
        x = self.root.winfo_x() + (WINDOW_WIDTH - 400) // 2
        y = self.root.winfo_y() + (WINDOW_HEIGHT - 250) // 2
        dialog.geometry(f"400x250+{x}+{y}")
        
        # Title with icon
        title_label = tk.Label(
            dialog,
            text=title,
            bg=COLORS['bg_primary'],
            fg=color,
            font=('Segoe UI', 18, 'bold')
        )
        title_label.pack(pady=(30, 20))
        
        # Message
        message_label = tk.Label(
            dialog,
            text=message,
            bg=COLORS['bg_primary'],
            fg=COLORS['text_primary'],
            font=FONTS['label'],
            justify=tk.CENTER
        )
        message_label.pack(pady=(0, 30))
        
        # OK button
        ok_btn = tk.Button(
            dialog,
            text="OK",
            bg=color,
            fg=COLORS['text_primary'],
            font=FONTS['button'],
            width=15,
            height=1,
            relief=tk.FLAT,
            cursor='hand2',
            command=dialog.destroy
        )
        ok_btn.pack()
        
        # Bind Enter key
        dialog.bind('<Return>', lambda e: dialog.destroy())
        dialog.bind('<Escape>', lambda e: dialog.destroy())
    
    def _on_exit(self):
        """Handle application exit."""
        if self.is_processing:
            result = messagebox.askyesno(
                "Exit",
                "An operation is in progress.\nAre you sure you want to exit?"
            )
            if not result:
                return
        
        self.root.quit()
        self.root.destroy()


def main():
    """Application entry point."""
    root = tk.Tk()
    
    # Set icon if available
    try:
        # Windows
        root.iconbitmap(default='')
    except Exception:
        pass
    
    app = VoiceAuthApp(root)
    root.protocol("WM_DELETE_WINDOW", app._on_exit)
    root.mainloop()


if __name__ == "__main__":
    main()
