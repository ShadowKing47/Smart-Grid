#!/usr/bin/env python3
"""
Run the Streamlit application.

This script provides a convenient way to start the Streamlit app from the project root.
"""
import os
import sys
import subprocess
from pathlib import Path

def main():
    """Run the Streamlit application."""
    # Get the absolute path to the app.py file
    app_path = Path(__file__).parent / "streamlit_app" / "app.py"
    
    if not app_path.exists():
        print(f"Error: Could not find {app_path}")
        sys.exit(1)
    
    # Set the working directory to the project root
    os.chdir(Path(__file__).parent)
    
    # Run the Streamlit app
    cmd = ["streamlit", "run", str(app_path)]
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
