@echo off
REM Batch file to set up and run the ML Pipeline application

:: Kill any existing Streamlit processes
taskkill /f /im streamlit.exe >nul 2>&1

echo ============================================
echo  ML Pipeline Application Setup and Launcher
echo ============================================

echo [1/4] Checking Python installation...
python --version
if %ERRORLEVEL% NEQ 0 (
    echo Error: Python is not found in PATH.
    echo Please install Python from https://www.python.org/downloads/
    echo Make sure to check 'Add Python to PATH' during installation.
    pause
    exit /b 1
)

echo [2/4] Setting up virtual environment...
if exist "venv\Scripts\activate" (
    echo Virtual environment already exists. Using existing...
) else (
    echo Creating new virtual environment...
    python -m venv venv
    if %ERRORLEVEL% NEQ 0 (
        echo Error: Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call venv\Scripts\activate
if %ERRORLEVEL% NEQ 0 (
    echo Error: Failed to activate virtual environment.
    pause
    exit /b 1
)

echo [3/4] Installing required packages...
python -m pip install --upgrade pip setuptools wheel
if %ERRORLEVEL% NEQ 0 (
    echo Error: Failed to upgrade pip and setuptools
    pause
    exit /b 1
)

echo Installing package in development mode...
python -m pip install -e .
if %ERRORLEVEL% NEQ 0 (
    echo Error: Failed to install package in development mode
    pause
    exit /b 1
)

echo [4/4] Starting ML Pipeline Dashboard...
start http://localhost:8501

:: Set environment variable to prevent multiple instances
set STREAMLIT_SERVER_PORT=8501
set STREAMLIT_SERVER_ADDRESS=127.0.0.1
set STREAMLIT_SERVER_HEADLESS=true

:: Run Streamlit in a single process
python -m streamlit run app.py --server.port=8501 --server.address=127.0.0.1 --server.headless=true --server.enableCORS=false --server.enableXsrfProtection=false

pause
