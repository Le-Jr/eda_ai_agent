@echo off
REM Startup script for EDA Agent (Windows)

echo EDA Agent - Starting Application
echo ================================

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Install requirements
echo Installing requirements...
pip install -r requirements.txt

REM Create .env file if it doesn't exist
if not exist ".env" (
    echo Creating .env file...
    copy .env.example .env
    echo Please update the .env file with your OpenAI API key
)

REM Start the application
echo Starting Streamlit application...
streamlit run interface/streamlit_app.py

pause