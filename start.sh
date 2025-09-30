#!/bin/bash
# Startup script for EDA Agent

echo "EDA Agent - Starting Application"
echo "================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "Creating .env file..."
    cp .env.example .env
    echo "Please update the .env file with your OpenAI API key"
fi

# Start the application
echo "Starting Streamlit application..."
streamlit run interface/streamlit_app.py