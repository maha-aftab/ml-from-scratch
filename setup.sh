#!/bin/bash

# Logistic Regression Project Setup Script
# This script sets up the virtual environment and installs dependencies

echo "=========================================="
echo "  Logistic Regression Project Setup"
echo "=========================================="
echo ""

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.7 or higher."
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""
echo "[2/3] Activating virtual environment and installing dependencies..."

# Activate virtual environment and install dependencies
source venv/bin/activate
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi

echo ""
echo "[3/3] Setup complete!"
echo ""
echo "=========================================="
echo "  Ready to run!"
echo "=========================================="
echo ""
echo "To run the complete project:"
echo "  1. Activate the virtual environment:"
echo "     source venv/bin/activate"
echo ""
echo "  2. Run the main script:"
echo "     python run_complete_project.py"
echo ""
echo "Or simply run:"
echo "  ./run.sh"
echo ""
echo "=========================================="

