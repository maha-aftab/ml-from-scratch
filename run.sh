#!/bin/bash

# Logistic Regression Project Runner Script
# Quick script to run the complete project

echo "=========================================="
echo "  Running Logistic Regression Project"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found."
    echo "Please run ./setup.sh first"
    exit 1
fi

# Activate virtual environment and run the project
source venv/bin/activate
python run_complete_project.py

echo ""
echo "=========================================="
echo "Project execution completed!"
echo ""
echo "Generated files:"
echo "  • loss_curve.png"
echo "  • decision_boundary.png"
echo "  • Logistic_Regression_Report.pdf"
echo "=========================================="

