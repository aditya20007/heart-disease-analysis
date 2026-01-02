#!/bin/bash

echo "======================================"
echo "🏥 Heart Disease Analysis Setup"
echo "======================================"

# Create directory structure
echo ""
echo "📁 Creating folder structure..."
mkdir -p data outputs

# Check if Python is installed
echo ""
echo "🐍 Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

python_version=$(python3 --version)
echo "✅ Found: $python_version"

# Install dependencies
echo ""
echo "📦 Installing Python dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully!"
else
    echo "❌ Failed to install dependencies."
    exit 1
fi

# Check if data file exists
echo ""
echo "📊 Checking for dataset..."
if [ -f "data/heartdisease.csv" ]; then
    echo "✅ Dataset found!"
else
    echo "⚠️  Dataset not found in data/ folder"
    echo ""
    echo "Please download the dataset:"
    echo "1. Go to: https://www.kaggle.com/datasets/neurocipher/heartdisease"
    echo "2. Download the CSV file"
    echo "3. Place it in the data/ folder as 'heartdisease.csv'"
    echo ""
    read -p "Press Enter to continue once you've added the file..."
fi

echo ""
echo "======================================"
echo "✅ Setup Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Run analysis:  python3 analysis.py"
echo "2. View dashboard: open dashboard.html"
echo ""
echo "Happy analyzing! 🎉"