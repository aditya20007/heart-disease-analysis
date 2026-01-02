# 🏥 Heart Disease Data Analysis Project

A comprehensive data analysis project for predicting and understanding heart disease patterns using machine learning and interactive visualizations.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Results](#results)
- [Technologies](#technologies)

## 🎯 Overview

This project analyzes heart disease data to identify key patterns, risk factors, and predictive indicators. It includes:
- Comprehensive statistical analysis
- 6 detailed visualizations
- Machine learning model (Random Forest)
- Interactive web dashboard
- Detailed analysis report

## ✨ Features

### Python Analysis (`analysis.py`)
- **Data Exploration**: Complete statistical overview
- **Data Cleaning**: Handle missing values and duplicates
- **Visualizations**: 
  - Feature distributions
  - Correlation matrix
  - Categorical analysis (age, gender, chest pain)
  - Blood pressure & cholesterol patterns
- **Machine Learning**:
  - Random Forest Classifier
  - 80/20 train-test split
  - Confusion matrix
  - ROC curve with AUC score
  - Feature importance ranking
- **Report Generation**: Comprehensive text report with insights

### Interactive Dashboard (`dashboard.html`)
- Real-time data filtering
- Interactive charts using Chart.js
- Dynamic statistics cards
- Upload custom CSV files
- Responsive design

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download
```bash
# Create project directory
mkdir heart-disease-analysis
cd heart-disease-analysis
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Download Dataset
```bash
# Create data folder
mkdir data

# Download from Kaggle (requires Kaggle API setup)
curl -L -o data/heartdisease.zip \
  https://www.kaggle.com/api/v1/datasets/download/neurocipher/heartdisease

# Unzip
unzip data/heartdisease.zip -d data/
```

**Alternative**: Download manually from [Kaggle](https://www.kaggle.com/datasets/neurocipher/heartdisease) and place in `data/` folder.

## 📖 Usage

### Run Python Analysis
```bash
python analysis.py
```

This will:
1. Load and explore the data
2. Clean and preprocess
3. Generate 6 visualization plots
4. Build and evaluate ML model
5. Create a detailed report

**Output**: All files saved to `outputs/` folder

### View Interactive Dashboard
```bash
# Open in browser
open dashboard.html

# Or double-click dashboard.html file
```

Then:
1. Click "Upload heartdisease.csv"
2. Select the CSV file from `data/` folder
3. Explore interactive charts and filters

## 📁 Project Structure

```
heart-disease-analysis/
│
├── data/
│   └── heartdisease.csv                     # Dataset
│
├── outputs/
│   ├── distributions.png                    # Feature distributions
│   ├── correlation_matrix.png               # Feature correlations
│   ├── categorical_analysis.png             # Disease by categories
│   ├── confusion_matrix.png                 # Model performance
│   ├── roc_curve.png                        # ROC curve
│   ├── feature_importance.png               # Feature rankings
│   └── analysis_report.txt                  # Detailed report
│
├── analysis.py                              # Main analysis script
├── dashboard.html                           # Interactive dashboard
├── requirements.txt                         # Python dependencies
└── README.md                                # This file
```

## 📊 Dataset

**Source**: [Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/neurocipher/heartdisease)

### Features (13 attributes):
1. **age**: Age in years
2. **sex**: Gender (1 = male, 0 = female)
3. **cp**: Chest pain type (0-3)
4. **trestbps**: Resting blood pressure (mm Hg)
5. **chol**: Serum cholesterol (mg/dl)
6. **fbs**: Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
7. **restecg**: Resting ECG results (0-2)
8. **thalach**: Maximum heart rate achieved
9. **exang**: Exercise induced angina (1 = yes, 0 = no)
10. **oldpeak**: ST depression induced by exercise
11. **slope**: Slope of peak exercise ST segment (0-2)
12. **ca**: Number of major vessels colored by fluoroscopy (0-3)
13. **thal**: Thalassemia (0-3)

### Target Variable:
- **target**: Heart disease diagnosis (1 = disease, 0 = no disease)

## 📈 Results

### Model Performance
- **Algorithm**: Random Forest Classifier (100 trees)
- **Accuracy**: ~85% (typical)
- **ROC AUC**: ~0.90 (typical)

### Key Findings
1. **Age**: Strong correlation with heart disease (increases after 50)
2. **Gender**: Males have higher disease prevalence
3. **Chest Pain**: Type 0 (typical angina) strongly indicates disease
4. **Max Heart Rate**: Lower values associated with disease
5. **Cholesterol**: Elevated levels increase risk

### Top 5 Predictive Features
1. Chest pain type (cp)
2. Maximum heart rate (thalach)
3. Number of major vessels (ca)
4. ST depression (oldpeak)
5. Thalassemia (thal)

## 🛠️ Technologies

### Python Libraries
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib**: Static visualizations
- **seaborn**: Statistical data visualization
- **scikit-learn**: Machine learning models

### Web Technologies
- **HTML5/CSS3**: Dashboard structure and styling
- **JavaScript**: Interactive functionality
- **Chart.js**: Interactive charts
- **Papa Parse**: CSV parsing in browser

## 📝 Example Output

After running `analysis.py`:

```
==============================================================
🏥 HEART DISEASE DATA ANALYSIS
==============================================================

📂 Loading data...
✅ Loaded 303 records with 14 features

==============================================================
📊 DATA EXPLORATION
==============================================================
...

==============================================================
✅ ANALYSIS COMPLETE!
==============================================================

📁 Generated Files:
   📊 outputs/distributions.png
   🔗 outputs/correlation_matrix.png
   📈 outputs/categorical_analysis.png
   🎯 outputs/confusion_matrix.png
   📉 outputs/roc_curve.png
   ⭐ outputs/feature_importance.png
   📄 outputs/analysis_report.txt
```

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements!

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Dataset: Kaggle Heart Disease Dataset
- Libraries: pandas, scikit-learn, matplotlib, seaborn
- Inspiration: UCI Machine Learning Repository

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Happy Analyzing! 🎉**