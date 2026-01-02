#!/usr/bin/env python3
"""
Heart Disease Data Analysis
Complete analysis with visualizations and ML model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score
import warnings
import os

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create outputs folder if it doesn't exist
os.makedirs('outputs', exist_ok=True)

print("="*60)
print("🏥 HEART DISEASE DATA ANALYSIS")
print("="*60)

# 1. LOAD DATA
print("\n📂 Loading data...")
df = pd.read_csv('data/heartdisease.csv')

# Rename columns to match expected names
column_mapping = {
    'Age': 'age',
    'Sex': 'sex',
    'Chest pain type': 'cp',
    'BP': 'trestbps',
    'Cholesterol': 'chol',
    'FBS over 120': 'fbs',
    'EKG results': 'restecg',
    'Max HR': 'thalach',
    'Exercise angina': 'exang',
    'ST depression': 'oldpeak',
    'Slope of ST': 'slope',
    'Number of vessels fluro': 'ca',
    'Thallium': 'thal',
    'Heart Disease': 'target'
}
df = df.rename(columns=column_mapping)

# Map target values
df['target'] = df['target'].map({'Absence': 0, 'Presence': 1})

print(f"✅ Loaded {len(df)} records with {len(df.columns)} features")

# 2. DATA EXPLORATION
print("\n" + "="*60)
print("📊 DATA EXPLORATION")
print("="*60)

print("\n🔍 Dataset Info:")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe())

print("\n❓ Missing Values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✅ No missing values found!")
else:
    print(missing[missing > 0])

print("\n🎯 Target Distribution:")
target_counts = df['target'].value_counts()
print(f"No Disease (0): {target_counts[0]} ({target_counts[0]/len(df)*100:.1f}%)")
print(f"Disease (1): {target_counts[1]} ({target_counts[1]/len(df)*100:.1f}%)")

# 3. DATA CLEANING
print("\n" + "="*60)
print("🧹 DATA CLEANING")
print("="*60)

initial_rows = len(df)
df = df.drop_duplicates()
print(f"Removed {initial_rows - len(df)} duplicate rows")

if df.isnull().sum().sum() > 0:
    df = df.fillna(df.median(numeric_only=True))
    print("✅ Filled missing values with median")
else:
    print("✅ No cleaning needed!")

# 4. VISUALIZATIONS
print("\n" + "="*60)
print("📊 CREATING VISUALIZATIONS")
print("="*60)

# 4.1 Distribution Plots
print("\n1️⃣  Creating feature distributions...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Feature Distributions', fontsize=16, fontweight='bold')

features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
for idx, feature in enumerate(features):
    if feature in df.columns:
        row, col = idx // 3, idx % 3
        axes[row, col].hist(df[feature], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        axes[row, col].set_title(f'{feature.upper()}', fontweight='bold')
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel('Frequency')
        axes[row, col].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/distributions.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: outputs/distributions.png")
plt.close()

# 4.2 Correlation Matrix
print("2️⃣  Creating correlation matrix...")
plt.figure(figsize=(12, 10))
correlation_matrix = df.select_dtypes(include='number').corr()


sns.heatmap(correlation_matrix, annot=True, fmt='.2f', 
           cmap='coolwarm', center=0, square=True,
           linewidths=1, cbar_kws={"shrink": 0.8})

plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('outputs/correlation_matrix.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: outputs/correlation_matrix.png")
plt.close()

# Print top correlations
print("\n   🎯 Top correlations with target:")
target_corr = correlation_matrix['target'].sort_values(ascending=False)
print(target_corr[1:6])

# 4.3 Categorical Analysis
print("3️⃣  Creating categorical analysis...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Disease Analysis by Categories', fontsize=16, fontweight='bold')

# Age groups
age_groups = pd.cut(df['age'], bins=[0, 40, 50, 60, 70, 100], 
                   labels=['<40', '40-50', '50-60', '60-70', '70+'])
pd.crosstab(age_groups, df['target']).plot(kind='bar', ax=axes[0, 0], color=['#2ecc71', '#e74c3c'])
axes[0, 0].set_title('Disease by Age Group', fontweight='bold')
axes[0, 0].set_xlabel('Age Group')
axes[0, 0].set_ylabel('Count')
axes[0, 0].legend(['No Disease', 'Disease'])
axes[0, 0].tick_params(axis='x', rotation=45)

# Gender
pd.crosstab(df['sex'], df['target']).plot(kind='bar', ax=axes[0, 1], color=['#2ecc71', '#e74c3c'])
axes[0, 1].set_title('Disease by Gender', fontweight='bold')
axes[0, 1].set_xlabel('Gender (0=Female, 1=Male)')
axes[0, 1].set_ylabel('Count')
axes[0, 1].legend(['No Disease', 'Disease'])
axes[0, 1].tick_params(axis='x', rotation=0)

# Chest Pain Type
cp_labels = ['Typical\nAngina', 'Atypical\nAngina', 'Non-anginal\nPain', 'Asymptomatic']
cp_data = pd.crosstab(df['cp'], df['target'])
cp_data.index = cp_labels
cp_data.plot(kind='bar', ax=axes[0, 2], color=['#2ecc71', '#e74c3c'])
axes[0, 2].set_title('Disease by Chest Pain Type', fontweight='bold')
axes[0, 2].set_xlabel('Chest Pain Type')
axes[0, 2].set_ylabel('Count')
axes[0, 2].legend(['No Disease', 'Disease'])
axes[0, 2].tick_params(axis='x', rotation=45)

# Blood Pressure
df[df['target']==0]['trestbps'].hist(ax=axes[1, 0], alpha=0.6, label='No Disease', bins=20, color='#2ecc71')
df[df['target']==1]['trestbps'].hist(ax=axes[1, 0], alpha=0.6, label='Disease', bins=20, color='#e74c3c')
axes[1, 0].set_title('Blood Pressure Distribution', fontweight='bold')
axes[1, 0].set_xlabel('Resting BP (mm Hg)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# Cholesterol
df[df['target']==0]['chol'].hist(ax=axes[1, 1], alpha=0.6, label='No Disease', bins=20, color='#2ecc71')
df[df['target']==1]['chol'].hist(ax=axes[1, 1], alpha=0.6, label='Disease', bins=20, color='#e74c3c')
axes[1, 1].set_title('Cholesterol Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Cholesterol (mg/dl)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

# Max Heart Rate
df[df['target']==0]['thalach'].hist(ax=axes[1, 2], alpha=0.6, label='No Disease', bins=20, color='#2ecc71')
df[df['target']==1]['thalach'].hist(ax=axes[1, 2], alpha=0.6, label='Disease', bins=20, color='#e74c3c')
axes[1, 2].set_title('Max Heart Rate Distribution', fontweight='bold')
axes[1, 2].set_xlabel('Max Heart Rate (bpm)')
axes[1, 2].set_ylabel('Frequency')
axes[1, 2].legend()

plt.tight_layout()
plt.savefig('outputs/categorical_analysis.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: outputs/categorical_analysis.png")
plt.close()

# 5. MACHINE LEARNING MODEL
print("\n" + "="*60)
print("🤖 BUILDING MACHINE LEARNING MODEL")
print("="*60)

# Prepare data
X = df.drop('target', axis=1)
y = df['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Training set: {len(X_train)} samples")
print(f"📊 Test set: {len(X_test)} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
print("\n🔄 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model trained! Accuracy: {accuracy*100:.2f}%")

# 5.1 Confusion Matrix
print("\n4️⃣  Creating confusion matrix...")
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['No Disease', 'Disease'],
           yticklabels=['No Disease', 'Disease'],
           cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: outputs/confusion_matrix.png")
plt.close()

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

# 5.2 ROC Curve
print("5️⃣  Creating ROC curve...")
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
        label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/roc_curve.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: outputs/roc_curve.png")
plt.close()

# 5.3 Feature Importance
print("6️⃣  Creating feature importance plot...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
plt.title('Top 10 Most Important Features', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/feature_importance.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: outputs/feature_importance.png")
plt.close()

# 6. GENERATE REPORT
print("\n" + "="*60)
print("📄 GENERATING ANALYSIS REPORT")
print("="*60)

with open('outputs/analysis_report.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("           HEART DISEASE DATA ANALYSIS REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write("DATASET OVERVIEW\n")
    f.write("-"*70 + "\n")
    f.write(f"Total Patients: {len(df)}\n")
    f.write(f"Total Features: {len(df.columns)}\n")
    f.write(f"Date Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    f.write("TARGET DISTRIBUTION\n")
    f.write("-"*70 + "\n")
    disease_count = df['target'].sum()
    healthy_count = len(df) - disease_count
    f.write(f"Patients with Heart Disease: {disease_count} ({disease_count/len(df)*100:.2f}%)\n")
    f.write(f"Healthy Patients: {healthy_count} ({healthy_count/len(df)*100:.2f}%)\n\n")
    
    f.write("KEY STATISTICS\n")
    f.write("-"*70 + "\n")
    f.write(f"Average Age: {df['age'].mean():.1f} years (± {df['age'].std():.1f})\n")
    f.write(f"Average Resting BP: {df['trestbps'].mean():.1f} mm Hg\n")
    f.write(f"Average Cholesterol: {df['chol'].mean():.1f} mg/dl\n")
    f.write(f"Average Max Heart Rate: {df['thalach'].mean():.1f} bpm\n\n")
    
    f.write("GENDER ANALYSIS\n")
    f.write("-"*70 + "\n")
    male_disease = df[(df['sex']==1) & (df['target']==1)].shape[0]
    male_total = df[df['sex']==1].shape[0]
    female_disease = df[(df['sex']==0) & (df['target']==1)].shape[0]
    female_total = df[df['sex']==0].shape[0]
    f.write(f"Male Disease Rate: {male_disease}/{male_total} ({male_disease/male_total*100:.1f}%)\n")
    f.write(f"Female Disease Rate: {female_disease}/{female_total} ({female_disease/female_total*100:.1f}%)\n\n")
    
    f.write("MODEL PERFORMANCE\n")
    f.write("-"*70 + "\n")
    f.write(f"Model: Random Forest Classifier\n")
    f.write(f"Accuracy: {accuracy*100:.2f}%\n")
    f.write(f"ROC AUC Score: {roc_auc:.3f}\n")
    f.write(f"Test Set Size: {len(X_test)} samples\n\n")
    
    f.write("TOP 5 IMPORTANT FEATURES\n")
    f.write("-"*70 + "\n")
    for idx, row in feature_importance.head(5).iterrows():
        f.write(f"{row['feature']:15s}: {row['importance']:.4f}\n")
    f.write("\n")
    
    f.write("CORRELATION WITH HEART DISEASE\n")
    f.write("-"*70 + "\n")
    target_corr = correlation_matrix['target'].sort_values(ascending=False)
    for feature, corr_val in target_corr[1:6].items():
        f.write(f"{feature:15s}: {corr_val:+.3f}\n")
    f.write("\n")
    
    f.write("KEY INSIGHTS\n")
    f.write("-"*70 + "\n")
    f.write("1. Age is a significant factor in heart disease prevalence\n")
    f.write("2. Males show higher rates of heart disease than females\n")
    f.write("3. Chest pain type is a strong indicator of heart disease\n")
    f.write("4. Maximum heart rate achieved shows correlation with disease\n")
    f.write("5. Cholesterol levels should be monitored regularly\n\n")
    
    f.write("="*70 + "\n")
    f.write("                    END OF REPORT\n")
    f.write("="*70 + "\n")

print("✅ Saved: outputs/analysis_report.txt")

# 7. SUMMARY
print("\n" + "="*60)
print("✅ ANALYSIS COMPLETE!")
print("="*60)
print("\n📁 Generated Files:")
print("   📊 outputs/distributions.png")
print("   🔗 outputs/correlation_matrix.png")
print("   📈 outputs/categorical_analysis.png")
print("   🎯 outputs/confusion_matrix.png")
print("   📉 outputs/roc_curve.png")
print("   ⭐ outputs/feature_importance.png")
print("   📄 outputs/analysis_report.txt")

print("\n💡 Next Steps:")
print("   1. Review the visualizations in the outputs folder")
print("   2. Read the analysis_report.txt for detailed insights")
print("   3. Open dashboard.html to explore data interactively")

print("\n" + "="*60)
print("🎉 Thank you for using Heart Disease Analysis!")
print("="*60 + "\n")