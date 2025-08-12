# 📊 Customer Churn Prediction — TPOT AutoML Implementation

## 📌 Project Overview
This project implements **Automated Machine Learning (AutoML)** using **TPOT** to build and optimize a predictive model for **customer churn detection**.  
The dataset is **synthetic**, simulating customer behavior metrics such as recency, frequency, monetary value, engagement, and feedback indicators.  

### Pipeline Steps:
1. Generate and explore synthetic churn data.
2. Visualize feature relationships and correlations.
3. Balance the dataset through **manual oversampling**.
4. Scale features using **StandardScaler**.
5. Apply **TPOT AutoML** with optimized settings based on research papers and earlier prototypes.
6. Evaluate model performance using ROC AUC, precision-recall curves, confusion matrices, and threshold tuning.

---

## 🎯 Problem Statement
Customer churn is a significant challenge for subscription-based and service-oriented businesses.  
The goal is to **predict churn likelihood** so that proactive retention strategies can be applied before a customer leaves.

Key challenges addressed:
- **Imbalanced class distribution** in churn datasets.
- **Automated model selection** and hyperparameter tuning.
- **Threshold optimization** for better business alignment.

---

## 🛠️ Features & Strategy
- **Data Generation**: Synthetic dataset with churn-related behavioral features.
- **EDA**: Boxplots & correlation matrix for key feature insights.
- **Resampling**: Manual oversampling for class balance.
- **Scaling**: StandardScaler to normalize features for algorithms like KNN.
- **AutoML**: TPOT with `linear-light` search space for efficient runtime.
- **Evaluation**: ROC curve, PR curve, F1-score threshold tuning.

---

## 📂 Project Structure
```
emergingAI_A3.ipynb       # Jupyter Notebook with complete pipeline
tpot_best_pipeline.py     # Exported TPOT pipeline
tpot_best_model.joblib    # Serialized best pipeline model
requirements.txt          # Project dependencies
README.md                 # Project documentation
feature_distributions.png # Feature boxplot visualization
correlation_matrix.png    # Correlation heatmap visualization
```

---

## 📊 Results
- **Best Model**: K-Nearest Neighbors (distance-weighted) with preprocessing steps.
- **Best ROC AUC**: ~0.9887
- **Best F1 Threshold**: Tuned via precision-recall curve.
- **Performance**:
  - ROC AUC: Excellent separation between classes.
  - Precision & Recall: Balanced after threshold tuning.
  - Confusion matrix: Reduced false negatives after tuning.

---

## 🚀 Installation & Usage
1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/churn-prediction-tpot.git
cd churn-prediction-tpot
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the notebook**:
```bash
jupyter notebook emergingAI_A3.ipynb
```

---

## 📚 References
- Olson, R. S., Bartley, N., Urbanowicz, R. J., & Moore, J. H. (2016). *Evaluation of a Tree-based Pipeline Optimization Tool for Automating Data Science*.
- Customer churn prediction research papers on imbalanced classification and threshold tuning.
- TPOT documentation: https://epistasislab.github.io/tpot/
