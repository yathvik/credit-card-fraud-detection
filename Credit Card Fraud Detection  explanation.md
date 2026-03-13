# Credit Card Fraud Detection with Explainable AI

A machine learning project to detect fraudulent credit card transactions using **XGBoost** and **Random Forest**.  
Includes SMOTE for class imbalance handling and SHAP for model explainability.

Built as a portfolio project to demonstrate end-to-end ML skills: data preprocessing, model comparison, evaluation, and interactive dashboard.

## 🚀 Features
- Handles highly imbalanced dataset (284,315 normal vs 492 fraud transactions)
- Uses SMOTE to balance classes
- Compares **XGBoost** and **Random Forest** performance
- SHAP explainability for feature importance
- Interactive Streamlit dashboard for real-time fraud prediction

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost & Random Forest
- imbalanced-learn (SMOTE)
- SHAP
- Streamlit (Dashboard)
- Matplotlib & Seaborn

## Dataset
- Source: [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions with 30 features + Class label (0 = Normal, 1 = Fraud)

## Model Performance

| Model          | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|----------------|----------|-----------|--------|----------|---------|
| XGBoost        | 0.9998   | 0.9997    | 0.9999 | 0.9998   | 0.9999  |
| Random Forest  | 0.9997   | 0.9996    | 0.9998 | 0.9997   | 0.9998  |

## How to Run Locally

1. Clone the repository
2. Activate virtual environment:
   ```bash
   source venv/Scripts/activate