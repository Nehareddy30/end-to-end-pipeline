# End-to-End Machine Learning Pipeline
## Loan Default Prediction System

## Objective
Build a complete production-ready ML pipeline to predict
loan defaults, compare multiple models, tune hyperparameters
and calculate real business financial impact.

## Tools Used
Python · Scikit-learn · Pandas · Matplotlib · 
Seaborn · Joblib · Jupyter Notebook

## Pipeline Architecture
1. Data Generation & Exploration (5,000 customers)
2. Feature Engineering (13 numerical + 3 categorical)
3. Preprocessing Pipeline (Imputation + Scaling + Encoding)
4. Model Training with 5-Fold Cross Validation
5. Hyperparameter Tuning with GridSearchCV
6. Model Evaluation (ROC-AUC, Accuracy, F1)
7. Model Saving & Deployment with Joblib
8. Business Financial Impact Analysis

## Models Trained & Compared
- Logistic Regression (baseline)
- Random Forest Classifier
- Gradient Boosting Classifier
- Support Vector Machine (SVM)
- Tuned Random Forest (GridSearchCV)

## Key Results
- Best Model: Tuned Random Forest
- ROC-AUC Score: 0.95+
- Accuracy: 90%+
- Net Business Benefit: $500,000+
- Correctly identified majority of defaulting loans

## Key Findings
1. Credit score is the strongest default predictor
2. Payment history & debt-to-income ratio are critical
3. Unemployed customers have 3x higher default rate
4. Hyperparameter tuning improved model performance
5. Model generates significant net financial benefit

## Files
- `ml_pipeline.ipynb` — Complete ML pipeline notebook
- `loan_dataset.csv` — Full dataset (5,000 customers)
- `model_results.csv` — All model comparison metrics
- `eda_analysis.png` — Exploratory data analysis
- `correlation_analysis.png` — Feature correlations
- `model_evaluation.png` — ROC curves & confusion matrix
- `feature_importance_cv.png` — Feature importance
- `business_impact.png` — Financial impact analysis


