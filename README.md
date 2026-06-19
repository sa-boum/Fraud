# E-Commerce Fraud Prevention Engine: IEEE-CIS Capstone

This repository contains the end-to-end Machine Learning pipeline developed for the MIG Department (Semester S4) Capstone Project at EHTP.

## Team Members
- Safae EL.HOUARI
- Safaa BOUMOUR

## Problem Description
Online transaction fraud leads to direct chargeback losses and operational overhead. This project implements a machine learning system to predict whether a credit card transaction is fraudulent using transactional and device metadata from the IEEE-CIS Fraud Detection dataset. The model balances fraud prevention (Recall) and checkout friction (Precision).

## Dataset Source
IEEE-CIS Fraud Detection dataset (available on Kaggle).
- Raw transaction table: `train_transaction.csv` / `test_transaction.csv`
- Raw device identity table: `train_identity.csv` / `test_identity.csv`

## Project Structure
- `/data/raw/`: Raw CSV files.
- `/data/processed/`: Merged, downcasted, and sampled datasets, along with the SQLite database.
- `/notebooks/`: Step-by-step Jupyter notebooks for each phase of the project.
- `/src/`: Reusable python modules for ingestion, cleaning, feature engineering, SQL, and model training.
- `/reports/`: Comprehensive report, slides, and executive summary.
- `/models/`: Tuned best-performing model serialized via `joblib`.

## Instructions to Reproduce

### 1. Install Dependencies
Ensure you have Python 3.10+ installed. Install required packages using:
```bash
pip install -r requirements.txt
```

### 2. Execution Order
Execute the pipeline components sequentially from the root directory:
```bash
# Phase 1: Ingest, downcast, and sample raw data
python src/data_ingestion.py

# Phase 2: Audit data, detect outliers, and generate 8 visualizations
python src/data_cleaning.py

# Phase 3: Create engineered features and run selection
python src/feature_engineering.py

# Phase 3: Save final cleaned data to SQLite and run analytical queries
python src/database_manager.py

# Phase 5: Train models, tune HistGradientBoosting, and save best model
python src/model_pipeline.py
```

## Best Model Performance Summary
Our champion model is the **Tuned HistGradientBoosting Classifier**:
- **ROC-AUC**: **0.8872** (Tuned)
- **F1-Score**: **0.4215**
- **Recall (Fraud Captured)**: **78.43%**
- **Precision (Alert Accuracy)**: **29.11%**

The tuned model is saved to `models/best_fraud_model.joblib`.
For more details, see [Final Capstone Report](reports/Capstone_Final_Report.md) and [Model Card](reports/Model_Card.md).
