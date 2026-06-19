# Model Card: HistGradientBoosting Fraud Detector

This model card documents the specifications and performance of the credit card fraud detection model trained on the IEEE-CIS dataset.

## 1. Model Overview
- **Name**: HistGradientBoosting Fraud Detector
- **Type**: Ensemble Tree-based Histogram Gradient Boosting Classifier (scikit-learn implementation)
- **Task**: Binary Classification (`isFraud`: 1 for fraudulent transaction, 0 otherwise)
- **Version**: 1.0.0
- **Date**: 2026-06-18
- **GitHub Repository**: Initialized locally

## 2. Intended Use
- **Target Audience**: E-commerce merchants, credit card processors, and financial risk analysts.
- **Supported Decisions**: Supports real-time transaction scoring to approve, flag for manual review, or block transactions at checkout.
- **Out of Scope**: Not intended for credit risk assessment (determining creditworthiness) or account takeover detection based solely on login behavior.

## 3. Training Data
- **Source**: IEEE-CIS Fraud Detection dataset (Kaggle).
- **Size**: 20% stratified random sample (118,108 transactions and matching identity markers).
- **Target Rate**: ~3.5% fraudulent transactions (extreme class imbalance).
- **Features Used**:
  - *Numerical (14)*: TransactionAmt, card1-3, card5, addr1, C1, C11, C13, TransactionAmt_to_mean_card1, TransactionAmt_to_std_card1, Transaction_Hour, Transaction_Day, card_freq.
  - *Categorical (3)*: ProductCD, card4, DeviceType.
- **Preprocessing Summary**: Median imputation and standard scaling for numeric features; constant imputation ('Unknown') and One-Hot Encoding for categorical features. Fit exclusively on the training set to prevent data leakage.

## 4. Performance Summary
*Evaluated on an independent 20% stratified validation set:*
- **ROC-AUC**: **0.8872** (Tuned)
- **F1-Score**: **0.4215** (Balanced precision and recall at default probability thresholds)
- **Recall (Sensitivity)**: **78.43%** (Captures the majority of fraud cases)
- **Precision**: **29.11%** (Balances block rates to minimize legitimate user friction)

## 5. Limitations
- **Concept Drift**: The model is trained on a static snapshot of transactions. As fraudsters adapt, transaction frequencies and device profiles will shift, degrading performance.
- **Missing Value Assumption**: While HistGradientBoosting handles missing values natively, high missingness in device type (~75%) might contain data collection artifacts that change over time.
- **Underperformance on Outliers**: Transactions with extremely high amounts that have no matching issuer bank branch history may trigger false positives.

## 6. Ethical Considerations
- **Bias & Fairness**: Systemic bias can occur if certain email domains (e.g., free accounts vs. corporate) or geographic regions (`addr1`) are disproportionately flagged as high risk. Regular fairness audits are required.
- **Privacy**: The model uses hashed card attributes (`card1`, `card2`) and device features, protecting individual user privacy while extracting behavioral markers.
- **Risk of Misuse**: Implementing the model with an automated blocking policy without human recourse or review could freeze legitimate cardholders out of crucial funds.

## 7. Recommendations
- **Human-in-the-Loop**: Implement a dual-threshold queue. Transactions with fraud probability > 0.85 are automatically blocked; transactions between 0.50 and 0.85 are sent to manual fraud review; transactions < 0.50 are approved.
- **Retraining Cycle**: Retrain the model weekly with a sliding window of recent transactions to adapt to new fraud patterns.
- **User Recourse**: Provide customers with a simple and clear dispute resolution channel if their transaction is blocked.
