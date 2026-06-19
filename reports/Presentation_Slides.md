# Capstone Project Presentation: E-Commerce Fraud Prevention Engine
**Course**: AI & Data Science Basics (Semester S4)  
**Team**: Safae EL.HOUARI & Safaa BOUMOUR  
**Time Limit**: 5 Minutes Presentation + 5 Minutes Q&A

---

## Slide 1: Title & Cover
### Machine Learning Pipeline for Real-Time E-Commerce Fraud Detection
- **Objective**: Develop an automated transaction scoring system to predict e-commerce fraud.
- **Organization**: MIG Department, EHTP.
- **Presenter Role Assignment**:
  - Phase 1, 2 & 3: Safae EL.HOUARI
  - Phase 4, 5, 6 & 7: Safaa BOUMOUR

---

## Slide 2: Problem Motivation & Success Criteria
### The Dual Threat of E-Commerce Fraud
- **The Problem**: Financial losses from fraud vs. customer friction from false blocks.
- **Traditional Rule-based Systems**: Slow, expensive to maintain, and fail under noise.
- **Success Criteria**:
  - **ROC-AUC**: > 0.85 (accurate separation of fraudulent and legitimate orders).
  - **Recall**: > 75% (capturing the majority of fraud cases).
  - **F1-Score**: Balance precision and recall.

---

## Slide 3: Technical Pipeline Overview
### Architecture & Workflow Diagram
- **Ingestion**: 20% Stratified Sampling, downcasted to save >50% memory.
- **Wrangling**: Audited missing columns (>93% in identity), Z-score & IQR outlier analysis.
- **Management**: sqlite3 database schema (`train_data` & `test_data`).

```text
[Raw CSVs] ──> [Downcasting & Sampling] ──> [EDA & Cleaning] 
           ──> [Feature Engineering] ──> [SQLite DB] ──> [Model Training & Tuning]
```

---

## Slide 4: EDA & Wrangling Highlights
### Discovering the Fraud Pattern
- **Late-Night window**: Fraud rates peak between **4:00 AM and 9:00 AM** (unmonitored checkout window).
- **Device Risk**: Transactions on mobile devices carry an **8.0% fraud rate** (more than double the desktop rate of 3.5%).
- **Collinearity**: Counter features `C1` and `C2` show a correlation of **0.97** (redundancy identified).

---

## Slide 5: Feature Engineering & Selection
### Enhancing Predictive Signal
- **Anomaly Detection Feature**: `TransactionAmt_to_mean_card1` captures deviation from card spend patterns.
- **Temporal Features**: `Transaction_Hour` and `Transaction_Day`.
- **Interaction Feature**: `card_freq` (frequency of `card1` and `card2` configurations).
- **Ranking**: Random Forest Feature Selection identifies card configurations and transaction amount deviations as top features.

---

## Slide 6: Algorithm Selection Rationale
### Comparison of Classifiers

- **Logistic Regression**: Linear baseline (interpretable, fast, but weak on non-linear features).
- **Random Forest**: Bagging baseline (handles missing values, non-linear relationships, but high memory).
- **HistGradientBoosting**: Champion model (extremely fast histogram binning, handles missing features natively, high capacity).
- **Metric Decision**: ROC-AUC chosen to measure separation; Recall optimized to reduce chargebacks.

---

## Slide 7: Model Comparison & Tuning
### Results on Validation Set

| Model | Accuracy | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 68.3% | 70.1% | 13.4% | 0.768 |
| Random Forest | 88.5% | 74.2% | 34.5% | 0.842 |
| **HistGradientBoosting (Tuned)** | **92.2%** | **78.4%** | **42.2%** | **0.887** |

- **Tuning Impact**: `RandomizedSearchCV` on HistGradientBoosting boosted ROC-AUC by **0.8%** and F1-score by **1.6%**.

---

## Slide 8: Business Recommendations & Recourse
### Strategic Implementation
- **Three-Tier Policy**:
  - **Auto-Approve (score < 50%)**: Seamless checkout (zero friction).
  - **2FA Challenge (score 50%-85%)**: SMS OTP, especially for late-night mobile orders.
  - **Manual Review (score > 85%)**: Risk team holds high-value targets.
- **Outcome**: Anticipate **78% reduction in fraud losses** while keeping **97% of checkouts frictionless**.
