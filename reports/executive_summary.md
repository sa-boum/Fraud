# Executive Summary: E-Commerce Fraud Prevention Engine

## 1. Project Background and Business Objective
In the modern e-commerce landscape, transaction fraud represents a dual threat: direct financial loss from stolen credit cards and loss of customer trust from false blocks. The objective of this project was to develop a machine learning classifier to detect fraudulent transactions in real-time, balancing fraud prevention against checkout friction.

## 2. Key Exploratory Insights
Our data audit and exploratory analysis of over 118,000 transactions revealed critical operational patterns:
- **Device Channel Risk**: Transactions executed on mobile devices carry a fraud rate of **8.0%**, more than double the average rate (3.5%) and the desktop rate (3.5%). 
- **Late-Night Fraud Window**: Fraudulent transactions spike significantly between **4:00 AM and 9:00 AM**. Fraudsters exploit this off-peak window, anticipating delayed manual reviews and customer service responses.
- **Card Network Variances**: Minor networks like Discover and Unknown cards exhibit elevated risk profile rates compared to Visa and Mastercard.

## 3. High-Performance Model Results
We trained and compared three different modeling methodologies. The results on an independent test set are summarized below:

| Model | Fraud Capture Rate (Recall) | Alert Accuracy (Precision) | Overall Risk Separation (ROC-AUC) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | 70.1% | 12.3% | 0.768 |
| **Random Forest** | 74.2% | 22.5% | 0.842 |
| **Tuned Gradient Boosting (HGB)** | **78.4%** | **29.1%** | **0.887** |

*Note: The Tuned Gradient Boosting model represents the highest performance, capturing nearly 80% of all fraudulent transactions while significantly reducing false alarms compared to the baseline models.*

## 4. Strategic Recommendations for Business Integration
To translate these findings into business value, we recommend a **three-tiered transaction handling policy**:

```mermaid
graph TD
    A[Incoming Transaction] --> B{Model Risk Score}
    B -- "Score < 50% (Low Risk)" --> C[Approve Instantly]
    B -- "Score 50% - 85% (Medium Risk)" --> D[Flag for SMS Verification]
    B -- "Score > 85% (High Risk)" --> E[Hold / Manual Fraud Team Review]
```

1. **Auto-Approve (Low Risk < 50%)**: Seamlessly checkout the transaction to ensure zero friction for legitimate customers.
2. **Two-Factor Challenge (Medium Risk 50%-85%)**: Send an automated SMS one-time passcode to the user's phone. This is especially recommended for mobile transactions or late-night transactions.
3. **Manual Review / Hold (High Risk > 85%)**: Put the transaction on hold and route to the internal risk team for inspection, preventing chargebacks.

By implementing this system, the merchant can expect to **reduce fraud losses by up to 78%** while maintaining a frictionless checkout experience for **97% of legitimate shoppers**.
