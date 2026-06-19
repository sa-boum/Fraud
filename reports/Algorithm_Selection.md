# Algorithm Selection and Justification

Before training our machine learning models, we analyze the characteristics of our candidate algorithms in the context of the credit card fraud detection task.

## 1. Candidate Algorithm Comparison

| Algorithm | How it Works | Key Assumptions | Strengths (IEEE-CIS Context) | Weaknesses (IEEE-CIS Context) |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Predicts the probability of a binary outcome using a logistic (sigmoid) function of a linear combination of features. | • Linearity between log-odds and features<br>• Independence of errors<br>• Little or no multicollinearity | • Extremely fast to train and evaluate<br>• Highly interpretable coefficients<br>• Good baseline model | • Struggles with high-dimensional non-linear interactions<br>• Highly sensitive to missing values and multicollinearity (common in C-features) |
| **Decision Tree** | Recursively splits data into subsets based on feature values that maximize information gain or minimize Gini impurity. | • No assumptions about data distribution or scale | • Handles non-linear relationships and interactions<br>• Handles missing values naturally by splitting them | • Prone to high variance and overfitting<br>• Can create unstable boundaries with minor changes in data |
| **Random Forest** | An ensemble of decision trees trained with bootstrap aggregation (bagging) and random feature selection. | • Independence of individual trees | • Reduces variance and overfitting compared to decision trees<br>• Highly robust to noise and outliers<br>• Provides reliable feature importance rankings | • High memory usage due to storing hundreds of trees<br>• Slower inference time than linear models |
| **LightGBM / HistGradientBoosting** | A gradient boosting framework that uses tree-based learning algorithms, growing trees leaf-wise (best-first) and binning numeric values. | • Assumes sequential tree adjustments can minimize residual errors | • Extremely fast training speeds and low memory usage<br>• Natively handles missing values and categorical data<br>• High accuracy on tabular datasets with complex interactions | • High susceptibility to overfitting if hyperparameters are untuned<br>• Black-box nature (harder to interpret than linear models) |

## 2. Selected Models and Justification

We select the following **three** algorithms for implementation:
1. **Logistic Regression (Linear Baseline)**: Serves as the linear baseline. It is cheap to run, highly interpretable, and tells us if the problem can be solved linearly. We will use a `class_weight='balanced'` setting to address the extreme class imbalance.
2. **Random Forest (Bagging Baseline)**: Selected as our bagging baseline. It provides high robustness to outliers and collinearity, acts as a benchmark tree model, and yields clear, stable feature importances.
3. **HistGradientBoosting / LightGBM (Gradient Boosting Challenger)**: Selected as our champion gradient boosting model. It is optimized for high-dimensional tabular datasets, handles missing values naturally without imputation-bias, and typically yields the highest ROC-AUC on fraud detection datasets by modeling complex, non-linear interactions.

We reject **Support Vector Machines (SVM)** because they have $O(n^3)$ computational complexity, which makes training extremely slow on a dataset of 118,000+ rows and 400+ features. We reject **K-Nearest Neighbors (KNN)** because it struggles with high dimensionality (curse of dimensionality) and is computationally expensive during inference, as it must scan all training data.

## 3. Evaluation Metrics Discussion

Credit card fraud detection is characterized by **extreme class imbalance** (~3.5% fraud). Accuracy is a highly deceptive metric: a naive model that predicts "not fraud" for all transactions yields 96.5% accuracy but is completely useless.

We evaluate our models using the following metrics:
- **ROC-AUC (Receiver Operating Characteristic - Area Under Curve)**: Our primary optimization metric. It measures the model's ability to rank fraudulent transactions higher than normal ones, regardless of the classification threshold.
- **Recall (Sensitivity)**: Critical for business operations, as missing a fraudulent transaction results in direct financial losses (chargebacks). We want high recall to capture as much fraud as possible.
- **Precision**: Measures the ratio of true fraudulent flags out of all flagged transactions. High precision is necessary to prevent customer friction (blocking legitimate users from purchasing).
- **F1-Score**: The harmonic mean of Precision and Recall, providing a single metric that balances the trade-off between missing fraud and blocking legitimate customers.
