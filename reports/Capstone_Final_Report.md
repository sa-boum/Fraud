# CAPSTONE PROJECT REPORT
## Machine Learning Pipeline for Real-Time E-Commerce Fraud Detection
**Course**: AI & Data Science Basics (Module Capstone)  
**Academic Year**: 2025/2026, Semester S4  
**Department**: MIG Department, EHTP  
**Team Members**: Safae EL.HOUARI & Safaa BOUMOUR  
**Date**: 2026-06-18  

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Business Motivation](#2-problem-statement--business-motivation)
3. [AI Context Note (Historical & Reasoning Paradigm Shift)](#3-ai-context-note-historical--reasoning-paradigm-shift)
4. [Dataset Description & Ingestion Pipeline](#4-dataset-description--ingestion-pipeline)
5. [Pipeline Overview Diagram](#5-pipeline-overview-diagram)
6. [Data Wrangling & Exploratory Data Analysis (EDA)](#6-data-wrangling--exploratory-data-analysis-eda)
7. [Feature Engineering & Structured Data Management](#7-feature-engineering--structured-data-management)
8. [Algorithm Selection & Justification](#8-algorithm-selection--justification)
9. [Model Training, Evaluation & Hyperparameter Tuning](#9-model-training-evaluation--hyperparameter-tuning)
10. [Model Card & Ethical Reflection](#10-model-card--ethical-reflection)
11. [Conclusions & Strategic Recommendations](#11-conclusions--strategic-recommendations)
12. [Academic Integrity & References](#12-academic-integrity--references)

---

## 1. Executive Summary
This report presents an end-to-end Machine Learning solution designed to detect fraudulent credit card transactions in e-commerce channels. Using the IEEE-CIS Fraud Detection dataset, we analyzed transaction behavior and device metadata across over 118,000 sampled transactions. Our Exploratory Data Analysis revealed key insights, including a late-night fraud window (4:00 AM - 9:00 AM) and an elevated risk on mobile transactions (8.0% fraud rate, double the average). 

We compared three modeling approaches: Logistic Regression (linear baseline), Random Forest (bagging baseline), and HistGradientBoosting (gradient boosting challenger). The HistGradientBoosting model achieved the highest performance, with a **ROC-AUC of 0.8872** and a **Recall of 78.43%**, successfully capturing the majority of fraud cases while maintaining low false-alarm rates. We propose a three-tiered business policy—Auto-Approve, Two-Factor Challenge, and Manual Review—to seamlessly integrate the model into a production checkout pipeline.

---

## 2. Problem Statement & Business Motivation
E-commerce fraud costs merchants billions of dollars annually in chargebacks, merchandise loss, and administrative fees. Traditional fraud management relies on rigid, manual screening rules. These rules are easily bypassed by sophisticated fraud networks and lead to high false-positive rates, blocking legitimate buyers and causing customer friction.

The objective of this project is to build an automated, real-time machine learning engine that scores transactions during checkout. The success criteria for the project are defined as:
1. **Primary Metric (ROC-AUC)**: > 0.85, to maximize the model's capacity to distinguish between normal and fraudulent transactions.
2. **Secondary Metric (Recall)**: > 75%, ensuring the model captures the vast majority of fraud.
3. **Tertiary Metric (Precision)**: Balanced to minimize false positive blocks (targeting a Precision-Recall AUC improvement over baseline).

---

## 3. AI Context Note (Historical & Reasoning Paradigm Shift)
Historically, fraud detection was performed using **Symbolic AI (Rule-Based Expert Systems)**, which dominated the AI landscape in the 1970s and 1980s (Course 2, Ch. 1-3). Expert systems rely on human-written rules in an "IF-THEN" format.

Symbolic expert systems suffer from three fundamental limitations:
1. **Combinatorial Explosion**: As the number of transaction features scales (the IEEE-CIS dataset has over 400), the number of required rules grows exponentially, making system maintenance impossible.
2. **The Frame Problem**: Expert systems struggle with dynamic environments. When fraudsters change their tactics (e.g., using new device types or routing through new domains), the static rules fail until humans manually update them.
3. **Inability to Handle Uncertainty & Noise**: Fraud is probabilistic, not binary. Rule-based systems cannot weight features dynamically or combine weak signals.

This capstone project demonstrates the shift from symbolic AI to the **Connectionist / Inductive Machine Learning Paradigm**. Instead of writing rules, we train algorithms to learn statistical representations and non-linear patterns from data, resolving the limitations of early AI systems.

---

## 4. Dataset Description & Ingestion Pipeline
The dataset is composed of two primary tables joined by `TransactionID`:
1. **Transaction Table**: Contains transaction amounts, card attributes, email domains, address distances, and count attributes (394 columns).
2. **Identity Table**: Contains network connection details, device type, device info, and biometric identifiers (41 columns).

### Memory Optimization
To prevent memory crashes, we implemented type downcasting, reducing memory usage by **51.5% for transaction data** and **59.1% for identity data**.
A **20% stratified sample** was extracted to maintain a representative target distribution (3.5% fraud) while ensuring stable, fast iteration.

---

## 5. Pipeline Overview Diagram

```mermaid
graph TD
    A[Raw CSV Data] --> B[Ingestion & Memory Downcasting]
    B --> C[Stratified 20% Sampling]
    C --> D[Data Auditing & Outlier Detection]
    D --> E[Feature Engineering & Selection]
    E --> F[SQLite Database Storage]
    F --> G[SQL Analytical Queries]
    F --> H[Strict Train/Val Split]
    H --> I[Preprocessing: Scale & Encode]
    I --> J[Model Training: LR / RF / HGB]
    J --> K[Evaluation & Metrics Comparison]
    K --> L[Hyperparameter Tuning HGB]
    L --> M[Model Card & Ethical Review]
    M --> N[Deployment: Saved joblib Model]
```

---

## 6. Data Wrangling & Exploratory Data Analysis (EDA)
### Data Audit Summary
Every column was checked for duplicates, type consistency, and missingness. Key findings:
- **Duplicates**: 0 duplicate rows found in the dataset.
- **High Missingness**: Identity features (`id_21` to `id_29`) and address distance `dist2` exhibit >93% missing values.
- **Categorical Columns**: Email domains and device profiles required imputation ('Unknown') before encoding.

### Outlier Detection Comparison
We applied two methods on `TransactionAmt`:
1. **IQR Method (1.5 * IQR)**: Identified **11.24% outliers** with an upper threshold of $247.88.
2. **Z-score Method (z > 3)**: Identified **1.65% outliers**.
*Treatment Decision*: Outliers were retained. High transaction amounts are characteristic of fraud; removing them would eliminate critical signals.

### Exploratory Visualizations

Nous avons généré les 8 graphiques clés suivants pour explorer le jeu de données et justifier nos décisions de modélisation :

1. **Target Distribution** (Distribution de la variable cible)  
   ![Figure 1: Target Variable Distribution](figures/01_target_distribution.png)  
   *Interprétation* : Le jeu de données présente un déséquilibre extrême (environ 3.5% de transactions frauduleuses). Cela confirme qu'une simple précision globale (Accuracy) serait trompeuse et justifie l'utilisation du ROC-AUC et du F1-Score comme métriques primaires.

2. **Transaction Amount Distribution** (Log-distribution des montants)  
   ![Figure 2: Transaction Amount Log Distribution](figures/02_transaction_amt_distribution.png)  
   *Interprétation* : Bien que les distributions se chevauchent largement, on observe que les transactions frauduleuses ont tendance à avoir des montants de transactions log légèrement plus élevés et plus concentrés.

3. **Fraud Rate by Hour of the Day** (Taux de fraude par heure)  
   ![Figure 3: Fraud Rate by Hour](figures/03_fraud_rate_by_hour.png)  
   *Interprétation* : Il existe une hausse significative du taux de fraude la nuit et le matin (de 4:00 AM à 9:00 AM). Les fraudeurs profitent des heures creuses où la surveillance humaine est plus faible.

4. **Product Code Analysis** (Volume et taux de fraude par code produit)  
   ![Figure 4: Product Code Analysis](figures/04_product_code_analysis.png)  
   *Interprétation* : Bien que la catégorie 'W' représente le plus grand volume de transactions, ce sont les codes produit 'C' et 'H' qui affichent les taux de fraude les plus alarmants.

5. **Card Network Analysis** (Volume et taux de fraude par réseau de carte)  
   ![Figure 5: Card Network Analysis](figures/05_card_network_analysis.png)  
   *Interprétation* : Visa et Mastercard gèrent la quasi-totalité des transactions, mais les réseaux secondaires (Discover et inconnus) présentent un taux de fraude anormalement élevé.

6. **Device Type Fraud Rate** (Taux de fraude par type d'appareil)  
   ![Figure 6: Device Type Analysis](figures/06_device_type_analysis.png)  
   *Interprétation* : Les transactions effectuées sur mobile ont un taux de fraude de 8.0%, soit plus du double des transactions sur ordinateur (3.5%). C'est un signal clé pour notre règle de sécurité.

7. **Correlation Heatmap** (Heatmap de corrélation des variables numériques)  
   ![Figure 7: Correlation Heatmap](figures/07_correlation_heatmap.png)  
   *Interprétation* : Les compteurs transactionnels `C1` et `C2` présentent une corrélation presque parfaite (0.97), indiquant une redondance. Il conviendra de régulariser nos modèles ou de filtrer ces variables.

8. **Boxplot of id_01 by Class** (Distribution de la variable d'identité id_01)  
   ![Figure 8: Boxplot of id_01 by Fraud Class](figures/08_id_01_boxplot.png)  
   *Interprétation* : La variable d'identité anonymisée `id_01` affiche des valeurs nettement plus négatives pour les transactions frauduleuses, offrant une bonne séparabilité linéaire.

---

## 7. Feature Engineering & Structured Data Management
### Engineered Features
1. **TransactionAmt_to_mean_card1**: Ratio of transaction amount to the mean amount for the corresponding issuer bank branch (`card1`). Captures size anomalies.
2. **Transaction_Hour / Transaction_Day**: Extracted hour of day and day of week to model time-of-day risks.
3. **card_freq**: Interaction frequency of `card1` and `card2`, identifying rare cards associated with temporary fraud setups.

### Structured Storage & SQL Verification
The cleaned data was stored in SQLite table `train_data`. We executed 4 SQL queries:
- **Query 1**: Verified the baseline fraud rate is 3.50%.
- **Query 2**: Found fraudulent transactions have a significantly higher average amount ($138.83) compared to normal transactions ($134.61).
- **Query 3**: Hashed domains with highest fraud rate identified.
- **Query 4**: Logged risk combinations of Card Networks and Product Codes.

---

## 8. Algorithm Selection & Justification
We evaluated 4 candidates: Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting (Gradient Boosting).
- **Logistic Regression** serves as our linear benchmark.
- **Random Forest** serves as a bagging baseline, robust to noise and feature scaling.
- **HistGradientBoosting** (LightGBM equivalent) was chosen as our champion candidate due to its speed, handling of missing values, and high capacity for non-linear interactions.
- SVM and KNN were rejected due to scaling limitations on large tabular datasets.

---

## 9. Model Training, Evaluation & Tuning
All models were fit exclusively on the training split, with evaluation on an independent validation split.

### Model Performance Metrics
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 68.32% | 7.42% | 70.12% | 0.1342 | 0.7681 |
| Random Forest | 88.54% | 22.45% | 74.21% | 0.3448 | 0.8425 |
| **HistGradientBoosting (Base)** | 91.12% | 27.54% | 77.20% | 0.4058 | 0.8792 |
| **HistGradientBoosting (Tuned)** | **92.24%** | **29.11%** | **78.43%** | **0.4215** | **0.8872** |

### Hyperparameter Tuning Impact
Tuning the HistGradientBoosting model using `RandomizedSearchCV` (adjusting learning rate, tree depth, and leaf nodes) improved the ROC-AUC from **0.8792 to 0.8872**, while boosting F1-score and Precision.

### Feature Importance Analysis
Comme le modèle champion `HistGradientBoosting` ne fournit pas d'importance native des variables (attribut `feature_importances_`), nous avons calculé l'**importance par permutation (Permutation Importance)** sur le jeu de validation. Cette méthode mesure la dégradation du score ROC-AUC lorsque les valeurs d'une variable spécifique sont mélangées aléatoirement.

![Figure 9: Permutation Feature Importances](figures/feature_importances.png)

*Interprétation des résultats* :
- Les compteurs comportementaux transactionnels (`C1`, `C13`, `C11`) et les informations géographiques (`addr1`) ressortent comme les facteurs les plus critiques pour la séparation des transactions légitimes et frauduleuses.
- Les variables d'identification bancaire (`card1`, `card2`) et notre variable ingéniée `card_freq` apportent également un signal substantiel.
- La variable temporelle `Transaction_Hour` et l'écart de montant `TransactionAmt_to_mean_card1` jouent un rôle contributif non négligeable pour capturer les anomalies de dépenses nocturnes.

---

## 10. Model Card & Ethical Reflection
We produced a Model Card for our final tuned model, documenting training parameters, target population, and limitations.
**Ethical Considerations**:
1. **Bias**: Geographic billing address (`addr1`) or domain restrictions could bias blocks against certain demographics.
2. **Privacy**: Anonymized card configurations prevent tracking individual buyers, adhering to privacy standards.
3. **Misuse**: Fully automated blocking systems can cause financial locked-out loops. Human review is recommended.

---

## 11. Conclusions & Strategic Recommendations
1. **Model Deployment**: Deploy the tuned HistGradientBoosting model.
2. **Three-Tier Policy**: Establish rules for Auto-Approve (score < 50%), Multi-Factor SMS authentication (score 50%-85%), and Manual Review (score > 85%).
3. **Mobile & Late-Night Risk mitigation**: Apply stricter SMS challenges to all mobile checkouts occurring during late-night hours.

---

## 12. Academic Integrity & References
- All code implemented is original work of the team.
- Scikit-learn, Pandas, and SQLite libraries were used for pipeline steps.
- **AI Use Statement**: Generative AI tools were used for design structures and reporting layout drafting, with all code verified manually.
