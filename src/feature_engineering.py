import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier

def engineer_features(train_path, test_path, output_dir):
    """
    Engineer domain-specific features and save the processed files.
    """
    print("\n--- STARTING FEATURE ENGINEERING ---")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Feature 1: TransactionAmt deviation relative to card1 group mean and standard deviation
    # card1 represents the issuer bank branch. Deviation shows abnormal spending sizing.
    print("Engineering Feature 1: TransactionAmt deviation relative to card1...")
    card1_mean = train_df.groupby('card1')['TransactionAmt'].transform('mean')
    card1_std = train_df.groupby('card1')['TransactionAmt'].transform('std')
    
    train_df['TransactionAmt_to_mean_card1'] = (train_df['TransactionAmt'] / card1_mean).replace([np.inf, -np.inf], np.nan).fillna(1)
    train_df['TransactionAmt_to_std_card1'] = (train_df['TransactionAmt'] / card1_std).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Avoid leakage: map train stats to test set
    card1_mean_map = train_df.groupby('card1')['TransactionAmt'].mean()
    card1_std_map = train_df.groupby('card1')['TransactionAmt'].std()
    
    test_df['TransactionAmt_to_mean_card1'] = (test_df['TransactionAmt'] / test_df['card1'].map(card1_mean_map)).replace([np.inf, -np.inf], np.nan).fillna(1)
    test_df['TransactionAmt_to_std_card1'] = (test_df['TransactionAmt'] / test_df['card1'].map(card1_std_map)).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Feature 2: Temporal Decomposition (Hour of day and Day of week)
    print("Engineering Feature 2: Hour of Day & Day of Week...")
    train_df['Transaction_Hour'] = (train_df['TransactionDT'] // 3600) % 24
    train_df['Transaction_Day'] = (train_df['TransactionDT'] // (3600*24)) % 7
    
    test_df['Transaction_Hour'] = (test_df['TransactionDT'] // 3600) % 24
    test_df['Transaction_Day'] = (test_df['TransactionDT'] // (3600*24)) % 7
    
    # Feature 3: Card Interaction frequency encoding
    print("Engineering Feature 3: Card interaction frequency...")
    train_df['card_str'] = train_df['card1'].astype(str) + "_" + train_df['card2'].astype(str)
    test_df['card_str'] = test_df['card1'].astype(str) + "_" + test_df['card2'].astype(str)
    
    card_freq = train_df['card_str'].value_counts()
    train_df['card_freq'] = train_df['card_str'].map(card_freq)
    test_df['card_freq'] = test_df['card_str'].map(card_freq)
    train_df['card_freq'] = train_df['card_freq'].fillna(1)
    test_df['card_freq'] = test_df['card_freq'].fillna(1)
    
    train_df = train_df.drop(columns=['card_str'])
    test_df = test_df.drop(columns=['card_str'])
    
    # Save the engineered files
    os.makedirs(output_dir, exist_ok=True)
    train_eng_path = os.path.join(output_dir, "train_engineered.csv")
    test_eng_path = os.path.join(output_dir, "test_engineered.csv")
    
    print(f"Saving engineered datasets to {output_dir}...")
    train_df.to_csv(train_eng_path, index=False)
    test_df.to_csv(test_eng_path, index=False)
    print("Feature engineering complete!")
    return train_df, test_df

def run_feature_selection(df):
    """
    Rank features based on Random Forest Importance.
    """
    print("\n--- RUNNING FEATURE SELECTION ANALYSIS ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude IDs, target, and timestamp
    numeric_cols = [c for c in numeric_cols if c not in ['TransactionID', 'isFraud', 'TransactionDT']]
    
    # Sample subset for fast ranking
    df_sub = df.sample(n=min(5000, len(df)), random_state=42)
    X = df_sub[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(df_sub[numeric_cols].median())
    y = df_sub['isFraud']
    
    rf = RandomForestClassifier(n_estimators=10, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    importances = pd.Series(rf.feature_importances_, index=numeric_cols).sort_values(ascending=False)
    print("\nTop 15 Predictive Features by Random Forest Importance:")
    print(importances.head(15))
    return importances

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    train_path = os.path.join(processed_dir, "train_sample.csv")
    test_path = os.path.join(processed_dir, "test_sample.csv")
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_eng, test_eng = engineer_features(train_path, test_path, processed_dir)
        run_feature_selection(train_eng)
    else:
        print("Error: train_sample.csv or test_sample.csv not found. Run ingestion first.")
