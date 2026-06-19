import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def perform_data_audit(df):
    """
    Check for missing values, duplicates, and data types.
    """
    print("--- DATA AUDIT ---")
    print(f"Total Rows: {len(df)}")
    print(f"Total Columns: {df.shape[1]}")
    print(f"Duplicate Row Count: {df.duplicated().sum()}")
    
    null_counts = df.isnull().sum()
    null_pct = df.isnull().mean() * 100
    audit_df = pd.DataFrame({
        'Dtype': df.dtypes,
        'NullCount': null_counts,
        'NullPct': null_pct
    })
    
    # Check for negative values in transaction amount
    neg_amts = (df['TransactionAmt'] < 0).sum()
    print(f"Negative Transaction Amounts: {neg_amts}")
    
    # Check if target is binary
    print("Target classes:", df['isFraud'].unique())
    
    return audit_df

def detect_outliers(df, col='TransactionAmt'):
    """
    Detect outliers using IQR and Z-score methods and compare them.
    """
    print("\n--- OUTLIER DETECTION ---")
    data_col = df[col].fillna(df[col].median())
    
    # 1. IQR Method
    q25 = data_col.quantile(0.25)
    q75 = data_col.quantile(0.75)
    iqr = q75 - q25
    iqr_lower = q25 - 1.5 * iqr
    iqr_upper = q75 + 1.5 * iqr
    iqr_outliers = df[(df[col] < iqr_lower) | (df[col] > iqr_upper)]
    
    # 2. Z-score Method
    z_scores = np.abs(stats.zscore(data_col))
    z_outliers = df[z_scores > 3]
    
    print(f"Method 1 (IQR): Thresholds [${iqr_lower:.2f}, ${iqr_upper:.2f}]")
    print(f"IQR Outliers: {len(iqr_outliers)} ({len(iqr_outliers)/len(df)*100:.2f}%)")
    print(f"Method 2 (Z-score): Threshold z > 3")
    print(f"Z-score Outliers: {len(z_outliers)} ({len(z_outliers)/len(df)*100:.2f}%)")
    
    # Return outliers and thresholds
    return {
        'iqr_thresholds': (iqr_lower, iqr_upper),
        'iqr_count': len(iqr_outliers),
        'z_count': len(z_outliers)
    }

def generate_eda_visualizations(df, output_dir):
    """
    Generate and save 8 visualizations covering distributions, relationships,
    target variables, and unexpected insights.
    """
    print("\n--- GENERATING VISUALIZATIONS ---")
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # Prepare temporary features for plotting
    df_plot = df.copy()
    df_plot['TransactionAmt_log'] = np.log1p(df_plot['TransactionAmt'])
    df_plot['card4'] = df_plot['card4'].fillna('Unknown')
    df_plot['DeviceType'] = df_plot['DeviceType'].fillna('Unknown')
    df_plot['Hour'] = (df_plot['TransactionDT'] // 3600) % 24
    
    # 1. Target Variable Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='isFraud', data=df_plot, palette='Set2')
    plt.title('Distribution of Target Variable (isFraud)', fontsize=14)
    plt.xlabel('Is Fraud')
    plt.ylabel('Count')
    plt.savefig(os.path.join(output_dir, '01_target_distribution.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 2. Transaction Amount Distribution (Log Scale)
    plt.figure(figsize=(8, 5))
    sns.histplot(x='TransactionAmt_log', hue='isFraud', data=df_plot, kde=True, bins=50, multiple='stack', palette='Set1')
    plt.title('Distribution of Transaction Amount (Log Scale)', fontsize=14)
    plt.xlabel('Log(TransactionAmt + 1)')
    plt.ylabel('Count')
    plt.savefig(os.path.join(output_dir, '02_transaction_amt_distribution.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 3. Fraud Rate by Hour of the Day
    hour_fraud = df_plot.groupby('Hour')['isFraud'].mean().reset_index()
    plt.figure(figsize=(8, 4))
    sns.barplot(x='Hour', y='isFraud', data=hour_fraud, palette='Blues_r')
    plt.axhline(df_plot['isFraud'].mean(), color='red', linestyle='--', label='Average Fraud Rate')
    plt.title('Fraud Rate by Hour of the Day', fontsize=14)
    plt.xlabel('Hour of Day')
    plt.ylabel('Fraud Rate')
    plt.legend()
    plt.savefig(os.path.join(output_dir, '03_fraud_rate_by_hour.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 4. Product Code Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x='ProductCD', data=df_plot, ax=axes[0], order=df_plot['ProductCD'].value_counts().index, palette='viridis')
    axes[0].set_title('Product Code Transaction Volume')
    prod_fraud = df_plot.groupby('ProductCD', observed=False)['isFraud'].mean().reset_index()
    sns.barplot(x='ProductCD', y='isFraud', data=prod_fraud, ax=axes[1], order=df_plot['ProductCD'].value_counts().index, palette='viridis')
    axes[1].set_title('Fraud Rate by Product Code')
    axes[1].axhline(df_plot['isFraud'].mean(), color='red', linestyle='--')
    plt.savefig(os.path.join(output_dir, '04_product_code_analysis.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 5. Card Network Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x='card4', data=df_plot, ax=axes[0], palette='coolwarm')
    axes[0].set_title('Transaction Count by Card Network')
    card_fraud = df_plot.groupby('card4', observed=False)['isFraud'].mean().reset_index()
    sns.barplot(x='card4', y='isFraud', data=card_fraud, ax=axes[1], palette='coolwarm')
    axes[1].set_title('Fraud Rate by Card Network')
    axes[1].axhline(df_plot['isFraud'].mean(), color='red', linestyle='--')
    plt.savefig(os.path.join(output_dir, '05_card_network_analysis.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 6. Device Type Analysis (Surprise Insight)
    plt.figure(figsize=(6, 4))
    device_fraud = df_plot.groupby('DeviceType', observed=False)['isFraud'].mean().reset_index()
    sns.barplot(x='DeviceType', y='isFraud', data=device_fraud, palette='magma')
    plt.axhline(df_plot['isFraud'].mean(), color='red', linestyle='--', label='Avg Fraud Rate')
    plt.title('Fraud Rate by Device Type', fontsize=14)
    plt.xlabel('Device Type')
    plt.ylabel('Fraud Rate')
    plt.legend()
    plt.savefig(os.path.join(output_dir, '06_device_type_analysis.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 7. Correlation Heatmap
    num_cols = ['TransactionAmt', 'card1', 'card2', 'card3', 'addr1', 'C1', 'C2', 'dist1']
    valid_cols = [c for c in num_cols if c in df_plot.columns]
    corr = df_plot[valid_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Heatmap of Selected Features', fontsize=14)
    plt.savefig(os.path.join(output_dir, '07_correlation_heatmap.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # 8. Boxplot of id_01 by Class
    plt.figure(figsize=(8, 5))
    if 'id_01' in df_plot.columns:
        sns.boxplot(x='isFraud', y='id_01', data=df_plot, palette='Set3')
        plt.title('Boxplot of id_01 by Fraud Class', fontsize=14)
        plt.xlabel('Is Fraud')
        plt.ylabel('id_01')
    else:
        # Fallback if id_01 missing in sample
        sns.boxplot(x='isFraud', y='card1', data=df_plot, palette='Set3')
        plt.title('Boxplot of card1 by Fraud Class (Fallback)', fontsize=14)
        plt.xlabel('Is Fraud')
        plt.ylabel('card1')
    plt.savefig(os.path.join(output_dir, '08_id_01_boxplot.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    print("All 8 visualizations saved successfully to", output_dir)

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    figures_dir = os.path.join(PROJECT_ROOT, "reports", "figures")
    train_path = os.path.join(processed_dir, "train_sample.csv")
    
    if os.path.exists(train_path):
        df = pd.read_csv(train_path)
        audit_res = perform_data_audit(df)
        print("\nAudit top 10 missing:")
        print(audit_res.sort_values(by='NullPct', ascending=False).head(10))
        
        detect_outliers(df)
        generate_eda_visualizations(df, figures_dir)
    else:
        print(f"Error: train_sample.csv not found at {train_path}. Run data_ingestion.py first.")
