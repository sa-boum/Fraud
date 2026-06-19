import sqlite3
import pandas as pd
import os

def create_and_populate_db(db_path, train_eng_path, test_eng_path):
    """
    Creates an SQLite database and writes training/testing tables into it.
    """
    print("\n--- CREATING SQLITE DATABASE ---")
    if os.path.exists(db_path):
        print(f"Removing existing database at {db_path}...")
        os.remove(db_path)
        
    conn = sqlite3.connect(db_path)
    
    print("Loading engineered train dataset...")
    train_df = pd.read_csv(train_eng_path)
    print(f"Loading engineered test dataset...")
    test_df = pd.read_csv(test_eng_path)
    
    print("Populating 'train_data' table in SQLite...")
    train_df.to_sql('train_data', conn, if_exists='replace', index=False)
    
    print("Populating 'test_data' table in SQLite...")
    test_df.to_sql('test_data', conn, if_exists='replace', index=False)
    
    print("Tables created and populated successfully.")
    conn.close()

def run_analytical_queries(db_path):
    """
    Run 4 analytical SQL queries on the transaction database.
    """
    print("\n--- RUNNING SQL ANALYTICAL QUERIES ---")
    conn = sqlite3.connect(db_path)
    
    # Query 1: Overall Summary of transactions and fraud rates
    q1 = """
    SELECT 
        COUNT(*) as total_transactions,
        SUM(isFraud) as total_fraud_cases,
        ROUND(AVG(isFraud) * 100, 2) as fraud_rate_percentage
    FROM train_data;
    """
    print("\nQuery 1: Overall Summary (Total Transactions, Fraud Cases, & Fraud Rate)")
    print(pd.read_sql_query(q1, conn))
    
    # Query 2: Stats of transaction amounts by fraud class
    q2 = """
    SELECT 
        isFraud,
        COUNT(*) as count,
        ROUND(AVG(TransactionAmt), 2) as avg_amount,
        ROUND(MIN(TransactionAmt), 2) as min_amount,
        ROUND(MAX(TransactionAmt), 2) as max_amount
    FROM train_data
    GROUP BY isFraud;
    """
    print("\nQuery 2: Transaction Amount Statistics by Class")
    print(pd.read_sql_query(q2, conn))
    
    # Query 3: Top email domains with high fraud rates (where transactions > 50)
    q3 = """
    SELECT 
        P_emaildomain,
        COUNT(*) as total_transactions,
        SUM(isFraud) as fraud_cases,
        ROUND(AVG(isFraud) * 100, 2) as fraud_rate
    FROM train_data
    GROUP BY P_emaildomain
    HAVING COUNT(*) > 50
    ORDER BY fraud_rate DESC
    LIMIT 5;
    """
    print("\nQuery 3: Top 5 High-Risk Email Domains (with >50 transactions)")
    print(pd.read_sql_query(q3, conn))
    
    # Query 4: Custom query - Top combinations of Card Network & Product Code by Fraud count
    q4 = """
    SELECT 
        card4 as card_network,
        ProductCD as product_code,
        COUNT(*) as total_transactions,
        SUM(isFraud) as fraud_cases,
        ROUND(AVG(isFraud) * 100, 2) as fraud_rate
    FROM train_data
    GROUP BY card4, ProductCD
    ORDER BY fraud_cases DESC
    LIMIT 5;
    """
    print("\nQuery 4 (Custom Query): Top Card Network and Product Code combinations by Fraud count")
    print(pd.read_sql_query(q4, conn))
    
    conn.close()

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    db_path = os.path.join(processed_dir, "fraud_data.db")
    train_eng_path = os.path.join(processed_dir, "train_engineered.csv")
    test_eng_path = os.path.join(processed_dir, "test_engineered.csv")
    
    if os.path.exists(train_eng_path) and os.path.exists(test_eng_path):
        create_and_populate_db(db_path, train_eng_path, test_eng_path)
        run_analytical_queries(db_path)
    else:
        print("Error: Engineered datasets not found. Run feature_engineering.py first.")
