import pandas as pd
import numpy as np
import os
import gc

def downcast_df(df):
    """
    Downcast numerical columns to save memory.
    """
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object and col_type.name != 'category' and not pd.api.types.is_datetime64_any_dtype(df[col]):
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type == object:
            # Check number of unique values, if low cardinality, convert to category
            num_unique = df[col].nunique()
            if num_unique < 100:
                df[col] = df[col].astype('category')
    end_mem = df.memory_usage().sum() / 1024**2
    print(f'Memory usage decreased from {start_mem:.2f} MB to {end_mem:.2f} MB ({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')
    return df

def ingest_data(raw_dir, processed_dir, sample_frac=0.2, seed=42):
    print("Starting data ingestion pipeline...")
    
    train_trans_path = os.path.join(raw_dir, "train_transaction.csv")
    train_ident_path = os.path.join(raw_dir, "train_identity.csv")
    test_trans_path = os.path.join(raw_dir, "test_transaction.csv")
    test_ident_path = os.path.join(raw_dir, "test_identity.csv")
    
    print("Loading train transactions...")
    train_trans = pd.read_csv(train_trans_path)
    train_trans = downcast_df(train_trans)
    
    print("Loading train identity...")
    train_ident = pd.read_csv(train_ident_path)
    train_ident = downcast_df(train_ident)
    
    print("Merging train datasets on TransactionID...")
    train = train_trans.merge(train_ident, on='TransactionID', how='left')
    del train_trans, train_ident
    gc.collect()
    
    print(f"Full Train shape: {train.shape}")
    
    # Stratified split on isFraud for train
    print(f"Sampling train dataset with fraction={sample_frac}...")
    # Stratified sampling
    train_sample = train.groupby('isFraud', group_keys=False).apply(lambda x: x.sample(frac=sample_frac, random_state=seed))
    print(f"Train sample shape: {train_sample.shape}")
    print(f"Train sample target distribution:\n{train_sample['isFraud'].value_counts(normalize=True)}")
    
    # Save processed train sample
    train_sample_path = os.path.join(processed_dir, "train_sample.csv")
    print(f"Saving sampled train dataset to {train_sample_path}...")
    train_sample.to_csv(train_sample_path, index=False)
    
    # Delete train data to free memory before loading test data
    del train, train_sample
    gc.collect()
    
    print("Loading test transactions...")
    test_trans = pd.read_csv(test_trans_path)
    test_trans = downcast_df(test_trans)
    
    print("Loading test identity...")
    test_ident = pd.read_csv(test_ident_path)
    test_ident = downcast_df(test_ident)
    
    print("Merging test datasets on TransactionID...")
    test = test_trans.merge(test_ident, on='TransactionID', how='left')
    del test_trans, test_ident
    gc.collect()
    
    print(f"Full Test shape: {test.shape}")
    
    print(f"Sampling test dataset with fraction={sample_frac}...")
    test_sample = test.sample(frac=sample_frac, random_state=seed)
    print(f"Test sample shape: {test_sample.shape}")
    
    test_sample_path = os.path.join(processed_dir, "test_sample.csv")
    print(f"Saving sampled test dataset to {test_sample_path}...")
    test_sample.to_csv(test_sample_path, index=False)
    
    print("Data ingestion complete!")

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(PROJECT_ROOT, "data", "raw")
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    ingest_data(raw_dir, processed_dir, sample_frac=0.2)
