import pandas as pd
import numpy as np
import os
import joblib
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.inspection import permutation_importance

def train_and_evaluate_models(db_path, models_dir, figures_dir):
    """
    Load data from SQLite, split, build pipelines, train models, compare, tune, and save the best model.
    """
    print("\n--- STARTING MODEL TRAINING & EVALUATION PIPELINE ---")
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM train_data", conn)
    conn.close()
    
    print(f"Data loaded from SQLite. Shape: {df.shape}")
    
    # Feature Definition
    num_features = [
        'TransactionAmt', 'card1', 'card2', 'card3', 'card5', 'addr1',
        'C1', 'C11', 'C13', 'TransactionAmt_to_mean_card1',
        'TransactionAmt_to_std_card1', 'Transaction_Hour', 'Transaction_Day', 'card_freq'
    ]
    cat_features = ['ProductCD', 'card4', 'DeviceType']
    
    # Fill categorical missing values as strings for OneHotEncoder
    for c in cat_features:
        df[c] = df[c].fillna('Unknown').astype(str)
        
    X = df[num_features + cat_features]
    y = df['isFraud']
    
    # Strict Train-Validation Split (80/20) to prevent leakage
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Train size: {X_train.shape[0]}, Validation size: {X_val.shape[0]}")
    
    # Column Transformers
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ])
        
    # Define candidate pipelines
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])
    
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1))
    ])
    
    # HistGradientBoosting classifier handles missing values natively and is fast
    hgb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', HistGradientBoostingClassifier(max_iter=100, max_depth=8, class_weight='balanced', random_state=42))
    ])
    
    pipelines = {
        'Logistic Regression': lr_pipeline,
        'Random Forest': rf_pipeline,
        'HistGradientBoosting': hgb_pipeline
    }
    
    # Fit and compare
    results = []
    os.makedirs(figures_dir, exist_ok=True)
    plt.figure(figsize=(10, 8))
    
    best_roc_auc = 0.0
    best_model_name = ""
    best_pipeline = None
    
    for name, pipe in pipelines.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        
        preds = pipe.predict(X_val)
        probs = pipe.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        acc = pipe.score(X_val, y_val)
        f1 = f1_score(y_val, preds)
        prec = precision_score(y_val, preds)
        rec = recall_score(y_val, preds)
        roc_auc = roc_auc_score(y_val, probs)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        })
        
        print(f"{name} Evaluation:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        
        # Keep track of the best base model based on ROC-AUC
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model_name = name
            best_pipeline = pipe
            
        # ROC plot
        fpr, tpr, _ = roc_curve(y_val, probs)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(figures_dir, 'roc_curves.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    # Plot Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, (name, pipe) in enumerate(pipelines.items()):
        preds = pipe.predict(X_val)
        cm = confusion_matrix(y_val, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
        axes[idx].set_title(f'{name} Confusion Matrix')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    plt.savefig(os.path.join(figures_dir, 'confusion_matrices.png'), bbox_inches='tight', dpi=150)
    plt.close()
    
    print("\nModel Comparison Table:")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    # ----------------------------------------------------
    # Hyperparameter Tuning on the Best Model (HistGradientBoosting)
    # ----------------------------------------------------
    print(f"\n--- TUNING BEST MODEL: {best_model_name} ---")
    
    best_final_model = None
    if best_model_name == 'HistGradientBoosting':
        param_dist = {
            'classifier__max_iter': [100, 150, 200],
            'classifier__learning_rate': [0.05, 0.1, 0.2],
            'classifier__max_leaf_nodes': [31, 63],
            'classifier__min_samples_leaf': [20, 50]
        }
        
        # Use simple RandomizedSearchCV
        print("Running RandomizedSearchCV on HistGradientBoosting...")
        random_search = RandomizedSearchCV(best_pipeline, param_distributions=param_dist, n_iter=4, cv=3, scoring='roc_auc', random_state=42, n_jobs=-1)
        random_search.fit(X_train, y_train)
        
        tuned_pipeline = random_search.best_estimator_
        print("Best Hyperparameters found:")
        print(random_search.best_params_)
        
        # Compare before vs after
        before_probs = best_pipeline.predict_proba(X_val)[:, 1]
        after_probs = tuned_pipeline.predict_proba(X_val)[:, 1]
        
        print("\nROC-AUC comparison for HistGradientBoosting:")
        print(f"  Before Tuning: {roc_auc_score(y_val, before_probs):.4f}")
        print(f"  After Tuning:  {roc_auc_score(y_val, after_probs):.4f}")
        
        # Save tuned model
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, "best_fraud_model.joblib")
        joblib.dump(tuned_pipeline, model_path)
        print(f"Saved tuned model to {model_path}")
        best_final_model = tuned_pipeline
        
    else:
        # Fallback if another model is best
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, "best_fraud_model.joblib")
        joblib.dump(best_pipeline, model_path)
        print(f"Saved base model to {model_path} (No tuning implemented for {best_model_name})")
        best_final_model = best_pipeline

    # ----------------------------------------------------
    # Feature Importance Analysis (Permutation Importance)
    # ----------------------------------------------------
    if best_final_model is not None:
        print("\nComputing Permutation Feature Importance for the best model...")
        result = permutation_importance(
            best_final_model, X_val, y_val, scoring='roc_auc', n_repeats=5, random_state=42, n_jobs=-1
        )
        
        sorted_importances_idx = result.importances_mean.argsort()[::-1]
        sorted_features = np.array(X_val.columns)[sorted_importances_idx]
        sorted_importances = result.importances_mean[sorted_importances_idx]
        
        print("\nTop Features by Permutation Importance:")
        for rank, (feat, imp) in enumerate(zip(sorted_features, sorted_importances), 1):
            print(f"  {rank:2d}. {feat:<30} {imp:.4f}")
            
        # Plot and save
        plt.figure(figsize=(10, 6))
        sns.barplot(x=sorted_importances[:15], y=sorted_features[:15], palette='viridis', hue=sorted_features[:15], legend=False)
        plt.title('Permutation Feature Importances (HistGradientBoosting)', fontsize=14)
        plt.xlabel('Decrease in ROC-AUC score on Validation Set')
        plt.ylabel('Features')
        importance_fig_path = os.path.join(figures_dir, 'feature_importances.png')
        plt.savefig(importance_fig_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"Saved feature importances plot to {importance_fig_path}")

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    figures_dir = os.path.join(PROJECT_ROOT, "reports", "figures")
    db_path = os.path.join(processed_dir, "fraud_data.db")
    
    if os.path.exists(db_path):
        train_and_evaluate_models(db_path, models_dir, figures_dir)
    else:
        print(f"Error: SQLite database not found at {db_path}. Run database_manager.py first.")
