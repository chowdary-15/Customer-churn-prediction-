"""
Model Training Script for Customer Churn Prediction
This script trains a Random Forest model and saves it along with the scaler
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = 'data/customer_churn_dataset.csv'
MODEL_OUTPUT_PATH = 'models/churn_model.pkl'
SCALER_OUTPUT_PATH = 'models/scaler.pkl'
TEST_SIZE = 0.2
RANDOM_STATE = 42

def load_data(filepath):
    """Load customer churn dataset"""
    print("Loading data...")
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    return df

def preprocess_data(df):
    """Preprocess the dataset"""
    print("\nPreprocessing data...")
    
    # Create a copy to avoid modifying original
    data = df.copy()
    
    # Handle missing values
    data = data.dropna(subset=['Churn'])
    
    # Select relevant features
    feature_columns = [
        'Age', 'Tenure', 'MonthlyCharges', 'TotalCharges', 
        'Gender', 'Contract', 'InternetService'
    ]
    
    # Verify all columns exist
    missing_cols = [col for col in feature_columns if col not in data.columns]
    if missing_cols:
        print(f"Warning: Missing columns - {missing_cols}")
        print("Using available columns instead")
        feature_columns = [col for col in feature_columns if col in data.columns]
    
    X = data[feature_columns].copy()
    y = data['Churn'].copy()
    
    # Encode target variable if necessary
    if y.dtype == 'object':
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)
    
    # Handle categorical features
    categorical_features = ['Gender', 'Contract', 'InternetService']
    
    for col in categorical_features:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
    
    # Convert TotalCharges to numeric if it's object type
    if 'TotalCharges' in X.columns and X['TotalCharges'].dtype == 'object':
        X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
        X['TotalCharges'].fillna(X['TotalCharges'].mean(), inplace=True)
    
    # Handle missing values in features
    X = X.fillna(X.mean(numeric_only=True))
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Class distribution:\n{pd.Series(y).value_counts()}")
    
    return X, y

def train_model(X, y):
    """Train Random Forest model"""
    print("\nTraining model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print("\nModel Performance:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 5 Important Features:")
    print(feature_importance.head())
    
    return model, scaler, X_test_scaled, y_test, accuracy, precision, recall, f1

def save_model(model, scaler):
    """Save model and scaler to disk"""
    print("\nSaving model and scaler...")
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    
    # Save model
    with open(MODEL_OUTPUT_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved to {MODEL_OUTPUT_PATH}")
    
    # Save scaler
    with open(SCALER_OUTPUT_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"✓ Scaler saved to {SCALER_OUTPUT_PATH}")

def main():
    """Main training pipeline"""
    try:
        # Check if data file exists
        if not os.path.exists(DATA_PATH):
            print(f"Error: Data file not found at {DATA_PATH}")
            print("Please ensure the customer churn dataset is in the data/ directory")
            return
        
        # Load and preprocess data
        df = load_data(DATA_PATH)
        X, y = preprocess_data(df)
        
        # Train model
        model, scaler, X_test, y_test, acc, prec, rec, f1 = train_model(X, y)
        
        # Save model and scaler
        save_model(model, scaler)
        
        print("\n" + "="*50)
        print("✓ Model training completed successfully!")
        print("="*50)
        print(f"\nModel Statistics:")
        print(f"  Accuracy:  {acc:.2%}")
        print(f"  Precision: {prec:.2%}")
        print(f"  Recall:    {rec:.2%}")
        print(f"  F1-Score:  {f1:.2%}")
        print(f"\nFiles created:")
        print(f"  - {MODEL_OUTPUT_PATH}")
        print(f"  - {SCALER_OUTPUT_PATH}")
        print("\nYou can now run the Flask app with: python app.py")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
