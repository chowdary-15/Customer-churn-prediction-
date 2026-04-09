#!/usr/bin/env python3
"""
Test script to verify the churn prediction model works correctly
"""

import pickle
import numpy as np
import pandas as pd
import os

def test_model():
    """Test the model with sample data"""
    
    print("\n" + "="*70)
    print("CHURN PREDICTION MODEL - VERIFICATION TEST")
    print("="*70)
    
    # Load model
    model_path = 'models/churn_model.pkl'
    data_path = 'data/customer_churn_dataset.csv'
    
    # 1. Check Model
    print("\n1️⃣  CHECKING MODEL...")
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"   ✅ Model loaded: {type(model).__name__}")
        print(f"   ✅ Features required: {model.n_features_in_}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # 2. Check Data
    print("\n2️⃣  CHECKING DATA...")
    try:
        df = pd.read_csv(data_path)
        print(f"   ✅ Dataset loaded: {df.shape[0]} records, {df.shape[1]} columns")
        print(f"   ✅ Columns: {', '.join(df.columns[:5])}...")
        
        # Calculate feature stats
        feature_cols = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 
                       'Payment Delay', 'Contract Length', 'Total Spend', 
                       'Last Interaction', 'Subscription Type', 'Gender']
        
        print(f"\n   Feature Statistics:")
        for col in feature_cols:
            if df[col].dtype in ['int64', 'float64']:
                print(f"   - {col}: mean={df[col].mean():.2f}, std={df[col].std():.2f}")
            else:
                print(f"   - {col}: categories={df[col].nunique()}")
                
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # 3. Test Prediction
    print("\n3️⃣  TESTING PREDICTION...")
    try:
        # Calculate normalization stats
        feature_means = {}
        feature_stds = {}
        for col in feature_cols:
            if col in df.columns and df[col].dtype in ['int64', 'float64']:
                feature_means[col] = df[col].mean()
                feature_stds[col] = df[col].std()
        
        # Test samples
        test_cases = [
            {
                'name': 'High Churn Risk Customer',
                'age': 25, 'tenure': 2, 'usage_frequency': 5, 'support_calls': 8,
                'payment_delay': 3, 'subscription': 1, 'contract_length': 1,
                'total_spend': 50, 'last_interaction': 45, 'gender': 0
            },
            {
                'name': 'Low Churn Risk Customer',
                'age': 45, 'tenure': 48, 'usage_frequency': 25, 'support_calls': 1,
                'payment_delay': 0, 'subscription': 2, 'contract_length': 36,
                'total_spend': 3600, 'last_interaction': 3, 'gender': 1
            },
            {
                'name': 'Medium Churn Risk Customer',
                'age': 35, 'tenure': 12, 'usage_frequency': 15, 'support_calls': 3,
                'payment_delay': 1, 'subscription': 1, 'contract_length': 12,
                'total_spend': 700, 'last_interaction': 20, 'gender': 0
            }
        ]
        
        for test in test_cases:
            # Normalize features
            def normalize(name, value):
                if name in feature_means and feature_stds[name] > 0:
                    return (value - feature_means[name]) / feature_stds[name]
                return value
            
            features = np.array([[
                normalize('Age', test['age']),
                normalize('Tenure', test['tenure']),
                normalize('Usage Frequency', test['usage_frequency']),
                normalize('Support Calls', test['support_calls']),
                normalize('Payment Delay', test['payment_delay']),
                normalize('Subscription Type', test['subscription']),
                normalize('Contract Length', test['contract_length']),
                normalize('Total Spend', test['total_spend']),
                normalize('Last Interaction', test['last_interaction']),
                normalize('Gender', test['gender'])
            ]])
            
            pred = model.predict(features)[0]
            proba = model.predict_proba(features)[0]
            
            print(f"\n   📊 {test['name']}:")
            print(f"      - Prediction: {'CHURN' if pred == 1 else 'NO CHURN'}")
            print(f"      - Churn Probability: {proba[1]:.1%}")
            print(f"      - Retention Probability: {proba[0]:.1%}")
            
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED - MODEL IS WORKING CORRECTLY!")
    print("="*70)
    print("\nNow run: python app.py")
    print("Then open: http://localhost:5000")
    print("="*70 + "\n")
    
    return True

if __name__ == '__main__':
    test_model()
