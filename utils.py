"""
Utility functions for Customer Churn Prediction Model
Provides helper functions for preprocessing, prediction, and data validation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
import os

class ChurnPredictor:
    """Utility class for making churn predictions"""
    
    def __init__(self, model_path, scaler_path):
        """
        Initialize the predictor with model and scaler
        
        Args:
            model_path (str): Path to saved model pickle file
            scaler_path (str): Path to saved scaler pickle file
        """
        self.model = None
        self.scaler = None
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.load_models()
    
    def load_models(self):
        """Load model and scaler from disk"""
        try:
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"✓ Model loaded from {self.model_path}")
            else:
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            if os.path.exists(self.scaler_path):
                with open(self.scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"✓ Scaler loaded from {self.scaler_path}")
            else:
                raise FileNotFoundError(f"Scaler file not found: {self.scaler_path}")
        
        except Exception as e:
            print(f"Error loading models: {e}")
            raise
    
    def validate_input(self, features):
        """
        Validate input features
        
        Args:
            features (dict): Dictionary of features
        
        Returns:
            tuple: (is_valid, error_message)
        """
        required_features = [
            'age', 'tenure', 'monthly_charges', 'total_charges',
            'gender_encoded', 'contract_encoded', 'internet_encoded'
        ]
        
        # Check all required features are present
        missing = [f for f in required_features if f not in features]
        if missing:
            return False, f"Missing features: {', '.join(missing)}"
        
        # Validate numeric ranges
        try:
            age = float(features.get('age', 0))
            tenure = float(features.get('tenure', 0))
            monthly = float(features.get('monthly_charges', 0))
            total = float(features.get('total_charges', 0))
            
            if age < 0 or age > 150:
                return False, "Age must be between 0 and 150"
            if tenure < 0 or tenure > 200:
                return False, "Tenure must be between 0 and 200"
            if monthly < 0:
                return False, "Monthly charges must be non-negative"
            if total < 0:
                return False, "Total charges must be non-negative"
            
        except ValueError as e:
            return False, f"Invalid numeric value: {e}"
        
        return True, ""
    
    def predict(self, features):
        """
        Make a churn prediction
        
        Args:
            features (dict or array): Customer features
        
        Returns:
            dict: Prediction result with probabilities
        """
        try:
            # Validate input if dictionary
            if isinstance(features, dict):
                is_valid, error_msg = self.validate_input(features)
                if not is_valid:
                    return {
                        'error': error_msg,
                        'prediction': None,
                        'probabilities': None
                    }
                
                # Convert dict to array
                features_array = np.array([[
                    float(features.get('age', 0)),
                    float(features.get('tenure', 0)),
                    float(features.get('monthly_charges', 0)),
                    float(features.get('total_charges', 0)),
                    float(features.get('gender_encoded', 0)),
                    float(features.get('contract_encoded', 0)),
                    float(features.get('internet_encoded', 0))
                ]])
            else:
                features_array = np.array(features).reshape(1, -1)
            
            # Scale features
            if self.scaler:
                features_scaled = self.scaler.transform(features_array)
            else:
                features_scaled = features_array
            
            # Make prediction
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            return {
                'error': None,
                'prediction': 'Churn' if prediction == 1 else 'No Churn',
                'churn_probability': float(probabilities[1]),
                'no_churn_probability': float(probabilities[0]),
                'prediction_value': int(prediction)
            }
        
        except Exception as e:
            return {
                'error': str(e),
                'prediction': None,
                'probabilities': None
            }
    
    def batch_predict(self, features_list):
        """
        Make predictions for multiple customers
        
        Args:
            features_list (list): List of feature dictionaries
        
        Returns:
            list: List of prediction results
        """
        results = []
        for features in features_list:
            result = self.predict(features)
            results.append(result)
        return results
    
    def get_feature_importance(self):
        """
        Get feature importance from the model
        
        Returns:
            dict: Feature importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            feature_names = [
                'Age', 'Tenure', 'Monthly Charges', 'Total Charges',
                'Gender', 'Contract Type', 'Internet Service'
            ]
            importances = self.model.feature_importances_
            
            importance_dict = {
                name: float(importance)
                for name, importance in zip(feature_names, importances)
            }
            
            # Sort by importance
            sorted_importance = dict(
                sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            )
            
            return sorted_importance
        
        return {}


class DataProcessor:
    """Utility class for data processing"""
    
    @staticmethod
    def encode_categorical(value, mapping):
        """
        Encode categorical value
        
        Args:
            value (str): Categorical value
            mapping (dict): Mapping dictionary
        
        Returns:
            int: Encoded value
        """
        return mapping.get(value, 0)
    
    @staticmethod
    def calculate_total_charges(tenure, monthly_charges):
        """
        Calculate total charges from tenure and monthly charges
        
        Args:
            tenure (float): Tenure in months
            monthly_charges (float): Monthly charges
        
        Returns:
            float: Total charges
        """
        return float(tenure) * float(monthly_charges)
    
    @staticmethod
    def create_feature_dict(age, tenure, monthly_charges, total_charges,
                           gender_encoded, contract_encoded, internet_encoded):
        """
        Create feature dictionary for prediction
        
        Args:
            age (float): Customer age
            tenure (float): Tenure in months
            monthly_charges (float): Monthly charges
            total_charges (float): Total charges
            gender_encoded (int): Encoded gender
            contract_encoded (int): Encoded contract type
            internet_encoded (int): Encoded internet service
        
        Returns:
            dict: Feature dictionary
        """
        return {
            'age': age,
            'tenure': tenure,
            'monthly_charges': monthly_charges,
            'total_charges': total_charges,
            'gender_encoded': gender_encoded,
            'contract_encoded': contract_encoded,
            'internet_encoded': internet_encoded
        }
    
    @staticmethod
    def normalize_value(value, min_val, max_val):
        """
        Normalize a value to 0-1 range
        
        Args:
            value (float): Value to normalize
            min_val (float): Minimum value
            max_val (float): Maximum value
        
        Returns:
            float: Normalized value
        """
        if max_val == min_val:
            return 0.0
        return (float(value) - float(min_val)) / (float(max_val) - float(min_val))


def get_churn_recommendations(prediction, probability):
    """
    Get business recommendations based on prediction
    
    Args:
        prediction (str): 'Churn' or 'No Churn'
        probability (float): Churn probability (0-1)
    
    Returns:
        dict: Recommendations
    """
    if prediction == 'Churn':
        if probability > 0.8:
            risk_level = 'Critical'
            actions = [
                'Immediate customer contact required',
                'Offer significant retention incentive',
                'Escalate to management',
                'Provide dedicated support'
            ]
        elif probability > 0.6:
            risk_level = 'High'
            actions = [
                'Contact customer this week',
                'Review service satisfaction',
                'Discuss renewal options',
                'Provide special offers'
            ]
        else:
            risk_level = 'Medium'
            actions = [
                'Monitor customer activity',
                'Proactive outreach recommended',
                'Address potential issues',
                'Consider loyalty program'
            ]
    else:
        if probability > 0.7:
            risk_level = 'Very Low'
            actions = [
                'Maintain current service quality',
                'Continue regular communication',
                'Reward customer loyalty',
                'Consider upselling opportunities'
            ]
        else:
            risk_level = 'Low'
            actions = [
                'Monitor for any changes',
                'Regular check-ins recommended',
                'Explore additional services',
                'Strengthen relationship'
            ]
    
    return {
        'risk_level': risk_level,
        'actions': actions,
        'probability_percentage': f'{probability:.1%}'
    }


# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = ChurnPredictor('models/churn_model.pkl', 'models/scaler.pkl')
    
    # Example prediction
    test_features = {
        'age': 35,
        'tenure': 12,
        'monthly_charges': 65.0,
        'total_charges': 780.0,
        'gender_encoded': 0,
        'contract_encoded': 0,
        'internet_encoded': 0
    }
    
    result = predictor.predict(test_features)
    print("Prediction Result:")
    print(result)
    
    # Get recommendations
    if result['prediction']:
        recommendations = get_churn_recommendations(
            result['prediction'],
            result['churn_probability']
        )
        print("\nRecommendations:")
        print(recommendations)
