from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import json

app = Flask(__name__)

class BugPredictor:
    def __init__(self):
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.lr_model = LogisticRegression(random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.is_trained = False
        
    def prepare_features(self, df):
        """Prepare features for training"""
        # Categorical columns to encode
        categorical_cols = ['module_type', 'language']
        
        # Create a copy to avoid modifying original
        df_processed = df.copy()
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in df_processed.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col])
                else:
                    # Transform using existing encoder
                    df_processed[col] = self.label_encoders[col].transform(df_processed[col])
        
        # Select features (exclude target and id columns)
        feature_cols = [col for col in df_processed.columns 
                       if col not in ['has_bug', 'file_id']]
        
        self.feature_names = feature_cols
        return df_processed[feature_cols]
    
    def train_models(self, df):
        """Train both Random Forest and Logistic Regression models"""
        X = self.prepare_features(df)
        y = df['has_bug']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features for logistic regression
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train models
        self.rf_model.fit(X_train, y_train)
        self.lr_model.fit(X_train_scaled, y_train)
        
        # Evaluate models
        rf_pred = self.rf_model.predict(X_test)
        lr_pred = self.lr_model.predict(X_test_scaled)
        
        rf_accuracy = accuracy_score(y_test, rf_pred)
        lr_accuracy = accuracy_score(y_test, lr_pred)
        
        self.is_trained = True
        
        return {
            'rf_accuracy': rf_accuracy,
            'lr_accuracy': lr_accuracy,
            'feature_importance': dict(zip(self.feature_names, self.rf_model.feature_importances_)),
            'test_size': len(X_test)
        }
    
    def predict_single(self, features):
        """Predict bug probability for single instance"""
        if not self.is_trained:
            return None
        
        # Create DataFrame from features
        df_single = pd.DataFrame([features])
        X_single = self.prepare_features(df_single)
        X_single_scaled = self.scaler.transform(X_single)
        
        # Get predictions from both models
        rf_prob = self.rf_model.predict_proba(X_single)[0][1]
        lr_prob = self.lr_model.predict_proba(X_single_scaled)[0][1]
        
        # Average the probabilities
        avg_prob = (rf_prob + lr_prob) / 2
        
        return {
            'rf_probability': float(rf_prob),
            'lr_probability': float(lr_prob),
            'average_probability': float(avg_prob),
            'prediction': int(avg_prob > 0.5)
        }

# Global predictor instance
predictor = BugPredictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train_model():
    try:
        # Check if dataset exists
        if not os.path.exists('software_bug_dataset.csv'):
            return jsonify({'error': 'Dataset not found. Please generate dataset first.'}), 400
        
        # Load dataset
        df = pd.read_csv('software_bug_dataset.csv')
        
        # Train models
        results = predictor.train_models(df)
        
        return jsonify({
            'success': True,
            'message': 'Models trained successfully!',
            'results': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not predictor.is_trained:
            return jsonify({'error': 'Models not trained yet. Please train first.'}), 400
        
        # Get features from request
        features = request.json
        
        # Validate required features
        required_features = [
            'module_type', 'language', 'lines_of_code', 'cyclomatic_complexity',
            'num_functions', 'developer_experience_years', 'code_review_score',
            'test_coverage_percent', 'num_tests', 'num_commits',
            'days_since_last_change', 'num_contributors', 'file_size_kb',
            'file_age_days', 'num_dependencies', 'dependency_age_avg_days'
        ]
        
        for feature in required_features:
            if feature not in features:
                return jsonify({'error': f'Missing feature: {feature}'}), 400
        
        # Make prediction
        result = predictor.predict_single(features)
        
        return jsonify({
            'success': True,
            'prediction': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/dataset_stats')
def dataset_stats():
    try:
        if not os.path.exists('software_bug_dataset.csv'):
            return jsonify({'error': 'Dataset not found'}), 400
        
        df = pd.read_csv('software_bug_dataset.csv')
        
        stats = {
            'total_samples': len(df),
            'bug_rate': float(df['has_bug'].mean()),
            'feature_stats': df.describe().to_dict(),
            'module_distribution': df['module_type'].value_counts().to_dict(),
            'language_distribution': df['language'].value_counts().to_dict()
        }
        
        return jsonify(stats)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    app.run(debug=True)