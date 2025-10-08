import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           roc_auc_score, confusion_matrix, classification_report, 
                           roc_curve, precision_recall_curve)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import joblib
import warnings
warnings.filterwarnings('ignore')

class AdvancedBugPredictor:
    def __init__(self):
        """Initialize the advanced bug predictor with multiple models"""
        self.models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(random_state=42, probability=True),
            'Neural Network': MLPClassifier(random_state=42, max_iter=1000),
            'Naive Bayes': GaussianNB(),
            'AdaBoost': AdaBoostClassifier(random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        
        self.trained_models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.best_model = None
        self.best_model_name = None
        self.feature_selector = None
        
    def load_data(self, filepath='software_bug_dataset.csv'):
        """Load and prepare the dataset"""
        print(f"Loading dataset from {filepath}...")
        try:
            self.df = pd.read_csv(filepath)
            print(f"Dataset loaded successfully!")
            print(f"Shape: {self.df.shape}")
            print(f"Bug rate: {self.df['has_bug'].mean():.2%}")
            return True
        except FileNotFoundError:
            print(f"Error: Dataset file '{filepath}' not found!")
            print("Please run 'python generate_dataset.py' first to create the dataset.")
            return False
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            return False
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic statistics
        print("\nDataset Info:")
        print(f"Total samples: {len(self.df)}")
        print(f"Features: {len(self.df.columns) - 2}")  # excluding 'has_bug' and 'file_id'
        print(f"Bug samples: {self.df['has_bug'].sum()}")
        print(f"Non-bug samples: {len(self.df) - self.df['has_bug'].sum()}")
        
        # Feature statistics
        print("\nNumerical Features Summary:")
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in ['has_bug', 'file_id']]
        print(self.df[numerical_cols].describe())
        
        # Categorical features
        print("\nCategorical Features:")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'file_id']
        for col in categorical_cols:
            print(f"\n{col}:")
            print(self.df[col].value_counts())
    
    def prepare_features(self, df):
        """Prepare features for training"""
        # Create a copy to avoid modifying original
        df_processed = df.copy()
        
        # Categorical columns to encode
        categorical_cols = ['module_type', 'language']
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in df_processed.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col])
                else:
                    # Handle unseen categories
                    le = self.label_encoders[col]
                    # Map unseen categories to a default value
                    df_processed[col] = df_processed[col].map(
                        lambda x: le.transform([x])[0] if x in le.classes_ else 0
                    )
        
        # Select features (exclude target and id columns)
        feature_cols = [col for col in df_processed.columns 
                       if col not in ['has_bug', 'file_id']]
        
        self.feature_names = feature_cols
        return df_processed[feature_cols]
    
    def feature_selection(self, X, y, k=10):
        """Perform feature selection"""
        print(f"\nPerforming feature selection (selecting top {k} features)...")
        
        # Statistical feature selection
        selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_features = np.array(self.feature_names)[selector.get_support()]
        print(f"Selected features: {list(selected_features)}")
        
        # Feature scores
        feature_scores = pd.DataFrame({
            'feature': self.feature_names,
            'score': selector.scores_
        }).sort_values('score', ascending=False)
        
        print("\nTop 10 Feature Importance Scores:")
        print(feature_scores.head(10))
        
        self.feature_selector = selector
        return X_selected, selected_features
    
    def train_models(self, use_feature_selection=True, cv_folds=5):
        """Train multiple models with cross-validation"""
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Prepare features
        X = self.prepare_features(self.df)
        y = self.df['has_bug']
        
        # Feature selection
        if use_feature_selection:
            X, selected_features = self.feature_selection(X, y, k=10)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store test data for later evaluation
        self.X_test = X_test_scaled
        self.X_test_unscaled = X_test
        self.y_test = y_test
        
        # Train models
        model_results = {}
        
        print(f"\nTraining {len(self.models)} models with {cv_folds}-fold cross-validation...")
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Use scaled data for models that need it
            if name in ['Logistic Regression', 'SVM', 'Neural Network']:
                X_train_model = X_train_scaled
                X_test_model = X_test_scaled
            else:
                X_train_model = X_train
                X_test_model = X_test
            
            try:
                # Cross-validation
                cv_scores = cross_val_score(
                    model, X_train_model, y_train, 
                    cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
                    scoring='accuracy'
                )
                
                # Train final model
                model.fit(X_train_model, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_model)
                y_pred_proba = model.predict_proba(X_test_model)[:, 1]
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                model_results[name] = {
                    'model': model,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'auc': auc,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                self.trained_models[name] = model
                
                print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                print(f"  Test Accuracy: {accuracy:.4f}")
                print(f"  F1 Score: {f1:.4f}")
                print(f"  AUC: {auc:.4f}")
                
            except Exception as e:
                print(f"  Error training {name}: {str(e)}")
                continue
        
        self.model_results = model_results
        
        # Find best model
        if model_results:
            self.best_model_name = max(model_results.keys(), 
                                     key=lambda x: model_results[x]['f1'])
            self.best_model = model_results[self.best_model_name]['model']
            
            print(f"\nBest model: {self.best_model_name}")
            print(f"Best F1 Score: {model_results[self.best_model_name]['f1']:.4f}")
        
        return model_results
    
    def hyperparameter_tuning(self, model_name='Random Forest'):
        """Perform hyperparameter tuning for a specific model"""
        print(f"\n" + "="*50)
        print(f"HYPERPARAMETER TUNING - {model_name}")
        print("="*50)
        
        if model_name not in self.models:
            print(f"Model {model_name} not available!")
            return None
        
        # Prepare data
        X = self.prepare_features(self.df)
        y = self.df['has_bug']
        
        if hasattr(self, 'feature_selector') and self.feature_selector:
            X = self.feature_selector.transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5, 10]
            },
            'Logistic Regression': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'SVM': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
        }
        
        if model_name not in param_grids:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return None
        
        print(f"Tuning hyperparameters for {model_name}...")
        
        # Use scaled data for models that need it
        if model_name in ['Logistic Regression', 'SVM', 'Neural Network']:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        
        # Grid search
        grid_search = GridSearchCV(
            self.models[model_name],
            param_grids[model_name],
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Results
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        # Test performance
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
        test_score = f1_score(y_test, y_pred)
        
        print(f"Test F1 score: {test_score:.4f}")
        
        # Update the model
        self.trained_models[f"{model_name}_tuned"] = best_model
        
        return grid_search
    
    def evaluate_models(self):
        """Comprehensive model evaluation"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        if not hasattr(self, 'model_results'):
            print("Models not trained yet!")
            return
        
        # Results summary
        results_df = pd.DataFrame({
            name: {
                'CV Mean': results['cv_mean'],
                'CV Std': results['cv_std'],
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1 Score': results['f1'],
                'AUC': results['auc']
            }
            for name, results in self.model_results.items()
        }).T
        
        print("\nModel Performance Summary:")
        print(results_df.round(4))
        
        # Best models by metric
        print(f"\nBest Models by Metric:")
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
            best_model = max(self.model_results.keys(), 
                           key=lambda x: self.model_results[x][metric])
            best_score = self.model_results[best_model][metric]
            print(f"  {metric.upper()}: {best_model} ({best_score:.4f})")
        
        return results_df
    
    def plot_results(self):
        """Plot model comparison and evaluation metrics"""
        if not hasattr(self, 'model_results'):
            print("Models not trained yet!")
            return
        
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Analysis', fontsize=16, fontweight='bold')
        
        # Model names and metrics
        models = list(self.model_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        
        # 1. Model Comparison - Bar Plot
        ax1 = axes[0, 0]
        metric_data = {metric: [self.model_results[model][metric] for model in models] 
                      for metric in metrics}
        
        x = np.arange(len(models))
        width = 0.15
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
        
        for i, (metric, values) in enumerate(metric_data.items()):
            ax1.bar(x + i*width, values, width, label=metric.upper(), color=colors[i])
        
        ax1.set_xlabel('Models')
        ax1.set_ylabel('Score')
        ax1.set_title('Model Performance Comparison')
        ax1.set_xticks(x + width*2)
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. ROC Curves
        ax2 = axes[0, 1]
        colors_roc = plt.cm.Set1(np.linspace(0, 1, len(models)))
        
        for i, (model_name, results) in enumerate(self.model_results.items()):
            fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
            auc_score = results['auc']
            ax2.plot(fpr, tpr, color=colors_roc[i], 
                    label=f'{model_name} (AUC = {auc_score:.3f})')
        
        ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('ROC Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Precision-Recall Curves
        ax3 = axes[1, 0]
        
        for i, (model_name, results) in enumerate(self.model_results.items()):
            precision, recall, _ = precision_recall_curve(self.y_test, results['probabilities'])
            ap_score = results['auc']  # Using AUC as approximation
            ax3.plot(recall, precision, color=colors_roc[i], 
                    label=f'{model_name} (AP = {ap_score:.3f})')
        
        ax3.set_xlabel('Recall')
        ax3.set_ylabel('Precision')
        ax3.set_title('Precision-Recall Curves')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Confusion Matrix for Best Model
        ax4 = axes[1, 1]
        best_results = self.model_results[self.best_model_name]
        cm = confusion_matrix(self.y_test, best_results['predictions'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4)
        ax4.set_xlabel('Predicted')
        ax4.set_ylabel('Actual')
        ax4.set_title(f'Confusion Matrix - {self.best_model_name}')
        
        plt.tight_layout()
        plt.show()
        
        # Feature Importance (for tree-based models)
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(10, 6))
            
            if hasattr(self, 'feature_selector') and self.feature_selector:
                # Get selected feature names
                selected_features = np.array(self.feature_names)[self.feature_selector.get_support()]
                feature_names = selected_features
            else:
                feature_names = self.feature_names
            
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.bar(range(len(importances)), importances[indices], color='skyblue')
            plt.xticks(range(len(importances)), 
                      [feature_names[i] for i in indices], rotation=45, ha='right')
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.title(f'Feature Importance - {self.best_model_name}')
            plt.tight_layout()
            plt.show()
    
    def save_models(self, directory='models'):
        """Save trained models to disk"""
        import os
        
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        print(f"\nSaving models to '{directory}' directory...")
        
        # Save individual models
        for name, model in self.trained_models.items():
            filename = f"{directory}/{name.lower().replace(' ', '_')}_model.joblib"
            joblib.dump(model, filename)
            print(f"Saved {name} to {filename}")
        
        # Save preprocessing objects
        joblib.dump(self.scaler, f"{directory}/scaler.joblib")
        joblib.dump(self.label_encoders, f"{directory}/label_encoders.joblib")
        
        if hasattr(self, 'feature_selector') and self.feature_selector:
            joblib.dump(self.feature_selector, f"{directory}/feature_selector.joblib")
        
        # Save feature names
        joblib.dump(self.feature_names, f"{directory}/feature_names.joblib")
        
        print("All models and preprocessing objects saved successfully!")
    
    def generate_report(self):
        """Generate a comprehensive training report"""
        if not hasattr(self, 'model_results'):
            print("Models not trained yet!")
            return
        
        report = []
        report.append("SOFTWARE BUG PREDICTION - TRAINING REPORT")
        report.append("="*50)
        report.append(f"Dataset: {len(self.df)} samples")
        report.append(f"Features: {len(self.feature_names)}")
        report.append(f"Bug Rate: {self.df['has_bug'].mean():.2%}")
        report.append("")
        
        report.append("MODEL PERFORMANCE SUMMARY")
        report.append("-"*30)
        
        for name, results in sorted(self.model_results.items(), 
                                  key=lambda x: x[1]['f1'], reverse=True):
            report.append(f"\n{name}:")
            report.append(f"  Cross-Validation: {results['cv_mean']:.4f} (+/- {results['cv_std']*2:.4f})")
            report.append(f"  Test Accuracy:    {results['accuracy']:.4f}")
            report.append(f"  Precision:        {results['precision']:.4f}")
            report.append(f"  Recall:           {results['recall']:.4f}")
            report.append(f"  F1 Score:         {results['f1']:.4f}")
            report.append(f"  AUC:              {results['auc']:.4f}")
        
        report.append(f"\nBEST MODEL: {self.best_model_name}")
        report.append(f"BEST F1 SCORE: {self.model_results[self.best_model_name]['f1']:.4f}")
        
        # Feature importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            report.append(f"\nTOP 10 IMPORTANT FEATURES ({self.best_model_name}):")
            report.append("-"*40)
            
            if hasattr(self, 'feature_selector') and self.feature_selector:
                selected_features = np.array(self.feature_names)[self.feature_selector.get_support()]
                feature_names = selected_features
            else:
                feature_names = self.feature_names
            
            importances = self.best_model.feature_importances_
            feature_imp = list(zip(feature_names, importances))
            feature_imp.sort(key=lambda x: x[1], reverse=True)
            
            for i, (feature, importance) in enumerate(feature_imp[:10]):
                report.append(f"{i+1:2d}. {feature:<25} {importance:.4f}")
        
        report_text = "\n".join(report)
        print(report_text)
        
        # Save report to file
        with open('training_report.txt', 'w') as f:
            f.write(report_text)
        print(f"\nReport saved to 'training_report.txt'")
        
        return report_text

def main():
    """Main training script"""
    print("SOFTWARE BUG PREDICTION - ADVANCED MODEL TRAINING")
    print("="*60)
    
    # Initialize predictor
    predictor = AdvancedBugPredictor()
    
    # Load data
    if not predictor.load_data():
        return
    
    # Explore data
    predictor.explore_data()
    
    # Train models
    results = predictor.train_models(use_feature_selection=True, cv_folds=5)
    
    if not results:
        print("No models trained successfully!")
        return
    
    # Evaluate models
    results_df = predictor.evaluate_models()
    
    # Plot results
    try:
        predictor.plot_results()
    except Exception as e:
        print(f"Error plotting results: {e}")
    
    # Hyperparameter tuning for best model
    print(f"\nPerforming hyperparameter tuning for {predictor.best_model_name}...")
    try:
        predictor.hyperparameter_tuning(predictor.best_model_name)
    except Exception as e:
        print(f"Error in hyperparameter tuning: {e}")
    
    # Save models
    predictor.save_models()
    
    # Generate report
    predictor.generate_report()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Best Model: {predictor.best_model_name}")
    print(f"Best F1 Score: {predictor.model_results[predictor.best_model_name]['f1']:.4f}")
    print("Models saved to 'models/' directory")
    print("Training report saved to 'training_report.txt'")

if __name__ == "__main__":
    main()