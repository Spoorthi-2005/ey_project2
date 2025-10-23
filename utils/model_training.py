from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, auc
)
import pandas as pd
import numpy as np
import joblib
import os

class ModelTrainer:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42),
            'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'LightGBM': LGBMClassifier(random_state=42),
            'CatBoost': CatBoostClassifier(random_state=42, verbose=0)
        }
        self.best_model = None
        self.best_score = 0
        self.best_model_name = ''
        self.results = {}

    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models and evaluate their performance"""
        results = []
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            # Store results
            result = {
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1,
                'ROC AUC': roc_auc
            }
            results.append(result)
            
            # Update best model
            if roc_auc > self.best_score:
                self.best_score = roc_auc
                self.best_model = model
                self.best_model_name = name
                
                # Save the best model
                self.save_model(model, f'best_model_{name.lower().replace(" ", "_")}.pkl')
        
        self.results = pd.DataFrame(results)
        return self.results
    
    def save_model(self, model, filename):
        """Save the trained model to disk"""
        model_path = os.path.join(self.models_dir, filename)
        joblib.dump(model, model_path)
        return model_path
    
    def load_model(self, model_path):
        """Load a trained model from disk"""
        return joblib.load(model_path)
    
    def get_feature_importance(self, model, feature_names):
        """Get feature importance from the model"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = model.coef_[0]
        else:
            return None
            
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
    
    def get_best_model(self):
        """Return the best performing model and its name"""
        return self.best_model, self.best_model_name, self.best_score
