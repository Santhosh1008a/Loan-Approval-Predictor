import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

def train_and_select_best_model(X_train, y_train, X_test, y_test, models_dir='models'):
    """
    Trains multiple models, evaluates them, and selects the best one
    based on F1-Score, then Recall if tied.
    """
    print("Starting Model Training...")

    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Support Vector Machine': SVC(probability=True, random_state=42)
    }

    if HAS_XGBOOST:
        models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

    best_model_name = None
    best_model_obj = None
    best_f1 = -1
    best_recall = -1

    results = []

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Calculate intermediate metrics for selection
        f1 = f1_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)

        results.append({
            'Model': name,
            'F1 Score': f1,
            'Recall': recall,
            'model_obj': model
        })

        # Selection logic
        if f1 > best_f1:
            best_f1 = f1
            best_recall = recall
            best_model_name = name
            best_model_obj = model
        elif f1 == best_f1:
            if recall > best_recall:
                best_recall = recall
                best_model_name = name
                best_model_obj = model

    print(f"\\nBest Model Selected: {best_model_name} (F1: {best_f1:.4f}, Recall: {best_recall:.4f})")

    # Save the best model
    model_path = os.path.join(models_dir, 'best_model.joblib')
    joblib.dump(best_model_obj, model_path)
    print(f"Best model saved to {model_path}")

    return results, best_model_name, best_model_obj
