import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

def evaluate_models(results, X_test, y_test, outputs_dir='outputs', screenshots_dir='screenshots'):
    """
    Evaluates all trained models, generates comparison tables,
    and produces required plots.
    """
    print("Starting Model Evaluation...")

    if not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir)
    if not os.path.exists(screenshots_dir):
        os.makedirs(screenshots_dir)

    comparison_data = []

    # 1. Evaluate all models to generate the comparison table
    for res in results:
        name = res['Model']
        model = res['model_obj']
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Some models (like SVC without probability=True) might not support predict_proba
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_proba)
        except AttributeError:
            roc_auc = np.nan

        comparison_data.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC-AUC': roc_auc
        })

    comparison_df = pd.DataFrame(comparison_data)

    # Save Model Comparison to CSV and as an image
    comparison_df.to_csv(os.path.join(outputs_dir, 'model_comparison.csv'), index=False)

    # Plot Model Comparison table as image
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(cellText=comparison_df.round(4).values, colLabels=comparison_df.columns, loc='center', cellLoc='center')
    table.scale(1, 2)
    plt.title('Model Comparison', fontweight="bold")
    plt.savefig(os.path.join(screenshots_dir, 'model_comparison.png'), bbox_inches='tight', dpi=300)
    plt.close()

    # We will generate specific plots for the best model to avoid clutter
    # In this case, we sort by F1 score to find the best model from the results list
    best_res = sorted(results, key=lambda x: (x['F1 Score'], x['Recall']), reverse=True)[0]
    best_model = best_res['model_obj']
    best_name = best_res['Model']

    y_pred = best_model.predict(X_test)
    if hasattr(best_model, "predict_proba"):
        y_proba = best_model.predict_proba(X_test)[:, 1]
    else:
        y_proba = None

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Rejected', 'Approved'], yticklabels=['Rejected', 'Approved'])
    plt.title(f'Confusion Matrix ({best_name})')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(screenshots_dir, 'confusion_matrix.png'), bbox_inches='tight')
    plt.close()

    # 3. Classification Report
    cr = classification_report(y_test, y_pred, target_names=['Rejected', 'Approved'])
    # Save as text image
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis('off')
    ax.text(0.01, 0.5, cr, {'fontsize': 12, 'fontfamily': 'monospace'}, transform=ax.transAxes, va='center')
    plt.title(f'Classification Report ({best_name})', fontweight="bold")
    plt.savefig(os.path.join(screenshots_dir, 'classification_report.png'), bbox_inches='tight', dpi=300)
    plt.close()

    # Write to a text file as well
    with open(os.path.join(outputs_dir, 'classification_report.txt'), 'w') as f:
        f.write(cr)

    # 4. ROC Curve
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        plt.figure(figsize=(6,4))
        plt.plot(fpr, tpr, label=f'ROC curve (area = {auc_val:.4f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve ({best_name})')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(screenshots_dir, 'roc_curve.png'), bbox_inches='tight')
        plt.close()

    # 5. Feature Importance (if applicable)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10,6))
        plt.title("Feature Importances")
        plt.bar(range(X_test.shape[1]), importances[indices], align="center")
        plt.xticks(range(X_test.shape[1]), X_test.columns[indices], rotation=90)
        plt.xlim([-1, X_test.shape[1]])
        plt.tight_layout()
        plt.savefig(os.path.join(screenshots_dir, 'feature_importance.png'), bbox_inches='tight')
        plt.close()

    print("Evaluation complete. Reports and screenshots saved.")
    return comparison_df, best_name
