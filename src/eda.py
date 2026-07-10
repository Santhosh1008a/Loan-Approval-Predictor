import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df, outputs_dir='outputs'):
    """
    Performs Exploratory Data Analysis and saves the required plots.
    """
    if not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir)

    # 1. Loan Status Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='Loan_Status')
    plt.title('Loan Status Distribution')
    plt.savefig(os.path.join(outputs_dir, 'loan_status_distribution.png'))
    plt.close()

    # 2. Applicant Income Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(data=df, x='ApplicantIncome', kde=True, bins=30)
    plt.title('Applicant Income Distribution')
    plt.savefig(os.path.join(outputs_dir, 'applicant_income_distribution.png'))
    plt.close()

    # 3. Coapplicant Income Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(data=df, x='CoapplicantIncome', kde=True, bins=30)
    plt.title('Coapplicant Income Distribution')
    plt.savefig(os.path.join(outputs_dir, 'coapplicant_income_distribution.png'))
    plt.close()

    # 4. Loan Amount Distribution
    plt.figure(figsize=(8,5))
    sns.histplot(data=df, x='LoanAmount', kde=True, bins=30)
    plt.title('Loan Amount Distribution')
    plt.savefig(os.path.join(outputs_dir, 'loan_amount_distribution.png'))
    plt.close()

    # 5. Education vs Loan Status
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='Education', hue='Loan_Status')
    plt.title('Education vs Loan Status')
    plt.savefig(os.path.join(outputs_dir, 'education_vs_loan_status.png'))
    plt.close()

    # 6. Credit History vs Loan Status
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='Credit_History', hue='Loan_Status')
    plt.title('Credit History vs Loan Status')
    plt.savefig(os.path.join(outputs_dir, 'credit_history_vs_loan_status.png'))
    plt.close()

    # 7. Property Area vs Loan Status
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='Property_Area', hue='Loan_Status')
    plt.title('Property Area vs Loan Status')
    plt.savefig(os.path.join(outputs_dir, 'property_area_vs_loan_status.png'))
    plt.close()

    # Generate numeric representation for correlations
    df_numeric = df.select_dtypes(include=['float64', 'int64']).copy()
    # If Loan_Status is categorical, we map it temporarily for correlation
    if 'Loan_Status' in df.columns and df['Loan_Status'].dtype == 'O':
        df_numeric['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

    # 8. Correlation Heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(df_numeric.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(os.path.join(outputs_dir, 'correlation_heatmap.png'))
    plt.close()

    # 9. Pairplot (Top Important Features)
    features_for_pairplot = ['ApplicantIncome', 'LoanAmount', 'Credit_History', 'Loan_Status']
    features_present = [f for f in features_for_pairplot if f in df.columns]

    if len(features_present) > 1:
        sns.pairplot(df[features_present].dropna(), hue='Loan_Status', diag_kind='kde')
        plt.savefig(os.path.join(outputs_dir, 'pairplot.png'))
        plt.close()

    print("EDA completed. Graphs saved to 'outputs/' folder.")
