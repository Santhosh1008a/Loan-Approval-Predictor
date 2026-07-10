import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

def load_data(filepath):
    """Loads the dataset from the specified path."""
    return pd.read_csv(filepath)

def preprocess_data(df, save_path='models/preprocessor.joblib'):
    """
    Performs preprocessing on the dataframe:
    - Drops Loan_ID
    - Handles missing values
    - Removes duplicates
    - Encodes categorical variables
    - Scales numerical variables
    Returns the preprocessed X and y.
    """
    print("Starting Preprocessing...")

    # 1. Duplicate removal
    df = df.drop_duplicates()

    # 2. Drop Loan_ID and Unnamed: 0 if present
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)

    # Separate target
    target_col = 'Loan_Status'
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Check if target is categorical ('Y'/'N') or numeric (1/0)
    # The DPhi dataset uses 1/0 for Loan_Status, we will map it if needed
    if df[target_col].dtype == 'O':
        df[target_col] = df[target_col].map({'Y': 1, 'N': 0})

    y = df[target_col]
    X = df.drop(target_col, axis=1)

    # Identify categorical and numerical columns
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    # 3. Missing Value Handling
    # For categorical, impute with mode
    cat_imputer = SimpleImputer(strategy='most_frequent')
    if len(cat_cols) > 0:
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

    # For numerical, impute with median
    num_imputer = SimpleImputer(strategy='median')
    if len(num_cols) > 0:
        X[num_cols] = num_imputer.fit_transform(X[num_cols])

    # 4. Encoding
    # Use pandas get_dummies for One-Hot Encoding (or Label Encoding)
    # To keep it consistent for future predictions, we will save the exact columns
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    encoded_columns = X_encoded.columns.tolist()

    # 5. Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    X_scaled = pd.DataFrame(X_scaled, columns=encoded_columns)

    # Save preprocessing objects (imputers, scaler, column names) to apply during prediction
    if not os.path.exists('models'):
        os.makedirs('models')

    preprocessor = {
        'cat_imputer': cat_imputer if len(cat_cols) > 0 else None,
        'num_imputer': num_imputer if len(num_cols) > 0 else None,
        'scaler': scaler,
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'encoded_columns': encoded_columns
    }
    joblib.dump(preprocessor, save_path)
    print(f"Preprocessing complete. Preprocessor saved to {save_path}")

    return X_scaled, y

def get_train_test_split(X, y, test_size=0.2, random_state=42):
    """Splits data into train and test sets (80/20)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
