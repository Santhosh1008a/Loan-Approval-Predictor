import joblib
import pandas as pd
import os

def predict_single_applicant(sample_data, model_path='models/best_model.joblib', preprocessor_path='models/preprocessor.joblib'):
    """
    Loads the trained model and preprocessor to predict loan status
    for a given sample applicant.
    """
    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        print("Model or preprocessor not found. Please run main.py first.")
        return

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    # Convert sample dict to dataframe
    df_sample = pd.DataFrame([sample_data])

    # 1. Apply Categorical Imputer
    if preprocessor['cat_imputer'] is not None and len(preprocessor['cat_cols']) > 0:
        df_sample[preprocessor['cat_cols']] = preprocessor['cat_imputer'].transform(df_sample[preprocessor['cat_cols']])

    # 2. Apply Numerical Imputer
    if preprocessor['num_imputer'] is not None and len(preprocessor['num_cols']) > 0:
        df_sample[preprocessor['num_cols']] = preprocessor['num_imputer'].transform(df_sample[preprocessor['num_cols']])

    # 3. Encoding
    # Use the same get_dummies approach and align with trained columns
    df_encoded = pd.get_dummies(df_sample, columns=preprocessor['cat_cols'])

    # Align columns to ensure exact match with training data (filling missing cols with 0)
    for col in preprocessor['encoded_columns']:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    # Ensure correct order
    df_encoded = df_encoded[preprocessor['encoded_columns']]

    # 4. Scaling
    df_scaled = preprocessor['scaler'].transform(df_encoded)
    df_scaled = pd.DataFrame(df_scaled, columns=preprocessor['encoded_columns'])

    # 5. Predict
    prediction = model.predict(df_scaled)[0]

    result = "Loan Approved" if prediction == 1 else "Loan Rejected"

    print("\\n==========================")
    print("   PREDICTION OUTPUT      ")
    print("==========================")
    print(f"Applicant Profile:")
    for k, v in sample_data.items():
        print(f"  {k}: {v}")
    print("\\nResult:", result)
    print("==========================\\n")

    return result

if __name__ == '__main__':
    # Sample Applicant Based on Dataset Schema
    sample_applicant = {
        'Gender': 'Male',
        'Married': 'Yes',
        'Dependents': '1',
        'Education': 'Graduate',
        'Self_Employed': 'No',
        'ApplicantIncome': 5000,
        'CoapplicantIncome': 2000,
        'LoanAmount': 150,
        'Loan_Amount_Term': 360,
        'Credit_History': 1.0,
        'Property_Area': 'Urban'
    }

    predict_single_applicant(sample_applicant)
