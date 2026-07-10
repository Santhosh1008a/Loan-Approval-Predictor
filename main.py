import os
from src.eda import perform_eda
from src.preprocessing import load_data, preprocess_data, get_train_test_split
from src.train_model import train_and_select_best_model
from src.evaluate import evaluate_models
from src.predict import predict_single_applicant

def main():
    print("==========================================")
    print("       LOAN APPROVAL PREDICTOR PIPELINE   ")
    print("==========================================\n")

    data_path = 'dataset/LoanApprovalPrediction.csv'
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please place the dataset and try again.")
        return

    # 1. Load Data
    print("[1/6] Loading Dataset...")
    df = load_data(data_path)
    print(f"Data loaded. Shape: {df.shape}")

    # 2. EDA
    print("\n[2/6] Performing Exploratory Data Analysis...")
    perform_eda(df)

    # 3. Preprocessing
    print("\n[3/6] Preprocessing Data...")
    X_scaled, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = get_train_test_split(X_scaled, y)
    print(f"Train data shape: {X_train.shape}, Test data shape: {X_test.shape}")

    # 4. Training and Model Selection
    print("\n[4/6] Training Models and Selecting Best Model...")
    results, best_model_name, best_model = train_and_select_best_model(X_train, y_train, X_test, y_test)

    # 5. Evaluation
    print("\n[5/6] Evaluating Models and Generating Reports...")
    evaluate_models(results, X_test, y_test)

    # 6. Prediction Example
    print("\n[6/6] Running Sample Prediction...")
    sample_applicant = {
        'Gender': 'Female',
        'Married': 'No',
        'Dependents': '0',
        'Education': 'Graduate',
        'Self_Employed': 'No',
        'ApplicantIncome': 4547,
        'CoapplicantIncome': 0.0,
        'LoanAmount': 115.0,
        'Loan_Amount_Term': 360.0,
        'Credit_History': 1.0,
        'Property_Area': 'Semiurban'
    }
    predict_single_applicant(sample_applicant)

    print("\nPipeline execution finished successfully!")
    print("Please check 'outputs/' and 'screenshots/' directories for generated files.")
    print("==========================================")

if __name__ == '__main__':
    main()
