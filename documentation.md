# Project Documentation: Loan Approval Predictor

## 1. Introduction
The **Loan Approval Predictor** is a Machine Learning project designed to automate the loan eligibility process. Financial institutions receive thousands of loan applications daily, and manually determining the credibility of an applicant is a time-consuming and error-prone task. This system attempts to solve this problem by leveraging historical data to predict if an applicant is eligible for a loan.

## 2. Dataset
We utilized a publicly available Loan Approval dataset comprising various applicant-specific details.
* **Target Variable:** `Loan_Status` (1 for Approved, 0 for Rejected).
* **Independent Variables:** `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`.

## 3. Methodology
The project follows a standard Data Science lifecycle:
1. Data Extraction
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Model Training & Hyperparameter Setup
5. Model Evaluation & Selection
6. Prediction & Deployment readiness

## 4. EDA (Exploratory Data Analysis)
Key findings during EDA:
* A strong correlation was found between `Credit_History` and `Loan_Status`. Applicants with a credit history of 1.0 are significantly more likely to be approved.
* The income distributions (`ApplicantIncome`, `CoapplicantIncome`) are highly right-skewed, indicating the presence of outliers or high-income individuals.
* `Property_Area` also plays a role, with Semiurban areas having a higher approval rate compared to Rural and Urban areas.

## 5. Preprocessing
To prepare the dataset for machine learning:
* **Missing Values:** Categorical columns were imputed with the mode, while numerical columns were imputed with the median.
* **Encoding:** Categorical variables were converted to numerical representations using One-Hot Encoding (via `pd.get_dummies`).
* **Scaling:** `StandardScaler` was applied to ensure all features contribute equally, mitigating the impact of drastically different scales between variables like `ApplicantIncome` and `Credit_History`.

## 6. Algorithms
We evaluated five different classification algorithms:
1. **Logistic Regression:** A baseline linear model for binary classification.
2. **Decision Tree:** A non-linear model capturing complex decision rules.
3. **Random Forest:** An ensemble method that improves upon Decision Trees by reducing variance.
4. **Support Vector Machine (SVM):** A model finding the optimal hyperplane to separate classes.
5. **XGBoost:** A highly optimized gradient boosting algorithm.

## 7. Evaluation
The models were evaluated using:
* **Accuracy:** Overall correctness.
* **Precision & Recall:** Given class imbalance, focusing on how well we predict actual positives (Approved).
* **F1-Score:** Harmonic mean of precision and recall.
* **ROC-AUC:** Area under the Receiver Operating Characteristic curve.

## 8. Results
After testing, **Logistic Regression** and **Support Vector Machine** achieved identical top performance (F1-Score: 0.8844, Recall: 0.9420). Logistic Regression was preferred due to a slightly higher ROC-AUC (0.8469 vs 0.8058) and interpretability.

## 9. Conclusion
The pipeline successfully learns from applicant profiles and accurately predicts loan eligibility. The heavy reliance on Credit History confirms standard financial intuitions. The developed project is robust, modular, and handles incoming raw data effectively through the saved `preprocessor.joblib`.

## 10. Future Scope
* Implementing advanced missing value imputation (e.g., KNNImputer).
* Combining `ApplicantIncome` and `CoapplicantIncome` into a single `TotalIncome` feature.
* Applying SMOTE to handle class imbalance if the dataset is skewed towards approvals.
* Creating a REST API using FastAPI to serve the predictive model to a frontend web application.
