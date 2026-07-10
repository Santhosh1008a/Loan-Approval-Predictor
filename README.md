# Loan Approval Predictor

**Intern ID:** CTTS057
**Full Name:** Santhosh Kumar.S
**No. of Weeks:** 6 Weeks
**Project Name:** Loan Approval Predictor

## Project Scope
The goal of this project is to build an end-to-end Machine Learning pipeline that predicts whether a loan application will be approved or rejected based on applicant details such as income, education, credit history, and property area. It handles the complete lifecycle from data extraction and cleaning to model training, evaluation, and finally, prediction.

## Workflow
1. **Data Collection:** Load a real-world dataset (`LoanApprovalPrediction.csv`).
2. **Exploratory Data Analysis (EDA):** Visualize distributions and relationships among features.
3. **Preprocessing:** Handle missing values, encode categorical features, scale numeric data, and split into training/testing sets.
4. **Model Training:** Train multiple machine learning models (Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost).
5. **Evaluation & Selection:** Compare models based on specific metrics (F1 Score, Recall) and select the best performing model.
6. **Prediction:** Deploy the saved model and preprocessor to predict the loan status for new applicants.

## Technologies Used
* **Language:** Python 3.11
* **Libraries:** pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, joblib
* **Tools:** Jupyter Notebook

## Model Comparison
The following metrics were generated during the execution of the pipeline on the test dataset (20% split):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.8283 | 0.8333 | 0.9420 | **0.8844** | 0.8469 |
| **Decision Tree** | 0.6970 | 0.8305 | 0.7101 | 0.7656 | 0.6884 |
| **Random Forest** | 0.8081 | 0.8378 | 0.8986 | 0.8671 | 0.8205 |
| **Support Vector Machine** | 0.8283 | 0.8333 | 0.9420 | 0.8844 | 0.8058 |
| **XGBoost** | 0.7475 | 0.8235 | 0.8116 | 0.8175 | 0.8256 |

*Based on highest F1-Score and ROC-AUC, **Logistic Regression** was chosen as the best model.*

## Results (Generated from Execution)
* The selected best model achieved an **Accuracy of 82.83%** and an **F1-Score of 88.44%**.
* The **Recall** for the Approved class is **94.20%**, meaning the model is highly effective at identifying eligible loan applicants.
* Complete evaluation reports including Confusion Matrix and ROC Curves have been saved in the `screenshots/` directory.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repo_url>
   cd Loan-Approval-Predictor
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the complete pipeline:**
   ```bash
   python main.py
   ```
   *This script will run EDA, preprocessing, model training, evaluation, and save the best model to the `models/` folder.*

4. **Run a single prediction:**
   ```bash
   python src/predict.py
   ```

*(Note: If screenshots such as `terminal_execution.png`, `folder_structure.png`, and `prediction_output.png` appear blank, please capture your terminal window manually after running `python main.py` and replace the placeholder files in the `screenshots/` folder).*

## Future Improvements
* Integration with a Web Framework (Flask/Django/FastAPI) to provide a UI for predictions.
* Utilizing hyperparameter tuning (GridSearchCV / RandomizedSearchCV) to further optimize the models.
* Testing on significantly larger datasets to generalize better to different demographics.

## Outputs
All generated EDA visualizations and metric comparison tables are stored in the `outputs/` folder. Classification Reports and graphical evaluation curves are stored in the `screenshots/` folder.
