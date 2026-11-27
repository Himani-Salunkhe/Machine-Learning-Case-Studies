# Machine Learning Case Studies

A collection of standalone Python examples covering classification, regression, clustering, model evaluation, and interactive visualizations. Most scripts load a CSV dataset, train a scikit-learn model, and print results; some also plot results or provide a Streamlit interface.

## Case studies

| Script | What it demonstrates |
| --- | --- |
| `Advertising_Agency.py` | Linear regression to estimate sales from TV, radio, and newspaper advertising spend; saves a model for the dashboard. |
| `Customer_Loan_Approval.py` | Logistic regression, K-nearest neighbors, decision tree, and hard/soft voting classifiers. |
| `Dashboard_Advertising_Agency.py` | Streamlit form for estimating advertising sales using the saved linear regression model. |
| `Dashboard_Customer_Churn.py` | Streamlit form for predicting customer churn using a saved logistic regression model. |
| `Employee_Attrition.py` | MLP classifier for employee attrition; reports evaluation results and displays the training loss curve in Streamlit. |
| `Ensemble_California_Bagging.py` | Bagging regression for California housing data. |
| `Ensemble_California_Boosting.py` | Gradient-boosting regression for California housing data. |
| `Fraudulent_Transaction_Detection.py` | Decision tree, bagging, random forest, AdaBoost, and voting classifiers for fraud detection. |
| `Individual_BreastCancer_Logistic.py` | Logistic regression for breast-cancer classification. |
| `Iris_classification.py` | Decision-tree classification and a scatter plot for the Iris dataset. |
| `Loan_Default_prediction_system.py` | MLP classifier for loan-default risk; includes a training loss curve. |
| `Mall_Customers_Spendings.py` | K-means customer segmentation and an elbow-method plot displayed in Streamlit. |
| `ML_Customer_Churn_Final.py` | Logistic-regression training and evaluation for customer churn; saves a model for the dashboard. |
| `Titanic_Survival_Predictor.py` | Data preprocessing, logistic-regression training, evaluation, and model saving for Titanic survival. |
| `WinePredictor.py` | K-nearest-neighbors classification and an accuracy-versus-K plot for wine data. |

## Datasets

The `Datasets/` directory contains:

- `Advertising.csv`
- `breast-cancer-wisconsin.csv`
- `breast_cancer.csv`
- `california_housing.csv`
- `customer_churn.csv`
- `customer_loan_approval.xlsx`
- `Employee_Attrition.csv`
- `Fraudulent_Transaction_Detection.csv`
- `fraud_detection_dataset.csv`
- `iris.csv`
- `Loan_Default.csv`
- `Mall_Customers.csv`
- `MarvellousTitanicDataset.csv`
- `WinePredictor.csv`

Some scripts read a bare filename (for example, `iris.csv`) from the current working directory instead of from `Datasets/`. Run scripts from the repository root and check each script's `read_csv` path; if necessary, update it to `Datasets/<filename>`. `Customer_Loan_Approval.py` currently expects `customer_loan_approval.csv`, while the repository provides `customer_loan_approval.xlsx`.

## Setup

Use Python and install the libraries used by the examples:

```cmd
py -m pip install pandas numpy scikit-learn matplotlib joblib streamlit
```

## Running the examples

Run a standalone case study from the repository root:

```cmd
py Advertising_Agency.py
```

Launch the Streamlit visualizations and dashboards with:

```cmd
py -m streamlit run Mall_Customers_Spendings.py
py -m streamlit run Employee_Attrition.py
```

The advertising and customer-churn dashboards require their model files to be generated first:

```cmd
py Advertising_Agency.py
py -m streamlit run Dashboard_Advertising_Agency.py

py ML_Customer_Churn_Final.py
py -m streamlit run Dashboard_Customer_Churn.py
```

Other case studies can be run with `py <script-name>.py`. Check their dataset paths first, as noted above.
