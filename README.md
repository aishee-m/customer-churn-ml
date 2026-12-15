# Customer Churn Prediction — End-to-End ML Service

An end-to-end machine learning project to predict customer churn using telecommunications customer data. The project covers exploratory data analysis, preprocessing, classification models, model evaluation, experiment tracking, and eventual deployment through a REST API.

**Status:** Milestone 1 complete — Data exploration and cleaning.

## 1. Problem Statement

**Business Problem:** A telecommunications company wants to identify customers at high risk of leaving so its retention team can prioritize outreach. One proposed use case is targeting the 10% of customers with the highest predicted churn risk.

**Machine Learning Objective:** Develop a binary classification model that estimates the probability of customer churn based on account information, billing history, subscribed services, and customer characteristics.

The eventual service will return a churn probability and risk classification for each customer.

## 2. Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [IBM Telco Customer Churn — GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

| Property | Description |
|---|---|
| Total records | 7,043 customers |
| Total columns | 21 |
| Target variable | `Churn` (Yes / No) |
| Feature types | Numerical and categorical |
| Churned customers | 1,869 (26.54%) |
| Retained customers | 5,174 (73.46%) |

The dataset includes customer demographics, contract types, internet services, payment methods, monthly charges, total charges, and tenure.

## 3. Exploratory Data Analysis

The initial EDA is available in [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb).

### Data Quality and Cleaning

- Inspected dataset schema, column types, missing values, and duplicate records.
- Identified 11 blank values in `TotalCharges`, all associated with customers having `tenure = 0`.
- Converted `TotalCharges` from string to numeric.
- Imputed zero for the 11 affected records based on the assumption that these accounts had not yet accumulated charges.
- Preserved all 7,043 customer records.

### Key Findings

| Feature | Observation |
|---|---|
| Contract | Month-to-month customers exhibit the highest churn rate (42.7%). |
| Tenure | Customers with 0–12 months of tenure have a 47.4% churn rate, compared with 9.5% for customers with 49–72 months. |
| MonthlyCharges | Churned customers have higher average monthly charges ($74.44 vs. $61.27). |
| InternetService | Fiber-optic customers have the highest observed churn rate (41.9%). |
| PaymentMethod | Electronic-check customers have the highest observed churn rate (45.3%). |
| Contract vs. Tenure | Longer contract durations are associated with higher customer tenure. |

These findings describe associations rather than causal relationships. The independent predictive contribution of each feature will be evaluated during modeling.

## 4. Technology Stack

**Currently used:**
- Python 3.12
- Pandas and NumPy
- Matplotlib and Seaborn
- Jupyter notebooks
- Git and GitHub

**Planned:**
- scikit-learn and XGBoost for modeling
- MLflow for experiment tracking
- FastAPI and Pydantic for inference
- Docker for containerization
- pytest and GitHub Actions for testing and CI

## 5. Reproducing the EDA

Clone the repository:

```bash
git clone https://github.com/aishee-m/customer-churn-ml.git
cd customer-churn-ml
```

Create a Python 3.12 virtual environment and activate it.

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the current EDA dependencies:

```powershell
python -m pip install numpy pandas matplotlib seaborn ipykernel
```
Download the dataset from IBM's public repository and save it to `data/raw/Telco-Customer-Churn.csv`.

Run `notebooks/01_EDA.ipynb` using the virtual environment as the Jupyter kernel.

## 6. Current Limitations

- The dataset is cross-sectional and does not contain a complete time-stamped history of customer behavior.
- Exploratory relationships do not establish causation.
- No predictive models have been trained or evaluated yet.
- Model performance, calibration, and deployment benchmarks will be documented in subsequent milestones.