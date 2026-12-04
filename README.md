# Customer Churn Analysis and Prediction
SaiKet Systems - Data Analysis Internship (Tasks 1-4 of 6 completed)

Dataset: Telco Customer Churn (7,043 customers, 21 columns).

## Structure
```
data/        raw CSV + cleaned / encoded / segmented outputs
src/         task1_cleaning.py, task2_eda.py, task3_segmentation.py, task4_model.py, build_report.py
outputs/     figures + result text files
Customer_Churn_Analysis_Report.pdf   full report
```

## Run
```
pip install -r requirements.txt
cd src
python task1_cleaning.py
python task2_eda.py
python task3_segmentation.py
python task4_model.py
python build_report.py
```

## Key findings
- Overall churn: 26.5%
- Month-to-month contracts churn 42.7% vs 2.8% on two-year
- Customers in first 12 months churn 47.4%; electronic-check users 45.3%
- New, month-to-month, high-bill segment churns 69%
- Logistic Regression: ROC-AUC 0.84, recall 78% (balanced)
