# Customer Churn Prediction

Machine learning project that predicts whether a telecom customer will churn (cancel their subscription) using demographic, billing, and service-usage data. Built for ESOF325 by team DataForge.

## Overview

The pipeline loads customer data, performs exploratory data analysis, trains three classification models, and compares their performance to identify the strongest churn predictors.

**Models compared:** Logistic Regression, Decision Tree, Random Forest

**Best result (sample dataset):** Random Forest — 91.7% accuracy, F1-score 0.89, ROC-AUC 0.95

## Key Findings

- **Contract type is the strongest churn predictor.** Month-to-month customers churn at roughly 7x the rate of two-year contract customers.
- Customers with higher monthly charges and fewer months of tenure are significantly more likely to churn.
- Frequent customer service calls correlate strongly with churn — customers who churned averaged almost twice as many service calls as those who stayed.

## Project Structure

```
customer-churn-prediction/
├── data/
│   └── customer_churn_sample_100.csv   # sample dataset (synthetic)
├── src/
│   ├── churn_analysis.py               # main analysis & ML pipeline
│   └── generate_data.py                # synthetic data generator
├── visuals/
│   ├── eda_analysis.png
│   └── churn_comprehensive_analysis.png
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
```

### 2. (Optional) Regenerate the sample dataset

A ready-to-use dataset is already included in `data/`. To generate a fresh one:

```bash
cd src
python generate_data.py
```

### 3. Run the analysis

```bash
cd src
python churn_analysis.py
```

This prints a full console report (data overview, preprocessing steps, model metrics, business insights) and saves two dashboard images to `visuals/`.

## Using Your Own Data

Replace `data/customer_churn_sample_100.csv` with your own dataset, keeping these columns:

| Column | Type | Description |
|---|---|---|
| `TenureMonths` | numeric | Months as a customer |
| `MonthlyCharges` | numeric | Monthly bill amount |
| `TotalCharges` | numeric | Cumulative billed amount |
| `CustomerServiceCalls` | numeric | Number of support calls made |
| `ContractType` | categorical | Month-to-Month / One Year / Two Year |
| `InternetService` | categorical | DSL / Fiber Optic / No |
| `PaymentMethod` | categorical | Electronic Check / Mailed Check / Bank Transfer / Credit Card |
| `Churn` | categorical | Yes / No (target variable) |

## Tech Stack

- **Python 3** — pandas, NumPy for data handling
- **scikit-learn** — model training and evaluation
- **Matplotlib / Seaborn** — visualizations

## Sample Output

![EDA Dashboard](visuals/eda_analysis.png)
![Results Dashboard](visuals/churn_comprehensive_analysis.png)

## Authors

Team DataForge — ESOF325, Fall 2025-26
