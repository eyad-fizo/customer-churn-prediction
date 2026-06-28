# =============================================================================
# Synthetic Data Generator - Customer Churn Dataset
# Generates a realistic sample dataset for the churn prediction project.
# Run this once to create data/customer_churn_sample_100.csv
# =============================================================================

import numpy as np
import pandas as pd

np.random.seed(42)

N = 300  # number of customers (bumped up from 100 for more stable model metrics)

contract_types = ['Month-to-Month', 'One Year', 'Two Year']
internet_services = ['DSL', 'Fiber Optic', 'No']
payment_methods = ['Electronic Check', 'Mailed Check', 'Bank Transfer', 'Credit Card']

contract_weights = [0.55, 0.25, 0.20]
internet_weights = [0.35, 0.45, 0.20]
payment_weights = [0.30, 0.20, 0.25, 0.25]

rows = []
for i in range(1, N + 1):
    contract = np.random.choice(contract_types, p=contract_weights)
    internet = np.random.choice(internet_services, p=internet_weights)
    payment = np.random.choice(payment_methods, p=payment_weights)

    tenure = max(0, int(np.random.exponential(20)))
    tenure = min(tenure, 72)

    base_charge = {'DSL': 45, 'Fiber Optic': 80, 'No': 25}[internet]
    monthly_charge = round(base_charge + np.random.normal(0, 8), 2)
    monthly_charge = max(18.0, monthly_charge)

    total_charge = round(monthly_charge * tenure + np.random.normal(0, 20), 2)
    total_charge = max(0.0, total_charge)

    service_calls = np.random.poisson(1.5)
    if contract == 'Month-to-Month':
        service_calls += np.random.poisson(0.8)

    # Churn probability model: higher for month-to-month, low tenure,
    # high monthly charges, and many service calls.
    churn_score = 0
    churn_score += 0.45 if contract == 'Month-to-Month' else (0.15 if contract == 'One Year' else 0.0)
    churn_score += 0.30 if tenure < 6 else (0.15 if tenure < 12 else 0.0)
    churn_score += 0.20 if monthly_charge > 75 else 0.0
    churn_score += 0.08 * min(service_calls, 5)
    churn_score += np.random.normal(0, 0.12)

    churn = 'Yes' if churn_score > 0.68 else 'No'

    rows.append({
        'CustomerID': f"CUST{i:04d}",
        'TenureMonths': tenure,
        'MonthlyCharges': monthly_charge,
        'TotalCharges': total_charge,
        'CustomerServiceCalls': int(service_calls),
        'ContractType': contract,
        'InternetService': internet,
        'PaymentMethod': payment,
        'Churn': churn
    })

df = pd.DataFrame(rows)

# Inject a tiny bit of realistic messiness (commented out by default to keep
# the pipeline simple for grading/demo purposes; uncomment to stress-test
# your preprocessing code):
# df.loc[np.random.choice(df.index, 3), 'TotalCharges'] = np.nan

output_path = '../data/customer_churn_sample_100.csv'
df.to_csv(output_path, index=False)

print(f"Generated {len(df)} customer records -> {output_path}")
print(f"Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.1f}%")
print(df.head())
