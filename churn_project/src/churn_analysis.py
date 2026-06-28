# =============================================================================
# Refactored version: same analysis pipeline as the original notebook-style
# script, reorganized into reusable functions so it can be imported, tested,
# and run end-to-end from the command line with `python churn_analysis.py`.
# =============================================================================

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

DATA_PATH = "../data/customer_churn_sample_100.csv"
VISUALS_DIR = "../visuals"

CATEGORICAL_COLUMNS = ["ContractType", "InternetService", "PaymentMethod", "Churn"]
FEATURE_COLUMNS = [
    "TenureMonths",
    "MonthlyCharges",
    "TotalCharges",
    "CustomerServiceCalls",
    "ContractType_encoded",
    "InternetService_encoded",
    "PaymentMethod_encoded",
]


# =============================================================================
# 1. DATA LOADING
# =============================================================================
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the churn dataset and print a quick overview."""
    df = pd.read_csv(path)

    print("=" * 60)
    print("ESOF325 - CUSTOMER CHURN PREDICTION ANALYSIS")
    print("GROUP: DATAFORGE")
    print("=" * 60)

    print("\n" + "=" * 30)
    print("DATASET OVERVIEW")
    print("=" * 30)
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())

    churn_counts = df["Churn"].value_counts()
    churn_rate = churn_counts.get("Yes", 0) / len(df) * 100
    print(f"\nChurn rate: {churn_rate:.2f}%")

    return df


# =============================================================================
# 2. PREPROCESSING
# =============================================================================
def preprocess(df: pd.DataFrame):
    """Encode categoricals, split train/test, and scale features.

    Returns a dict with everything downstream steps need, so the function
    can be unit-tested in isolation from plotting/printing side effects.
    """
    print("\n" + "=" * 30)
    print("DATA PREPROCESSING")
    print("=" * 30)

    missing = df.isnull().sum()
    if missing.any():
        print("Missing values found:")
        print(missing[missing > 0])
    else:
        print("No missing values found.")

    label_encoders = {}
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        df[col + "_encoded"] = le.fit_transform(df[col])
        label_encoders[col] = le

    X = df[FEATURE_COLUMNS]
    y = df["Churn_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")

    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "label_encoders": label_encoders,
    }


# =============================================================================
# 3. EXPLORATORY DATA ANALYSIS
# =============================================================================
def run_eda(df: pd.DataFrame, save_dir: str = VISUALS_DIR):
    """Generate and save the EDA dashboard."""
    print("\n" + "=" * 30)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 30)

    churn_counts = df["Churn"].value_counts()

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("Exploratory Data Analysis - Customer Churn", fontsize=16, fontweight="bold")

    axes[0, 0].pie(
        churn_counts.values,
        labels=churn_counts.index,
        autopct="%1.1f%%",
        colors=["lightgreen", "lightcoral"],
        startangle=90,
    )
    axes[0, 0].set_title("Customer Churn Distribution")

    df.boxplot(column="TenureMonths", by="Churn", ax=axes[0, 1])
    axes[0, 1].set_title("Tenure Distribution by Churn Status")
    axes[0, 1].set_ylabel("Tenure (Months)")

    df.boxplot(column="MonthlyCharges", by="Churn", ax=axes[1, 0])
    axes[1, 0].set_title("Monthly Charges Distribution by Churn Status")
    axes[1, 0].set_ylabel("Monthly Charges ($)")

    service_calls_churn = df.groupby("Churn")["CustomerServiceCalls"].mean()
    axes[1, 1].bar(
        service_calls_churn.index, service_calls_churn.values, color=["lightgreen", "lightcoral"]
    )
    axes[1, 1].set_title("Average Service Calls by Churn Status")
    axes[1, 1].set_ylabel("Average Number of Service Calls")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/eda_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_dir}/eda_analysis.png")


# =============================================================================
# 4. MODEL TRAINING AND EVALUATION
# =============================================================================
def train_and_evaluate(prepped: dict) -> dict:
    """Train Logistic Regression, Decision Tree, and Random Forest models."""
    print("\n" + "=" * 30)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 30)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5),
    }

    results = {}
    for name, model in models.items():
        print(f"\n{'-' * 20} {name} {'-' * 20}")

        if name == "Logistic Regression":
            model.fit(prepped["X_train_scaled"], prepped["y_train"])
            y_pred = model.predict(prepped["X_test_scaled"])
            y_pred_proba = model.predict_proba(prepped["X_test_scaled"])[:, 1]
        else:
            model.fit(prepped["X_train"], prepped["y_train"])
            y_pred = model.predict(prepped["X_test"])
            y_pred_proba = model.predict_proba(prepped["X_test"])[:, 1]

        y_test = prepped["y_test"]
        results[name] = {
            "model": model,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_pred_proba),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

        r = results[name]
        print(f"Accuracy: {r['accuracy']:.4f} | Precision: {r['precision']:.4f} | "
              f"Recall: {r['recall']:.4f} | F1: {r['f1_score']:.4f} | "
              f"ROC-AUC: {r['roc_auc']:.4f}")
        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    return results


# =============================================================================
# 5. DASHBOARD VISUALIZATION
# =============================================================================
def plot_results(df: pd.DataFrame, results: dict, y_test: pd.Series, save_dir: str = VISUALS_DIR):
    """Build the comprehensive results dashboard (feature importance, ROC, etc.)."""
    print("\n" + "=" * 30)
    print("VISUALIZATIONS AND ANALYSIS")
    print("=" * 30)

    fig, axes = plt.subplots(2, 3, figsize=(20, 15))
    fig.suptitle(
        "Customer Churn Prediction - Comprehensive Analysis Dashboard",
        fontsize=18,
        fontweight="bold",
    )

    churn_counts = df["Churn"].value_counts()
    axes[0, 0].pie(
        churn_counts.values,
        labels=churn_counts.index,
        autopct="%1.1f%%",
        colors=["lightgreen", "lightcoral"],
        startangle=90,
    )
    axes[0, 0].set_title("Customer Churn Distribution", fontweight="bold")

    rf_model = results["Random Forest"]["model"]
    feature_importance = pd.DataFrame(
        {"feature": FEATURE_COLUMNS, "importance": rf_model.feature_importances_}
    ).sort_values("importance", ascending=True)

    bars = axes[0, 1].barh(
        feature_importance["feature"], feature_importance["importance"], color="skyblue"
    )
    axes[0, 1].set_title("Feature Importance (Random Forest)", fontweight="bold")
    for bar in bars:
        width = bar.get_width()
        axes[0, 1].text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                         f"{width:.3f}", ha="left", va="center")

    metrics_comparison = pd.DataFrame(
        {
            model: [r["accuracy"], r["precision"], r["recall"], r["f1_score"]]
            for model, r in results.items()
        },
        index=["Accuracy", "Precision", "Recall", "F1-Score"],
    )
    metrics_comparison.T.plot(kind="bar", ax=axes[0, 2], width=0.8)
    axes[0, 2].set_title("Model Performance Comparison", fontweight="bold")
    axes[0, 2].tick_params(axis="x", rotation=45)
    axes[0, 2].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    axes[0, 2].grid(True, alpha=0.3)

    best_model_name = max(results.keys(), key=lambda x: results[x]["f1_score"])
    best = results[best_model_name]
    sns.heatmap(
        best["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"], ax=axes[1, 0],
    )
    axes[1, 0].set_title(
        f"Confusion Matrix - {best_model_name}\n(F1-Score: {best['f1_score']:.3f})",
        fontweight="bold",
    )

    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["probabilities"])
        axes[1, 1].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {r['roc_auc']:.3f})")
    axes[1, 1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Classifier")
    axes[1, 1].set_xlabel("False Positive Rate", fontweight="bold")
    axes[1, 1].set_ylabel("True Positive Rate", fontweight="bold")
    axes[1, 1].set_title("ROC Curves - Model Comparison", fontweight="bold")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    contract_churn_rates = df.groupby("ContractType")["Churn_encoded"].mean() * 100
    contract_churn_rates.plot(kind="bar", ax=axes[1, 2], color="lightcoral")
    axes[1, 2].set_title("Churn Rate by Contract Type", fontweight="bold")
    axes[1, 2].set_ylabel("Churn Rate (%)")
    axes[1, 2].tick_params(axis="x", rotation=45)
    for i, v in enumerate(contract_churn_rates):
        axes[1, 2].text(i, v + 1, f"{v:.1f}%", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/churn_comprehensive_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_dir}/churn_comprehensive_analysis.png")

    return best_model_name, feature_importance


# =============================================================================
# 6. INSIGHTS & SUMMARY
# =============================================================================
def print_summary(df: pd.DataFrame, results: dict, feature_importance: pd.DataFrame):
    print("\n" + "=" * 50)
    print("COMPREHENSIVE PERFORMANCE SUMMARY")
    print("=" * 50)

    performance_df = pd.DataFrame({
        "Model": list(results.keys()),
        "Accuracy": [r["accuracy"] for r in results.values()],
        "Precision": [r["precision"] for r in results.values()],
        "Recall": [r["recall"] for r in results.values()],
        "F1-Score": [r["f1_score"] for r in results.values()],
        "ROC-AUC": [r["roc_auc"] for r in results.values()],
    })
    print(performance_df.round(4).to_string(index=False))

    best_model = max(results.items(), key=lambda x: x[1]["f1_score"])
    print(f"\nBest performing model: {best_model[0]} (F1 = {best_model[1]['f1_score']:.4f})")

    print("\nTop 3 features for churn prediction:")
    for _, row in feature_importance.tail(3).iterrows():
        print(f"  {row['feature']:25}: {row['importance']:.4f}")

    print("\nBusiness recommendations:")
    print("1. Convert month-to-month customers to longer-term contracts.")
    print("2. Reduce service-call frequency through better self-service tools.")
    print("3. Target retention offers at customers in their first 12 months.")
    print("4. Review pricing for the high-monthly-charge segment.")
    print("5. Use the trained model to flag at-risk customers proactively.")


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main():
    df = load_data()
    prepped = preprocess(df)
    run_eda(prepped["df"])
    results = train_and_evaluate(prepped)
    best_model_name, feature_importance = plot_results(prepped["df"], results, prepped["y_test"])
    print_summary(prepped["df"], results, feature_importance)

    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("Generated files: visuals/eda_analysis.png, visuals/churn_comprehensive_analysis.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
