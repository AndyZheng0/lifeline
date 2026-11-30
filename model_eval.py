
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from typesafe_sdk import Choice, TypeSafeClient
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

load_dotenv()

# Configuration
BASE_URL = "http://127.0.0.1:8888"
API_KEY = os.environ["unsloth_key"]

INPUT_FILE = Path("data/lifeline_test.csv")
OUTPUT_FILE = Path("data/lifeline_predictions.csv")

TARGET = "churned_next_90d"
THRESHOLD = 0.50

EXCLUDED_COLUMNS = [
    "customer_id",
    "snapshot_date",
    "actual_subscription_end_date",
    "churn_reason",
    TARGET,
]

df = pd.read_csv(INPUT_FILE)

# Resume previously completed predictions
if OUTPUT_FILE.exists():
    results = pd.read_csv(OUTPUT_FILE)
else:
    results = pd.DataFrame()

completed = (
    set(results["customer_id"])
    if not results.empty else set()
)

predictions = results.to_dict("records")

print(f"Total customers: {len(df)}")
print(f"Previously completed: {len(completed)}")

questions = {
    "churn": Choice(
        instructions="Will this customer churn within the next 90 days?",
        criteria={
            "0": "Customer will not churn within the next 90 days",
            "1": "Customer will churn within the next 90 days",
        },
    ),
}

# Only contact the API if predictions are needed
if len(completed) < len(df):

    with TypeSafeClient(
        base_url=BASE_URL,
        api_key=API_KEY,
    ) as client:

        for _, row in df.iterrows():

            customer_id = row["customer_id"]

            if customer_id in completed:
                continue

            features = row.drop(
                labels=EXCLUDED_COLUMNS,
                errors="ignore",
            )

            state = "\n".join(
                f"{key}: {value if pd.notna(value) else 'Unknown'}"
                for key, value in features.items()
            )

            response = client.system_one(
                state=state,
                questions=questions,
            )

            answer = response.choices["churn"]

            churn_probability = float(
                answer.probabilities["1"]
            )

            no_churn_probability = float(
                answer.probabilities["0"]
            )

            prediction = int(
                churn_probability >= THRESHOLD
            )

            record = row.to_dict()

            record.update({
                "PredictedChurn": prediction,
                "ChurnProbability": churn_probability,
                "NoChurnProbability": no_churn_probability,
                "ModelChoice": int(answer.choice),
            })

            predictions.append(record)
            completed.add(customer_id)

            print(
                f"[{len(completed)}/{len(df)}] "
                f"{customer_id} | "
                f"Churn: {prediction} | "
                f"Risk: {churn_probability:.2%}"
            )

            # Save progress after every prediction
            pd.DataFrame(predictions).to_csv(
                OUTPUT_FILE, index=False
            )

results = pd.DataFrame(predictions)

# Recalculate predictions using the configured threshold
results["PredictedChurn"] = (
    results["ChurnProbability"] >= THRESHOLD
).astype(int)

results.to_csv(OUTPUT_FILE, index=False)

# Prediction summary
churn_count = int(results["PredictedChurn"].sum())
no_churn_count = len(results) - churn_count

print("\n========== PREDICTION SUMMARY ==========")
print(f"Total customers: {len(results)}")
print(f"No churn: {no_churn_count}")
print(f"Churn: {churn_count}")
print(f"Predicted churn rate: {churn_count / len(results):.2%}")
print(f"Classification threshold: {THRESHOLD:.2f}")

print("\n========== PROBABILITY SUMMARY =========")
print(f"Minimum: {results['ChurnProbability'].min():.4f}")
print(f"Maximum: {results['ChurnProbability'].max():.4f}")
print(f"Average: {results['ChurnProbability'].mean():.4f}")
print(f"Std Dev: {results['ChurnProbability'].std():.4f}")

# Evaluate against ground truth, if available
if TARGET in results.columns:

    y_true = results[TARGET].astype(int)
    y_pred = results["PredictedChurn"]
    y_prob = results["ChurnProbability"]

    print("\n========== EVALUATION METRICS ==========")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_true, y_prob):.4f}")
    print(f"PR-AUC (AP): {average_precision_score(y_true, y_prob):.4f}")

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    print("\n========== CONFUSION MATRIX ============")
    print(f"True negatives:  {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"True positives:  {tp}")

print(f"\nResults saved to {OUTPUT_FILE}")
