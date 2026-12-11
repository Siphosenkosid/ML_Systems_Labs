
import json
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.model_selection import train_test_split


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
MODELS = RESULTS / "models"

BASE_URL = "http://127.0.0.1:8001"


def main():

    print("CREDIT CARD FRAUD DETECTION")
    print("DEPLOYMENT VALIDATION")
    print("=" * 60)

    # Load original configuration
    with open(
        PROJECT / "src" / "config.yaml",
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    dataset_path = (
        PROJECT.parent / config["dataset"]["path"]
    )

    df = pd.read_csv(dataset_path)

    if config["dataset"]["remove_duplicates"]:
        df = df.drop_duplicates().reset_index(drop=True)

    target = config["dataset"]["target"]

    X = df.drop(columns=[target])
    y = df[target]

    # Recreate the original held-out test split
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"],
        stratify=y if config["split"]["stratify"] else None
    )

    model = joblib.load(
        MODELS / "baseline_model.joblib"
    )

    preprocessor = joblib.load(
        MODELS / "preprocessor.joblib"
    )

    with open(
        RESULTS / "feature_names.json",
        encoding="utf-8"
    ) as file:
        features = json.load(file)

    # Select five transactions from each class
    legitimate = X_test.loc[
        y_test == 0
    ].sample(5, random_state=42)

    fraudulent = X_test.loc[
        y_test == 1
    ].sample(5, random_state=42)

    samples = pd.concat(
        [legitimate, fraudulent]
    )

    results = []

    with httpx.Client(
        timeout=30,
        trust_env=False
    ) as client:

        health = client.get(
            f"{BASE_URL}/health"
        )

        health.raise_for_status()

        print("\nAPI health:", health.json())

        for number, (index, row) in enumerate(
            samples.iterrows(), start=1
        ):

            actual = int(y_test.loc[index])

            transaction = {
                name: float(row[name])
                for name in features
            }

            # Original offline model prediction
            frame = pd.DataFrame(
                [transaction],
                columns=features
            )

            processed = preprocessor.transform(frame)

            offline_prediction = int(
                model.predict(processed)[0]
            )

            offline_probability = float(
                model.predict_proba(processed)[0, 1]
            )

            # API prediction
            response = client.post(
                f"{BASE_URL}/predict",
                json={"features": transaction}
            )

            response.raise_for_status()

            prediction = response.json()

            agreement = (
                prediction["prediction"]
                == offline_prediction
                and np.isclose(
                    prediction["fraud_probability"],
                    offline_probability
                )
            )

            correct = (
                prediction["prediction"] == actual
            )

            result = {
                "transaction_number": number,
                "actual_class": actual,
                "offline_prediction": offline_prediction,
                "api_prediction": prediction["prediction"],
                "classification": prediction["classification"],
                "fraud_probability": prediction["fraud_probability"],
                "latency_ms": prediction["latency_ms"],
                "model_agreement": bool(agreement),
                "correct_prediction": bool(correct)
            }

            results.append(result)

            print(f"\nTRANSACTION {number}")
            print("-" * 40)

            print(
                "Actual:",
                "Fraudulent" if actual == 1
                else "Legitimate"
            )

            print(
                "Predicted:",
                prediction["classification"]
            )

            print(
                "Fraud probability:",
                f"{prediction['fraud_probability']:.4%}"
            )

            print(
                "Latency:",
                prediction["latency_ms"],
                "ms"
            )

            print(
                "Model agreement:",
                "PASSED" if agreement else "FAILED"
            )

            print(
                "Classification:",
                "CORRECT" if correct else "INCORRECT"
            )

    agreements = sum(
        item["model_agreement"]
        for item in results
    )

    correct_predictions = sum(
        item["correct_prediction"]
        for item in results
    )

    average_latency = float(np.mean([
        item["latency_ms"]
        for item in results
    ]))

    summary = {
        "total_transactions": len(results),
        "legitimate_samples": 5,
        "fraudulent_samples": 5,
        "model_agreements": agreements,
        "correct_predictions": correct_predictions,
        "sample_accuracy": (
            correct_predictions / len(results)
        ),
        "average_latency_ms": average_latency,
        "transactions": results
    }

    with open(
        RESULTS / "deployment_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("DEPLOYMENT VALIDATION SUMMARY")
    print("Transactions tested:", len(results))
    print("Model agreement:", f"{agreements}/10")
    print("Correct predictions:", f"{correct_predictions}/10")

    print(
        "Sample accuracy:",
        f"{summary['sample_accuracy']:.2%}"
    )

    print(
        "Average latency:",
        f"{average_latency:.4f} ms"
    )

    print("Results saved to deployment_results.json")

    assert agreements == len(results), (
        "API and offline model predictions differ."
    )

    print("DEPLOYMENT VALIDATION PASSED.")


if __name__ == "__main__":
    main()
