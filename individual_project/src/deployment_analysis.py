
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
PLOTS = RESULTS / "plots"

LOG_FILE = (
    RESULTS / "logs" / "deployment_requests.jsonl"
)

PLOTS.mkdir(parents=True, exist_ok=True)


def main():

    print("CREDIT CARD FRAUD DETECTION")
    print("DEPLOYMENT MONITORING ANALYSIS")
    print("=" * 60)

    # Load monitoring logs
    if not LOG_FILE.exists():
        raise FileNotFoundError(
            "Monitoring log file does not exist."
        )

    with open(LOG_FILE, encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not records:
        raise ValueError("Monitoring log is empty.")

    df = pd.DataFrame(records)

    successful = df[df["status_code"] == 200]
    rejected = df[df["status_code"] == 400]
    server_errors = df[df["status_code"] >= 500]

    total = len(df)
    success_count = len(successful)
    rejected_count = len(rejected)

    if successful.empty:
        raise ValueError(
            "No successful predictions available."
        )

    legitimate = int(
        (successful["prediction"] == 0).sum()
    )

    suspected_fraud = int(
        (successful["prediction"] == 1).sum()
    )

    latency = successful["latency_ms"].to_numpy()

    mean_latency = float(np.mean(latency))
    p50 = float(np.percentile(latency, 50))
    p95 = float(np.percentile(latency, 95))
    p99 = float(np.percentile(latency, 99))

    # Request statistics
    print("\n1. REQUEST STATISTICS")
    print("-" * 60)

    print("Total requests:", total)
    print("Successful requests:", success_count)
    print("Rejected requests:", rejected_count)
    print("Logged server errors:", len(server_errors))

    print(
        f"Success rate: "
        f"{success_count / total:.2%}"
    )

    print(
        f"Rejection rate: "
        f"{rejected_count / total:.2%}"
    )

    # Prediction statistics
    print("\n2. PREDICTION STATISTICS")
    print("-" * 60)

    print("Legitimate predictions:", legitimate)
    print("Suspected fraud predictions:", suspected_fraud)

    print(
        f"Fraud prediction rate: "
        f"{suspected_fraud / success_count:.2%}"
    )

    # Latency statistics
    print("\n3. SUCCESSFUL PREDICTION LATENCY")
    print("-" * 60)

    print(f"Mean latency: {mean_latency:.4f} ms")
    print(f"Minimum latency: {latency.min():.4f} ms")
    print(f"Maximum latency: {latency.max():.4f} ms")
    print(f"P50 latency: {p50:.4f} ms")
    print(f"P95 latency: {p95:.4f} ms")
    print(f"P99 latency: {p99:.4f} ms")

    # Verify monitoring records
    hashes_present = bool(
        successful["input_hash"].notna().all()
    )

    rejected_without_prediction = bool(
        rejected["prediction"].isna().all()
    )

    valid_probabilities = bool(
        successful["fraud_probability"]
        .between(0, 1)
        .all()
    )

    valid_latency = bool(
        np.isfinite(df["latency_ms"]).all()
        and (df["latency_ms"] >= 0).all()
    )

    monitoring_passed = all([
        hashes_present,
        rejected_without_prediction,
        valid_probabilities,
        valid_latency
    ])

    print("\n4. MONITORING VALIDATION")
    print("-" * 60)

    checks = {
        "Successful requests contain hashes":
            hashes_present,

        "Rejected requests contain no prediction":
            rejected_without_prediction,

        "Fraud probabilities are valid":
            valid_probabilities,

        "Latency values are valid":
            valid_latency
    }

    for name, passed in checks.items():

        print(
            name + ":",
            "PASSED" if passed else "FAILED"
        )

    # Save monitoring metrics
    metrics = {
        "total_requests": total,
        "successful_requests": success_count,
        "rejected_requests": rejected_count,
        "logged_server_errors": len(server_errors),

        "success_rate": success_count / total,
        "rejection_rate": rejected_count / total,

        "legitimate_predictions": legitimate,
        "suspected_fraud_predictions": suspected_fraud,

        "fraud_prediction_rate": (
            suspected_fraud / success_count
        ),

        "latency_ms": {
            "mean": mean_latency,
            "minimum": float(latency.min()),
            "maximum": float(latency.max()),
            "p50": p50,
            "p95": p95,
            "p99": p99
        },

        "monitoring_checks": checks,
        "monitoring_passed": monitoring_passed
    }

    with open(
        RESULTS / "deployment_monitoring_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    # Plot 1: Request status
    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        ["Successful", "Rejected", "Logged server errors"],
        [success_count, rejected_count, len(server_errors)],
        color=["seagreen", "darkorange", "crimson"]
    )

    plt.bar_label(bars, padding=3)

    plt.title("Deployment Request Status")
    plt.ylabel("Number of Requests")
    plt.ylim(0, max(success_count, rejected_count, 1) * 1.2)
    plt.tight_layout()

    plt.savefig(
        PLOTS / "deployment_request_status.png",
        dpi=300
    )

    plt.close()

    # Plot 2: Prediction distribution
    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        ["Legitimate", "Suspected Fraud"],
        [legitimate, suspected_fraud],
        color=["steelblue", "crimson"]
    )

    plt.bar_label(bars, padding=3)

    plt.title("Deployment Prediction Distribution")
    plt.ylabel("Number of Predictions")
    plt.ylim(0, max(legitimate, suspected_fraud, 1) * 1.2)
    plt.tight_layout()

    plt.savefig(
        PLOTS / "deployment_prediction_distribution.png",
        dpi=300
    )

    plt.close()

    # Plot 3: Prediction latency
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, success_count + 1),
        latency,
        marker="o",
        color="steelblue",
        label="Prediction latency"
    )

    plt.axhline(
        mean_latency,
        color="green",
        linestyle="--",
        label=f"Mean: {mean_latency:.2f} ms"
    )

    plt.axhline(
        p95,
        color="red",
        linestyle="--",
        label=f"P95: {p95:.2f} ms"
    )

    plt.title("Deployment Prediction Latency")
    plt.xlabel("Successful Request Number")
    plt.ylabel("Latency (ms)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS / "deployment_latency.png",
        dpi=300
    )

    plt.close()

    # Plot 4: Latency percentiles
    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        ["P50", "P95", "P99"],
        [p50, p95, p99],
        color=["steelblue", "darkorange", "crimson"]
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    plt.title("Deployment Latency Percentiles")
    plt.ylabel("Latency (ms)")
    plt.ylim(0, max(p99, 1) * 1.2)
    plt.tight_layout()

    plt.savefig(
        PLOTS / "deployment_latency_percentiles.png",
        dpi=300
    )

    plt.close()

    # Save monitoring report
    report = f"""
CREDIT CARD FRAUD DETECTION
DEPLOYMENT MONITORING REPORT
============================================================

REQUEST STATISTICS
------------------------------------------------------------
Total requests: {total}
Successful requests: {success_count}
Rejected requests: {rejected_count}
Logged server errors: {len(server_errors)}
Success rate: {success_count / total:.2%}
Rejection rate: {rejected_count / total:.2%}

PREDICTION STATISTICS
------------------------------------------------------------
Legitimate predictions: {legitimate}
Suspected fraud predictions: {suspected_fraud}
Fraud prediction rate: {suspected_fraud / success_count:.2%}

LATENCY STATISTICS
------------------------------------------------------------
Mean latency: {mean_latency:.4f} ms
Minimum latency: {latency.min():.4f} ms
Maximum latency: {latency.max():.4f} ms
P50 latency: {p50:.4f} ms
P95 latency: {p95:.4f} ms
P99 latency: {p99:.4f} ms

MONITORING VALIDATION
------------------------------------------------------------
Input hashes present: {hashes_present}
Rejected requests have no prediction: {rejected_without_prediction}
Valid fraud probabilities: {valid_probabilities}
Valid latency measurements: {valid_latency}
Monitoring passed: {monitoring_passed}

LIMITATIONS
------------------------------------------------------------
The logs contain held-out demonstration transactions
and synthetic API tests.

The rejection rate reflects deliberate validation tests,
not a production service failure rate.

The fraud prediction rate is not representative of
real-world fraud prevalence.

Latency measures server-side prediction processing,
excluding network and logging overhead.

The small sample limits the reliability of tail
latency estimates such as P95 and P99.

Monitoring uses local JSONL storage without automated
log rotation or unhandled exception tracking.

CONCLUSION
------------------------------------------------------------
The deployed fraud detection API records prediction
requests, transaction hashes, classification results,
probability scores and processing latency.

Invalid requests are rejected and recorded separately.
Raw transaction features are not stored in monitoring logs.
"""

    (RESULTS / "deployment_monitoring_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    print("\n5. SAVED FILES")
    print("-" * 60)

    print("deployment_monitoring_metrics.json")
    print("deployment_monitoring_report.txt")
    print("deployment_request_status.png")
    print("deployment_prediction_distribution.png")
    print("deployment_latency.png")
    print("deployment_latency_percentiles.png")

    assert monitoring_passed, "Monitoring validation failed."

    print("\nMONITORING ANALYSIS PASSED.")


if __name__ == "__main__":
    main()
