
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from scipy.stats import ks_2samp
from torchvision import datasets


LAB_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
DATA_DIR = ROOT_DIR / "data"

REFERENCE_PATH = RESULTS_DIR / "task6_reference.npy"
REQUEST_LOG = RESULTS_DIR / "logs" / "requests.jsonl"
ALERT_LOG = RESULTS_DIR / "logs" / "drift_alerts.jsonl"

REFERENCE_SIZE = 5000
WINDOW_SIZE = 200
DRIFT_THRESHOLD = 0.01
SEED = 42


# Create the reference distribution from training data
def create_reference():
    dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        download=True
    )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=REFERENCE_SIZE,
        replace=False
    )

    images = dataset.data[indices].numpy()
    images = images.astype(np.float32) / 255.0

    reference = images.mean(axis=(1, 2))

    np.save(REFERENCE_PATH, reference)

    return reference


# Read recent successful prediction requests
def read_recent_inputs():
    values = []

    if not REQUEST_LOG.exists():
        return np.array(values)

    with open(REQUEST_LOG, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if (
                record["status_code"] == 200
                and record["pixel_mean"] is not None
            ):
                values.append(record["pixel_mean"])

    return np.array(
        values[-WINDOW_SIZE:],
        dtype=np.float32
    )


# Compare reference and incoming distributions
def detect_drift(reference, current, scenario):

    if len(current) < WINDOW_SIZE:
        raise ValueError(
            f"At least {WINDOW_SIZE} samples are required."
        )

    statistic, p_value = ks_2samp(
        reference,
        current
    )

    drift_detected = bool(
        p_value < DRIFT_THRESHOLD
    )

    result = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "scenario": scenario,
        "reference_samples": len(reference),
        "current_samples": len(current),
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean()),
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "threshold": DRIFT_THRESHOLD,
        "drift_detected": drift_detected,
        "status": (
            "DRIFT ALERT"
            if drift_detected
            else "NORMAL"
        )
    }

    print("\nScenario:", scenario)
    print("Reference samples:", len(reference))
    print("Current samples:", len(current))
    print(f"Reference mean: {reference.mean():.6f}")
    print(f"Current mean: {current.mean():.6f}")
    print(f"KS statistic: {statistic:.6f}")
    print(f"P-value: {p_value:.6e}")
    print("Status:", result["status"])

    if drift_detected:
        with open(
            ALERT_LOG, "a", encoding="utf-8"
        ) as file:
            file.write(json.dumps(result) + "\n")

    return result


if __name__ == "__main__":

    print("LAB 10 - TASK 6: DATA DRIFT DETECTION")
    print("-" * 50)

    reference = create_reference()

    print("Training reference created.")
    print("Reference samples:", len(reference))
    print(f"Mean: {reference.mean():.6f}")
    print(f"Standard deviation: {reference.std():.6f}")
    print("Reference saved to:", REFERENCE_PATH)

    current = read_recent_inputs()

    print("\nAvailable recent inputs:", len(current))

    if len(current) >= WINDOW_SIZE:
        detect_drift(
            reference,
            current,
            "Recent API requests"
        )
    else:
        print("Not enough requests for drift detection.")
        print("Required samples:", WINDOW_SIZE)
