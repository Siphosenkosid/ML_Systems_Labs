
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


# Project paths
PROJECT = Path(__file__).resolve().parents[1]

LOG_DIR = PROJECT / "results" / "logs"
LOG_FILE = LOG_DIR / "deployment_requests.jsonl"

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOCK = Lock()


# Generate a unique transaction hash
def hash_transaction(features):

    serialized = json.dumps(
        features,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# Record prediction requests
def log_request(
    status_code,
    latency_ms,
    features=None,
    prediction=None,
    classification=None,
    fraud_probability=None
):

    record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_hash": (
            hash_transaction(features)
            if features is not None
            else None
        ),

        "status_code": status_code,
        "prediction": prediction,
        "classification": classification,
        "fraud_probability": fraud_probability,
        "latency_ms": round(latency_ms, 4)
    }

    with LOCK:

        with open(
            LOG_FILE,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(record) + "\n"
            )
