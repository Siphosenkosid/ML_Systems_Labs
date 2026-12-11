
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np


LAB_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = LAB_DIR / "results" / "logs"
LOG_FILE = LOG_DIR / "requests.jsonl"

LOG_DIR.mkdir(parents=True, exist_ok=True)

log_lock = Lock()


def log_request(
    image,
    result,
    latency_ms,
    status_code=200,
    error=None
):
    input_hash = None
    pixel_mean = None
    pixel_std = None

    if image is not None:
        try:
            image_array = np.asarray(
                image, dtype=np.float32
            )

            input_hash = hashlib.sha256(
                image_array.tobytes()
            ).hexdigest()

            if (
                image_array.shape == (28, 28)
                and np.isfinite(image_array).all()
                and image_array.min() >= 0
                and image_array.max() <= 1
            ):
                pixel_mean = float(image_array.mean())
                pixel_std = float(image_array.std())

        except (ValueError, TypeError, OverflowError):
            pass

    result = result or {}

    record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_hash": input_hash,
        "prediction": result.get("prediction"),
        "class_name": result.get("class_name"),
        "confidence": result.get("confidence"),
        "latency_ms": round(latency_ms, 4),
        "status_code": status_code,
        "pixel_mean": pixel_mean,
        "pixel_std": pixel_std,
        "error": error
    }

    with log_lock:
        with open(
            LOG_FILE, "a", encoding="utf-8"
        ) as file:
            file.write(
                json.dumps(record, allow_nan=False) + "\n"
            )

    return record
