
import json
from pathlib import Path

import numpy as np
import httpx


BASE_URL = "http://127.0.0.1:8000"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

rng = np.random.default_rng(42)

test_cases = {
    "valid_image": rng.random((28, 28)).tolist(),
    "invalid_shape": np.zeros((10, 10)).tolist(),
    "invalid_range": np.full((28, 28), 2.0).tolist(),
    "negative_values": np.full((28, 28), -1.0).tolist(),
    "invalid_type": "not an image"
}

results = {}

print("LAB 10 - TASK 2: API VALIDATION")
print("-" * 50)

with httpx.Client(timeout=30, trust_env=False) as client:

    # Test the health endpoint
    response = client.get(f"{BASE_URL}/health")

    results["health"] = {
        "status_code": response.status_code,
        "response": response.json(),
        "passed": (
            response.status_code == 200
            and response.json().get("model_loaded") is True
        )
    }

    print("\nHEALTH CHECK")
    print(response.json())
    print("Status code:", response.status_code)

    # Test valid and invalid predictions
    for name, image in test_cases.items():

        response = client.post(
            f"{BASE_URL}/predict",
            json={"image": image}
        )

        expected_status = 200 if name == "valid_image" else 400
        passed = response.status_code == expected_status

        body = response.json()

        if name == "valid_image" and passed:
            probabilities = body.get("probabilities", [])
            passed = (
                len(probabilities) == 10
                and all(0 <= p <= 1 for p in probabilities)
                and np.isclose(sum(probabilities), 1.0)
            )

        results[name] = {
            "status_code": response.status_code,
            "expected_status": expected_status,
            "response": body,
            "passed": bool(passed)
        }

        print(f"\nTEST: {name}")
        print("Expected status:", expected_status)
        print("Actual status:", response.status_code)
        print("Response:", body)
        print("Result:", "PASSED" if passed else "FAILED")

# Save all results
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(RESULTS_DIR / "task2_results.json", "w") as file:
    json.dump(results, file, indent=4)

passed_count = sum(test["passed"] for test in results.values())

print("\n" + "-" * 50)
print(f"Tests passed: {passed_count}/{len(results)}")
print("Results saved to task2_results.json")

assert passed_count == len(results), "Some API checks failed."
