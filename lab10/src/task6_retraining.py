
import json
from datetime import date, timedelta
from pathlib import Path

from task1 import BASELINE_ACCURACY


LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = LAB_DIR / "results"

ACCURACY_DROP_THRESHOLD = 0.05
DRIFT_DAYS_THRESHOLD = 3


def evaluate_retraining(daily_drift, current_accuracy):

    consecutive_days = 0
    previous_day = None

    for day, drift in sorted(daily_drift.items()):

        current_day = date.fromisoformat(day)

        if not drift:
            consecutive_days = 0

        elif (
            previous_day is not None
            and current_day - previous_day
            == timedelta(days=1)
        ):
            consecutive_days += 1

        else:
            consecutive_days = 1

        previous_day = current_day

    accuracy_drop = (
        BASELINE_ACCURACY - current_accuracy
    )

    reasons = []

    if consecutive_days >= DRIFT_DAYS_THRESHOLD:
        reasons.append(
            "Data drift detected for three consecutive days."
        )

    if accuracy_drop > ACCURACY_DROP_THRESHOLD + 1e-12:
        reasons.append(
            "Model accuracy dropped by more than "
            "5 percentage points."
        )

    retraining_required = bool(reasons)

    return {
        "baseline_accuracy": BASELINE_ACCURACY,
        "current_accuracy": current_accuracy,
        "accuracy_drop_percentage_points": round(
            accuracy_drop * 100, 4
        ),
        "consecutive_drift_days": consecutive_days,
        "retraining_required": retraining_required,
        "reasons": reasons,
        "decision": (
            "RETRAINING REQUIRED"
            if retraining_required
            else "CONTINUE MONITORING"
        )
    }


def main():

    print("LAB 10 - TASK 6: RETRAINING POLICY")
    print("-" * 50)

    # Simulated monitoring scenarios
    scenarios = {
        "normal_operation": {
            "daily_drift": {
                "2026-12-08": False,
                "2026-12-09": False,
                "2026-12-10": False
            },
            "accuracy": 0.9090
        },

        "single_day_drift": {
            "daily_drift": {
                "2026-12-08": False,
                "2026-12-09": False,
                "2026-12-10": True
            },
            "accuracy": 0.9000
        },

        "persistent_drift": {
            "daily_drift": {
                "2026-12-08": True,
                "2026-12-09": True,
                "2026-12-10": True
            },
            "accuracy": 0.9000
        },

        "accuracy_degradation": {
            "daily_drift": {
                "2026-12-08": False,
                "2026-12-09": False,
                "2026-12-10": False
            },
            "accuracy": 0.8300
        }
    }

    results = {}

    for name, scenario in scenarios.items():

        result = evaluate_retraining(
            scenario["daily_drift"],
            scenario["accuracy"]
        )

        results[name] = {
            "simulated": True,
            "daily_drift": scenario["daily_drift"],
            **result
        }

        print("\nScenario:", name)

        print(
            "Current accuracy:",
            f"{result['current_accuracy']:.2%}"
        )

        print(
            "Accuracy drop:",
            result["accuracy_drop_percentage_points"],
            "percentage points"
        )

        print(
            "Consecutive drift days:",
            result["consecutive_drift_days"]
        )

        print("Decision:", result["decision"])

        for reason in result["reasons"]:
            print("Reason:", reason)

    assert not results[
        "normal_operation"
    ]["retraining_required"]

    assert not results[
        "single_day_drift"
    ]["retraining_required"]

    assert results[
        "persistent_drift"
    ]["retraining_required"]

    assert results[
        "accuracy_degradation"
    ]["retraining_required"]

    with open(
        RESULTS_DIR / "task6_retraining_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\n" + "-" * 50)
    print("All four policy checks PASSED.")
    print("Retraining policy results saved.")


if __name__ == "__main__":
    main()
