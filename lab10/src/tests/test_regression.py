
import json
import time
from pathlib import Path

import numpy as np
from torchvision import datasets, transforms

from task1 import (
    load_model,
    predict,
    BASELINE_ACCURACY,
    REGRESSION_THRESHOLD
)


LAB_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
DATA_DIR = ROOT_DIR / "data"

SAMPLE_SIZE = 1000
SEED = 42


def test_model_regression():

    # Load the Fashion-MNIST test dataset
    test_data = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    # Select the same 1000 images for every test run
    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(test_data),
        size=SAMPLE_SIZE,
        replace=False
    )

    session = load_model()

    correct = 0
    start_time = time.perf_counter()

    for index in indices:

        image, label = test_data[int(index)]

        image = image.squeeze(0).numpy()

        result = predict(session, image)

        if result["prediction"] == label:
            correct += 1

    elapsed_time = time.perf_counter() - start_time

    accuracy = correct / SAMPLE_SIZE
    accuracy_drop = BASELINE_ACCURACY - accuracy

    passed = accuracy >= REGRESSION_THRESHOLD

    results = {
        "dataset": "Fashion-MNIST",
        "sample_size": SAMPLE_SIZE,
        "random_seed": SEED,
        "correct_predictions": correct,
        "incorrect_predictions": SAMPLE_SIZE - correct,
        "baseline_accuracy": BASELINE_ACCURACY,
        "regression_threshold": REGRESSION_THRESHOLD,
        "measured_accuracy": accuracy,
        "accuracy_drop_percentage_points": accuracy_drop * 100,
        "evaluation_time_seconds": elapsed_time,
        "passed": passed,
        "test_indices": indices.tolist()
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        RESULTS_DIR / "task3_regression.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nLAB 10 - TASK 3: REGRESSION TEST")
    print("-" * 50)

    print(f"Test images: {SAMPLE_SIZE}")
    print(f"Random seed: {SEED}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {SAMPLE_SIZE - correct}")
    print(f"Lab 8 accuracy: {BASELINE_ACCURACY:.2%}")
    print(f"Regression threshold: {REGRESSION_THRESHOLD:.2%}")
    print(f"Measured accuracy: {accuracy:.2%}")
    print(f"Accuracy drop: {accuracy_drop * 100:.2f} pp")
    print(f"Evaluation time: {elapsed_time:.4f} seconds")
    print("Regression test:", "PASSED" if passed else "FAILED")

    assert passed, (
        f"Model accuracy {accuracy:.2%} is below "
        f"the required threshold {REGRESSION_THRESHOLD:.2%}"
    )
