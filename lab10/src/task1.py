
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


# File paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "results/models/baseline_cnn.onnx"
RESULTS_DIR = BASE_DIR / "results"

# Fashion-MNIST classes
CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

BASELINE_ACCURACY = 0.9094
REGRESSION_THRESHOLD = BASELINE_ACCURACY - 0.02


def preprocess(image):
    image = np.asarray(image, dtype=np.float32)

    if image.shape != (28, 28):
        raise ValueError("Image must have a shape of 28 x 28.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains invalid values.")

    if np.any(image < 0) or np.any(image > 1):
        raise ValueError("Pixel values must be between 0 and 1.")

    return image.reshape(1, 1, 28, 28)


def softmax(logits):
    exp_values = np.exp(logits - np.max(logits))
    return exp_values / np.sum(exp_values)


def load_model():
    return ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )


def predict(session, image):
    input_data = preprocess(image)
    input_name = session.get_inputs()[0].name

    output = session.run(
        None, {input_name: input_data}
    )[0].reshape(-1)

    if output.size != 10 or not np.isfinite(output).all():
        raise ValueError("Invalid model output.")

    # Avoid applying softmax twice if the model
    # already returns probabilities.
    if np.all(output >= 0) and np.isclose(output.sum(), 1):
        probabilities = output
    else:
        probabilities = softmax(output)

    predicted_class = int(np.argmax(probabilities))

    return {
        "prediction": predicted_class,
        "class_name": CLASSES[predicted_class],
        "confidence": float(probabilities[predicted_class]),
        "probabilities": probabilities.tolist()
    }


def main():
    print("LAB 10 - TASK 1: MODEL SELECTION")
    print("-" * 50)

    session = load_model()

    print("Model:", MODEL_PATH.name)
    print("Runtime: ONNX Runtime")
    print("Device: CPU")
    print("Model input:", session.get_inputs()[0].shape)
    print("Model output:", session.get_outputs()[0].shape)

    # Generate a reproducible test input
    rng = np.random.default_rng(42)
    test_image = rng.random((28, 28), dtype=np.float32)

    result = predict(session, test_image)

    schema = {
        "model": MODEL_PATH.name,
        "dataset": "Fashion-MNIST",
        "baseline_accuracy": BASELINE_ACCURACY,
        "regression_threshold": REGRESSION_THRESHOLD,
        "input": {
            "shape": [28, 28],
            "tensor_shape": [1, 1, 28, 28],
            "dtype": "float32",
            "range": [0, 1],
            "channels": 1
        },
        "output": {
            "shape": [10],
            "type": "class probabilities",
            "classes": CLASSES
        }
    }

    print("\nINPUT SCHEMA")
    print("Image shape: 28 x 28")
    print("Data type: float32")
    print("Pixel range: [0, 1]")

    print("\nOUTPUT SCHEMA")
    print("Number of classes: 10")

    for name, probability in zip(
        CLASSES, result["probabilities"]
    ):
        print(f"{name:15s}: {probability:.6f}")

    probability_sum = sum(result["probabilities"])

    print("\nPrediction:", result["class_name"])
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Probability sum: {probability_sum:.6f}")
    print(f"Baseline accuracy: {BASELINE_ACCURACY:.2%}")
    print(f"Regression threshold: {REGRESSION_THRESHOLD:.2%}")

    assert np.isclose(probability_sum, 1.0)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_DIR / "task1_schema.json", "w") as file:
        json.dump(schema, file, indent=4)

    with open(RESULTS_DIR / "task1_results.json", "w") as file:
        json.dump(result, file, indent=4)

    print("\nModel inference: PASSED")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()
