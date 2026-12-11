
import json

import httpx
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets

from task6_drift import (
    DATA_DIR,
    RESULTS_DIR,
    REFERENCE_PATH,
    WINDOW_SIZE,
    SEED,
    read_recent_inputs,
    detect_drift
)


BASE_URL = "http://127.0.0.1:8000"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def send_images(images, scenario):

    print(f"\nSending images: {scenario}")

    successful = 0

    with httpx.Client(
        timeout=30,
        trust_env=False
    ) as client:

        for index, image in enumerate(images):

            response = client.post(
                f"{BASE_URL}/predict",
                json={"image": image.tolist()}
            )

            if response.status_code != 200:
                raise RuntimeError(
                    f"Request failed: {response.text}"
                )

            successful += 1

            if (index + 1) % 50 == 0:
                print(
                    f"Completed {index + 1}/{len(images)}"
                )

    print("Successful requests:", successful)

    return read_recent_inputs()


def main():

    print("LAB 10 - TASK 6: DRIFT SIMULATION")
    print("-" * 50)

    reference = np.load(REFERENCE_PATH)

    dataset = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        download=True
    )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=WINDOW_SIZE,
        replace=False
    )

    normal_images = (
        dataset.data[indices].numpy()
        .astype(np.float32) / 255.0
    )

    # Increase brightness to simulate data drift
    shifted_images = np.clip(
        normal_images + 0.4,
        0.0,
        1.0
    )

    # Experiment 1: Normal incoming data
    normal_values = send_images(
        normal_images,
        "Normal data"
    )

    normal_result = detect_drift(
        reference,
        normal_values,
        "Normal data"
    )

    # Experiment 2: Shifted incoming data
    shifted_values = send_images(
        shifted_images,
        "Shifted data"
    )

    shifted_result = detect_drift(
        reference,
        shifted_values,
        "Shifted data"
    )

    # Save experimental results
    results = {
        "random_seed": SEED,
        "brightness_shift": 0.4,
        "normal_data": normal_result,
        "shifted_data": shifted_result
    }

    with open(
        RESULTS_DIR / "task6_drift_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    # Plot input distributions
    bins = np.linspace(0, 1, 41)

    plt.figure(figsize=(10, 6))

    plt.hist(
        reference,
        bins=bins,
        density=True,
        alpha=0.5,
        label="Training reference"
    )

    plt.hist(
        normal_values,
        bins=bins,
        density=True,
        alpha=0.5,
        label="Normal incoming data"
    )

    plt.hist(
        shifted_values,
        bins=bins,
        density=True,
        alpha=0.5,
        label="Shifted incoming data"
    )

    plt.xlabel("Mean pixel intensity")
    plt.ylabel("Density")
    plt.title("Data Drift Distribution Comparison")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "task6_drift_distribution.png",
        dpi=300
    )

    plt.close()

    # Plot KS statistics
    plt.figure(figsize=(8, 5))

    plt.bar(
        ["Normal data", "Shifted data"],
        [
            normal_result["ks_statistic"],
            shifted_result["ks_statistic"]
        ]
    )

    plt.ylabel("KS statistic")
    plt.title("KS Statistic Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "task6_ks_comparison.png",
        dpi=300
    )

    plt.close()

    # Save example images
    fig, axes = plt.subplots(1, 2, figsize=(7, 4))

    axes[0].imshow(
        normal_images[0],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0].set_title("Original image")
    axes[0].axis("off")

    axes[1].imshow(
        shifted_images[0],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Shifted image")
    axes[1].axis("off")

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "task6_image_comparison.png",
        dpi=300
    )

    plt.close()

    print("\n" + "-" * 50)
    print("DRIFT SIMULATION SUMMARY")
    print("Normal data:", normal_result["status"])
    print("Shifted data:", shifted_result["status"])
    print("Total successful requests: 400")
    print("Results and plots saved successfully.")


if __name__ == "__main__":
    main()
