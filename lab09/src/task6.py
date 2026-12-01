from pathlib import Path
import time
import random
import csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import OfflineEmissionsTracker

# Configuration
SEED = 42
THREADS = 4
EPOCHS = 1
BATCH_SIZE = 64
WARMUP = 10
REPETITIONS = 100

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(THREADS)

# Directories
lab_dir = Path(__file__).resolve().parents[1]
results_dir = lab_dir / "results"
plots_dir = results_dir / "plots"
models_dir = results_dir / "models"
data_dir = lab_dir.parent / "data"

plots_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

# CNN architecture
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.network(x)


# Load Fashion-MNIST
transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(
    root=str(data_dir),
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root=str(data_dir),
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Load benchmark model
model = CNN()

model.load_state_dict(
    torch.load(
        models_dir / "benchmark_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Create CodeCarbon tracker
def create_tracker(name):

    return OfflineEmissionsTracker(
        country_iso_code="POL",
        project_name=name,
        output_dir=str(results_dir),
        output_file=f"{name}_emissions.csv",
        measure_power_secs=1,
        tracking_mode="machine",
        log_level="error",
        save_to_file=True
    )


# Read energy from CodeCarbon CSV
def read_energy(filename):

    with open(
        results_dir / filename,
        newline="",
        encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    return float(rows[-1]["energy_consumed"])


print("\nLAB 09 - TASK 6: ENERGY AND CARBON")
print("-" * 65)

print(f"Device: CPU")
print(f"CPU threads: {THREADS}")
print(f"Country: Poland")
print(f"Training samples: {len(train_dataset)}")
print(f"Training epochs: {EPOCHS}")

# PART A: TRAINING
print("\nPART A: TRAINING")
print("-" * 65)

model.train()

training_tracker = create_tracker(
    "task6_training"
)

training_tracker.start()

start = time.perf_counter()

for epoch in range(EPOCHS):

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total * 100

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

training_time = time.perf_counter() - start

training_emissions = training_tracker.stop()

training_energy = read_energy(
    "task6_training_emissions.csv"
)

# Save trained model separately
torch.save(
    model.state_dict(),
    models_dir / "task6_trained_cnn.pth"
)

print(f"Training time: {training_time:.4f} seconds")
print(f"Training energy: {training_energy:.10f} kWh")
print(f"Training emissions: {training_emissions:.10f} kg CO2e")

# PART B: INFERENCE
print("\nPART B: INFERENCE")
print("-" * 65)

# Restore original benchmark weights
model.load_state_dict(
    torch.load(
        models_dir / "benchmark_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

image, label = test_dataset[0]
sample = image.unsqueeze(0)

# Warm-up before measurement
with torch.inference_mode():

    for _ in range(WARMUP):
        model(sample)

inference_tracker = create_tracker(
    "task6_inference"
)

inference_tracker.start()

start = time.perf_counter()

with torch.inference_mode():

    for _ in range(REPETITIONS):
        model(sample)

inference_time = time.perf_counter() - start

inference_emissions = inference_tracker.stop()

inference_energy = read_energy(
    "task6_inference_emissions.csv"
)

print(f"Inference repetitions: {REPETITIONS}")
print(f"Inference time: {inference_time:.6f} seconds")
print(f"Inference energy: {inference_energy:.10f} kWh")
print(f"Inference emissions: {inference_emissions:.10f} kg CO2e")

# Energy per sample
training_energy_per_sample = (
    training_energy / (len(train_dataset) * EPOCHS)
)

inference_energy_per_sample = (
    inference_energy / REPETITIONS
)

# Energy comparison
if inference_energy > 0:

    energy_ratio = training_energy / inference_energy

    ratio_message = f"{energy_ratio:.2f}x"

else:

    ratio_message = "Unavailable: inference energy rounded to zero"

# Summary
report = f"""
LAB 09 - TASK 6: ENERGY AND CARBON
--------------------------------------------------

CONFIGURATION
Device: CPU
CPU threads: {THREADS}
Country: Poland
Tracking mode: Machine
Random seed: {SEED}

TRAINING RESULTS
Epochs: {EPOCHS}
Training samples: {len(train_dataset)}
Training batch size: {BATCH_SIZE}
Training accuracy: {accuracy:.2f}%
Training loss: {average_loss:.4f}
Duration: {training_time:.6f} seconds
Energy: {training_energy:.10f} kWh
Emissions: {training_emissions:.10f} kg CO2e
Energy per sample: {training_energy_per_sample:.12e} kWh

INFERENCE RESULTS
Batch size: 1
Warm-up: {WARMUP}
Repetitions: {REPETITIONS}
Duration: {inference_time:.6f} seconds
Energy: {inference_energy:.10f} kWh
Emissions: {inference_emissions:.10f} kg CO2e
Energy per sample: {inference_energy_per_sample:.12e} kWh

COMPARISON
Training-to-inference total energy ratio: {ratio_message}

LIMITATIONS
- CodeCarbon estimates hardware energy consumption.
- Carbon intensity is based on country-level data.
- Actual electricity sources can vary over time.
- Background processes may influence machine-level tracking.
- Short inference runs may produce unreliable estimates.
- Training and inference process different sample counts.
- Training includes data loading and optimization.
- Inference excludes data loading and preprocessing.
- Energy per sample is also affected by batch size.
- Embodied hardware emissions are not included.

CONCLUSION
Training requires forward propagation, backpropagation
and parameter updates, while inference only requires
forward propagation.

The measurements are estimates and should not be
treated as exact electricity meter readings.
"""

print(report)

# Save report
(results_dir / "task6_results.txt").write_text(
    report,
    encoding="utf-8"
)

# Save comparison CSV
comparison = [
    {
        "workload": "Training",
        "duration_seconds": training_time,
        "energy_kwh": training_energy,
        "emissions_kg": training_emissions,
        "samples": len(train_dataset) * EPOCHS,
        "energy_per_sample_kwh": training_energy_per_sample
    },
    {
        "workload": "Inference",
        "duration_seconds": inference_time,
        "energy_kwh": inference_energy,
        "emissions_kg": inference_emissions,
        "samples": REPETITIONS,
        "energy_per_sample_kwh": inference_energy_per_sample
    }
]

with open(
    results_dir / "task6_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(comparison[0].keys())
    )

    writer.writeheader()
    writer.writerows(comparison)

# Plot energy consumption
plt.figure(figsize=(8, 6))

plt.bar(
    ["Training", "Inference"],
    [training_energy * 1000, inference_energy * 1000],
    color=["steelblue", "orange"]
)

plt.title("Training vs Inference Energy")
plt.ylabel("Energy (Wh)")
plt.tight_layout()

plt.savefig(
    plots_dir / "task6_energy.png",
    dpi=300
)

plt.close()

# Plot carbon emissions
plt.figure(figsize=(8, 6))

plt.bar(
    ["Training", "Inference"],
    [training_emissions * 1000, inference_emissions * 1000],
    color=["steelblue", "orange"]
)

plt.title("Training vs Inference Carbon Emissions")
plt.ylabel("Emissions (g CO2e)")
plt.tight_layout()

plt.savefig(
    plots_dir / "task6_carbon.png",
    dpi=300
)

plt.close()

print("All Task 6 results saved successfully.")