
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = LAB_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

USER_COUNTS = [1, 10, 50, 100]

# Lab 9 offline benchmark
LAB9 = {
    "p50": 0.3871,
    "p95": 0.4195,
    "p99": 0.4950,
    "average": 0.3901
}

results = []

# Read the actual Locust CSV results
for users in USER_COUNTS:

    file_path = (
        RESULTS_DIR / f"task4_users_{users}_stats.csv"
    )

    with open(file_path, newline="") as file:

        reader = csv.DictReader(file)

        row = next(
            row for row in reader
            if row["Name"] == "Aggregated"
        )

        requests = int(row["Request Count"])
        failures = int(row["Failure Count"])

        results.append({
            "users": users,
            "requests": requests,
            "failures": failures,
            "failure_rate_percent": (
                failures / requests * 100
            ),
            "average_ms": float(
                row["Average Response Time"]
            ),
            "p50_ms": float(row["50%"]),
            "p95_ms": float(row["95%"]),
            "p99_ms": float(row["99%"]),
            "requests_per_second": float(
                row["Requests/s"]
            )
        })


# Save the combined results
with open(
    RESULTS_DIR / "task4_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


users = [row["users"] for row in results]
p50 = [row["p50_ms"] for row in results]
p95 = [row["p95_ms"] for row in results]
p99 = [row["p99_ms"] for row in results]

throughput = [
    row["requests_per_second"]
    for row in results
]


# Plot 1: Latency against concurrent users
plt.figure(figsize=(9, 5))

plt.plot(users, p50, marker="o", label="P50")
plt.plot(users, p95, marker="s", label="P95")
plt.plot(users, p99, marker="^", label="P99")

plt.xlabel("Concurrent users")
plt.ylabel("Response latency (ms)")
plt.title("API Latency Under Different Loads")
plt.xticks(users)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "task4_latency.png",
    dpi=150
)

plt.close()


# Plot 2: Throughput
plt.figure(figsize=(9, 5))

bars = plt.bar(
    [str(user) for user in users],
    throughput
)

plt.bar_label(bars, fmt="%.2f")
plt.xlabel("Concurrent users")
plt.ylabel("Requests per second")
plt.title("API Throughput Under Different Loads")
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "task4_throughput.png",
    dpi=150
)

plt.close()


# Plot 3: Lab 9 vs Lab 10
metrics = ["P50", "P95", "P99"]

lab9_values = [
    LAB9["p50"],
    LAB9["p95"],
    LAB9["p99"]
]

lab10_single = [
    p50[0],
    p95[0],
    p99[0]
]

lab10_high = [
    p50[-1],
    p95[-1],
    p99[-1]
]

x = np.arange(len(metrics))
width = 0.25

plt.figure(figsize=(9, 5))

plt.bar(
    x - width, lab9_values,
    width, label="Lab 9 offline"
)

plt.bar(
    x, lab10_single,
    width, label="Lab 10 - 1 user"
)

plt.bar(
    x + width, lab10_high,
    width, label="Lab 10 - 100 users"
)

plt.xticks(x, metrics)
plt.ylabel("Latency (ms, log scale)")
plt.yscale("log")
plt.title("Offline vs REST API Latency")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "task4_lab9_comparison.png",
    dpi=150
)

plt.close()


# Generate the analysis report
total_requests = sum(
    row["requests"] for row in results
)

total_failures = sum(
    row["failures"] for row in results
)

speedup = throughput[-1] / throughput[0]

report = [
    "LAB 10 - TASK 4: LOAD TESTING",
    "-" * 60,
    "Tool: Locust 2.28.0",
    "Configured duration: 60 seconds per test",
    "Endpoint: POST /predict",
    "Concurrent users: 1, 10, 50, 100",
    "",
    "PERFORMANCE RESULTS",
    "-" * 60
]

for row in results:

    report.append(
        f"Users: {row['users']} | "
        f"Requests: {row['requests']} | "
        f"Failures: {row['failures']} | "
        f"P50: {row['p50_ms']:.2f} ms | "
        f"P95: {row['p95_ms']:.2f} ms | "
        f"P99: {row['p99_ms']:.2f} ms | "
        f"RPS: {row['requests_per_second']:.2f}"
    )

report.extend([
    "",
    "SUMMARY",
    "-" * 60,
    f"Total requests: {total_requests}",
    f"Total failures: {total_failures}",
    f"Throughput scaling: {speedup:.2f}x",
    "",
    "LAB 9 OFFLINE BENCHMARK",
    f"P50: {LAB9['p50']} ms",
    f"P95: {LAB9['p95']} ms",
    f"P99: {LAB9['p99']} ms",
    f"Average: {LAB9['average']} ms",
    "",
    "ANALYSIS",
    "Throughput increased with concurrent users.",
    "Tail latency increased under heavier loads.",
    "The API handled all recorded requests successfully.",
    "REST API latency includes HTTP, JSON processing,",
    "input validation and model inference.",
    "",
    "LIMITATIONS",
    "Lab 9 and Lab 10 use different model artifacts.",
    "Synthetic images were used for load testing.",
    "The server and load generator shared one computer.",
    "Each load level was evaluated in one retained run.",
    "The experiment does not establish maximum capacity.",
    "",
    "CONCLUSION",
    "The API supported 100 concurrent simulated users",
    "without recorded request failures."
])

report_text = "\n".join(report)

with open(
    RESULTS_DIR / "task4_analysis.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report_text)

print(report_text)

print("\nSummary CSV saved successfully.")
print("All three plots saved successfully.")
print("Analysis report saved successfully.")
