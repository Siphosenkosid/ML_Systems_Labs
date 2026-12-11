# Lab 10 – Model Deployment, Testing and Monitoring

## 1. Introduction

The purpose of this lab was to deploy a trained machine learning model as a REST API and evaluate its reliability, performance and behaviour under changing data conditions.

The lab builds on the model optimization and benchmarking experiments completed in Labs 8 and 9.

## 2. Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.11.8 |
| Processor | Intel Core i7-8650U |
| Device | CPU |
| PyTorch | 2.3.1 |
| ONNX Runtime | 1.18.0 |
| FastAPI | 0.111.0 |
| Pytest | 8.2.2 |
| Locust | 2.28.0 |
| Dataset | Fashion-MNIST |

## 3. Task 1 – Model Selection

The baseline CNN exported to ONNX format in Lab 8 was selected for deployment because it provided good classification accuracy and efficient CPU inference.

| Metric | Result |
|---|---:|
| Model accuracy | 90.94% |
| Model size | 3.2681 MB |
| ONNX inference latency | 0.2101 ms |
| PyTorch inference latency | 1.0246 ms |
| ONNX speedup | 4.88× |

The model accepts normalized grayscale images of size 28 × 28. Pixel values must be between 0 and 1.

The preprocessing function converts the input to float32 and reshapes it to (1, 1, 28, 28).

The prediction output contains ten class probabilities, the predicted class, class name and confidence score.

The model was saved in `results/models/baseline_cnn.onnx`.

## 4. Task 2 – REST API Deployment

FastAPI was used to deploy the ONNX model as a REST API. The model is loaded once during application startup to avoid unnecessary loading during prediction requests.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | API information |
| GET | /health | Model and server health |
| POST | /predict | Image classification |
| GET | /docs | Interactive API documentation |

Input validation was implemented to reject incorrect image shapes, invalid data types and pixel values outside the accepted range.

### API validation results

| Test | HTTP status | Result |
|---|---:|---|
| Health check | 200 | Passed |
| Valid image | 200 | Passed |
| Invalid shape | 400 | Passed |
| Invalid pixel range | 400 | Passed |
| Negative pixel values | 400 | Passed |
| Invalid data type | 400 | Passed |

All six API validation checks passed.

## 5. Task 3 – Automated Testing

Pytest was used to test preprocessing, API functionality and model regression.

### Test summary

| Test category | Passed |
|---|---:|
| Preprocessing tests | 8 |
| API integration tests | 6 |
| Regression tests | 1 |
| Total | 15 |

### Regression testing

A fixed sample of 1,000 Fashion-MNIST test images was selected using random seed 42.

| Metric | Result |
|---|---:|
| Lab 8 baseline accuracy | 90.94% |
| Minimum accepted accuracy | 88.94% |
| Measured accuracy | 90.90% |
| Correct predictions | 909 |
| Incorrect predictions | 91 |
| Accuracy drop | 0.04 percentage points |
| Regression result | Passed |

The deployed model maintained its accuracy within the allowed tolerance of two percentage points.

The final automated test run completed with 15 passed tests and three dependency warnings in 17.05 seconds.

## 6. Task 4 – Load Testing

Locust was used to evaluate API performance under different levels of concurrent users.

Each load test was configured to run for 60 seconds using simulated prediction requests.

### Load testing results

| Users | Requests | p50 (ms) | p95 (ms) | p99 (ms) | Requests/s | Failures |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 189 | 13 | 25 | 34 | 3.29 | 0 |
| 10 | 1,756 | 11 | 96 | 170 | 30.43 | 0 |
| 50 | 7,943 | 19 | 230 | 410 | 139.79 | 0 |
| 100 | 12,717 | 80 | 440 | 760 | 219.33 | 0 |

A total of 22,605 requests were recorded in the saved Locust summary, with no failed requests.

Throughput increased as the number of users increased. However, response latency also increased significantly at higher concurrency levels.

### Comparison with Lab 9

| Metric | Lab 9 offline inference | Lab 10 API, 1 user |
|---|---:|---:|
| p50 | 0.3871 ms | 13 ms |
| p95 | 0.4195 ms | 25 ms |
| p99 | 0.4950 ms | 34 ms |

API latency was higher because it includes HTTP communication, JSON processing, input validation, inference and response generation.

The comparison is not strictly equivalent because the offline benchmark and deployed API use different model artifacts and execution conditions.

### Load testing plots

![API latency](results/plots/task4_latency.png)

![API throughput](results/plots/task4_throughput.png)

![Lab 9 comparison](results/plots/task4_lab9_comparison.png)

## 7. Task 5 – Continuous Integration

GitHub Actions was configured to automatically install dependencies and execute the automated tests whenever changes are pushed or a pull request is created.

The workflow is located at `.github/workflows/lab10-ci.yml` in the repository root.

The workflow performs the following operations:

- Checks out the repository.
- Configures Python 3.11.
- Installs the required dependencies.
- Executes the Pytest test suite.
- Uploads the test report as an artifact.

An initial successful CI run was verified. A temporary failing test was introduced to demonstrate failure detection and was subsequently removed.

The final local test suite contains 15 passing tests. Remote failure and recovery evidence should be checked in the GitHub Actions history.

## 8. Task 6 – Monitoring and Data Drift

### 8.1 Request monitoring

The prediction API records requests in JSONL format.

Each record includes:

- UTC timestamp.
- SHA-256 input hash, where available.
- Predicted class and class name.
- Prediction confidence.
- Server-side processing latency.
- HTTP status code.
- Mean and standard deviation of pixel intensity.
- Error information for rejected requests.

Logs are stored in `results/logs/requests.jsonl`.

A successful validation request predicted the Bag class with 97.82% confidence and a server-side processing latency of 5.8784 ms.

### 8.2 Training reference distribution

A reference distribution was created using 5,000 randomly selected Fashion-MNIST training images.

| Parameter | Result |
|---|---:|
| Reference samples | 5,000 |
| Mean pixel intensity | 0.289402 |
| Standard deviation | 0.127651 |
| Monitoring window | 200 requests |
| Significance threshold | 0.01 |
| Random seed | 42 |

The Kolmogorov–Smirnov test was used to compare incoming image brightness distributions with the training reference.

### 8.3 Drift simulation

Two experiments were conducted using 200 normal test images and the same 200 images with increased brightness.

The brightness of the shifted images was increased by 0.4, with pixel values clipped to the range from 0 to 1.

| Metric | Normal data | Shifted data |
|---|---:|---:|
| Samples | 200 | 200 |
| Mean pixel intensity | 0.286282 | 0.629487 |
| KS statistic | 0.0628 | 0.9120 |
| P-value | 0.418448 | 7.690404e-196 |
| Drift detected | No | Yes |

All 400 API requests completed successfully.

The normal data did not trigger a drift alert. The shifted data produced a p-value below 0.01, resulting in an automatic drift alert.

Alerts are stored in `results/logs/drift_alerts.jsonl`.

### Drift visualization

![Data drift distribution](results/plots/task6_drift_distribution.png)

![KS statistic comparison](results/plots/task6_ks_comparison.png)

![Original and shifted images](results/plots/task6_image_comparison.png)

### 8.4 Retraining policy

The retraining policy recommends retraining when:

- Data drift is detected for three consecutive days.
- Model accuracy decreases by more than five percentage points.

With a baseline accuracy of 90.94%, the accuracy-based trigger applies when measured accuracy falls below 85.94%.

| Simulated scenario | Decision |
|---|---|
| Normal operation | Continue monitoring |
| Single-day drift | Continue monitoring |
| Persistent drift | Retraining required |
| Accuracy degradation | Retraining required |

All four policy checks passed.

These scenarios demonstrate the retraining decision logic. Actual automatic retraining and redeployment have not been implemented.

### 8.5 Hidden technical debt

Two sources of hidden technical debt were identified.

**Data dependencies:** The model depends on consistent image preprocessing and input distributions. Changes in brightness or preprocessing may reduce prediction quality.

**Undeclared consumers:** Applications that depend on the API may break when input requirements, class labels or response formats change.

These risks can be reduced through data versioning, continuous monitoring, API versioning, backward compatibility and automated testing.

The complete analysis is available in `results/task6_technical_debt.md`.

## 9. Project Structure

```text
lab10/
├── src/
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_api.py
│   │   ├── test_preprocessing.py
│   │   └── test_regression.py
│   ├── requirements.txt
│   ├── task1.py
│   ├── task2.py
│   ├── task2_check.py
│   ├── task4.py
│   ├── task4_analysis.py
│   ├── task6_monitoring.py
│   ├── task6_drift.py
│   ├── task6_simulation.py
│   └── task6_retraining.py
├── results/
│   ├── models/
│   ├── logs/
│   ├── plots/
│   └── Experimental results
└── README.md
```

## 10. Running the Project

Run the following commands from the repository root.

### Install dependencies

```bash
pip install -r lab10/src/requirements.txt
```

### Start the API

```bash
python -m uvicorn task2:app --app-dir lab10/src --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

### Validate the API

```bash
python lab10/src/task2_check.py
```

### Run automated tests

```bash
python -m pytest lab10/src/tests -v
```

### Run load testing

```bash
locust -f lab10/src/task4.py --headless -u 100 -r 100 -t 60s --host http://127.0.0.1:8000 --csv lab10/results/task4_users_100
```

### Generate the training reference

```bash
python lab10/src/task6_drift.py
```

### Run drift simulation

```bash
python lab10/src/task6_simulation.py
```

### Evaluate the retraining policy

```bash
python lab10/src/task6_retraining.py
```

The API server must be running during API validation, load testing and drift simulation.

## 11. Limitations and Future Improvements

- Monitoring currently focuses on prediction requests.
- Mean pixel intensity cannot detect every type of data drift.
- Local monitoring logs require rotation and long-term storage management.
- Load testing was conducted locally using synthetic requests before monitoring was integrated.
- Production accuracy monitoring requires labelled data.
- The retraining policy is demonstrated through simulated scenarios.
- Automated retraining, model version management and redeployment could be implemented in future work.

## 12. Conclusion

This lab demonstrated the deployment of a machine learning model using ONNX Runtime and FastAPI.

The deployed model achieved 90.90% regression accuracy, passed all 15 automated tests and handled increasing levels of concurrent requests without failures during the load testing experiments.

The monitoring system successfully recorded prediction requests and detected a simulated change in the input data distribution.

Overall, the lab demonstrated the importance of automated testing, continuous integration, performance benchmarking, monitoring and retraining policies when developing reliable machine learning systems.