
# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project develops a machine learning system for detecting fraudulent credit card transactions.

The main challenge is the highly imbalanced dataset, where fraudulent transactions represent a very small percentage of all transactions.

The project covers data preprocessing, model training, evaluation, REST API deployment, automated testing and request monitoring.

## Dataset

The dataset was obtained from Kaggle.

Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- Original transactions: 284,807
- Input features: 30
- Missing values: 0
- Duplicates removed: 1,081
- Cleaned transactions: 283,726
- Legitimate transactions: 283,253
- Fraudulent transactions: 473

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib
- FastAPI
- Uvicorn
- Pytest
- HTTPX
- JSON

## Data Preprocessing

The dataset was cleaned by removing duplicate records and divided into training and testing sets using an 80/20 stratified split.

The preprocessing pipeline uses SimpleImputer and StandardScaler. It was fitted only on the training data to prevent data leakage.

The trained preprocessing pipeline was saved and reused during deployment to ensure consistent feature transformation.

## Baseline Model

Logistic Regression was selected because it is simple, fast and interpretable.

Balanced class weights were used to address the class imbalance.

### Model Configuration

- Model: Logistic Regression
- Solver: LBFGS
- Class weight: balanced
- Maximum iterations: 1000
- Random seed: 42
- Classification threshold: 0.5
- Training samples: 226,980
- Testing samples: 56,746

## Baseline Results

| Metric | Result |
|---|---:|
| Accuracy | 97.53% |
| Precision | 5.64% |
| Recall | 87.37% |
| F1-score | 10.59% |
| ROC-AUC | 96.57% |
| Average precision | 67.19% |
| Specificity | 97.55% |
| Training time | 0.9541 seconds |
| Model size | 1.0928 KB |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraudulent |
|---|---:|---:|
| Legitimate | 55,262 | 1,389 |
| Fraudulent | 12 | 83 |

![Confusion Matrix](results/plots/baseline_confusion_matrix.png)

![Baseline Metrics](results/plots/baseline_metrics.png)

![ROC Curve](results/plots/baseline_roc_curve.png)

![Precision Recall Curve](results/plots/baseline_precision_recall.png)

## Results Analysis

The baseline model successfully detected 83 out of 95 fraudulent transactions.

Although the model achieved high recall and ROC-AUC, its precision was low because of the large number of false positives.

These results demonstrate why accuracy alone is not sufficient when evaluating an imbalanced dataset.

## Model Deployment

The trained Logistic Regression model was deployed locally using FastAPI and Uvicorn.

The model and preprocessing pipeline are loaded once when the application starts.

The API accepts 30 numerical transaction features, applies the saved preprocessing pipeline and returns a prediction.

### Deployment Architecture

Transaction Input
    |
    v
FastAPI REST API
    |
    v
Input Validation
    |
    v
Preprocessing Pipeline
    |
    v
Logistic Regression Model
    |
    v
Fraud Prediction
    |
    v
Response and Monitoring Logs

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Project information |
| GET | /health | Model and API health |
| GET | /schema | Required transaction features |
| POST | /predict | Fraud prediction |
| GET | /docs | Interactive API documentation |

### Input Validation

The API validates:

- Missing features
- Unexpected features
- Invalid numerical values
- NaN and infinite values
- Negative transaction amounts
- Negative transaction times

Invalid transactions return HTTP status code 400.

### Prediction Output

The API returns:

- Predicted class
- Transaction classification
- Fraud probability score
- Legitimate probability score
- Decision threshold
- Prediction latency

## Deployment Validation

The deployed API was tested using ten held-out transactions from the original testing dataset.

Five legitimate and five fraudulent transactions were selected.

| Metric | Result |
|---|---:|
| Transactions tested | 10 |
| API and offline model agreement | 100% |
| Correct predictions | 9/10 |
| Sample accuracy | 90% |
| Legitimate transactions detected | 5/5 |
| Fraudulent transactions detected | 4/5 |
| Average prediction latency | 6.8237 ms |

All API predictions matched the original offline model predictions.

One fraudulent transaction was incorrectly classified as legitimate. This was a limitation of the trained model rather than a deployment error.

The ten-transaction sample was intentionally balanced and does not represent the overall dataset distribution.

## Automated Testing

Pytest and FastAPI TestClient were used to verify API functionality.

| Test | Result |
|---|---|
| Health check | PASSED |
| Input schema | PASSED |
| Valid transaction | PASSED |
| Missing feature | PASSED |
| Unexpected feature | PASSED |
| Negative amount | PASSED |
| Negative time | PASSED |
| Invalid data type | PASSED |
| Empty request | PASSED |
| Feature order independence | PASSED |

### Test Summary

- Total tests: 10
- Passed: 10
- Failed: 0
- Success rate: 100%
- Execution time: 6.11 seconds
- Dependency deprecation warnings: 2

The automated test report is saved in:

`results/deployment_pytest.xml`

## Request Monitoring

A monitoring system was implemented to record successful and rejected prediction requests.

Each monitoring record contains:

- UTC timestamp
- SHA-256 transaction input hash for valid predictions
- HTTP status code
- Predicted class
- Transaction classification
- Fraud probability score
- Processing latency

Raw transaction features are not stored in the monitoring logs.

Logs are stored locally in:

`results/logs/deployment_requests.jsonl`

## Monitoring Results

| Metric | Result |
|---|---:|
| Total monitored requests | 19 |
| Successful requests | 13 |
| Rejected requests | 6 |
| Logged server errors | 0 |
| Request success rate | 68.42% |
| Request rejection rate | 31.58% |
| Legitimate predictions | 9 |
| Suspected fraud predictions | 4 |
| Fraud prediction rate | 30.77% |

The six rejected requests were deliberately generated during automated input validation tests.

The rejection rate does not represent a production service failure rate.

![Request Status](results/plots/deployment_request_status.png)

![Prediction Distribution](results/plots/deployment_prediction_distribution.png)

## Latency Analysis

| Metric | Latency |
|---|---:|
| Mean | 6.5798 ms |
| Minimum | 4.3124 ms |
| Maximum | 8.5333 ms |
| P50 | 6.6606 ms |
| P95 | 8.4499 ms |
| P99 | 8.5166 ms |

The latency measurements represent server-side prediction processing rather than complete network response time.

![Prediction Latency](results/plots/deployment_latency.png)

![Latency Percentiles](results/plots/deployment_latency_percentiles.png)

### Monitoring Validation

| Validation Check | Result |
|---|---|
| Successful requests contain hashes | PASSED |
| Rejected requests contain no prediction | PASSED |
| Fraud probabilities are valid | PASSED |
| Latency values are valid | PASSED |

All four monitoring validation checks passed.

## Project Structure

    individual_project/
    |
    |-- data/
    |   |-- creditcard.csv
    |
    |-- src/
    |   |-- config.yaml
    |   |-- data_pipeline.py
    |   |-- train_baseline.py
    |   |-- deployment.py
    |   |-- deployment_check.py
    |   |-- deployment_monitoring.py
    |   |-- deployment_analysis.py
    |   |-- requirements.txt
    |   |-- tests/
    |       |-- test_deployment.py
    |
    |-- results/
    |   |-- models/
    |   |-- plots/
    |   |-- logs/
    |   |-- feature_names.json
    |   |-- metrics.json
    |   |-- baseline_comparison.csv
    |   |-- baseline_report.txt
    |   |-- data_pipeline_metrics.json
    |   |-- data_pipeline_report.txt
    |   |-- deployment_results.json
    |   |-- deployment_pytest.xml
    |   |-- deployment_monitoring_metrics.json
    |   |-- deployment_monitoring_report.txt
    |
    |-- README.md

## How to Run

All commands should be executed from the repository root.

### 1. Install Dependencies

    python -m pip install -r individual_project/src/requirements.txt

### 2. Download the Dataset

Download the dataset from Kaggle and place it in:

`individual_project/data/creditcard.csv`

The dataset must be downloaded separately.

### 3. Run Data Preprocessing

    python individual_project/src/data_pipeline.py

### 4. Train the Baseline Model

    python individual_project/src/train_baseline.py

### 5. Start the API

    python -m uvicorn deployment:app --app-dir individual_project/src --host 127.0.0.1 --port 8001

### 6. Access the API

Interactive documentation:

http://127.0.0.1:8001/docs

Health endpoint:

http://127.0.0.1:8001/health

Input schema:

http://127.0.0.1:8001/schema

### 7. Validate Deployment

Keep the API running and execute the following command in another terminal:

    python individual_project/src/deployment_check.py

### 8. Run Automated Tests

    python -m pytest individual_project/src/tests -v --junitxml=individual_project/results/deployment_pytest.xml

### 9. Run Monitoring Analysis

    python individual_project/src/deployment_analysis.py

The analysis generates monitoring metrics, reports and visualizations from the recorded requests.

## Limitations

- The dataset is highly imbalanced.
- The baseline model produces many false positives.
- The classification threshold has not been optimised.
- Probability scores have not been calibrated.
- Deployment validation uses a small sample of transactions.
- Monitoring uses local JSONL files without log rotation.
- Unhandled server exceptions are not comprehensively monitored.
- Latency measurements are based on a small number of requests.
- The API is deployed locally as an academic prototype.
- Production security, authentication and public hosting are not implemented.

## Future Improvements

- Compare Random Forest, XGBoost and neural network models.
- Optimise the classification threshold using validation data.
- Investigate alternative class imbalance techniques.
- Reduce false positives while maintaining high fraud detection recall.
- Investigate chronological data splitting.
- Improve probability calibration.
- Implement data drift detection.
- Perform larger API load tests.
- Implement automated retraining.
- Add continuous integration for individual project tests.
- Investigate secure cloud deployment.

## Conclusion

The credit card fraud detection system was successfully implemented, evaluated and deployed as a local REST API.

The deployed model achieved 100% agreement with the original offline model across ten held-out transactions.

All ten automated API tests and all four monitoring validation checks passed.

The project demonstrates the complete process of developing a machine learning prototype, from data preprocessing and model training to deployment, testing and monitoring.

Further improvements are needed to reduce false positives and prepare the system for real-world financial applications.
