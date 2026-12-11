# Task 6 – Hidden Technical Debt Analysis

## 1. Data Dependencies and Preprocessing

The deployed model depends on Fashion-MNIST images with a resolution of 28 × 28 pixels and normalized pixel values between 0 and 1.

Changes in image brightness, resolution or preprocessing can affect model performance, even when the API continues to operate normally.

During the drift simulation, increasing image brightness changed the mean pixel intensity from 0.286282 to 0.629487. The KS statistic increased from 0.0628 to 0.9120, triggering a drift alert.

### Risks

- Reduced prediction accuracy.
- Incorrect predictions with high confidence.
- Differences between training and production data.
- Unexpected behaviour when input data changes.

### Mitigation

- Maintain consistent preprocessing during training and deployment.
- Monitor incoming data distributions.
- Version training datasets and preprocessing configurations.
- Retrain the model when persistent drift or significant accuracy degradation is detected.

## 2. Undeclared Consumers and API Dependencies

External applications may depend on the prediction API, including its response format, class labels, confidence scores and input requirements.

Changing the model or API without considering these consumers could break dependent applications, even if the updated model achieves better accuracy.

### Risks

- Breaking existing client applications.
- Incompatible API responses.
- Incorrect interpretation of predicted classes.
- Increased maintenance costs.

### Mitigation

- Maintain API versioning and documentation.
- Preserve backward compatibility.
- Use automated API and regression tests.
- Document and communicate changes before deployment.
- Validate new model versions before replacing the existing model.

## Current System Limitations

- Drift detection currently monitors mean pixel intensity only.
- Monitoring logs are stored locally without automatic rotation.
- The retraining policy has been validated using simulated scenarios.
- Actual production accuracy monitoring requires labelled data.
- Retraining and model redeployment are not yet automated.
- Request monitoring currently focuses on the prediction endpoint.

## Conclusion

Monitoring, automated testing, data validation and retraining policies help reduce technical debt and improve the reliability of the deployed machine learning system. However, continuous maintenance and monitoring are necessary to ensure long-term performance.