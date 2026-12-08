# Model Comparison Report

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| gradient_boosting | 0.930 | 0.903 | 0.875 | 0.889 | 0.966 |
| xgboost | 0.930 | 0.879 | 0.906 | 0.892 | 0.962 |
| random_forest | 0.930 | 0.879 | 0.906 | 0.892 | 0.974 |
| logistic_regression | 0.880 | 0.833 | 0.781 | 0.806 | 0.946 |

## Recommendation

Prioritize recall (minimizing false negatives) because the cost of missing a churning customer is higher than the cost of a false alarm.