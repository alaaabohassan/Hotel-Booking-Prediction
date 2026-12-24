# Hotel-Booking-Prediction

This project uses hotel booking data to build two machine learning models:

- **Classification:** predict if a booking will be canceled.
- **Regression:** predict the Average Daily Rate (ADR).

## Steps
1. Understand and explore the data (EDA).
2. Clean the data and handle missing values.
3. Select features and split the data.
4. Prepare numerical and categorical features.
5. Train and compare machine learning models.
6. Evaluate the final models using test data.

## Final Models
- Decision Tree Classifier
- Decision Tree Regressor

## Test Results

**Classification**
- Accuracy: 79.48%
- Recall: 83.71%
- F1-score: 70.24%
- ROC-AUC: 88.89%

**Regression**
- MAE: 18.82
- RMSE: 48.68
- R²: 0.4332

The regression RMSE was affected by one extreme ADR value (5400), found during final error analysis. It was kept and documented.
