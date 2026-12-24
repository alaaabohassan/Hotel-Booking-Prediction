# Hotel Booking Prediction | Machine Learning

A machine learning project built on hotel booking records to solve two predictive tasks: **booking cancellation classification** and **Average Daily Rate (ADR) regression**.

> The project follows an end-to-end workflow: data understanding, exploratory data analysis, cleaning, preprocessing, feature selection, model comparison, and final evaluation.

---

## Project Overview

The project uses hotel booking data from two hotel types in Portugal:

- **City Hotel**
- **Resort Hotel**

The notebook describes a dataset containing **117,576 records and 27 columns**.

| Task | Target | Problem Type | Selected Model |
|---|---|---|---|
| Booking cancellation prediction | `is_canceled` | Binary classification | Decision Tree Classifier |
| Average Daily Rate prediction | `adr` | Regression | Decision Tree Regressor |

### Objectives

1. Identify bookings that are likely to be canceled.
2. Estimate the average daily room rate (ADR).
3. Investigate data quality issues and evaluate how they affect model development.
4. Compare multiple models and select final models using validation performance.

---

## Workflow

```text
Dataset
   │
   ▼
Data Understanding & EDA
   │
   ▼
Data Cleaning
   │
   ├── Task-specific dataset preparation
   │
   ▼
Train / Test Split
   │
   ▼
Preprocessing Pipelines
   │
   ├── Classification → Model Comparison → Final Evaluation
   │
   └── Regression     → Model Comparison → Final Evaluation
```

## Exploratory Data Analysis

EDA covered numerical and categorical distributions, monthly booking patterns, cancellation rates, lead time, ADR distributions, and numerical feature correlations.

### Cancellation Rate by Hotel Type

![Cancellation rate by hotel type](assets/cancellation_by_hotel.png)

### Cancellation Rate by Deposit Type

![Cancellation rate by deposit type](assets/cancellation_by_deposit_type.png)

---

## Data Cleaning & Preparation

The cleaning strategy was designed around the requirements of each prediction task.

| Issue | Decision |
|---|---|
| Missing values in `children` | Median imputation inside the preprocessing pipeline |
| Missing categorical values | Constant imputation using `Unknown` |
| Exact duplicate records | Removed exact duplicate rows |
| Invalid zero-night bookings | Excluded because they did not represent meaningful accommodation stays |
| Negative ADR values | Excluded from the regression dataset; retained for classification |
| Extreme ADR observation | Investigated and excluded from the regression dataset before the final train-test split |

### Separate Treatment for Classification and Regression

The same record can be valid for one task and unsuitable for another. Negative ADR values were therefore retained for cancellation classification, where `is_canceled` is the target, but excluded from ADR regression, where `adr` is the target.

Preprocessing steps such as imputation, scaling, and encoding were incorporated into pipelines to help prevent data leakage.

---

## Key Challenge: Investigating the Extreme ADR Outlier

One of the most important challenges in this project was an unusually high ADR value of **5,400**.

### What happened?

The extreme observation was identified during the initial model evaluation and residual-analysis stage, after the first modeling and evaluation process had already been completed.

Further investigation showed that the record represented:

- A **canceled booking**
- A **one-night stay**
- An unusually high ADR value of **5,400**

The value raised concerns about its influence on regression training and evaluation, particularly on **RMSE**, because RMSE penalizes large prediction errors more strongly.

### Initial Evidence: ADR Boxplot

The original ADR distribution showed an extreme value that warranted further investigation.

![ADR boxplot showing the extreme value](assets/adr_outlier_boxplot.png)

### How was it handled?

Rather than changing the data without investigation, the workflow was revisited:

1. Returned to the original data and inspected the extreme ADR observation.
2. Investigated the booking context and confirmed that it was a canceled, one-night booking.
3. Excluded the observation from the **regression dataset** because ADR was the regression target.
4. Applied the exclusion **before the final train-test split**, so the observation would not be present in either training or test data.
5. Restarted the notebook kernel and reran all cells to ensure the final results were generated consistently from the revised data.

### Why was classification not changed?

The outlier adjustment applied only to the regression dataset. The classification target is `is_canceled`, while ADR is not the classification target. Therefore, the classification dataset and its final results were not affected by this ADR-specific exclusion.

### What did this teach us?

- Model evaluation and residual analysis can reveal data issues that were not obvious during initial exploration.
- Extreme target values can strongly affect regression error metrics, especially RMSE.
- Cleaning decisions should be based on investigation and the prediction task—not applied identically to every model.
- When an upstream data-preparation decision changes, the split and modeling workflow should be rerun consistently.

---

## Modeling Strategy

Models were compared using cross-validation on the training data. The held-out test set was reserved for final evaluation.

### Classification Models

The notebook evaluated:

- Dummy Classifier (baseline)
- Logistic Regression
- Random Forest and regularized Random Forest configurations
- Decision Tree Classifier

**Selection rationale:** The Decision Tree Classifier was selected because it achieved the highest Recall among the evaluated classification models during cross-validation. Recall was given particular consideration because identifying canceled bookings was an important project objective. This choice involves a trade-off with Precision.

Final Decision Tree configuration:

```python
DecisionTreeClassifier(
    max_depth=15,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced"
)
```

### Regression Models

The notebook evaluated:

- Dummy Regressor (median baseline)
- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- ElasticNet

**Selection rationale:** The Decision Tree Regressor achieved the best validation MAE and RMSE, as well as the highest validation R² among the evaluated regression models.

Final Decision Tree configuration:

```python
DecisionTreeRegressor(
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10
)
```

---

## Final Results

The following metrics are the **final held-out test results**, after the ADR outlier cleaning revision and complete notebook rerun.

### 1. Classification — Booking Cancellation

| Metric | Test Score |
|---|---:|
| Accuracy | **79.48%** |
| Precision | **60.50%** |
| Recall | **83.71%** |
| F1-score | **70.24%** |
| ROC-AUC | **88.89%** |

The model achieved a Recall of 83.71%, meaning it identified a large proportion of the canceled bookings in the test set. Precision was lower, reflecting the trade-off accepted when prioritizing Recall.

#### Confusion Matrix

![Classification confusion matrix](assets/classification_confusion_matrix.png)

#### ROC Curve

![Classification ROC curve](assets/classification_roc_curve.png)

### 2. Regression — ADR Prediction

| Metric | Test Score |
|---|---:|
| MAE | **18.3591** |
| RMSE | **27.5739** |
| R² | **0.7054** |

The model explains approximately **70.54%** of the variation in ADR on the held-out test set.

#### Actual vs. Predicted ADR

![Actual versus predicted ADR](assets/regression_actual_vs_predicted.png)

#### Residual Analysis

![Regression residual plot](assets/regression_residuals.png)

![Regression residual distribution](assets/regression_residual_distribution.png)

---

## Leakage & Generalization Checks

The notebook includes several precautions:

- Target variables were kept separate from input features.
- `is_canceled` was not used as an input feature.
- `adr` was excluded from regression input features.
- Train-test splitting was performed before model fitting.
- Imputation, scaling, and encoding were included inside preprocessing pipelines.
- Cross-validation used training data only.
- The test set was reserved for final model evaluation.
- Training and validation scores were compared to assess potential overfitting.

---

## Problems Encountered & Solutions

| Challenge | Approach |
|---|---|
| Missing numerical values | Median imputation within the pipeline |
| Missing categorical values | `Unknown` constant imputation |
| Duplicate rows | Removed exact duplicates |
| Zero-night bookings | Excluded invalid records |
| Negative ADR | Excluded for regression, retained for classification |
| Class imbalance | Evaluated Precision, Recall, F1-score, and ROC-AUC—not Accuracy alone |
| Random Forest overfitting | Compared regularized configurations using training and validation performance |
| Extreme ADR = 5,400 | Investigated after initial evaluation; excluded from regression data before splitting; kernel restarted and full notebook rerun |
| Mixed numerical and categorical features | Used separate preprocessing pipelines |

---

## Repository Contents

Suggested repository structure:

```text
hotel-booking-prediction/
│
├── Hotel_Bookings_ML_Project-2.ipynb
├── README.md
├── hotel_bookings_v2.csv        # Add locally if redistribution is permitted
│
└── assets/
    ├── adr_outlier_boxplot.png
    ├── cancellation_by_hotel.png
    ├── cancellation_by_deposit_type.png
    ├── classification_confusion_matrix.png
    ├── classification_roc_curve.png
    ├── regression_actual_vs_predicted.png
    ├── regression_residuals.png
    └── regression_residual_distribution.png
```

> **Dataset note:** The notebook loads `hotel_bookings_v2.csv` from the project directory. The dataset file is not included in this README package. Add it to the repository only if you have permission to redistribute it, or document the appropriate source/access instructions.

## How to Run

1. Clone or download this repository.
2. Make sure Python and Jupyter Notebook/JupyterLab are installed.
3. Place `hotel_bookings_v2.csv` in the same directory as the notebook.
4. Install the libraries used in the notebook, if they are not already installed.
5. Open `Hotel_Bookings_ML_Project-2.ipynb`.
6. Run the notebook cells from top to bottom.

The notebook uses common Python data-science libraries, including pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.

---

## Conclusion

This project demonstrates an end-to-end machine learning workflow for hotel booking data, covering both cancellation classification and ADR regression.

The final models were selected through validation-based comparison and evaluated on a held-out test set. An especially important part of the work was the investigation of the extreme ADR value discovered during initial evaluation. Revisiting the cleaning stage, applying a task-specific correction before the final split, and rerunning the complete notebook helped ensure that the reported regression results correspond to the revised workflow.

**The project highlights that reliable machine learning is not only about selecting a model—it also requires understanding the data, investigating unexpected results, and documenting decisions transparently.**
