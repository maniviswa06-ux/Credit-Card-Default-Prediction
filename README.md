# Credit Card Default Prediction – Comparative Analysis of Boosting Algorithms
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green) ![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-green)

**Topics:** `machine-learning` · `data-science` · `python` · `xgboost` · `lightgbm` · `adaboost` · `gradient-boosting` · `credit-risk` · `ensemble-learning` · `classification` · `predictive-analytics` · `financial-analytics` · `jupyter-notebook` · `model-comparison`


## Project Overview

This project applies supervised machine learning to predict whether a credit card customer will default on their next month's payment. Four boosting algorithms are compared using predictive performance, computational efficiency and feature importance to understand their suitability for financial risk assessment.

## Business Objective

- Identify customers at risk of defaulting on credit card payments.
- Compare boosting algorithms to support model selection.
- Understand the contribution of repayment history and other financial variables.
- Support proactive credit risk monitoring and repayment assistance.

## Dataset

The notebook uses credit_card_clean.csv, containing historical credit card customer information and repayment records from April to September 2005. Monetary amounts are expressed in New Taiwan dollars (NTD).
| Dataset characteristic | Value |
| --- | --- |
| Customer records | 30,000 |
| Original columns | 25 |
| Input features after removing ID and target | 23 |
| Missing values reported | 0 |
| Training records | 24,000 (80%) |
| Testing records | 6,000 (20%) |
| Target | DEFAULT |
Target classes: 0 = No default; 1 = Default.

## Feature Categories

| Features | Description |
| --- | --- |
| LIMIT_BAL | Credit limit |
| SEX, EDUCATION, MARRIAGE, AGE | Customer demographic information |
| PAY_1 to PAY_6 | Monthly repayment status |
| BILL_AMT1 to BILL_AMT6 | Monthly bill statement amounts |
| PAY_AMT1 to PAY_AMT6 | Monthly payment amounts |

## Technologies Used

- Python and Jupyter Notebook
- Pandas – data manipulation
- Scikit-learn – preprocessing, model training and evaluation
- XGBoost and LightGBM – boosting classifiers
- Seaborn – feature importance visualization

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Data Understanding]
    B --> C[Missing Value and Data Type Checks]
    C --> D[Remove ID and Encode Categories]
    D --> E[Stratified 80:20 Train-Test Split]
    E --> F[Train Four Boosting Models]
    F --> G[Evaluate Predictions and Training Time]
    G --> H[Feature Importance Analysis]
    H --> I[Credit Risk Insights]
```

## Data Preparation

- Checked dataset dimensions, missing values and data types.
- Removed the customer ID column.
- Applied LabelEncoder to SEX, EDUCATION and MARRIAGE.
- Separated input features and the DEFAULT target.
- Used a stratified train-test split with random_state=123 to preserve class proportions.

## Models Implemented

| Algorithm | Configuration |
| --- | --- |
| AdaBoost | Default parameters |
| Gradient Boosting | 50 estimators |
| XGBoost | 200 estimators |
| LightGBM | 200 estimators |

## Model Performance

The following results are based on the notebook's saved test-set outputs. Recall and F1-score are calculated from its confusion matrices because the original recall print statement rounds incorrectly.
| Model | Accuracy | Precision | Recall | F1-score | Training time (wall) |
| --- | --- | --- | --- | --- | --- |
| AdaBoost | 82.18% | 70.48% | 33.46% | 45.38% | 2.670 s |
| Gradient Boosting | 82.33% | 69.49% | 35.87% | 47.32% | 7.290 s |
| XGBoost | 80.85% | 61.96% | 34.74% | 44.52% | 0.857 s |
| LightGBM | 82.28% | 69.02% | 36.10% | 47.40% | 0.594 s |

## Key Findings

- Gradient Boosting achieved the highest accuracy (82.33%) among the four configurations.
- AdaBoost achieved the highest precision (70.48%), producing the fewest false positives.
- LightGBM achieved the highest recall (36.10%), highest F1-score (47.40%) and the shortest recorded training time (0.594 seconds).
- XGBoost achieved 80.85% accuracy in this experiment.
- LightGBM offers a useful speed-performance trade-off, but the low recall across all models limits their current suitability for operational credit risk decisions.
Training times are specific to the recorded environment. Different estimator counts and untuned configurations mean these results are not a definitive benchmark of the algorithms.

## Confusion Matrix Comparison

| Model | True negatives | False positives | False negatives | True positives |
| --- | --- | --- | --- | --- |
| AdaBoost | 4,487 | 186 | 883 | 444 |
| Gradient Boosting | 4,464 | 209 | 851 | 476 |
| XGBoost | 4,390 | 283 | 866 | 461 |
| LightGBM | 4,458 | 215 | 848 | 479 |

## Feature Importance Analysis

The notebook extracts feature importance from all four classifiers and visualizes the top 10 Gradient Boosting features using Seaborn.
| Rank | Feature | Gradient Boosting importance |
| --- | --- | --- |
| 1 | PAY_1 | 65.53% |
| 2 | PAY_2 | 9.33% |
| 3 | PAY_3 | 4.15% |
| 4 | LIMIT_BAL | 2.69% |
| 5 | BILL_AMT1 | 2.30% |
Recent repayment status (PAY_1) is the most influential feature in the Gradient Boosting, AdaBoost and XGBoost models. LightGBM uses split-count importance by default, so its raw scores should not be directly compared with the other models' normalized importance values. Feature importance indicates model reliance, not causation.

## Business Insights

- Recent repayment behavior can help prioritize accounts for further risk review.
- Credit limits, outstanding bills and previous payments provide additional risk signals.
- False negatives are particularly important because they represent missed potential defaults.
- The test set contains 1,327 defaulters out of 6,000 customers (22.12%). A majority-class baseline achieves 77.88% accuracy, demonstrating why accuracy alone is insufficient.

## Installation and Usage

1. Place credit_card_clean.csv in the same directory as the notebook.
2. Install the required libraries:
```bash
pip install pandas scikit-learn xgboost lightgbm seaborn matplotlib notebook
```
Alternatively, run this inside Jupyter:
```python
%pip install pandas scikit-learn xgboost lightgbm seaborn matplotlib
```
3. Restart the kernel if necessary and open Comparitive Analysis.ipynb.
4. Run all cells in sequence.

## Suggested Repository Structure

```text
credit-card-default-prediction/
├── Comparitive Analysis.ipynb
├── credit_card_clean.csv
└── README.md
```
The CSV is required to reproduce the notebook and should only be published if its distribution terms permit it.

## Limitations and Future Enhancements

- Correct all recall print statements to use round(recall_score(y_test, y_pred), 4).
- Fit preprocessing on training data using a reproducible pipeline.
- Apply stratified cross-validation and hyperparameter tuning.
- Investigate class weighting and decision-threshold optimization to improve default detection.
- Compare ROC-AUC, PR-AUC and probability calibration.
- Conduct fairness analysis of demographic features before considering real-world deployment.
- Validate against more recent data and develop a dashboard or API for risk monitoring.

## Conclusion

This project demonstrates a comparative machine learning workflow for credit card default prediction, covering data preparation, ensemble model training, performance evaluation, computational efficiency and feature importance. Gradient Boosting leads on accuracy, while LightGBM leads on F1-score, recall and training speed in the recorded experiment. Further validation and recall improvement are necessary before applying these models to real credit decisions.

## Author

Siva Subramanian A
