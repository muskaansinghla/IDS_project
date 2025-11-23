# Intrusion Detection System (IDS) using Logistic Regression (From Scratch) and Random Forest

## Overview
This repository contains two separate implementations of an Intrusion Detection System (IDS):
1. Logistic Regression implemented completely from scratch using only NumPy.
2. Random Forest implemented using scikit-learn.

Both models are trained on the same synthetic IDS log dataset, which simulates real-world network behavior and intrusion patterns.

## Repository Structure
```
IDS-Project/
│
├── README.md
├── logistic_regression_scratch.py
├── random_forest_model.py
└── ids_logs.xlsx
```

## Dataset Description
The dataset is generated synthetically and contains:
- failed_logins  
- session_duration  
- data_transferred_mb  
- same_ip_requests  
- country  
- request_type  
- label (0 = Normal, 1 = Intrusion)

The dataset is produced automatically every time either script is run.

## Logistic Regression (From Scratch)

### Features
- Custom implementation using gradient descent.
- Sigmoid-based probability estimation.
- Manual weight and bias update.
- One-hot encoded categorical features.
- Complete training, evaluation, and interactive prediction support.

### Purpose
This model demonstrates the internal working of logistic regression without relying on external ML libraries.

## Random Forest (Library-Based)

### Features
- Implemented using RandomForestClassifier from scikit-learn.
- Handles non-linearity, noise, and feature interactions easily.
- Higher accuracy and robustness compared to logistic regression.
- Useful for practical IDS applications.

## Performance Comparison

### Which Model Performs Better?
Random Forest performs better overall due to its non-linear decision boundaries and ability to capture feature interactions.

### Accuracy Range
- Logistic Regression (Scratch): 70–85%
- Random Forest: 90–98%

## When to Use Which Model

### Use Logistic Regression When:
- Interpretability is important.
- Understanding ML algorithms internally is the goal.
- Dataset is simple or linearly separable.

### Use Random Forest When:
- High accuracy is required.
- Dataset contains complex intrusion patterns.
- Real-world IDS deployment is needed.

## Trade-Off Summary

| Category              | Logistic Regression       | Random Forest |
|-----------------------|---------------------------|---------------|
| Accuracy              | Moderate                  | High          |
| Interpretability      | Very High                 | Moderate      |
| Non-linearity         | No                        | Yes           |
| Noise Handling        | Low                       | High          |
| Training Speed        | Slower                    | Faster        |
| Educational Value     | Highest                   | Medium        |

## How to Run the Project

### Logistic Regression Script
```
python IDS_ML_Project_using_LR.py
```

### Random Forest Script
```
python IDS_ML_Project_using_RF.py
```

## Authors
Krrish Singh (A24ARIU0019)  
Muskaan Singhla (A24ARIU0008)
