# predicting-employee-attrition
ML classification project predicting employee attrition — model comparison with a focus on class imbalance and recall vs. accuracy trade-offs.
# Employee Attrition Prediction

Predicting whether an employee will leave a company, using the IBM HR Analytics dataset. 
The project's main focus: showing why accuracy alone is a misleading metric when the 
target class is imbalanced, and how to address it.

## Dataset
IBM HR Analytics Employee Attrition dataset (source: Kaggle) — 1,470 employees, 
35 features (age, salary, job role, satisfaction scores, etc.), 
target: Attrition (Yes/No). Note: only ~16% of employees left, making this an 
imbalanced classification problem.

## Approach
- Preprocessing: missing value check, one-hot encoding for multi-category features, 
  binary mapping for 2-category features, StandardScaler for continuous/rating features
- Trained and compared 3 models: Logistic Regression, Decision Tree, Random Forest
- Investigated why high accuracy (~86%) masked poor recall (~13-43%) on actual leavers
- Applied `class_weight="balanced"` and re-compared all 3 models

## Results

| Model | Accuracy | Recall (Yes) | Precision (Yes) |
|---|---|---|---|
| Logistic Regression (default) | 0.86 | 0.34 | 0.62 |
| Logistic Regression (balanced) | 0.75 | 0.64 | 0.35 |
| Decision Tree (default) | 0.78 | 0.43 | 0.34 |
| Random Forest (default) | 0.84 | 0.13 | 0.55 |
| Random Forest (balanced) | 0.83 | 0.28 | 0.46 |

## Key takeaway
Accuracy alone is misleading on imbalanced data — a model can score 86% while missing 
two-thirds of actual leavers. Logistic Regression with `class_weight="balanced"` gave 
the best recall, which matters most for this use case: missing an at-risk employee 
(false negative) is costlier than a false alarm (false positive).

## Tools
Python, pandas, scikit-learn (SimpleImputer, OneHotEncoder, StandardScaler, 
LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)
