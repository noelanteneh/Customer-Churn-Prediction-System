# Customer Churn Prediction System

Predicting which telecom customers are likely to leave, using exploratory data analysis, machine learning models, and a small Streamlit web app.

![App screenshot](screenshot.png)

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset: 7,043 customers and 21 columns (demographics, services, contract, billing). The target is `Churn` (Yes/No).

After cleaning, 7,032 customers remain (11 rows with a blank `TotalCharges` were dropped, all new customers with tenure 0).

## Key findings from the EDA

- About 26.6% of customers churn, so the data is imbalanced.
- Customers with **month-to-month contracts**, **Fiber optic internet** and **electronic check** payments churn the most.
- Churn is highest in the **first year**, and customers with longer tenure tend to stay.
- Customers without **tech support** or **online security** are more likely to leave.
- Customers with a partner or dependents, and customers on longer contracts, churn less.
- **Gender** has no meaningful effect on churn.

## Models

Data was cleaned, categorical columns were encoded with `pd.get_dummies`, and the data was split 80/20 (stratified). Four models were trained and compared on the test set (1,407 customers).

| Model | Accuracy | Churn recall | Churn F1 |
|---|---|---|---|
| Logistic Regression | 80.38% | 0.57 | 0.61 |
| Gradient Boosting | 79.53% | 0.53 | 0.58 |
| Random Forest | 78.96% | 0.52 | 0.57 |
| Decision Tree | 71.86% | 0.46 | 0.47 |
| **Logistic Regression (balanced)** | 73% | **0.80** | 0.61 |

**Why recall matters:** because only about a quarter of customers churn, a model can reach about 73% accuracy by always predicting "stay". Accuracy alone is misleading here. The plain Logistic Regression caught only 57% of the customers who actually left.

Using `class_weight='balanced'` raised churn recall from 0.57 to 0.80. The trade-off is lower precision (0.49) and lower accuracy (73%), meaning more false alarms. This is the better choice when missing a churner costs more than a retention offer sent to someone who would have stayed.

The saved model used by the app is the **balanced Logistic Regression**.

## Streamlit app

The app takes a customer's details and shows the predicted churn probability.

```
pip install -r requirements.txt
streamlit run app.py
```

Run the command from the project folder so the model file is found.

## Project structure

```
Customer Churn Prediction System/
├── app.py                  # Streamlit app
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   ├── churn_model.pkl     # saved model and feature columns
│   └── columns.pkl
├── note_book/
│   ├── EDA.ipynb           # exploratory data analysis
│   └── model.ipynb         # model training and comparison
└── requirements.txt
```

## Tools

Python, pandas, NumPy, seaborn, matplotlib, plotly, scikit-learn, joblib, Streamlit

## Notes

- `TotalCharges` in the app is estimated as tenure × monthly charges.
- The model was trained with scikit-learn 1.8.0. Loading it with a very different version may show a warning or fail.

## Possible improvements

- Scale numeric features and add cross-validation.
- Tune hyperparameters with `GridSearchCV`.
- Evaluate with ROC-AUC and adjust the decision threshold.
- Add feature importance to show the main churn drivers in the app.
