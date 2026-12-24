# Bank Customer Churn Analysis & Prediction

Analysing 10,000 bank customer records to understand why customers leave, and building models to predict who is likely to leave next.

## Dataset

A public Kaggle dataset (`Churn_Modelling.csv`) of 10,000 bank customers in France, Germany and Spain. Each record includes demographics (age, gender, country), account details (balance, tenure, number of products, credit card, activity status) and whether the customer left the bank. About **20.4%** of customers churned.

## Key Findings

- **Country:** customers in Germany churn at **32.4%**, about twice the rate in France (16.2%) and Spain (16.7%).
- **Activity:** inactive customers churn at **26.9%**, nearly twice the rate of active customers (14.3%).
- **Age:** customers who churned tend to be older; most fall between 35 and 50, while most who stayed are 30 to 42.
- **Products:** customers with 2 products are the most stable; those with 3 or more churn the most.
- **Little effect:** tenure, salary and owning a credit card show almost no link to churn.

| Churn by country | Churn by activity status |
|---|---|
| ![Churn by country](images/churn_by_country.png) | ![Churn by activity status](images/churn_by_activity.png) |

## Approach

1. **Cleaning and EDA:** explored churn across every customer attribute ([Analysis.ipynb](customer_churn/Analysis.ipynb)).
2. **Preprocessing:** one-hot encoded categorical features, standardised numerical features, and used a stratified 80/20 train-test split.
3. **Baseline models:** logistic regression, SVM, random forest and gradient boosting.
4. **Handling class imbalance:** the baseline models had good accuracy but missed most churned customers (low recall), so the training data was balanced with **SMOTE**.
5. **Hyperparameter tuning:** grid search with 5-fold cross-validation, optimising F1 score.
6. **Threshold tuning:** tested lower decision thresholds to catch more churned customers.

Steps 2–6 are in [preprocessing-and-model.ipynb](customer_churn/preprocessing-and-model.ipynb).

**Why recall?** For a bank, missing a customer who is about to leave usually costs more than wrongly flagging one who stays, so the focus was on catching as many churned customers as possible.

## Results

Test-set performance after SMOTE and hyperparameter tuning:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.708 | 0.380 | 0.688 | 0.490 | 0.752 |
| SVM | 0.775 | 0.467 | **0.754** | 0.577 | 0.839 |
| Random Forest | 0.807 | 0.518 | 0.693 | 0.593 | 0.846 |
| Gradient Boosting | **0.835** | **0.589** | 0.624 | **0.606** | **0.854** |

- **Gradient boosting** gives the best overall balance.
- **SVM** catches the most churned customers.
- **Lowering the threshold** to 0.3 lets gradient boosting catch about **85%** of churned customers, at a precision of about 0.40.

The right model and threshold depend on the business goal: how costly a missed churner is compared with a retention offer sent to someone who would have stayed.

## Project Structure

```
customer_churn/
├── Analysis.ipynb                  # cleaning and EDA
├── preprocessing-and-model.ipynb   # preprocessing, models, tuning, thresholds
├── data/Churn_Modelling.csv
└── models/                         # saved tuned models (.pkl)
images/                             # charts used in this README
```

## Tech Stack

Python, pandas, scikit-learn, imbalanced-learn (SMOTE), Matplotlib, Seaborn
