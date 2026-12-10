# Loki's Defection Radar

Explainable customer churn prediction with retention recommendations, built with classical machine learning and a Streamlit dashboard.

Developed for **MechMind: The Banner Protocols**, Chapter 4: Loki's Defection Radar.

## INTRODUCTION

Telecom companies lose revenue every month when customers quietly switch to a rival. Only about one in four customers churn, so a lazy model that always predicts "No churn" is right about 73% of the time while catching nobody.

This project predicts which customers are likely to leave, explains why using SHAP, and turns the top drivers into concrete retention actions.

## OBJECTIVE

- Predict churn from contract, tenure, services and billing data
- Handle class imbalance and judge the model on recall, F1 and ROC-AUC, not accuracy alone
- Tune the decision threshold without touching the test set
- Name the top churn drivers and recommend an action for each
- Provide an interactive dashboard for live risk assessment

## DATASET

Telco Customer Churn dataset.

- 7,043 customers and 21 columns
- Target: `Churn` (26.54% Yes, 73.46% No)
- No duplicate rows found; `customerID` dropped
- Blank `TotalCharges` values (brand-new customers) converted to numbers
- Stratified 80/20 split with `random_state=42`: 5,634 train and 1,409 test rows

## APPROACH

**Step 1: EDA**

Churn was explored across contract type, internet service, payment method, tenure, monthly charges and demographics, using distributions, a correlation heatmap and mutual information.

**Step 2: Feature Engineering**

Domain-driven features built from the EDA, including:

- `contract_months_ord`: contract length as an ordered value
- `mtm_fiber`: month-to-month contract combined with fibre-optic internet
- `is_new_customer`, `is_electronic_check`, `is_auto_pay`, `is_single_household`
- Service counts: protection add-ons, streaming add-ons, total services
- Billing features: average monthly spend, difference from average, charge per service

**Step 3: Preprocessing Pipeline**

A scikit-learn `Pipeline` with `ColumnTransformer` (median imputation, scaling where needed, one-hot encoding), so every step learns from training data only and nothing leaks into the test set.

**Step 4: Imbalance and Model Tuning**

Class weights and `scale_pos_weight` handle the imbalance. Logistic Regression, Random Forest, XGBoost and LightGBM were compared, and the tree models were tuned with `RandomizedSearchCV` using stratified 5-fold cross-validation.

**Step 5: Ensemble and Threshold Tuning**

Out-of-fold predictions from XGBoost, LightGBM and Random Forest feed a Logistic Regression meta-classifier (stacking). The decision threshold was chosen from the training out-of-fold predictions to maximise F1, then applied to the test set once.

**Step 6: Explainability and Recommendations**

SHAP (TreeSHAP on the tuned XGBoost model) identifies the churn drivers, which feed a rule-based retention recommendation engine.

## KEY RESULTS

Final model: **stacking ensemble**, evaluated once on the 1,409-customer test set at a tuned threshold of **0.570**.

- **Recall:** 76.2% of actual churners caught
- **F1-score:** 0.6355
- **ROC-AUC:** 0.8450
- **PR-AUC:** 0.6599
- **Precision:** 0.5449
- **Accuracy:** 76.79%

The baseline of always predicting "No" reaches about 73% accuracy with zero churners caught. The final model identifies roughly three out of four churners.

## TOP CHURN DRIVERS

Ranked by mean absolute SHAP value:

1. **Contract length:** month-to-month customers churn far more. *Action:* offer a discount or free upgrade for moving to a 1-year or 2-year plan.
2. **Tenure:** new customers are the most likely to leave. *Action:* proactive onboarding and a 30-day check-in call.
3. **Electronic check payment:** linked to higher churn. *Action:* offer a bill credit for switching to automatic payment.

Month-to-month fibre-optic customers also form a high-risk segment, so the app recommends contract-lock-in and support bundles for them.

## FEATURES

- Live churn probability and HIGH / LOW risk label for a single customer
- Retention actions tailored to each customer's profile
- EDA highlights dashboard
- Model evaluation: ROC curve, precision-recall curve, F1 vs. threshold and confusion matrix
- Global SHAP bar and beeswarm plots

## TECHNOLOGY STACK

**Modeling:** Scikit-Learn, XGBoost, LightGBM, SHAP

**Data and visualisation:** Pandas, NumPy, Matplotlib, Seaborn

**App:** Streamlit, Joblib

Classical ML only, with no neural networks, as required by the hackathon rules.

## PROJECT STRUCTURE

```
Customer-Churn-Prediction-and-Recommendation/
├── Exp.ipynb                     # EDA, modeling, SHAP and artifact export
├── app.py                        # Streamlit dashboard
├── Telco-Customer-Churn.csv      # Dataset
├── Abstract.pdf                  # Project abstract
├── requirements.txt              # Python dependencies
└── artifacts/
    └── churn_artifacts.joblib    # Saved models, threshold and plot data
```

## HOW TO RUN

```bash
git clone https://github.com/AdityaJaipuriar/Customer-Churn-Prediction-and-Recommendation.git
cd Customer-Churn-Prediction-and-Recommendation

pip install -r requirements.txt

streamlit run app.py
```

`app.py` loads `artifacts/churn_artifacts.joblib`. To regenerate it, run `Exp.ipynb` end to end (the last cell saves the file).

## LIVE DEPLOYMENT

- **Dashboard:** [Customer Churn Prediction and Recommendation](https://customer-churn-prediction-and-recommendation-76h9aymcbbvzxe6gf.streamlit.app/)

## TAGLINE

A defector is just a pattern nobody noticed in time.
