import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    f1_score,
)


# Must be defined in __main__ so joblib.load resolves the saved Pipeline
class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature engineering derived from EDA."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

        internet_addons = [
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        for col in internet_addons:
            df[col] = df[col].replace({"No internet service": "No"})
        df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})

        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        df["contract_months_ord"] = df["Contract"].map(contract_map)

        protection_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
        streaming_cols = ["StreamingTV", "StreamingMovies"]

        df["num_protection_addons"] = (df[protection_cols] == "Yes").sum(axis=1)
        df["num_streaming_addons"] = (df[streaming_cols] == "Yes").sum(axis=1)
        df["total_services"] = (
            (df["PhoneService"] == "Yes").astype(int)
            + (df["MultipleLines"] == "Yes").astype(int)
            + (df["InternetService"] != "No").astype(int)
            + df["num_protection_addons"]
            + df["num_streaming_addons"]
        )

        df["is_fiber"] = (df["InternetService"] == "Fiber optic").astype(int)
        df["fiber_no_protection"] = (
            (df["InternetService"] == "Fiber optic") & (df["num_protection_addons"] == 0)
        ).astype(int)
        df["mtm_fiber"] = (
            (df["Contract"] == "Month-to-month") & (df["InternetService"] == "Fiber optic")
        ).astype(int)
        df["is_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)
        df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
        df["is_single_household"] = ((df["Partner"] == "No") & (df["Dependents"] == "No")).astype(int)
        df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

        df["avg_monthly_spend"] = np.where(
            df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
        )
        df["charge_diff_from_avg"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
        df["expected_total_diff"] = df["TotalCharges"] - (df["tenure"] * df["MonthlyCharges"])
        df["charge_per_service"] = df["MonthlyCharges"] / np.maximum(df["total_services"], 1)

        drop_cols = [c for c in ["customerID", "gender"] if c in df.columns]
        return df.drop(columns=drop_cols)


def get_retention_recommendations(row, churn_prob, is_churn):
    """Generate targeted retention actions based on customer risk factors."""
    actions = []

    if row["Contract"] == "Month-to-month":
        if row["InternetService"] == "Fiber optic":
            actions.append(
                "**Contract & Fiber Lock-In:** Offer a 15–20% discount or free speed tier upgrade "
                "for switching from Month-to-month to a 1-year or 2-year Fiber contract."
            )
        else:
            actions.append(
                "**Contract Upgrade Incentive:** Pitch an annual plan with 1–2 months waived "
                "to eliminate month-to-month churn exposure."
            )

    if row["InternetService"] == "Fiber optic" and (
        row["OnlineSecurity"] == "No" or row["TechSupport"] == "No"
    ):
        actions.append(
            "**Security & Support Bundle:** Provide a 3-month complimentary trial of "
            "Online Security and Tech Support to increase service stickiness."
        )

    if row["PaymentMethod"] == "Electronic check":
        actions.append(
            "**Auto-Pay Migration:** Offer a $5/month bill credit for switching from "
            "Electronic check to automatic bank transfer or credit card."
        )

    if row["tenure"] <= 6:
        actions.append(
            "**Early-Tenure Onboarding:** Schedule a proactive 30-day check-in call and "
            "service quality review to stabilize the onboarding experience."
        )

    if row["MonthlyCharges"] >= 75.0:
        actions.append(
            "**Bill Optimization Review:** Conduct a personalized plan audit or offer a "
            "loyalty bundle discount to reduce perceived price sensitivity."
        )

    if not actions:
        if is_churn:
            actions.append(
                "**Proactive Outreach:** Assign to a retention specialist for a targeted "
                "satisfaction survey and custom loyalty credit."
            )
        else:
            actions.append(
                "**Standard Loyalty Engagement:** Maintain regular service updates and "
                "enroll in referral/loyalty rewards."
            )

    return actions


st.set_page_config(
    page_title="Loki's Defection Radar (Customer Churn Prediction and Recommendation)",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    return joblib.load("artifacts/churn_artifacts.joblib")


art = load_artifacts()
base_pipes = art["base_pipelines"]
meta_clf = art["meta_clf"]
threshold = float(art["best_thresh"])

st.title("Customer Churn Prediction and Recommendation")
st.caption("Explainable Customer Churn Prediction & Retention Analytics ")

tab_predict, tab_dashboard = st.tabs(["🎯 Churn Predictor", "📊 Analytics & SHAP Dashboard"])

# TAB 1: LIVE CHURN PREDICTION & RETENTION
with tab_predict:
    st.subheader("Live Subscriber Risk Assessment")

    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=4)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=130.0, value=85.0)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=9000.0,
                value=float(tenure * monthly_charges),
            )
        with c2:
            payment_method = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        with c3:
            online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            tech_sup = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            online_bak = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            dev_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            stream_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            stream_mov = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        input_row = {
            "customerID": "LIVE-0001",
            "gender": "Male",
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bak,
            "DeviceProtection": dev_prot,
            "TechSupport": tech_sup,
            "StreamingTV": stream_tv,
            "StreamingMovies": stream_mov,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": str(total_charges),
        }
        input_df = pd.DataFrame([input_row])

        probs = [
            base_pipes[m].predict_proba(input_df)[:, 1][0]
            for m in ["XGBoost", "LightGBM", "RandomForest"]
        ]
        churn_prob = float(meta_clf.predict_proba(np.array([probs]))[:, 1][0])
        is_churn = churn_prob >= threshold

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Probability", f"{churn_prob:.1%}")
        m2.metric("Prediction", "HIGH RISK (Churn)" if is_churn else "LOW RISK (Retain)")
        m3.metric("Optimal Threshold", f"{threshold:.3f}")

        st.subheader("Recommended Retention Actions")
        recommendations = get_retention_recommendations(input_row, churn_prob, is_churn)
        if is_churn:
            st.warning("High churn risk detected. Prioritize the following interventions:")
        else:
            st.success("Low churn risk. Suggested preventive/loyalty actions:")

        for rec in recommendations:
            st.markdown(f"- {rec}")

# TAB 2: ANALYTICS & GLOBAL SHAP DASHBOARD
with tab_dashboard:
    sub_eda, sub_perf, sub_shap = st.tabs([
        "EDA Highlights",
        "Model & Threshold Evaluation",
        "Global SHAP Drivers",
    ])

    with sub_eda:
        train_df = art["train_df"].copy()
        train_df["Churn_num"] = (train_df["Churn"] == "Yes").astype(int)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Churn Rate: Contract × InternetService")
            pivot_ci = train_df.pivot_table(
                index="Contract", columns="InternetService", values="Churn_num", aggfunc="mean"
            )
            fig, ax = plt.subplots(figsize=(4.5, 3))
            sns.heatmap(pivot_ci, annot=True, fmt=".1%", cmap="YlOrRd", ax=ax)
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        with col2:
            st.subheader("Tenure Distribution by Churn")
            fig, ax = plt.subplots(figsize=(4.5, 3))
            sns.kdeplot(
                data=train_df,
                x="tenure",
                hue="Churn",
                fill=True,
                common_norm=False,
                ax=ax,
                palette=["#2b5c8f", "#d95f02"],
            )
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Monthly Charges by Churn")
            fig, ax = plt.subplots(figsize=(4.5, 3))
            sns.kdeplot(
                data=train_df,
                x="MonthlyCharges",
                hue="Churn",
                fill=True,
                common_norm=False,
                ax=ax,
                palette=["#2b5c8f", "#d95f02"],
            )
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        with col4:
            st.subheader("Churn Rate by Payment Method")
            pay_churn = (
                train_df.groupby("PaymentMethod")["Churn_num"]
                .mean()
                .sort_values(ascending=True)
            )
            fig, ax = plt.subplots(figsize=(4.5, 3))
            pay_churn.plot(kind="barh", color="#d95f02", ax=ax)
            ax.set_xlabel("Churn Rate")
            ax.set_ylabel("")
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        col5, col6 = st.columns(2)
        with col5:
            st.subheader("Churn Rate: Senior Citizen")
            sen_churn = train_df.groupby("SeniorCitizen")["Churn_num"].mean()
            fig, ax = plt.subplots(figsize=(4.5, 3))
            sen_churn.index = ["No", "Yes"]
            sen_churn.plot(kind="bar", color=["#2b5c8f", "#d95f02"], ax=ax, rot=0)
            ax.set_ylabel("Churn Rate")
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        with col6:
            st.subheader("Churn Rate: Paperless Billing")
            pap_churn = train_df.groupby("PaperlessBilling")["Churn_num"].mean()
            fig, ax = plt.subplots(figsize=(4.5, 3))
            pap_churn.plot(kind="bar", color=["#2b5c8f", "#d95f02"], ax=ax, rot=0)
            ax.set_ylabel("Churn Rate")
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

    with sub_perf:
        st.subheader("5-Fold Cross-Validation Benchmark")
        st.dataframe(art["results_df"].round(4), use_container_width=True)

        y_test = art["y_test"]
        test_final = art["test_final"]

        c1, c2 = st.columns(2)
        with c1:
            fpr, tpr, _ = roc_curve(y_test, test_final)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.4f}", color="#2b5c8f", lw=2)
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax.set_title("ROC Curve")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        with c2:
            prec, rec, _ = precision_recall_curve(y_test, test_final)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(
                rec,
                prec,
                label=f"PR-AUC = {average_precision_score(y_test, test_final):.4f}",
                color="#d95f02",
                lw=2,
            )
            ax.set_title("Precision-Recall Curve")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            thresholds = np.linspace(0.3, 0.7, 51)
            f1_scores = [f1_score(y_test, (test_final >= t).astype(int)) for t in thresholds]
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(thresholds, f1_scores, color="#1b9e77", lw=2, label="F1 Score")
            ax.axvline(
                threshold,
                color="#d95f02",
                linestyle="--",
                lw=1.5,
                label=f"Selected t = {threshold:.3f}",
            )
            ax.set_title("F1 Score vs. Decision Threshold")
            ax.set_xlabel("Threshold")
            ax.set_ylabel("F1 Score")
            ax.legend()
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        with c4:
            cm = confusion_matrix(y_test, (test_final >= threshold).astype(int))
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["No", "Yes"],
                yticklabels=["No", "Yes"],
                ax=ax,
            )
            ax.set_title(f"Confusion Matrix (t={threshold:.3f})")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig, clear_figure=True, use_container_width=True)

    with sub_shap:
        st.subheader("Top Churn Drivers (XGBoost TreeSHAP)")
        fig1 = plt.figure(figsize=(9, 6))
        shap.summary_plot(art["shap_vals_churn"], art["X_test_shap_df"], plot_type="bar", max_display=15, show=False)
        st.pyplot(fig1, clear_figure=True, use_container_width=True)

        fig2 = plt.figure(figsize=(9, 6))
        shap.summary_plot(art["shap_vals_churn"], art["X_test_shap_df"], max_display=15, show=False)
        st.pyplot(fig2, clear_figure=True, use_container_width=True)