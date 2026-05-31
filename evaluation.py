import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (

    r2_score,
    mean_absolute_error,
    mean_squared_error

)

# --------------------------------
# EVALUATION FUNCTION
# --------------------------------

def show_evaluation():

    st.title("📈 Model Evaluation")
    
    df = pd.read_csv("california.csv")
    model = pickle.load(open("model.pkl", "rb"))

    X = df.drop("Price", axis=1)
    y = df["Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pred = model.predict(X_test)

    # -------------------------
    # METRICS
    # -------------------------

    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)

    st.subheader("Performance Metrics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("R² Score", round(r2, 4))
    c2.metric("MAE", round(mae, 4))
    c3.metric("MSE", round(mse, 4))
    c4.metric("RMSE", round(rmse, 4))

    st.markdown("---")

    # -------------------------
    # ACTUAL VS PREDICTED
    # -------------------------

    st.subheader("Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(8,5))

    ax.scatter(y_test, pred, alpha=0.5, edgecolors='black')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Values")
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    # -------------------------
    # RESIDUAL PLOT
    # -------------------------

    st.subheader("Residual Plot")

    residuals = y_test - pred

    fig2, ax2 = plt.subplots(figsize=(8,5))

    ax2.scatter(pred, residuals, alpha=0.5, edgecolors='black')
    ax2.axhline(0, color="red", linestyle="--", linewidth=2)
    ax2.set_xlabel("Predicted Values")
    ax2.set_ylabel("Residuals")
    ax2.set_title("Residual Plot")
    ax2.grid(True, alpha=0.3)

    st.pyplot(fig2)
    plt.close(fig2)

    # -------------------------
    # ERROR DISTRIBUTION
    # -------------------------

    st.subheader("Error Distribution")

    fig3, ax3 = plt.subplots(figsize=(8,5))

    ax3.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
    ax3.set_xlabel("Residuals")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Residual Distribution")
    ax3.axvline(0, color='red', linestyle='--', linewidth=2)
    ax3.grid(True, alpha=0.3)

    st.pyplot(fig3)
    plt.close(fig3)

    # -------------------------
    # SAMPLE PREDICTIONS
    # -------------------------

    st.subheader("Sample Predictions")

    results = pd.DataFrame({
        "Actual": y_test.values[:20],
        "Predicted": pred[:20],
        "Difference": abs(y_test.values[:20] - pred[:20])
    })

    st.dataframe(
        results,
        use_container_width=True
    )

    # -------------------------
    # MODEL DETAILS
    # -------------------------

    st.subheader("Stacking Regressor Information")

    st.info("""
    **Base Models:**
    • Linear Regression
    • Decision Tree Regressor
    • Random Forest Regressor
    
    **Meta Model:**
    • Linear Regression
    
    Final Prediction comes from combining all base model outputs.
    """)