import streamlit as st
import pandas as pd
import pickle
import joblib
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# Custom CSS for better UI
st.markdown("""
<style>
.stApp { background-color: #f0f2f6; }
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 1rem;
    text-align: center;
    color: white;
    margin-bottom: 2rem;
}
.result-card {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    padding: 2rem;
    border-radius: 1rem;
    text-align: center;
    color: white;
    font-size: 2rem;
    font-weight: bold;
    margin: 1rem 0;
}
.metric-card {
    background: white;
    padding: 1rem;
    border-radius: 0.5rem;
    text-align: center;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# Load data
df = pd.read_csv("california.csv")
model = joblib.load(open("model.pkl", "rb"))

# Prepare data for evaluation
X = df.drop("Price", axis=1)
y = df["Price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

# Calculate metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# Header
st.markdown('<div class="main-header"><h1>🏠 California House Price Predictor</h1><p>Stacking Regressor | Linear + Decision Tree + Random Forest</p></div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("📌 Navigation")
    page = st.radio("Select Page", ["📊 Dashboard", "📈 EDA", "🎯 Model Evaluation", "🔮 Predict Price"])
    st.markdown("---")
    st.info("**Model**: Stacking Regressor\n\n**Base Models**:\n• Linear Regression\n• Decision Tree\n• Random Forest\n\n**Meta Model**: Linear Regression")

# ==================== DASHBOARD PAGE ====================
if page == "📊 Dashboard":
    st.subheader("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("📊 Total Rows", f"{df.shape[0]:,}")
    with col2: st.metric("📋 Features", len(df.columns)-1)
    with col3: st.metric("🎯 Target", "Price")
    with col4: st.metric("🤖 Model", "Stacking")
    
    # Model Performance Summary
    st.markdown("---")
    st.subheader("🎯 Model Performance Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("R² Score", f"{r2:.4f}")
    with col2: st.metric("MAE", f"{mae:.4f}")
    with col3: st.metric("MSE", f"{mse:.4f}")
    with col4: st.metric("RMSE", f"{rmse:.4f}")
    
    tab1, tab2 = st.tabs(["📁 Dataset Preview", "⭐ Feature Importance"])
    
    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), width='stretch')
        st.caption(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    with tab2:
        try:
            rf_model = model.named_estimators_["rf"]
            importance = pd.DataFrame({
                "Feature": df.columns[:-1],
                "Importance (%)": (rf_model.feature_importances_ * 100).round(2)
            }).sort_values("Importance (%)", ascending=True)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(importance["Feature"], importance["Importance (%)"], color='#667eea')
            ax.set_xlabel("Importance (%)", fontsize=12)
            ax.set_title("Feature Importance", fontsize=14, fontweight='bold')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
            plt.close()
            st.dataframe(importance, width='stretch')
        except Exception as e:
            st.info("Feature importance available after training the model")

# ==================== EDA PAGE ====================
elif page == "📈 EDA":
    st.subheader("📈 Exploratory Data Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Statistics", "📉 Distributions", "🔗 Correlations", "📈 Target Analysis"])
    
    # Tab 1: Statistics
    with tab1:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), width='stretch')
        
        st.subheader("Missing Values")
        missing = df.isnull().sum()
        if missing.sum() == 0:
            st.success("✅ No missing values found in the dataset!")
        else:
            st.dataframe(missing[missing > 0], width='stretch')
    
    # Tab 2: Distributions
    with tab2:
        st.subheader("Feature Distributions")
        feature = st.selectbox("Select Feature", df.columns[:-1])
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(df[feature], bins=30, edgecolor='black', color='skyblue')
        axes[0].set_xlabel(feature)
        axes[0].set_ylabel("Frequency")
        axes[0].set_title(f"Distribution of {feature}")
        axes[0].grid(True, alpha=0.3)
        
        axes[1].boxplot(df[feature], vert=False)
        axes[1].set_xlabel(feature)
        axes[1].set_title(f"Boxplot of {feature}")
        axes[1].grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close()
    
    # Tab 3: Correlations
    with tab3:
        st.subheader("Correlation Matrix")
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df.corr()
        im = ax.imshow(corr, cmap='coolwarm', aspect='auto')
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha='right')
        ax.set_yticklabels(corr.columns)
        plt.colorbar(im, ax=ax)
        ax.set_title("Correlation Matrix")
        st.pyplot(fig)
        plt.close()
        
        st.subheader("Top Correlations with Target")
        corr_with_target = corr["Price"].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(corr_with_target.index, corr_with_target.values, color='#667eea')
        ax.set_xlabel("Correlation")
        ax.set_title("Feature Correlation with Price")
        st.pyplot(fig)
        plt.close()
    
    # Tab 4: Target Analysis
    with tab4:
        st.subheader("Target Variable Analysis")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(df["Price"], bins=30, edgecolor='black', color='lightgreen')
        axes[0].set_xlabel("Price")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Distribution of House Prices")
        axes[0].grid(True, alpha=0.3)
        
        axes[1].boxplot(df["Price"], vert=True)
        axes[1].set_ylabel("Price")
        axes[1].set_title("Boxplot of House Prices")
        axes[1].grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close()

# ==================== MODEL EVALUATION PAGE ====================
elif page == "🎯 Model Evaluation":
    st.subheader("🎯 Model Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1: 
        st.markdown(f'<div class="metric-card"><h3>R² Score</h3><h2 style="color:#667eea">{r2:.4f}</h2></div>', unsafe_allow_html=True)
    with col2: 
        st.markdown(f'<div class="metric-card"><h3>MAE</h3><h2 style="color:#667eea">{mae:.4f}</h2></div>', unsafe_allow_html=True)
    with col3: 
        st.markdown(f'<div class="metric-card"><h3>MSE</h3><h2 style="color:#667eea">{mse:.4f}</h2></div>', unsafe_allow_html=True)
    with col4: 
        st.markdown(f'<div class="metric-card"><h3>RMSE</h3><h2 style="color:#667eea">{rmse:.4f}</h2></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📈 Actual vs Predicted", "📊 Residual Analysis", "📋 Sample Predictions"])
    
    # Tab 1: Actual vs Predicted
    with tab1:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_test, y_pred, alpha=0.5, edgecolors='black', color='#667eea')
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2, label='Perfect Prediction')
        ax.set_xlabel("Actual Values", fontsize=12)
        ax.set_ylabel("Predicted Values", fontsize=12)
        ax.set_title("Actual vs Predicted Values", fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()
        
        st.info(f"📊 The model explains **{r2*100:.2f}%** of the variance in house prices")
    
    # Tab 2: Residual Analysis
    with tab2:
        residuals = y_test - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residual plot
        axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolors='black', color='#764ba2')
        axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
        axes[0].set_xlabel("Predicted Values", fontsize=12)
        axes[0].set_ylabel("Residuals", fontsize=12)
        axes[0].set_title("Residual Plot", fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[1].hist(residuals, bins=30, edgecolor='black', color='#764ba2', alpha=0.7)
        axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[1].set_xlabel("Residuals", fontsize=12)
        axes[1].set_ylabel("Frequency", fontsize=12)
        axes[1].set_title("Residual Distribution", fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close()
        
        st.info(f"📊 Residuals range from **{residuals.min():.4f}** to **{residuals.max():.4f}** with mean near zero")
    
    # Tab 3: Sample Predictions
    with tab3:
        results = pd.DataFrame({
            "Actual": y_test.values[:20],
            "Predicted": y_pred[:20],
            "Difference": (y_test.values[:20] - y_pred[:20]),
            "Absolute Error": np.abs(y_test.values[:20] - y_pred[:20])
        })
        results["Difference"] = results["Difference"].round(4)
        results["Absolute Error"] = results["Absolute Error"].round(4)
        st.dataframe(results, width='stretch')
        
        # Download button for predictions
        full_results = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": y_pred,
            "Difference": y_test.values - y_pred,
            "Absolute Error": np.abs(y_test.values - y_pred)
        })
        st.download_button("📥 Download All Predictions", 
                          data=full_results.to_csv(index=False),
                          file_name="model_predictions.csv", 
                          mime="text/csv")

# ==================== PREDICTION PAGE ====================
else:
    st.subheader("🔍 Enter House Details")
    
    col1, col2 = st.columns(2)
    input_data = {}
    features = list(df.columns[:-1])
    
    for i, feature in enumerate(features):
        with col1 if i % 2 == 0 else col2:
            input_data[feature] = st.slider(
                feature,
                min_value=float(df[feature].min()),
                max_value=float(df[feature].max()),
                value=float(df[feature].mean()),
                format="%.3f"
            )
    
    if st.button("🚀 Predict Price", type="primary"):
        with st.spinner("Predicting..."):
            time.sleep(0.5)
            pred = model.predict(pd.DataFrame([input_data]))[0] * 100000
            
            st.markdown(f"""
            <div class='result-card'>
            🏡 Predicted House Price<br>
            <span style='font-size: 3rem;'>${pred:,.2f}</span>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            with col2:
                st.download_button("📥 Download Result", 
                    data=pd.DataFrame([{"Features": input_data, "Predicted_Price": pred}]).to_csv(index=False),
                    file_name="prediction.csv", 
                    mime="text/csv")
            st.balloons()
