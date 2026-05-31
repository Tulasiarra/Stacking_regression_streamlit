import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------
# EDA FUNCTION
# --------------------------------

def show_eda(df=None):
    
    st.title("📊 Exploratory Data Analysis")
    
    if df is None:
        df = pd.read_csv("california.csv")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Dataset",
            "Statistics",
            "Correlation",
            "Distributions"
        ]
    )

    # -------------------------
    # Dataset Tab
    # -------------------------

    with tab1:

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.subheader("Dataset Shape")

        c1, c2 = st.columns(2)

        c1.metric("Rows", df.shape[0])
        c2.metric("Columns", df.shape[1])

        st.subheader("Missing Values")

        missing = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum()
        })

        st.dataframe(
            missing,
            use_container_width=True
        )

    # -------------------------
    # Statistics Tab
    # -------------------------

    with tab2:

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(),
            use_container_width=True
        )

    # -------------------------
    # Correlation Tab (using matplotlib only)
    # -------------------------

    with tab3:

        st.subheader("Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(10, 6))
        
        corr = df.corr()
        im = ax.imshow(corr, cmap='Blues', aspect='auto')
        
        # Add colorbar
        plt.colorbar(im, ax=ax)
        
        # Set ticks
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha='right')
        ax.set_yticklabels(corr.columns)
        
        # Add value annotations
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                text = ax.text(j, i, f'{corr.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        ax.set_title("Correlation Matrix")
        st.pyplot(fig)
        plt.close(fig)

    # -------------------------
    # Distribution Tab (using matplotlib only)
    # -------------------------

    with tab4:

        st.subheader("Feature Distribution")

        feature = st.selectbox(
            "Select Feature",
            df.columns
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Histogram
        ax.hist(df[feature], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        ax.set_xlabel(feature)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {feature}")
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close(fig)

        if feature != "Price":

            st.subheader(f"{feature} vs Target (Price)")

            fig2, ax2 = plt.subplots(figsize=(8,5))
            
            ax2.scatter(df[feature], df["Price"], alpha=0.5, edgecolors='black')
            ax2.set_xlabel(feature)
            ax2.set_ylabel("Price")
            ax2.set_title(f"{feature} vs Price")
            ax2.grid(True, alpha=0.3)
            
            st.pyplot(fig2)
            plt.close(fig2)