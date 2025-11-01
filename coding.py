import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import plotly.express as px
import sys

# --- Configuration and Setup ---
st.set_page_config(
    page_title="Data Analysis & Visualization Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set Matplotlib style for better visuals
plt.style.use('seaborn-v0_8-whitegrid')

# --- Utility Functions (Core Features) ---

def load_data(uploaded_file):
    """Loads CSV data and performs initial validation."""
    try:
        # Use StringIO to read the file content
        stringio = io.StringIO(uploaded_file.getvalue().decode("utf-8"))
        df = pd.read_csv(stringio)
        
        # Input Validation: Check for empty file
        if df.empty:
            st.error("Uploaded file is empty or corrupted.")
            return None
        return df
    except Exception as e:
        st.error(f"Error reading file. Please ensure it is a valid CSV. Error: {e}")
        return None

def display_summary(df):
    """Displays dataset preview, structure, and basic summary statistics."""
    st.header("1. Data Preview & Structure")
    st.info(f"**Rows:** {df.shape[0]}, **Columns:** {df.shape[1]}")
    
    st.subheader("Dataset Head (First 5 Rows)")
    st.dataframe(df.head(), use_container_width=True)
    
    st.subheader("Data Types and Non-Null Counts")
    
    # Use st.dataframe for an appealing display of types and counts
    summary_df = pd.DataFrame({
        'Dtype': df.dtypes,
        'Non-Null Count': df.count(),
        'Missing Count': df.isnull().sum()
    })
    st.dataframe(summary_df, use_container_width=True)

    st.header("2. Data Summary (Descriptive Statistics)")
    # df.describe(include='all') covers BOTH numeric and text/categorical comparisons
    st.dataframe(df.describe(include='all').T, use_container_width=True) 

    # Compute custom NumPy stats (for numeric columns)
    numeric_cols = df.select_dtypes(include=np.number).columns
    if not numeric_cols.empty:
        st.subheader("NumPy-based Central Tendency & Dispersion (Numeric Only)")
        stats_data = {
            'Mean': [np.mean(df[col].dropna()) for col in numeric_cols],
            'Median': [np.median(df[col].dropna()) for col in numeric_cols],
            'Std Dev': [np.std(df[col].dropna()) for col in numeric_cols]
        }
        stats_df = pd.DataFrame(stats_data, index=numeric_cols)
        st.dataframe(stats_df, use_container_width=True)
    else:
        st.warning("⚠️ Warning: No numeric columns found for mean/median/std dev calculation.")

def handle_missing_data(df):
    """Identifies and provides options for handling missing data, now including categorical imputation."""
    st.header("3. Missing Data Analysis & Handling")
    
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    missing_percent = (missing_data / len(df)) * 100

    if missing_data.empty:
        st.success("🎉 No missing values found in the dataset!")
        return df

    st.subheader("Missing Values per Column")
    missing_df = pd.DataFrame({
        'Missing Count': missing_data,
        'Percentage': missing_percent.round(2)
    })
    st.dataframe(missing_df, use_container_width=True)

    # Missing Data Heatmap 
    st.subheader("Missing Data Visualization (Heatmap)")
    fig_heatmap, ax_heatmap = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', ax=ax_heatmap)
    plt.title("Missing Data Heatmap")
    st.pyplot(fig_heatmap)
    plt.close(fig_heatmap) # Prevent Matplotlib memory leak
    
    st.subheader("Action on Missing Data")
    
    # Use a Streamlit form for better control over button clicks and state management
    with st.form("missing_data_form"):
        # UPDATED: Added option for filling categorical values with mode
        action = st.radio("Select an action:", 
                          ["None", 
                           "Drop rows with missing values", 
                           "Fill missing numeric values with mean",
                           "Fill missing categorical values with mode"], 
                          index=0)
        submitted = st.form_submit_button("Apply Action")

    if submitted and action != "None":
        df_cleaned = st.session_state['df'].copy() # Use the latest session state copy
        
        if action == "Drop rows with missing values":
            initial_len = len(df_cleaned)
            df_cleaned.dropna(inplace=True)
            st.success(f"✅ Successfully dropped {initial_len - len(df_cleaned)} rows with missing values. The dataset is updated.")
            st.session_state['df'] = df_cleaned
            st.rerun() 
            
        elif action == "Fill missing numeric values with mean":
            numeric_cols = df_cleaned.select_dtypes(include=np.number).columns
            if numeric_cols.empty:
                st.warning("⚠️ Cannot fill with mean: No numeric columns available.")
            else:
                for col in numeric_cols:
                    # Only fill if the column has missing values
                    if df_cleaned[col].isnull().any():
                        df_cleaned[col].fillna(df_cleaned[col].mean(), inplace=True)
                st.success("✅ Successfully filled missing **numeric** values with column mean. The dataset is updated.")
                st.session_state['df'] = df_cleaned
                st.rerun()
                
        # NEW LOGIC: Fill categorical columns with mode
        elif action == "Fill missing categorical values with mode":
            # Select columns with object or category dtypes
            categorical_cols = df_cleaned.select_dtypes(include=['object', 'category']).columns
            if categorical_cols.empty:
                st.warning("⚠️ Cannot fill with mode: No categorical columns available (object/category dtypes).")
            else:
                imputed_cols = []
                for col in categorical_cols:
                    if df_cleaned[col].isnull().any():
                        # mode()[0] returns the first mode if multiple exist
                        mode_val = df_cleaned[col].mode()[0]
                        df_cleaned[col].fillna(mode_val, inplace=True)
                        imputed_cols.append(col)

                if imputed_cols:
                    st.success(f"✅ Successfully filled missing **categorical** values in {len(imputed_cols)} columns with the column mode. The dataset is updated.")
                else:
                    st.info("No missing categorical values to fill.")
                
                st.session_state['df'] = df_cleaned
                st.rerun()

    return st.session_state['df'] # Return the latest (potentially updated) DF

def visualize_data(df):
    """
    Interactive data visualization panel using Seaborn/Matplotlib, allowing selection
    of ALL columns for X and Y axes, with internal validation.
    """
    st.header("4. Data Visualization")
    
    all_cols = df.columns.tolist()
    
    if not all_cols:
        st.warning("Dataset has no columns for visualization.")
        return

    # Dictionary mapping plot names to their requirement type for easy validation
    plot_map = {
        "Select Plot Type": "None",
        "Histogram (1 Numeric)": "1N",
        "KDE Plot (1 Numeric)": "1N",
        "Count Plot (1 Categorical)": "1C",
        "Scatter Plot (2 Numeric)": "2N",
        "Line Plot (2 Numeric)": "2N",
        "Bar Plot (1C, 1N)": "1C1N", # X must be Cat, Y must be Num
        "Box Plot (1C, 1N)": "1C1N", # X must be Cat, Y must be Num
        "Violin Plot (1C, 1N)": "1C1N",
        "Correlation Heatmap (All Numeric)": "ALLN",
        "Pair Plot (Multi-variable Numeric)": "ALLN_MULTI"
    }

    # Plot type selection is moved to the main area for better context with axes selection
    plot_type = st.selectbox("Select Plot Type:", list(plot_map.keys()))
    
    x_col = None
    y_col = None
    hue_col = None
    limit_categories = False # Initialize the new control variable

    # Helper function to check if a column is numeric
    def is_numeric(column_name):
        return pd.api.types.is_numeric_dtype(df[column_name])
    
    # --- Column Selection Widgets ---
    if plot_type not in ["Correlation Heatmap (All Numeric)", "Pair Plot (Multi-variable Numeric)", "Select Plot Type"]:
        st.subheader("Select Axes")
        col1, col2 = st.columns(2)
        
        with col1:
            # X-Axis Dropdown 
            x_col = st.selectbox("X-Axis Column:", all_cols, key='vis_x')
        with col2:
            # Y-Axis Dropdown 
            # Y column is optional for 1-variable plots, but mandatory for 2-variable plots
            y_col = st.selectbox("Y-Axis Column (Optional):", [None] + all_cols, key='vis_y', 
                                 disabled=(plot_map[plot_type] in ["1N", "1C"]))
            
        # Add Hue/Color option for relational plots (2N and 1C1N)
        if plot_map[plot_type] in ["2N", "1C1N"]:
            categorical_cols = [col for col in all_cols if not pd.api.types.is_numeric_dtype(df[col])]
            if categorical_cols:
                hue_col = st.selectbox("Color/Hue Column (Optional):", [None] + categorical_cols, key='vis_hue')
            else:
                st.info("No categorical columns available for Color/Hue grouping.")
                
        # --- FIX: New Category Limit Control for Count Plot ---
        if plot_type == "Count Plot (1 Categorical)" and x_col is not None and not is_numeric(x_col):
            # Check if filtering is potentially needed (original logic used > 50)
            if df[x_col].nunique() > 50:
                st.info(f"Column '{x_col}' has **{df[x_col].nunique()}** unique values.")
                # The new user control
                limit_categories = st.checkbox(
                    "Limit plot to the top 20 most frequent categories (Recommended for readability)", 
                    value=True
                )
            else:
                # If unique count is small, we show all by default (limit_categories remains False)
                limit_categories = False 
            
    # --- Plotting Logic with Validation ---
    if plot_type != "Select Plot Type":
        st.subheader(f"Generated Plot: {plot_type}")

        try:
            # FIX APPLIED: Explicitly creating figure/axis for ALL Matplotlib plots
            fig, ax = plt.subplots(figsize=(10, 6))
            plot_valid = True
            
            # --- 1. Single Variable Plots (1N / 1C) ---
            if plot_map[plot_type] == "1N":
                if x_col is None or not is_numeric(x_col):
                    st.error(f"❌ **{plot_type}** requires the **X-Axis** to be a **Numeric** column.")
                    plot_valid = False
                elif plot_type == "Histogram (1 Numeric)":
                    sns.histplot(df, x=x_col, kde=True, ax=ax)
                    ax.set_title(f'Distribution of {x_col}')
                elif plot_type == "KDE Plot (1 Numeric)":
                    sns.kdeplot(df, x=x_col, fill=True, ax=ax)
                    ax.set_title(f'KDE Distribution of {x_col}')
            
            elif plot_map[plot_type] == "1C":
                if x_col is None or is_numeric(x_col):
                    st.error(f"❌ **{plot_type}** requires the **X-Axis** to be a **Categorical/Object** column.")
                    plot_valid = False
                elif plot_type == "Count Plot (1 Categorical)":
                    
                    # --- UPDATED LOGIC TO HONOR THE USER'S SELECTION ---
                    if limit_categories:
                        st.info("Displaying only the top 20 most frequent categories to maintain clarity.")
                        top_categories = df[x_col].value_counts().nlargest(20).index
                        df_filtered = df[df[x_col].isin(top_categories)]
                        sns.countplot(data=df_filtered, x=x_col, ax=ax, order=top_categories)
                    else:
                        # This path shows ALL categories, addressing the user's request.
                        if df[x_col].nunique() > 50:
                             st.warning("Displaying **all** categories. The resulting plot may be difficult to read due to many bars.")
                        sns.countplot(data=df, x=x_col, ax=ax)
                        
                    ax.set_title(f'Frequency of {x_col}')
                    plt.xticks(rotation=45, ha='right')

            # --- 2. Two Variable Plots (2N / 1C1N) ---
            elif plot_map[plot_type] == "2N":
                if x_col is None or y_col is None or not is_numeric(x_col) or not is_numeric(y_col):
                    st.error(f"❌ **{plot_type}** requires **two Numeric** columns for X and Y axes.")
                    plot_valid = False
                elif plot_type == "Scatter Plot (2 Numeric)":
                    sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                    ax.set_title(f'Scatter Plot: {x_col} vs {y_col}')
                elif plot_type == "Line Plot (2 Numeric)":
                    # Using Plotly for a more interactive line plot experience
                    plt.close(fig) # Close Matplotlib figure as it's not used
                    fig_plotly = px.line(df, x=x_col, y=y_col, color=hue_col, title=f'Line Plot: {x_col} vs {y_col}')
                    st.plotly_chart(fig_plotly, use_container_width=True)
                    plot_valid = False # Prevents Matplotlib output below

            elif plot_map[plot_type] == "1C1N":
                # X must be Categorical, Y must be Numeric
                if x_col is None or y_col is None or is_numeric(x_col) or not is_numeric(y_col):
                    st.error(f"❌ **{plot_type}** requires **X-Axis** to be **Categorical** and **Y-Axis** to be **Numeric**.")
                    plot_valid = False
                
                elif plot_type == "Bar Plot (1C, 1N)":
                    sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                    ax.set_title(f'Bar Plot of Mean {y_col} by {x_col}')
                    plt.xticks(rotation=45, ha='right')

                elif plot_type == "Box Plot (1C, 1N)":
                    sns.boxplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                    ax.set_title(f'Box Plot of {y_col} by {x_col}')
                    plt.xticks(rotation=45, ha='right')
                elif plot_type == "Violin Plot (1C, 1N)":
                    sns.violinplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                    ax.set_title(f'Violin Plot of {y_col} by {x_col}')
                    plt.xticks(rotation=45, ha='right')

            # --- 3. Full Dataset Plots (ALLN / ALLN_MULTI) ---
            elif plot_type == "Correlation Heatmap (All Numeric)":
                numeric_df = df.select_dtypes(include=np.number)
                if numeric_df.shape[1] < 2:
                    st.error("❌ **Heatmap** requires at least two numeric columns in the dataset.")
                    plot_valid = False
                else:
                    corr_matrix = numeric_df.corr()
                    # Resize figure for larger heatmaps
                    if numeric_df.shape[1] > 10:
                        fig.set_size_inches(12, 12)
                    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5, ax=ax)
                    ax.set_title("Correlation Heatmap of Numeric Features")
            
            elif plot_type == "Pair Plot (Multi-variable Numeric)":
                numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
                
                # Allow user to select specific columns for the pairplot (max 5 for performance)
                if len(numeric_cols) < 2:
                    st.error("❌ **Pair Plot** requires at least two numeric columns in the dataset.")
                    plot_valid = False
                else:
                    pair_cols = st.multiselect("Select columns for Pair Plot (Max 5 Recommended):", 
                                             numeric_cols, 
                                             default=numeric_cols[:min(5, len(numeric_cols))])

                    if len(pair_cols) < 2:
                        st.error("❌ **Pair Plot** requires selecting at least two numeric columns.")
                        plot_valid = False
                    else:
                        st.set_option('deprecation.showPyplotGlobalUse', False)
                        # Pairplot generates its own figure, so we don't use the pre-created fig/ax
                        pair_fig = sns.pairplot(df[pair_cols].dropna()) 
                        st.pyplot(pair_fig)
                        plt.close(pair_fig)
                        plot_valid = False # Prevents st.pyplot(fig) from being called below for pairplot

            # --- Display Final Matplotlib Plot ---
            if plot_valid:
                plt.tight_layout()
                # FIX APPLIED: Pass the created figure object (fig) explicitly
                st.pyplot(fig) 
                plt.close(fig) # Prevent Matplotlib memory leak

        except Exception as e:
            st.error(f"❌ An error occurred during plotting. Check data consistency or try selecting different columns. Error: {e}")
            # Ensure the figure is closed on error, if it was created
            if 'fig' in locals() or 'fig' in globals():
                plt.close(fig)


def download_report(df):
    """Allows downloading the descriptive statistics report."""
    st.header("5. Download Descriptive Report")
    
    st.subheader("Descriptive Statistics for Download")
    # T stands for transpose, making it easier to read
    desc_df = df.describe(include='all').T.reset_index().rename(columns={'index': 'Feature'})
    st.dataframe(desc_df, use_container_width=True)
    
    # Ensure the report data is clean before exporting
    csv = desc_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Report as CSV",
        data=csv,
        file_name='data_analysis_report.csv',
        mime='text/csv',
    )

def show_about():
    """Displays the 'About' section."""
    st.header("About This Dashboard")
    st.write("""
    This interactive Data Analysis and Visualization Dashboard is built using **Python** and **Streamlit**.
    It implements a comprehensive 6-step data analysis workflow:
    
    1.  **Dataset Upload:** Load your `.csv` file.
    2.  **Data Summary:** View the structure, data types, and **descriptive statistics for all column types (numerical and categorical)**.
    3.  **Missing Data Handling:** Identify missing values via counts and a heatmap, and perform cleaning actions (drop, fill with mean, or **fill categorical with mode**).
    4.  **Data Visualization:** Generate interactive statistical plots (Histograms, Box Plots, Heatmaps, etc.) to explore data patterns.
    5.  **Download Report:** Export the descriptive summary as a CSV file.
    6.  **Interactive Navigation:** Use the sidebar to switch between sections easily.
    
    **Key Libraries Used:**
    * **Pandas** for data handling.
    * **NumPy** for numerical computations.
    * **Seaborn/Matplotlib** for statistical plotting.
    * **Plotly** for interactive plots (Line Plot).
    * **Streamlit** for the interactive dashboard interface.
    """)

# --- Main Streamlit App Logic ---

def main():
    st.sidebar.title("Data Dashboard Navigator 🧭")
    
    # Initialize session state for DataFrame storage
    if 'df' not in st.session_state:
        st.session_state['df'] = None
    if 'last_upload_name' not in st.session_state:
        st.session_state['last_upload_name'] = None
    
    # 1. Dataset Upload (Always in the sidebar)
    st.sidebar.subheader("1. Dataset Upload")
    uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=['csv'])
    
    # Logic to load data only if a new file is uploaded or if the existing session state is empty
    if uploaded_file is not None:
        # Check if a new file (based on name) is uploaded or if the session state DF is missing
        if st.session_state['last_upload_name'] != uploaded_file.name or st.session_state['df'] is None:
            df = load_data(uploaded_file)
            if df is not None:
                st.session_state['df'] = df # Store loaded data in session state
                st.session_state['last_upload_name'] = uploaded_file.name
                st.sidebar.success(f"CSV '{uploaded_file.name}' loaded successfully!")
                st.rerun() # Rerun to apply the new data
    
    df = st.session_state['df']
    
    if df is None:
        st.title("Welcome to the Interactive Data Analysis Dashboard 📊")
        st.markdown("""
        ### Get Started
        
        Please upload a **CSV file** using the control panel on the left sidebar to begin your data analysis.
        
        This dashboard will guide you through:
        
        - **Data Summaries** (Structure, Types, Statistics)
        - **Missing Data Cleanup**
        - **Interactive Visualization**
        - **Report Generation**
        """)
        # Stop execution here until a file is loaded
        st.stop()

    # Interactive Navigation Menu (The 6 steps)
    menu = ["Data Summary", "Missing Data", "Visualization", "Download Report", "About Section"]
    st.sidebar.subheader("6. Interactive Navigation")
    choice = st.sidebar.selectbox("Select Section:", menu)

    st.title(f"Section: {choice}")
    
    # --- Feature Mapping based on choice ---
    if choice == "Data Summary":
        display_summary(df) 
        
    elif choice == "Visualization":
        visualize_data(df)
        
    elif choice == "Missing Data":
        # The function updates st.session_state['df'] if an action is confirmed
        handle_missing_data(df) 
        
    elif choice == "Download Report":
        download_report(df)
        
    elif choice == "About Section":
        show_about()

if __name__ == '__main__':
    main()

