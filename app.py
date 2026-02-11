import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from scipy import stats
import plotly.express as px

# Function to load the data
def load_data(uploaded_file):
    if uploaded_file is not None:
        if uploaded_file.name.endswith('csv'):
            data = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('xlsx'):
            data = pd.read_excel(uploaded_file)
        return data
    return None

# Handle missing values
def handle_missing_values(data, method, custom_value=None):
    if method == 'Drop rows':
        return data.dropna()
    elif method == 'Fill with Mean':
        return data.fillna(data.mean())
    elif method == 'Fill with Median':
        return data.fillna(data.median())
    elif method == 'Fill with Mode':
        return data.fillna(data.mode().iloc[0])
    elif method == 'Fill with Custom Value':
        return data.fillna(custom_value)
    return data

# Detect and remove duplicates
def remove_duplicates(data):
    return data.drop_duplicates()

# Detect and handle outliers using IQR or Z-score
def handle_outliers(data, method='IQR'):
    if method == 'IQR':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        data = data[~((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).any(axis=1)]
    elif method == 'Z-score':
        z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
        data = data[(z_scores < 3).all(axis=1)]
    return data

# Encode categorical variables using One-Hot or Label Encoding
def encode_categorical(data, encoding_method='One-Hot'):
    categorical_cols = data.select_dtypes(include=['object']).columns
    if encoding_method == 'One-Hot':
        return pd.get_dummies(data, columns=categorical_cols)
    elif encoding_method == 'Label Encoding':
        le = LabelEncoder()
        for col in categorical_cols:
            data[col] = le.fit_transform(data[col])
        return data

# Scale numerical features
def scale_data(data, scaler_method='MinMax'):
    numerical_cols = data.select_dtypes(include=[np.number]).columns
    if scaler_method == 'MinMax':
        scaler = MinMaxScaler()
        data[numerical_cols] = scaler.fit_transform(data[numerical_cols])
    elif scaler_method == 'Standard':
        scaler = StandardScaler()
        data[numerical_cols] = scaler.fit_transform(data[numerical_cols])
    return data

# Function to visualize data
def visualize_data(data, dataset_type):
    if dataset_type == "Numerical" or dataset_type == "Mixed":
        # Histogram for numerical columns
        st.subheader('Histogram')
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        selected_column = st.selectbox("Select numerical column for histogram", numerical_cols)
        st.pyplot(data[selected_column].plot(kind='hist', bins=20, figsize=(10, 6)).get_figure())

        # Boxplot for numerical columns
        st.subheader('Boxplot')
        selected_column_box = st.selectbox("Select numerical column for boxplot", numerical_cols)
        st.pyplot(sns.boxplot(x=data[selected_column_box]).figure)

        # Correlation heatmap for numerical columns
        st.subheader('Correlation Heatmap')
        numerical_data = data.select_dtypes(include=[np.number])  # Select only numeric columns
        correlation_matrix = numerical_data.corr()
        st.pyplot(sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', figsize=(10, 6)).figure)

        # Scatter plot between two numerical columns
        st.subheader('Scatter Plot')
        selected_numerical_columns = st.multiselect("Select two numerical columns", numerical_cols)
        if len(selected_numerical_columns) == 2:
            fig = px.scatter(data_frame=data, x=selected_numerical_columns[0], y=selected_numerical_columns[1], title="Scatter plot")
            st.plotly_chart(fig)

        # Pairplot of selected numerical columns
        st.subheader('Pairplot of Selected Numerical Columns')
        selected_numerical_pair_columns = st.multiselect("Select numerical columns for pairplot", numerical_cols)
        if len(selected_numerical_pair_columns) > 0:
            st.pyplot(sns.pairplot(data[selected_numerical_pair_columns]).figure)

    if dataset_type == "Categorical" or dataset_type == "Mixed":
        # Bar chart for categorical columns
        st.subheader('Bar Chart for Categorical Columns')
        categorical_cols = data.select_dtypes(include=['object']).columns
        if categorical_cols.size > 0:
            selected_categorical_column = st.selectbox("Select categorical column", categorical_cols)
            st.pyplot(data[selected_categorical_column].value_counts().plot(kind='bar', figsize=(10, 6)).get_figure())

# Function to show summary statistics
def summary_statistics(data):
    st.subheader('Summary Statistics')
    st.write(data.describe())

# Main Streamlit app function
def main():
    st.title("Data Analysis Web App")

    # Upload dataset
    uploaded_file = st.file_uploader("Upload CSV or Excel File", type=["csv", "xlsx"])

    if uploaded_file is not None:
        data = load_data(uploaded_file)

        # Select dataset type (Categorical, Numerical, or Mixed)
        dataset_type = st.selectbox("Select Dataset Type", ["Categorical", "Numerical", "Mixed"])

        # Add "Analyze Data" button
        analyze_button = st.button("Analyze Data")

        if analyze_button:
            st.write(f"Analyzing {dataset_type} dataset...")

            # Perform appropriate data preprocessing based on dataset type
            if dataset_type == "Numerical" or dataset_type == "Mixed":
                # Handle missing values for numerical data
                st.sidebar.subheader('Handle Missing Values')
                missing_method = st.sidebar.selectbox('Select method to handle missing values', 
                                                      ['Drop rows', 'Fill with Mean', 'Fill with Median', 'Fill with Mode', 'Fill with Custom Value'])
                if missing_method == 'Fill with Custom Value':
                    custom_value = st.sidebar.text_input('Enter Custom Value')
                    data = handle_missing_values(data, missing_method, custom_value)
                else:
                    data = handle_missing_values(data, missing_method)

                # Remove duplicates
                if st.sidebar.button('Remove Duplicates'):
                    data = remove_duplicates(data)
                
                # Handle outliers for numerical columns
                outlier_method = st.sidebar.selectbox('Select method to handle outliers', ['IQR', 'Z-score'])
                if st.sidebar.button('Remove Outliers'):
                    data = handle_outliers(data, outlier_method)

                # Scale numerical data
                scale_method = st.sidebar.selectbox('Select Scaling Method', ['MinMax', 'Standard'])
                if st.sidebar.button('Apply Scaling'):
                    data = scale_data(data, scale_method)

                # Display summary statistics
                summary_statistics(data)

                # Visualize data
                visualize_data(data, dataset_type)

            if dataset_type == "Categorical" or dataset_type == "Mixed":
                # Handle missing values for categorical data
                st.sidebar.subheader('Handle Missing Values')
                missing_method = st.sidebar.selectbox('Select method to handle missing values', 
                                                      ['Drop rows', 'Fill with Mode', 'Fill with Custom Value'])
                if missing_method == 'Fill with Custom Value':
                    custom_value = st.sidebar.text_input('Enter Custom Value')
                    data = handle_missing_values(data, missing_method, custom_value)
                else:
                    data = handle_missing_values(data, missing_method)

                # Remove duplicates
                if st.sidebar.button('Remove Duplicates'):
                    data = remove_duplicates(data)

                # Encode categorical variables
                encoding_method = st.sidebar.selectbox('Select Encoding Method', ['One-Hot', 'Label Encoding'])
                if st.sidebar.button('Apply Encoding'):
                    data = encode_categorical(data, encoding_method)

                # Display summary statistics
                summary_statistics(data)

                # Visualize data (only bar chart for categorical)
                visualize_data(data, dataset_type)

            # Export cleaned data
            if st.sidebar.button('Export Cleaned Data'):
                data.to_csv("cleaned_data.csv", index=False)
                st.sidebar.write("Data exported successfully.")

if __name__ == "__main__":
    main()
