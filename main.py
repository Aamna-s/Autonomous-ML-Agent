from enum import unique
import streamlit as st
import pandas as pd
import numpy as np
import os
import io
from openai import OpenAI
import json
import urllib3, requests
from e2b_code_interpreter import Sandbox
from dotenv import load_dotenv
import base64
from cerebras.cloud.sdk import Cerebras
import joblib

def generate_summary(uploaded_data):
    buffer = io.StringIO()
    uploaded_data.to_csv(buffer, index=False)
    dtypes = uploaded_data.dtypes.astype(str).to_dict()
    not_null_count = uploaded_data.notnull().sum().to_dict()
    null_count = uploaded_data.isnull().sum().to_dict()
    unique = uploaded_data.nunique().to_dict()
    numeric_cols = uploaded_data.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = uploaded_data.select_dtypes(include='object').columns.tolist()
    description = uploaded_data[numeric_cols].describe(include="all").to_dict() if numeric_cols else {}

    uploaded_data_summary = "\n"
    uploaded_data_summary += f" Data Types : \n"
    for col,dt in dtypes.items():
        uploaded_data_summary += f"Column Name: {col} - {dt}\n"

    uploaded_data_summary += f" Not Null Count : \n"
    for col,count in not_null_count.items():
        uploaded_data_summary += f"Column Name: {col} - {count}\n"

    uploaded_data_summary += f" Null Count : \n"
    for col,count in null_count.items():
        uploaded_data_summary += f"Column Name: {col} - {count}\n"

    uploaded_data_summary += f" Unique Count : \n"
    for col,count in unique.items():
        uploaded_data_summary += f"Column Name: {col} - {count}\n"

    uploaded_data_summary += f" Description : \n"
    for col, desc in description.items():
        uploaded_data_summary += f"Column Name: {col}\n"
        for stat, value in desc.items():
            uploaded_data_summary += f"   {stat}: {value}\n"

    uploaded_data_summary += f" Numeric Columns : \n"
    for col in numeric_cols:
        uploaded_data_summary += f"Column Name: {col}\n"
    uploaded_data_summary += f" Categorical Columns : \n"
    for col in categorical_cols:
        uploaded_data_summary += f"Column Name: {col}\n"
    uploaded_data_summary += f" Data : \n"
    uploaded_data_summary += f"{uploaded_data.to_string(index=False)}"
    uploaded_data_summary += f" Buffer : \n"
    uploaded_data_summary += f"{buffer.getvalue()}"
    return uploaded_data_summary

def open_ai_api_call(prompt, role_instructions):
    client = Cerebras(
        api_key=os.environ.get("CERE_BASE_API_KEY")
    )

    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": role_instructions},
            {"role": "user", "content": prompt}
        ],
        model="qwen-3-235b-a22b-instruct-2507",
        max_completion_tokens=20000,
        temperature=0.7,
        top_p=0.8
    )
    text = response.choices[0].message.content
    json_obj = json.loads(text)
    return json_obj.get("script", "").strip()

def cleaning_data_prompt(uploaded_data, summary):
    prompt = f"""You are a data scientist. You are given with a summary of data or description below:
{summary}. 
Make sure to load data from "data.csv" file.
You need to pre-process the data having all steps.
-- Handle missing/null values of numerical data intelligently 
-- Handle outliers 
-- Handle categorical data
-- scallerization

### important
-- Write the python script to preprocess the data, and return the script in a json property "script".
-- Make sure to save the pre processed data in a csv file named "cleaned_data.csv" (USE RELATIVE PATH, NOT ABSOLUTE PATH).
-- Ensure the code has no leading whitespace or indentation errors.
-- The script should handle common preprocessing steps for machine learning.
"""
    role = "You are a Data clesning assistant. You are strict to return json object regarding user's schema."
    return open_ai_api_call(prompt, role)

def training_model_prompt(uploaded_data, summary):
    st.write("Training Model...")
    prompt = f"""
    Write Python code to train a machine learning model with these requirements:

    DATA: {summary}

   REQUIREMENTS:
    - Load data from 'data.csv'
    - Use LogisticRegression, RandomForestClassifier, and SVC
    - Focus on RECALL as the primary metric
    - Perform hyperparameter tuning using GridSearchCV
    - Handle class imbalance with class_weight='balanced'
    - Include StandardScaler for models that need scaling
    - Save the best model as 'model.pkl'
    - Prioritize recall for **class '0'**
    - Also save metrics of best model in a file named "metrics.json".
    - Ensure best_model is never None (fallback if needed)
    - Include error handling
    After training, save the model using joblib.dump(model, "model.pkl")
- Read "model.pkl" as binary and encode it into base64
- Save the base64 string into a file named "model.pkl.b64"
    - Return only Python executable code
    
    ### JSON FORMAT:
    return in json format like this: {{"script": "python_code_here"}}
    """

    role = "You are a Python developer. Return only code without explanations."
    return open_ai_api_call(prompt, role)
def hyperparameter_tuning_prompt(summary, model_type):
    prompt = f"""You are a Machine Learning Engineer. Given this data summary:
    {summary}
    
    Write Python code for hyperparameter tuning of a {model_type} model.
    
    IMPORTANT SANDBOX CONSTRAINTS:
    - Tune only the {model_type} model (already selected as best)
    - split dat afor testing and training
    - Use Bayesian Optimization or Random Search
    - Limit to 5-10 total iterations maximum
    - Use only 1 CPU core (n_jobs=1)
    - Use 2-3 fold CV maximum
    - Include timeout protection
    - Save the tuned model as "tuned_model.pkl"
    
    Requirements:
    1. Load cleaned data from "data.csv"
    2. Tune only {model_type} model parameters
    3. Focus on recall metric
    4. Try 3-4 key parameters for {model_type}
    5. Include proper error handling
    6. Use only scikit-learn (do not import skopt or external libraries)
    7. Save the best tuned model as "tuned_model.pkl"
    8. Save metrics having 2 decimal places in a file named "metrics.json"
    9. Prioritize recall for **class '0'**
    After training, save the model using joblib.dump(model, "tuned_model.pkl")
    - Read "tuned_model.pkl" as binary and encode it into base64
    - Save the base64 string into a file named "tuned_model.pkl.b64"
    
    Return format: {{"script": "python_code_here"}}
    """
    role = "You are a hyperparameter tuning Engineer. You are strict to return json object regarding user's schema."
    return open_ai_api_call(prompt, role)
    
# sessions
if "cleaned" not in st.session_state:
    st.session_state.cleaned = False
if "trained" not in st.session_state:
    st.session_state.trained = False


st.title('Autonomous ML Agent')
uploaded_data = st.file_uploader('Upload a csv file', type='csv')

if uploaded_data is not None:
    file = pd.read_csv(uploaded_data).head(50)
    st.write('Data Preview:')
    st.dataframe(file.head())

    clean_data_button = st.button('Clean Data')
    my_secret = os.environ['E2B_API_KEY']

    # Clean Data
    sandbox = Sandbox.create(api_key=my_secret)
    if clean_data_button:
        with st.spinner('Generating data summary...'):
            with st.spinner('Generating data summary...'):
                summary = generate_summary(file)
            with st.spinner('Generating cleaning script...'):
                response = cleaning_data_prompt(file, summary)
            csv_bytes = file.to_csv(index=False).encode()
            load_dotenv()
            try:
                sandbox.files.write("data.csv", csv_bytes)
                result = sandbox.run_code(response.strip())
                if result.error:
                    st.error(f"Execution error: {result.error}")
                else:
                    content = sandbox.files.read('cleaned_data.csv')
                    st.success("Successfully loaded cleaned data!")
                    cleaned_df = pd.read_csv(io.StringIO(content))
                    cleaned_df.to_csv("cleaned_data.csv", index=False)
                    st.dataframe(cleaned_df.head())
                    st.session_state.cleaned = True
                    clean_data_button = False
            except Exception as e:
                st.error(f"Sandbox error: {e}")

        # Train Model
    if st.session_state.cleaned:
        train_button = st.button('Train Model')
        if train_button:
            cleaned_df = pd.read_csv('cleaned_data.csv')
            with st.spinner('Generating data summary...'):
                summary = generate_summary(cleaned_df)
            with st.spinner('Generating training script...'):
                 trainingModel = training_model_prompt(cleaned_df, summary)
                 csv_bytes = cleaned_df.to_csv(index=False).encode()
                 sandbox.files.write("data.csv", csv_bytes)
            with st.spinner('Training model...'):
                 result = sandbox.run_code(trainingModel.strip())
                 if result.error:
                     st.error(f"Execution error: {result.error}")
                 else:
                     model_base64 = sandbox.files.read("model.pkl.b64")
                     model_bytes = base64.b64decode(model_base64)
                     with open("model.pkl", "wb") as f:
                         f.write(model_bytes)
                     model = joblib.load("model.pkl")
                     st.success("Model Trained successfully!")
                     metrics_json = sandbox.files.read("metrics.json")
                     metrics = json.loads(metrics_json)
                     st.json(metrics)
                     st.session_state.trained = True
                     train_button = False
                     st.session_state.cleaned = False
    # Hyperparameter Tuning
    if st.session_state.trained:
        hyperparameter_button = st.button('Hyperparameter Tuning')
        if hyperparameter_button:
            model = joblib.load("model.pkl")
            model_type = type(model).__name__
            cleaned_df = pd.read_csv('cleaned_data.csv')
            summary = generate_summary(cleaned_df)
    
            with st.spinner("Generated Tuning Script:"):
                tuning_script = hyperparameter_tuning_prompt(summary, model_type)
    
            csv_bytes = cleaned_df.to_csv(index=False).encode()
            sandbox.files.write("data.csv", csv_bytes)
            with st.spinner("Hyperparameter Tuning..."):
                result = sandbox.run_code(tuning_script)
                if result.error:
                    st.error(f"Tuning error: {result.error}")
                else:
                     model_base64 = sandbox.files.read("tuned_model.pkl.b64")
                     model_bytes = base64.b64decode(model_base64)
                     with open("tuned_model.pkl", "wb") as f:
                         f.write(model_bytes)
                     st.success(f"model {model_type} tunned successfully!")
                     metrics_json = sandbox.files.read("metrics.json")
                     metrics = json.loads(metrics_json)
                     st.json(metrics)
                     hyperparameter_button = False
                     st.session_state.trained = False