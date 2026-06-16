import numpy as np
import joblib 
import pandas as pd
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

import os

# Setting page Configurration
st.set_page_config(page_title="Apex Card Guard", page_icon="🛡", layout="centered")
st.title("🛡 Apex Card Guard: Real-Time Fraud Assessment")
st.write("Enter the transactions below to evaluate the probability score")

# Get the directory of the current script
@st.cache_resource
def load_all_assets():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_names = ["Card_fraud_detector_model.pk1", "Labelencoder.pk1", "model_features.pk1"]
    return [joblib.load(os.path.join(script_dir, file)) for file in file_names]
model, label, features = load_all_assets()

try:
    model,label,features = load_all_assets()
except FileNotFoundError:
    st.error("Model file not found!, Ensure Card_fraud_detector_model.pk1, Labelencoder.pk1, model_features.pk1 are in the same" \
    "folder as the script")
    st.stop()


st.subheader("Transaction Metadata")
col1, col2 = st.columns(2)

#Populating Selectbox dynamically from my actual trained label classes
with col1:
    amt = st.number_input("Transaction amount ($)", min_value=0.1, max_value=10000.0, value=25.0, step=1.0)
    try:
        category_choice = [x for x in label.classes_ if x not in ["M","F","Female", "Male"]] 
    except:
        category_choice = ['entertainment','food_dining', 'gas_tranport', 'grocery_pos', 'health_fitness','home', 'kids_pet','misc_pos','shopping_pos','travel']

    category = st.selectbox("Expenses category",'category choices')
    gender = st.selectbox("Card_Holder Gender", ['M','F'])
    city_pop = st.number_input("City Popultion Size", min_value=10, max_value=5000000,value=5000,step=100)

with col2:
    age = st.slider("Card holder age (years)", min_value=18,max_value=110, value=35)
    hour = st.slider("Hour of transaction (0-23)",min_value=0, max_value=23, value=12)
    day_of_week = st.selectbox("Day of week", options=[0,1,2,3,4,5,6], format_func=lambda x: ['Sun','Mon','Tue','Wed','Thur','Fri','Sat'][x])

# Geographical tracking 
st.markdown("### Location Setting")
col3, col4 = st.columns(2)

with col3:
    latitude = st.number_input("Card holder latitude locations", value=40.0)
    longitude = st.number_input("Card holder longitude locations", value=74.0)
    
#Additional inputs for geographical tracking properties
merch_zip_code = st.number_input("merchant_zipcode (-1 if unknown)", value=1)
state = st.text_input("State Code (e.g AKS, EBS,LGS)", value="AKS", max_chars=3)

#Prediction Buttton
if st.button("Check transaction risk"):
    #Dynamically encoding categories using the loaded labellabel
    try:
        encoded_category = label.transform([category])[0]
    except:
        category_mapping = {cat: i for i,cat in enumerate(category_choice) }
        encoded_category = category_mapping.get(category,0)

    #Standard translation mapping for gender profile
    gender_mapping = {'M':1, 'F':0}

    #Simple integer mapping strategy for profile features
    encoded_state  = 1

    #processing input into structured dictionary mactching the exact trainning properties
    input_data = {
        'category': encoded_category,
        'amt': amt,
        'gender': gender_mapping.get(gender, 0),
        'state': encoded_state,
        'zip': 0,
        'latitude': latitude,
        'longitude': longitude,
        'city_pop': city_pop,
        'merch_zipcode': merch_zip_code,
        'hour':hour,
        'day_of_week':day_of_week,
        'age':age

    }

    #Tranforming dictionary data into structured dataframe array
    input_df = pd.DataFrame([input_data])

    #Checking  structure integrity against columns matrices
    for col in features:
        if col not in input_df.columns:
            input_df[col] = 0

    #Explicitly enforce identical feature structure alignment prior to pipline processing
    input_df = input_df[features]

    #General evaluation for prediction
    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.markdown("---")
   
    if prediction ==1 or probability > 0.5:
        st.error(f"**High alert: Potential fraud detected!** (Risk source: {probability: .1%})")
        st.write("This transaction exhibits behaviour highly consistenet with standar fraud risk indicators.")
    else:
        st.success(f"**Transactions appears legitmate!** (Risk source: {probability: .1%})")
        st.write("Risk metrics fall confortably with normal user profiles.")
    
st.markdown("---")   
github_username = "Eliteview"
custom_name = "Eliteview"
profile_pic_url = f"https://github.com/{github_username}.png"

footer_html = f"""
<div style="display: flex; align-items:center; justify-content:center; gap:12px; margin-top:20px; padding-bottom:20px;">
<img src="{profile_pic_url}" style="border-radius:50%; width:50px; height:50px; border:2px; solid #ff4b4b;">
<span style="font-family: san-serif; color:#555555; font-size:16px;">
Developed by <strong style="color: #ff4b4b;">{custom_name}</strong>
</span>
    </div>
"""
st.markdown(footer_html, unsafe_allow_html=True)

    





