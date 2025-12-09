import streamlit as st
import pandas as pd
import joblib

# 1. Load Model and Data
try:
    model = joblib.load('rf_model.pkl')
    test_data = pd.read_csv('processed_test_data.csv')
except FileNotFoundError:
    st.error("Files missing! Run 'train_model.py' first.")
    st.stop()

st.set_page_config(page_title="HR Retention Radar", page_icon="🎯")
st.title("HR Retention Radar 🎯")
st.markdown("### Real-Time Prediction on IBM Dataset")

# 2. Sidebar Selection
st.sidebar.header("Select Employee Profile")
# Allow user to pick a row from the test set
row_index = st.sidebar.selectbox("Select Employee Index (Test Set)", test_data.index)

# Get row data
selected_row = test_data.loc[row_index]
actual_status = "Left Company" if selected_row['Actual_Attrition'] == 1 else "Stayed"

# Prepare data for prediction (remove target)
features = selected_row.drop('Actual_Attrition')
features_df = pd.DataFrame([features])

# 3. Display Info
st.subheader(f"Employee Profile #{row_index}")
col1, col2, col3 = st.columns(3)
col1.metric("Age", int(selected_row['Age']))
col2.metric("Monthly Income", f"${int(selected_row['MonthlyIncome'])}")
col3.metric("OverTime", "Yes" if selected_row['OverTime'] == 1 else "No")

# 4. Prediction Button
if st.button("Run Prediction"):
    prediction_prob = model.predict_proba(features_df)[0][1]
    risk_score = round(prediction_prob * 100, 1)

    st.divider()
    if risk_score > 50:
        st.error(f"⚠️ HIGH RISK: {risk_score}% probability of leaving.")
    else:
        st.success(f"✅ LOW RISK: {risk_score}% probability of leaving.")

    st.write(f"**Actual Status:** {actual_status}")

    if (risk_score > 50 and actual_status == "Left Company") or (risk_score < 50 and actual_status == "Stayed"):
        st.info("The model predicted correctly! 🎉")
    else:
        st.warning("The model predicted incorrectly.")