import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Load Dataset
print("Loading dataset...")
try:
    df = pd.read_csv('dataset.csv')
except FileNotFoundError:
    print("Error: Please download the 'WA_Fn-UseC_-HR-Employee-Attrition.csv' from Kaggle and rename it to 'dataset.csv'")
    exit()

# 2. Preprocessing
print("Preprocessing data...")
drop_cols = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df_clean = df.drop(drop_cols, axis=1, errors='ignore')

# Encode Text to Numbers
label_encoders = {}
categorical_cols = df_clean.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le

# 3. Train Model
X = df_clean.drop('Attrition', axis=1)
y = df_clean['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Random Forest Model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train, y_train)

# 4. Save Artifacts for the App
print("Saving model and test data...")
joblib.dump(rf_model, 'rf_model.pkl')

# Save processed test data so the App can simulate real predictions
X_test_with_target = X_test.copy()
X_test_with_target['Actual_Attrition'] = y_test
X_test_with_target.to_csv('processed_test_data.csv', index=False)

print("Success! Run 'streamlit run app.py' to launch the prototype.")