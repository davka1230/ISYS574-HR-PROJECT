# HR Attrition Prediction Project 📉
**ISYS 574: Group Project**

## 📌 Project Overview
This project leverages Machine Learning to predict employee attrition using the IBM HR Analytics dataset. We built a Random Forest classifier to identify employees at risk of leaving, enabling HR to take proactive retention measures.

## 🛠 Methodology
1. **Data:** IBM HR Analytics Dataset (Kaggle).
2. **Preprocessing:** Label Encoding and Feature Selection.
3. **Model:** Random Forest Classifier (Class Weight Balanced).
4. **App:** Streamlit Dashboard for real-time predictions on the test set.

## 🚀 Results
* **Accuracy:** 86%
* **Top Predictors:** OverTime, MonthlyIncome, Age.

## 💻 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Train the model: `python train_model.py`
3. Run the dashboard: `streamlit run app.py`