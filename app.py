import streamlit as st
import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt

# -----------------------------
# Create Model (same as training)
# -----------------------------
def create_model(input_shape):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense

    model = Sequential([
        Dense(16, activation='relu', input_shape=(input_shape,)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    return model

# -----------------------------
# Load Model Weights
# -----------------------------
model = create_model(8)
model.load_weights("model/model.weights.h5")

# -----------------------------
# Load Scaler
# -----------------------------
with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -----------------------------
# Load Dataset (for SHAP background)
# -----------------------------
df = pd.read_csv("data/diabetes.csv")
X = df.drop("Outcome", axis=1)
X_scaled = scaler.transform(X)

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Medical AI", layout="centered")

st.title("🧠 Explainable Medical Diagnosis System")
st.write("Predict Diabetes with AI + SHAP")

# -----------------------------
# Input Fields
# -----------------------------
pregnancies = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose Level", 0, 200)
bp = st.number_input("Blood Pressure", 0, 150)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 120)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict"):
    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0][0]

    if prediction > 0.5:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk")

    # -----------------------------
    # SHAP Explanation
    # -----------------------------
    st.markdown("### 🔎 Why this prediction?")

    # Use small background for speed
    explainer = shap.KernelExplainer(model.predict, X_scaled[:50])
    shap_values = explainer.shap_values(input_scaled)

    # Fix shape
    shap_values_clean = np.squeeze(shap_values)

    # -----------------------------
    # Feature Contribution Table
    # -----------------------------
    shap_df = pd.DataFrame([shap_values_clean], columns=X.columns)

    st.subheader("📊 Feature Contributions")
    st.dataframe(shap_df)

    # -----------------------------
    # Human-Friendly Explanation
    # -----------------------------
    st.subheader("🧾 Interpretation (Simple Explanation)")

    feature_names = X.columns
    contributions = shap_values_clean

    positive_features = []
    negative_features = []

    for name, value in zip(feature_names, contributions):
        if value > 0:
            positive_features.append((name, value))
        else:
            negative_features.append((name, value))

    # Sort by impact
    positive_features = sorted(positive_features, key=lambda x: abs(x[1]), reverse=True)
    negative_features = sorted(negative_features, key=lambda x: abs(x[1]), reverse=True)

    explanation = ""

    if positive_features:
        explanation += "🔴 Factors increasing diabetes risk:\n"
        for name, val in positive_features[:3]:
            explanation += f"- {name} is increasing the risk (impact: {val:.2f})\n"

    if negative_features:
        explanation += "\n🟢 Factors reducing diabetes risk:\n"
        for name, val in negative_features[:3]:
            explanation += f"- {name} is reducing the risk (impact: {val:.2f})\n"

    st.markdown(f"```{explanation}```")

    # -----------------------------
    # SHAP Visualization
    # -----------------------------
    shap.summary_plot(
        shap_values_clean.reshape(1, -1),
        pd.DataFrame(input_data, columns=X.columns),
        show=False
    )

    st.pyplot(plt)