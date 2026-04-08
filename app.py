import streamlit as st
import numpy as np
import pickle

# Load reduced model
with open("heart_model_top7.pkl", "rb") as f:
    model = pickle.load(f)

st.title(" Heart Disease Prediction")
st.markdown("### Using Top 7 Clinical Features")

# Collect inputs
age = st.slider("Age", 20, 80, 50)
sex = st.selectbox("Sex (1=Male, 0=Female)", [1, 0])
cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
exang = st.selectbox("Exercise-Induced Angina (1=True, 0=False)", [0, 1])
thalach = st.slider("Max Heart Rate Achieved", 70, 200, 130)
chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 250)
oldpeak = st.slider("ST Depression Induced by Exercise", 0.0, 6.5, 1.0)
thal = st.selectbox("Thalassemia (0=Normal, 1=Fixed, 2=Reversible)", [0, 1, 2])

if st.button("Predict"):
    X_input = np.array([oldpeak, sex, cp, exang, thalach, chol, thal]).reshape(1, -1)
    X_norm = (X_input - model["means"]) / model["stds"]
    z = np.dot(X_norm, model["weights"]) + model["bias"]
    prob = 1 / (1 + np.exp(-z))

    prob_value = float(prob.item())
    pred = 1 if prob_value >= 0.5 else 0

    st.write(f"**Raw Probability:** {prob_value:.4f}")

    if pred == 1:
        st.error(f" Heart Disease Detected (Confidence: {prob_value * 100:.2f}%)")
    else:
        st.success(f" No Heart Disease (Confidence: {(1 - prob_value) * 100:.2f}%)")

    # Feature importance explanation
    st.markdown("---")
    st.markdown("### Feature Influence on Prediction")
    weights = model["weights"].flatten()
    for feat, w in zip(model["features"], weights):
        st.write(f"- **{feat}** → weight = {w:.3f}")