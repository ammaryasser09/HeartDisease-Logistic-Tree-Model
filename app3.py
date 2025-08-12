import streamlit as st
import onnxruntime as ort
import numpy as np

@st.cache_resource
def load_model():
    return ort.InferenceSession("lg.onnx")  

model = load_model()


input_name = model.get_inputs()[0].name

st.title("Heart Disease Prediction App 💓")
st.write("Enter the details below to predict the risk of heart disease.")

age = st.number_input("Age", min_value=1, max_value=120, value=30)
sex = st.selectbox("Sex (1 = male, 0 = female)", [0, 1])
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = true, 0 = false)", [0, 1])
restecg = st.selectbox("Resting ECG Results (0-2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = st.selectbox("Exercise Induced Angina (1 = yes, 0 = no)", [0, 1])
oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=1.0)
slope = st.selectbox("Slope of the Peak Exercise ST Segment (0-2)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect)", [1, 2, 3])


if st.button("Predict"):
 
    input_data = np.array([[
    age, sex, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal
]], dtype=np.float32)


    
    prediction = model.run(None, {input_name: input_data})

    
    result = int(prediction[0][0])  

    if result == 1:
        st.error("⚠ High risk of heart disease!")
    else:
        st.success("✅ Low risk of heart disease.")
